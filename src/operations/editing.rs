//! Time-domain editing: trimming, padding, splitting, concatenating, stacking
//! sources as channels, mixing, fading, repeating, reversing and removing silence,
//! as the methods of [`AudioEditing`]. Most work on mono and multi-channel audio
//! alike. To trim silence by frame energy relative to the loudest frame rather
//! than by an absolute threshold, see
//! [Choosing between overlapping APIs](crate::operations#choosing-between-overlapping-apis).
//!
//! ```rust
//! use audio_samples::{AudioEditing, AudioSamples, sample_rate};
//! use ndarray::Array1;
//!
//! // One second at 100 Hz.
//! let audio = AudioSamples::new_mono(Array1::<f32>::zeros(100), sample_rate!(100))?;
//!
//! // Keep 0.25 s to 0.75 s: samples 25 to 74.
//! let trimmed = audio.trim(0.25, 0.75)?;
//! assert_eq!(trimmed.samples_per_channel().get(), 50);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Conventions
//!
//! Times are in seconds and converted to samples with the audio's sample rate.
//!
//! [`AudioEditing`]: crate::operations::traits::AudioEditing

use std::num::NonZeroUsize;

use crate::operations::types::{FadeCurve, NoiseColor, PadSide};

#[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
use crate::operations::types::{PerturbationConfig, PerturbationMethod};
use crate::repr::{AudioData, with_slice_mut};
use crate::traits::apply_gain_to_sample;
use crate::utils::seconds_to_samples;
use crate::{
    AudioEditing, AudioSampleError, AudioSampleResult, AudioSamples, AudioTypeConversion,
    ChannelRequirement, ConvertTo, LayoutError, ParameterError, StandardSample,
};

use ndarray::{Array1, Array2, Axis, s};
use non_empty_slice::{NonEmptySlice, NonEmptyVec};

#[cfg(feature = "random-generation")]
use rand::Rng;

/// Validates time bounds for trim operations
fn validate_time_bounds(start: f64, end: f64, duration: f64) -> AudioSampleResult<()> {
    if !(start.is_finite() && start >= 0.0) {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "start_seconds",
            format!("got {start} s; the start time must be a finite number, 0 or more"),
        )));
    }
    if !end.is_finite() || end <= start {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "end_seconds",
            format!(
                "end time {end} s is not after start time {start} s; the end must be later than the start"
            ),
        )));
    }
    if end > duration {
        return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
            "end_seconds",
            end,
            start,
            duration,
            "the end time must not be past the end of the audio",
        )));
    }
    Ok(())
}

/// Returns the half-open `(start, end)` ranges that survive silence removal.
///
/// Every maximal run of `true` (silent) entries at least `min_run` long
/// (and at least one entry) is removed; all other entries, including shorter
/// silent runs, are kept. Adjacent kept entries form one range.
fn kept_segments(silent: &[bool], min_run: usize) -> Vec<(usize, usize)> {
    let min_run = min_run.max(1);
    let n = silent.len();
    let mut segments = Vec::new();
    let mut keep_start = 0usize;
    let mut i = 0usize;
    while i < n {
        if silent[i] {
            let run_start = i;
            while i < n && silent[i] {
                i += 1;
            }
            if i - run_start >= min_run {
                if keep_start < run_start {
                    segments.push((keep_start, run_start));
                }
                keep_start = i;
            }
        } else {
            i += 1;
        }
    }
    if keep_start < n {
        segments.push((keep_start, n));
    }
    segments
}

/// Applies a per-sample gain ramp to a contiguous slice.
///
/// Position for sample `i` is computed as `start + i as f64 * step` - a
/// multiply rather than a sequential accumulation - so there is no
/// loop-carried dependency on the position value and LLVM can vectorise the
/// gain computation across multiple samples in parallel.
///
/// Use a negative `step` for a fade-out ramp (position counts down from
/// `start` towards zero).  `gain_fn` is monomorphised for each call site so
/// the gain formula is inlined directly into the loop body.
///
/// The gain is applied with `apply_gain_to_sample`, so integer sample types
/// get fractional gains (rounded and saturated on the normalised scale)
/// instead of a gain truncated to an integer.
#[inline(always)]
fn apply_gain_to_slice<T, F>(slice: &mut [T], step: f64, start: f64, gain_fn: F)
where
    T: StandardSample,
    F: Fn(f64) -> f64,
{
    for (i, x) in slice.iter_mut().enumerate() {
        *x = apply_gain_to_sample(*x, gain_fn(start + i as f64 * step));
    }
}

impl<T> AudioEditing for AudioSamples<'_, T>
where
    T: StandardSample,
    Self: AudioTypeConversion<Sample = T>,
{
    /// Returns a time-reversed copy of the signal.
    ///
    /// All channels are reversed independently.  The sample rate and
    /// channel count are preserved.
    ///
    /// # Returns
    /// A new [`AudioSamples`] with the sample order reversed.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    ///
    /// let audio = AudioSamples::new_mono(
    ///     array![1.0f32, 2.0, 3.0], sample_rate!(44100),
    /// )?;
    /// let rev = audio.reverse();
    /// assert_eq!(rev[0], 3.0);
    /// assert_eq!(rev[1], 2.0);
    /// assert_eq!(rev[2], 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn reverse<'b>(&self) -> AudioSamples<'b, T> {
        match self.data() {
            AudioData::Mono(arr) => {
                // Reverse the 1D array using ndarray's reverse slicing
                let reversed = arr.slice(s![..;-1]).to_owned();

                // SAFETY: `reversed` has as many samples as `self`, which is non-empty.
                AudioSamples::new(
                    unsafe { AudioData::from_array1(reversed) },
                    self.sample_rate(),
                )
            }
            AudioData::Multi(arr) => {
                // Reverse along the time axis (axis 1)
                let reversed = arr.slice(s![.., ..;-1]).to_owned();
                // SAFETY: `reversed` has the same shape as `self`, which is non-empty.
                AudioSamples::new(
                    unsafe { AudioData::from_array2(reversed) },
                    self.sample_rate(),
                )
            }
        }
    }

    /// Reverses the sample order in place.
    ///
    /// All channels are reversed independently.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// Does not fail.
    fn reverse_in_place(&mut self) -> AudioSampleResult<()> {
        match self.data_mut() {
            AudioData::Mono(arr) => {
                arr.with_slice_mut(<[T]>::reverse);
            }
            AudioData::Multi(arr) => {
                // Reverse along the time axis (axis 1)
                for channel in arr.axis_iter_mut(Axis(0)) {
                    with_slice_mut(channel, <[T]>::reverse);
                }
            }
        }
        Ok(())
    }

    /// Extracts a segment of audio between two time boundaries.
    ///
    /// Works on both mono and multi-channel audio.  Time values are
    /// converted to sample indices using the signal's sample rate.
    ///
    /// # Arguments
    /// - `start_seconds` - start of the segment in seconds (`>= 0`).
    /// - `end_seconds` - end of the segment in seconds
    ///   (`> start_seconds`, `<= duration`).
    ///
    /// # Returns
    /// A new [`AudioSamples`] containing the requested segment.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if `start_seconds < 0`,
    ///   `end_seconds <= start_seconds`, or `end_seconds` exceeds the
    ///   signal duration.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::Array1;
    ///
    /// let audio = AudioSamples::new_mono(
    ///     Array1::<f32>::zeros(100), sample_rate!(100),
    /// )?;
    /// let trimmed = audio.trim(0.25, 0.75)?;
    /// assert_eq!(trimmed.samples_per_channel().get(), 50);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn trim<'b>(
        &self,
        start_seconds: f64,
        end_seconds: f64,
    ) -> AudioSampleResult<AudioSamples<'b, T>> {
        let duration: f64 = self.duration_seconds();
        validate_time_bounds(start_seconds, end_seconds, duration)?;

        let start_sample = seconds_to_samples(start_seconds, self.sample_rate());
        let end_sample = seconds_to_samples(end_seconds, self.sample_rate());

        match self.data() {
            AudioData::Mono(arr) => {
                if end_sample > arr.len().get() {
                    return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                        "end_seconds",
                        format!(
                            "end time {end_seconds} s falls at sample {}, past the last sample {}; use an earlier end time",
                            end_sample,
                            arr.len().get()
                        ),
                    )));
                }
                let trimmed = arr.slice(s![start_sample..end_sample]).to_owned();
                AudioSamples::new_mono(trimmed, self.sample_rate())
            }
            AudioData::Multi(arr) => {
                if end_sample > arr.ncols().get() {
                    return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                        "end_seconds",
                        format!(
                            "end time {end_seconds} s falls at sample {}, past the last sample {}; use an earlier end time",
                            end_sample,
                            arr.ncols().get()
                        ),
                    )));
                }
                let trimmed = arr.slice(s![.., start_sample..end_sample]).to_owned();
                AudioSamples::new_multi_channel(trimmed, self.sample_rate())
            }
        }
    }

    /// Extracts a time-bounded segment in place, replacing `self`.
    ///
    /// In-place twin of [`trim`](Self::trim).
    ///
    /// # Errors
    /// See [`trim`](Self::trim).
    fn trim_in_place(&mut self, start_seconds: f64, end_seconds: f64) -> AudioSampleResult<()> {
        *self = self.trim(start_seconds, end_seconds)?.into_owned();
        Ok(())
    }

    /// Adds silence (or a constant value) at the beginning and/or end.
    ///
    /// Works on both mono and multi-channel audio.
    ///
    /// # Arguments
    /// - `pad_start_seconds` - duration of padding prepended, in seconds.
    ///   Must be `>= 0`.
    /// - `pad_end_seconds` - duration of padding appended, in seconds.
    ///   Must be `>= 0`.
    /// - `pad_value` - the sample value used for the padded region
    ///   (typically the zero value of `T` for silence).
    ///
    /// # Returns
    /// A new [`AudioSamples`] with the requested padding applied.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if either padding
    ///   duration is negative.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::Array1;
    ///
    /// let audio = AudioSamples::new_mono(
    ///     Array1::from_elem(5, 1.0f32), sample_rate!(10),
    /// )?;
    /// // 0.2 s at 10 Hz = 2 samples each side
    /// let padded = audio.pad(0.2, 0.2, 0.0)?;
    /// assert_eq!(padded.samples_per_channel().get(), 9);
    /// assert_eq!(padded[0], 0.0);
    /// assert_eq!(padded[2], 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn pad<'b>(
        &self,
        pad_start_seconds: f64,
        pad_end_seconds: f64,
        pad_value: T,
    ) -> AudioSampleResult<AudioSamples<'b, T>> {
        if !pad_start_seconds.is_finite()
            || !pad_end_seconds.is_finite()
            || pad_start_seconds < 0.0
            || pad_end_seconds < 0.0
        {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "pad_start_seconds/pad_end_seconds",
                format!(
                    "got {pad_start_seconds} s and {pad_end_seconds} s; padding durations must be 0 or more"
                ),
            )));
        }

        let start_samples = seconds_to_samples(pad_start_seconds, self.sample_rate());
        let end_samples = seconds_to_samples(pad_end_seconds, self.sample_rate());

        match self.data() {
            AudioData::Mono(arr) => {
                let n = arr.len().get();
                let total = start_samples + n + end_samples;
                let mut v: Vec<T> = Vec::with_capacity(total);
                v.resize(start_samples, pad_value);
                match arr.as_slice() {
                    Some(src) => v.extend_from_slice(src),
                    None => v.extend(arr.iter().copied()),
                }
                v.resize(total, pad_value);
                AudioSamples::new_mono(Array1::from(v), self.sample_rate())
            }
            AudioData::Multi(arr) => {
                let total_length = start_samples + arr.ncols().get() + end_samples;
                let mut padded = Array2::from_elem((arr.nrows().get(), total_length), pad_value);

                // Copy original data to the middle
                padded
                    .slice_mut(s![.., start_samples..start_samples + arr.ncols().get()])
                    .assign(&arr.view());

                AudioSamples::new_multi_channel(padded, self.sample_rate())
            }
        }
    }

    /// Adds padding in place, replacing `self`.
    ///
    /// In-place twin of [`pad`](Self::pad).
    ///
    /// # Errors
    /// See [`pad`](Self::pad).
    fn pad_in_place(
        &mut self,
        pad_start_seconds: f64,
        pad_end_seconds: f64,
        pad_value: T,
    ) -> AudioSampleResult<()> {
        *self = self
            .pad(pad_start_seconds, pad_end_seconds, pad_value)?
            .into_owned();
        Ok(())
    }

    /// Pads with a constant value on the right to reach a target sample count.
    ///
    /// If the signal already has `target_num_samples` or more samples per
    /// channel it is returned unchanged (as an owned clone).
    ///
    /// # Arguments
    /// - `target_num_samples` - desired number of samples per channel.
    /// - `pad_value` - the sample value used for the padded region.
    ///
    /// # Returns
    /// A new [`AudioSamples`] with at least `target_num_samples` samples
    /// per channel.
    ///
    /// # Errors
    /// None in practice (the result is never empty); the `Result` is kept for
    /// API consistency.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    ///
    /// let audio = AudioSamples::new_mono(
    ///     array![1.0f32, 2.0, 3.0], sample_rate!(44100),
    /// )?;
    /// let padded = audio.pad_samples_right(6, 0.0)?;
    /// assert_eq!(padded.samples_per_channel().get(), 6);
    /// assert_eq!(padded[3], 0.0); // padded region is silent
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn pad_samples_right<'b>(
        &self,
        target_num_samples: usize,
        pad_value: T,
    ) -> AudioSampleResult<AudioSamples<'b, T>> {
        let current_num_samples = self.samples_per_channel().get();
        if target_num_samples <= current_num_samples {
            return Ok(self.clone().into_owned());
        }

        // Work in samples directly: a round trip through seconds truncates
        // and could come out one sample short. Each output sample is written
        // once: the samples are copied, then the padding is appended.
        let pad = target_num_samples - current_num_samples;
        let push_row = |out: &mut Vec<T>, row: ndarray::ArrayView1<'_, T>| {
            match row.as_slice() {
                Some(x) => out.extend_from_slice(x),
                None => out.extend(row.iter().copied()),
            }
            out.extend(std::iter::repeat_n(pad_value, pad));
        };
        match self.data() {
            AudioData::Mono(arr) => {
                let mut out = Vec::with_capacity(target_num_samples);
                push_row(&mut out, arr.as_view());
                AudioSamples::new_mono(Array1::from_vec(out), self.sample_rate())
            }
            AudioData::Multi(arr) => {
                let n_rows = arr.nrows().get();
                let mut out = Vec::with_capacity(n_rows * target_num_samples);
                for row in arr.as_view().outer_iter() {
                    push_row(&mut out, row);
                }
                let out =
                    Array2::from_shape_vec((n_rows, target_num_samples), out).map_err(|e| {
                        crate::AudioSampleError::Layout(crate::LayoutError::shape_error(
                            "pad_samples_right",
                            e,
                        ))
                    })?;
                AudioSamples::new_multi_channel(out, self.sample_rate())
            }
        }
    }

    /// Pads on the right to a target sample count in place, replacing `self`.
    ///
    /// In-place twin of [`pad_samples_right`](Self::pad_samples_right).
    ///
    /// # Errors
    /// See [`pad_samples_right`](Self::pad_samples_right).
    fn pad_samples_right_in_place(
        &mut self,
        target_num_samples: usize,
        pad_value: T,
    ) -> AudioSampleResult<()> {
        *self = self
            .pad_samples_right(target_num_samples, pad_value)?
            .into_owned();
        Ok(())
    }

    /// Pads the signal to reach a target duration.
    ///
    /// Padding is added on the side specified by `pad_side`.  If the
    /// signal is already at least as long as `target_duration_seconds`
    /// it is returned unchanged (as an owned clone).
    ///
    /// # Arguments
    /// - `target_duration_seconds` - desired length in seconds.
    /// - `pad_value` - the sample value used for the padded region.
    /// - `pad_side` - which end to pad ([`PadSide::Left`] or
    ///   [`PadSide::Right`]).
    ///
    /// # Returns
    /// A new [`AudioSamples`] at least `target_duration_seconds` long.
    ///
    /// # Errors
    /// Propagates any error from the underlying [`pad`] call.
    ///
    /// [`pad`]: Self::pad
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use audio_samples::operations::types::PadSide;
    /// use ndarray::Array1;
    ///
    /// // 100 samples at 100 Hz = 1.0 s
    /// let audio = AudioSamples::new_mono(
    ///     Array1::<f32>::ones(100), sample_rate!(100),
    /// )?;
    /// // Pad to 1.5 s on the right → 50 extra samples of silence
    /// let padded = audio.pad_to_duration(1.5, 0.0, PadSide::Right)?;
    /// assert_eq!(padded.samples_per_channel().get(), 150);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn pad_to_duration<'b>(
        &self,
        target_duration_seconds: f64,
        pad_value: T,
        pad_side: PadSide,
    ) -> AudioSampleResult<AudioSamples<'b, T>> {
        let current_duration = self.duration_seconds();

        if target_duration_seconds <= current_duration {
            return Ok(self.clone().into_owned());
        }

        let total_target_samples =
            seconds_to_samples(target_duration_seconds, self.sample_rate().get());
        let current_samples = self.samples_per_channel().get();
        let total_padding_samples = total_target_samples - current_samples;

        let (pad_start_samples, pad_end_samples) = match pad_side {
            PadSide::Left => (total_padding_samples, 0),
            PadSide::Right => (0, total_padding_samples),
        };

        let padded = self.pad(
            pad_start_samples as f64 / f64::from(self.sample_rate().get()),
            pad_end_samples as f64 / f64::from(self.sample_rate().get()),
            pad_value,
        )?;

        Ok(padded)
    }

    /// Pads to a target duration in place, replacing `self`.
    ///
    /// In-place twin of [`pad_to_duration`](Self::pad_to_duration).
    ///
    /// # Errors
    /// See [`pad_to_duration`](Self::pad_to_duration).
    fn pad_to_duration_in_place(
        &mut self,
        target_duration_seconds: f64,
        pad_value: T,
        pad_side: PadSide,
    ) -> AudioSampleResult<()> {
        *self = self
            .pad_to_duration(target_duration_seconds, pad_value, pad_side)?
            .into_owned();
        Ok(())
    }

    /// Splits the signal into segments of a fixed duration.
    ///
    /// The last segment may be shorter than `segment_duration_seconds`
    /// if the signal does not divide evenly.  Works on both mono and
    /// multi-channel audio.
    ///
    /// # Arguments
    /// - `segment_duration_seconds` - target length of each segment in
    ///   seconds.  Must be `> 0` and must not exceed the signal length.
    ///
    /// # Returns
    /// A vector of segments in chronological order.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if the duration is not
    ///   positive or exceeds the signal length.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::Array1;
    ///
    /// let audio = AudioSamples::new_mono(
    ///     Array1::<f32>::zeros(100), sample_rate!(100),
    /// )?;
    /// let segments = audio.split(0.25)?;
    /// assert_eq!(segments.len(), 4);
    /// assert_eq!(segments[0].samples_per_channel().get(), 25);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn split(
        &self,
        segment_duration_seconds: f64,
    ) -> AudioSampleResult<Vec<AudioSamples<'static, T>>> {
        if !(segment_duration_seconds.is_finite() && segment_duration_seconds > 0.0) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "segment_duration_seconds",
                format!(
                    "got {segment_duration_seconds} s; the segment duration must be a finite number above 0"
                ),
            )));
        }

        let segment_samples =
            seconds_to_samples(segment_duration_seconds, self.sample_rate().get());
        let total_samples = self.samples_per_channel().get();

        if segment_samples > total_samples {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "segment_duration_seconds",
                format!(
                    "a segment of {segment_duration_seconds} s is {segment_samples} samples, longer than the audio ({total_samples} samples); use a shorter segment"
                ),
            )));
        }

        let mut segments = Vec::new();
        let mut start = 0;

        while start < total_samples {
            let end = (start + segment_samples).min(total_samples);

            match self.data() {
                AudioData::Mono(arr) => {
                    let segment = arr.slice(s![start..end]).to_owned();
                    segments.push(AudioSamples::new_mono(segment, self.sample_rate())?);
                }
                AudioData::Multi(arr) => {
                    let segment = arr.slice(s![.., start..end]).to_owned();
                    segments.push(AudioSamples::new_multi_channel(
                        segment,
                        self.sample_rate(),
                    )?);
                }
            }

            start += segment_samples;
        }

        Ok(segments)
    }

    /// Joins multiple audio segments end-to-end.
    ///
    /// All segments must share the same sample rate and channel count.
    /// The output preserves the order of the input slice.
    ///
    /// # Arguments
    /// - `segments` - the segments to join, in order.
    ///
    /// # Returns
    /// A single [`AudioSamples`] containing all segments concatenated.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if any segment has a
    ///   different sample rate from the first.
    /// - [`crate::AudioSampleError::Layout`] if any segment has a different
    ///   channel count or layout from the first.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    /// use non_empty_slice::non_empty_vec;
    ///
    /// let a = AudioSamples::new_mono(array![1.0f32, 2.0], sample_rate!(44100))?;
    /// let b = AudioSamples::new_mono(array![3.0f32, 4.0], sample_rate!(44100))?;
    /// let segments = non_empty_vec![a, b];
    /// let joined = AudioSamples::concatenate(&segments)?;
    /// assert_eq!(joined.as_slice().ok_or("the samples are not contiguous")?, &[1.0, 2.0, 3.0, 4.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn concatenate<'b>(
        segments: &'b NonEmptySlice<AudioSamples<'b, T>>,
    ) -> AudioSampleResult<AudioSamples<'b, T>> {
        // Validate all segments have the same sample rate and channel count
        let first_sample_rate = segments[0].sample_rate();
        let first_num_channels = segments[0].num_channels();
        for (idx, segment) in segments.iter().enumerate().skip(1) {
            if segment.sample_rate() != first_sample_rate {
                return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                    "segments",
                    format!(
                        "segment {idx} has sample rate {} Hz, but segment 0 has {first_sample_rate} Hz; resample the segments to one rate first",
                        segment.sample_rate()
                    ),
                )));
            }
            if segment.num_channels() != first_num_channels {
                return Err(LayoutError::channel_count_unsupported(
                    format!("concatenate (segment {idx})"),
                    ChannelRequirement::Exactly(first_num_channels.get()),
                    segment.num_channels().get(),
                )
                .into());
            }
        }

        let first_sample_rate = segments[0].sample_rate();
        let first_is_mono = segments[0].is_mono();

        if first_is_mono {
            let mut all_samples = Vec::new();
            for segment in segments {
                let owned_segment = segment.clone().into_owned();

                let segment = owned_segment.as_mono().ok_or_else(|| {
                    AudioSampleError::Layout(LayoutError::IncompatibleFormat {
                        operation: "concatenate".to_string(),
                        reason: "segment 0 is mono but a later segment is one-channel multi-channel audio; give every segment the same layout".to_string(),
                    })
                })?;
                all_samples.extend_from_slice(segment.as_slice().ok_or_else(|| {
                    AudioSampleError::Layout(LayoutError::NonContiguous {
                        operation: "concatenate".to_string(),
                        layout_type: "non-contiguous mono data".to_string(),
                    })
                })?);
            }

            let concatenated = Array1::from_vec(all_samples);
            AudioSamples::new_mono(concatenated, first_sample_rate)
        } else {
            let num_channels = segments[0].num_channels().get();
            let mut total_samples = 0;

            // Calculate total length
            for segment in segments {
                total_samples += segment.samples_per_channel().get();
            }

            // Create concatenated array
            let mut concatenated_data: Vec<T> =
                Vec::with_capacity(num_channels as usize * total_samples);

            // For each channel, concatenate all segments
            for channel_idx in 0..num_channels as usize {
                for segment in segments {
                    let owned_segment = segment.clone().into_owned();

                    let segment_multi = owned_segment.as_multi_channel().ok_or_else(|| {
                        AudioSampleError::Layout(LayoutError::IncompatibleFormat {
                            operation: "concatenate".to_string(),
                            reason: "segment 0 is multi-channel but a later segment is mono; give every segment the same layout".to_string(),
                        })
                    })?;
                    let channel_data = segment_multi.row(channel_idx);
                    concatenated_data.extend_from_slice(channel_data.as_slice().ok_or_else(
                        || {
                            AudioSampleError::Layout(LayoutError::NonContiguous {
                                operation: "concatenate".to_string(),
                                layout_type: "non-contiguous channel data".to_string(),
                            })
                        },
                    )?);
                }
            }

            let concatenated =
                Array2::from_shape_vec((num_channels as usize, total_samples), concatenated_data)?;

            AudioSamples::new_multi_channel(concatenated, first_sample_rate)
        }
    }

    /// Interleaves multiple mono signals into a single multi-channel signal.
    ///
    /// Each source becomes one channel in the output.  If only one source
    /// is provided it is returned unchanged (as an owned clone).
    ///
    /// # Arguments
    /// - `sources` - mono audio signals of equal length and sample rate.
    ///
    /// # Returns
    /// A multi-channel [`AudioSamples`] with one channel per source.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if any source is
    ///   multi-channel, or if the sources differ in sample rate or length.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let ch1 = AudioSamples::new_mono(array![1.0f32, 2.0], sample_rate!(44100))?;
    /// let ch2 = AudioSamples::new_mono(array![3.0f32, 4.0], sample_rate!(44100))?;
    /// let sources = NonEmptyVec::new(vec![ch1, ch2])?;
    /// let stereo = AudioSamples::stack(&sources)?;
    /// assert_eq!(stereo.num_channels().get(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn stack(sources: &NonEmptySlice<Self>) -> AudioSampleResult<AudioSamples<'static, T>> {
        if sources.len() == NonZeroUsize::MIN {
            return Ok(sources[0].clone().into_owned());
        }

        // Validate all sources have the same sample rate and length
        let first: &AudioSamples<T> = &sources[0];
        if first.is_multi_channel() {
            return Err(AudioSampleError::Layout(
                LayoutError::channel_count_unsupported(
                    "stack",
                    ChannelRequirement::Mono,
                    first.num_channels().get(),
                ),
            ));
        }

        for (idx, source) in sources.iter().enumerate().skip(1) {
            if source.is_multi_channel() {
                return Err(AudioSampleError::Layout(
                    LayoutError::channel_count_unsupported(
                        format!("stack (source at index {idx})"),
                        ChannelRequirement::Mono,
                        source.num_channels().get(),
                    ),
                ));
            }

            if source.sample_rate() != first.sample_rate() {
                return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                    "sources",
                    format!(
                        "source {idx} has sample rate {} Hz, but source 0 has {} Hz; resample the sources to one rate first",
                        source.sample_rate(),
                        first.sample_rate()
                    ),
                )));
            }
            if source.samples_per_channel() != first.samples_per_channel() {
                return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                    "sources",
                    format!(
                        "source {idx} has {} samples, but source 0 has {}; pad or trim the sources to the same length",
                        source.samples_per_channel(),
                        first.samples_per_channel()
                    ),
                )));
            }
        }

        // Create stacked array

        let num_sources = sources.len();
        let num_samples = first.samples_per_channel();
        let mut stacked = Array2::zeros((num_sources.get(), num_samples.get()));
        for (i, source) in sources.iter().enumerate() {
            if let AudioData::Mono(arr) = source.data() {
                stacked.slice_mut(s![i, ..]).assign(&arr.view());
            }
        }

        AudioSamples::new_multi_channel(stacked, first.sample_rate())
    }

    /// Produces a weighted sum of multiple audio sources.
    ///
    /// Computes `y[n] = Σ_k w_k · x_k[n]`. All sources must have the same
    /// sample rate, channel count, and length.  When `weights` is `None`,
    /// equal weighting (1 / N per source) is applied. The sum is not
    /// clipped for float sample types; for integer sample types it is
    /// computed in `f64` on the normalised `[-1, 1]` scale, then rounded and
    /// saturated.
    ///
    /// # Arguments
    /// - `sources` - the audio signals to mix.
    /// - `weights` - optional per-source gain factors.  Must have the
    ///   same length as `sources`.
    ///
    /// # Returns
    /// The mixed signal.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if the sources differ in
    ///   sample rate or length, or if the weights slice length does not
    ///   match the sources.
    /// - [`crate::AudioSampleError::Layout`] if the sources differ in
    ///   channel count.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::Array1;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let a = AudioSamples::new_mono(Array1::from_elem(4, 1.0f32), sample_rate!(44100))?;
    /// let b = AudioSamples::new_mono(Array1::from_elem(4, 3.0f32), sample_rate!(44100))?;
    /// let sources = NonEmptyVec::new(vec![a, b])?;
    /// let mixed = AudioSamples::mix(&sources, None)?;
    /// // Equal weighting: (1.0 + 3.0) / 2 = 2.0
    /// assert_eq!(mixed[0], 2.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn mix(
        sources: &NonEmptySlice<Self>,
        weights: Option<&NonEmptySlice<f64>>,
    ) -> AudioSampleResult<AudioSamples<'static, T>> {
        // Validate all sources have the same properties
        let first: &AudioSamples<T> = &sources[0];

        for (idx, source) in sources.iter().enumerate().skip(1) {
            if source.sample_rate() != first.sample_rate() {
                return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                    "sources",
                    format!(
                        "source {idx} has sample rate {} Hz, but source 0 has {} Hz; resample the sources to one rate first",
                        source.sample_rate(),
                        first.sample_rate()
                    ),
                )));
            }
            if source.num_channels() != first.num_channels() {
                return Err(LayoutError::channel_count_unsupported(
                    format!("mix (source {idx})"),
                    ChannelRequirement::Exactly(first.num_channels().get()),
                    source.num_channels().get(),
                )
                .into());
            }
            if source.samples_per_channel() != first.samples_per_channel() {
                return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                    "sources",
                    format!(
                        "source {idx} has {} samples, but source 0 has {}; pad or trim the sources to the same length",
                        source.samples_per_channel(),
                        first.samples_per_channel()
                    ),
                )));
            }
        }

        // Validate weights if provided
        let mix_weights = if let Some(w) = weights {
            if w.len() != sources.len() {
                return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                    "weights",
                    format!(
                        "got {} weights for {} sources; give one weight per source",
                        w.len(),
                        sources.len()
                    ),
                )));
            }
            w.as_slice()
        } else {
            // Equal weights
            &vec![1.0 / sources.len().get() as f64; sources.len().get()]
        };

        if !T::SAMPLE_TYPE.is_float() {
            // Integer samples: a weight converted to `T` would be meaningless
            // (0.5 becomes 16384 for i16), so accumulate the weighted sum in
            // f64 on the normalised [-1, 1] scale and round/saturate once.
            let total = first.samples_per_channel().get() * first.num_channels().get() as usize;
            let mut acc = vec![0.0f64; total];
            for (source, &w) in sources.iter().zip(mix_weights.iter()) {
                let add = |x: &T| -> f64 {
                    let v: f64 = (*x).convert_to();
                    w * v
                };
                match source.data() {
                    AudioData::Mono(arr) => {
                        for (a, x) in acc.iter_mut().zip(arr.iter()) {
                            *a += add(x);
                        }
                    }
                    AudioData::Multi(arr) => {
                        for (a, x) in acc.iter_mut().zip(arr.iter()) {
                            *a += add(x);
                        }
                    }
                }
            }
            let mut result = first.clone();
            match result.data_mut() {
                AudioData::Mono(arr) => {
                    for (r, &v) in arr.iter_mut().zip(acc.iter()) {
                        *r = v.convert_to();
                    }
                }
                AudioData::Multi(arr) => {
                    for (r, &v) in arr.iter_mut().zip(acc.iter()) {
                        *r = v.convert_to();
                    }
                }
            }
            return Ok(result.into_owned());
        }

        match first.data() {
            AudioData::Mono(_) => {
                let mut result = first.clone();
                if let AudioData::Mono(result_arr) = result.data_mut() {
                    if let AudioData::Mono(_first_arr) = first.data() {
                        let weight: T = mix_weights[0].convert_to();
                        result_arr.mapv_inplace(|x| x * weight);
                    }

                    // Add remaining sources
                    for (i, source) in sources.iter().skip(1).enumerate() {
                        if let AudioData::Mono(source_arr) = source.data() {
                            let weight: T = mix_weights[i + 1].convert_to();
                            for (r, s) in result_arr.iter_mut().zip(source_arr.iter()) {
                                *r += *s * weight;
                            }
                        }
                    }
                }
                Ok(result.into_owned())
            }
            AudioData::Multi(_) => {
                let mut result = first.clone();

                if let AudioData::Multi(result_arr) = result.data_mut() {
                    // Start with first source * weight
                    if let AudioData::Multi(_first_arr) = first.data() {
                        let weight: T = mix_weights[0].convert_to();
                        result_arr.mapv_inplace(|x| x * weight);
                    }

                    // Add remaining sources
                    for (i, source) in sources.iter().skip(1).enumerate() {
                        if let AudioData::Multi(source_arr) = source.data() {
                            let weight: T = mix_weights[i + 1].convert_to();
                            for (r, s) in result_arr.iter_mut().zip(source_arr.iter()) {
                                *r += *s * weight;
                            }
                        }
                    }
                }
                Ok(result.into_owned())
            }
        }
    }

    /// Applies a fade-in envelope to the beginning of the signal.
    ///
    /// The first `n = ⌊duration_seconds · sample_rate⌋` samples of
    /// every channel are multiplied by `g(p)`, where `g` is the curve's gain
    /// function (see [`FadeCurve`]) and `p = i/n` for sample `i = 0, …, n−1`.
    /// The ramp therefore starts at gain 0 and its last sample has gain
    /// `g((n−1)/n)`, one step short of 1; samples after the fade are
    /// unchanged. If `duration_seconds` exceeds the signal length the entire
    /// signal is faded.
    ///
    /// # Arguments
    /// - `duration_seconds` - fade length in seconds.  Must be `> 0`.
    /// - `curve` - the envelope shape (see [`FadeCurve`]).
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if `duration_seconds`
    ///   is not positive.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use audio_samples::operations::types::FadeCurve;
    /// use ndarray::Array1;
    ///
    /// let mut audio = AudioSamples::new_mono(
    ///     Array1::<f32>::ones(100), sample_rate!(100),
    /// )?;
    /// audio.fade_in_in_place(0.5, FadeCurve::Linear)?;
    /// // First sample is at position 0 → gain 0
    /// assert_eq!(audio.as_slice().ok_or("the samples are not contiguous")?[0], 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn fade_in_in_place(
        &mut self,
        duration_seconds: f64,
        curve: FadeCurve,
    ) -> AudioSampleResult<()> {
        if !(duration_seconds.is_finite() && duration_seconds > 0.0) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "duration_seconds",
                format!(
                    "got {duration_seconds} s; the fade duration must be a finite number above 0"
                ),
            )));
        }

        let fade_samples = seconds_to_samples(duration_seconds, self.sample_rate());
        let total_samples = self.samples_per_channel().get();
        let actual_fade_samples = fade_samples.min(total_samples);

        let n = actual_fade_samples;
        let step = 1.0_f64 / n as f64;

        // Hoist the curve dispatch outside the sample loop so each variant
        // gets its own tight inner loop that LLVM can auto-vectorise.
        macro_rules! apply_fade_in {
            ($gain:expr) => {{
                match self.data_mut() {
                    AudioData::Mono(arr) => {
                        arr.with_slice_mut(|s| apply_gain_to_slice(&mut s[..n], step, 0.0, $gain));
                    }
                    AudioData::Multi(arr) => {
                        for ch in arr.axis_iter_mut(Axis(0)) {
                            with_slice_mut(ch, |s| {
                                apply_gain_to_slice(&mut s[..n], step, 0.0, $gain);
                            });
                        }
                    }
                }
            }};
        }

        match curve {
            FadeCurve::Linear => apply_fade_in!(|p: f64| p),
            FadeCurve::Exponential => apply_fade_in!(|p: f64| p * p),
            FadeCurve::Logarithmic => apply_fade_in!(|p: f64| {
                if p <= 0.0 {
                    0.0
                } else {
                    p.ln_1p() / 2.0f64.ln()
                }
            }),
            FadeCurve::SmoothStep => apply_fade_in!(|p: f64| p * p * 2.0f64.mul_add(-p, 3.0)),
        }

        Ok(())
    }

    /// Applies a fade-out envelope to the end of the signal.
    ///
    /// The last `n = ⌊duration_seconds · sample_rate⌋` samples of
    /// every channel are multiplied by `g(p)`, where `g` is the curve's gain
    /// function (see [`FadeCurve`]) and `p = 1 − i/n` for the `i`-th faded
    /// sample (`i = 0, …, n−1`). The ramp starts at gain 1 and its final
    /// sample has gain `g(1/n)`, one step before silence. If
    /// `duration_seconds` exceeds the signal length the entire signal is
    /// faded.
    ///
    /// # Arguments
    /// - `duration_seconds` - fade length in seconds.  Must be `> 0`.
    /// - `curve` - the envelope shape (see [`FadeCurve`]).
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if `duration_seconds`
    ///   is not positive.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use audio_samples::operations::types::FadeCurve;
    /// use ndarray::Array1;
    ///
    /// let mut audio = AudioSamples::new_mono(
    ///     Array1::<f32>::ones(100), sample_rate!(100),
    /// )?;
    /// audio.fade_out_in_place(0.5, FadeCurve::Linear)?;
    /// // Last sample has position p = 1/n = 1/50 → linear gain 0.02
    /// let last = *audio.as_slice().ok_or("the samples are not contiguous")?.last().ok_or("no values")?;
    /// assert!(last < 0.1);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn fade_out_in_place(
        &mut self,
        duration_seconds: f64,
        curve: FadeCurve,
    ) -> AudioSampleResult<()> {
        if !(duration_seconds.is_finite() && duration_seconds > 0.0) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "duration_seconds",
                format!(
                    "got {duration_seconds} s; the fade duration must be a finite number above 0"
                ),
            )));
        }

        let fade_samples = seconds_to_samples(duration_seconds, self.sample_rate());
        let total_samples = self.samples_per_channel().get();
        let actual_fade_samples = fade_samples.min(total_samples);
        let start_sample = total_samples - actual_fade_samples;

        let n = actual_fade_samples;
        let start = start_sample;
        // Negative step: position counts down from 1.0 to 1/n over n samples.
        let step = 1.0_f64 / n as f64;

        macro_rules! apply_fade_out {
            ($gain:expr) => {{
                match self.data_mut() {
                    AudioData::Mono(arr) => {
                        arr.with_slice_mut(|s| {
                            apply_gain_to_slice(&mut s[start..start + n], -step, 1.0, $gain);
                        });
                    }
                    AudioData::Multi(arr) => {
                        for ch in arr.axis_iter_mut(Axis(0)) {
                            with_slice_mut(ch, |s| {
                                apply_gain_to_slice(&mut s[start..start + n], -step, 1.0, $gain);
                            });
                        }
                    }
                }
            }};
        }

        match curve {
            FadeCurve::Linear => apply_fade_out!(|p: f64| p),
            FadeCurve::Exponential => apply_fade_out!(|p: f64| p * p),
            FadeCurve::Logarithmic => apply_fade_out!(|p: f64| {
                if p <= 0.0 {
                    0.0
                } else {
                    p.ln_1p() / 2.0f64.ln()
                }
            }),
            FadeCurve::SmoothStep => apply_fade_out!(|p: f64| p * p * 2.0f64.mul_add(-p, 3.0)),
        }

        Ok(())
    }

    /// Tiles the signal, repeating it end-to-end.
    ///
    /// Works on both mono and multi-channel audio.  A count of 1
    /// returns an owned clone of the original.
    ///
    /// # Arguments
    /// - `count` - number of repetitions.  Must be `>= 1`.
    ///
    /// # Returns
    /// A new [`AudioSamples`] whose length is `original_length × count`.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if `count` is 0.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    ///
    /// let audio = AudioSamples::new_mono(
    ///     array![1.0f32, 2.0], sample_rate!(44100),
    /// )?;
    /// let tiled = audio.repeat(3)?;
    /// assert_eq!(tiled.as_slice().ok_or("the samples are not contiguous")?, &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn repeat(&self, count: usize) -> AudioSampleResult<AudioSamples<'static, T>> {
        if count == 0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "count",
                "got 0; the repeat count must be 1 or more",
            )));
        }

        if count == 1 {
            return Ok(self.clone().into_owned());
        }

        match self.data() {
            AudioData::Mono(arr) => {
                let mut repeated = Array1::zeros(arr.len().get() * count);
                for i in 0..count {
                    let start = i * arr.len().get();
                    let end = start + arr.len().get();
                    repeated.slice_mut(s![start..end]).assign(&arr.view());
                }
                AudioSamples::new_mono(repeated, self.sample_rate())
            }
            AudioData::Multi(arr) => {
                let mut repeated = Array2::zeros((arr.nrows().get(), arr.ncols().get() * count));
                for i in 0..count {
                    let start = i * arr.ncols().get();
                    let end = start + arr.ncols().get();
                    repeated.slice_mut(s![.., start..end]).assign(&arr.view());
                }
                AudioSamples::new_multi_channel(repeated, self.sample_rate())
            }
        }
    }

    /// Tiles the signal in place, replacing `self`.
    ///
    /// In-place twin of [`repeat`](Self::repeat).
    ///
    /// # Errors
    /// See [`repeat`](Self::repeat).
    fn repeat_in_place(&mut self, count: usize) -> AudioSampleResult<()> {
        *self = self.repeat(count)?.into_owned();
        Ok(())
    }

    /// Removes leading and trailing silence from the signal.
    ///
    /// A sample (or, for multi-channel audio, an entire frame) is
    /// considered silent when its absolute value is at or below the
    /// linear equivalent of `threshold_db`.  If the entire signal is
    /// silent a zero-filled signal of the same length is returned.
    ///
    /// # Arguments
    /// - `threshold_db` - silence threshold in dB (typically negative,
    ///   e.g. `-40.0`).  Samples with amplitude at or below
    ///   `10^(threshold_db / 20)` are treated as silence.
    ///
    /// # Returns
    /// A new [`AudioSamples`] with leading and trailing silence removed.
    ///
    /// # Errors
    /// Cannot fail for valid input; errors are propagated from internal
    /// signal construction only.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    ///
    /// // 3 silent samples, 2 loud samples, 3 silent samples
    /// let data = array![0.0f32, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0];
    /// let audio = AudioSamples::new_mono(data, sample_rate!(8))?;
    /// let trimmed = audio.trim_silence(-10.0)?;
    /// assert_eq!(trimmed.samples_per_channel().get(), 2);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn trim_silence(&self, threshold_db: f64) -> AudioSampleResult<AudioSamples<'static, T>> {
        // Convert dB threshold to linear amplitude
        // dB = 20 * log10(x)  =>  x = 10^(dB / 20)
        let threshold_lin: f64 = 10.0f64.powf(threshold_db / 20.0);

        match self.data() {
            AudioData::Mono(arr) => {
                // Find first non-silent sample
                let mut start = 0usize;
                let mut found_start = false;

                for (idx, sample) in arr.iter().enumerate() {
                    let value: f64 = (*sample).convert_to();
                    if value.abs() > threshold_lin {
                        start = idx;
                        found_start = true;
                        break;
                    }
                }

                // If no non-silent sample was found, return silence
                if !found_start {
                    return Ok(AudioSamples::zeros_mono(arr.len(), self.sample_rate()));
                }

                // Find last non-silent sample
                let mut end = arr.len().get() - 1;
                for (idx, sample) in arr.iter().enumerate().rev() {
                    let value: f64 = (*sample).convert_to();
                    if value.abs() > threshold_lin {
                        end = idx;
                        break;
                    }
                }

                AudioSamples::new_mono(arr.slice(s![start..=end]).to_owned(), self.sample_rate())
            }

            AudioData::Multi(arr) => {
                let n_frames = arr.ncols().get();

                // Find first non-silent frame
                let mut start = 0usize;
                let mut found_start = false;
                for idx in 0..n_frames {
                    let col = arr.column(idx);
                    let is_silent = col.iter().all(|&x| {
                        let value: f64 = x.convert_to();
                        value.abs() <= threshold_lin
                    });
                    if !is_silent {
                        start = idx;
                        found_start = true;
                        break;
                    }
                }

                if !found_start {
                    return Ok(AudioSamples::zeros_multi(
                        self.num_channels(),
                        arr.len(),
                        self.sample_rate(),
                    ));
                }

                // Find last non-silent frame
                let mut end = n_frames - 1;
                for idx in (0..n_frames).rev() {
                    let col = arr.column(idx);
                    let is_silent = col.iter().all(|&x| {
                        let value: f64 = x.convert_to();
                        value.abs() <= threshold_lin
                    });
                    if !is_silent {
                        end = idx;
                        break;
                    }
                }

                AudioSamples::new_multi_channel(
                    arr.slice(s![.., start..=end]).to_owned(),
                    self.sample_rate(),
                )
            }
        }
    }

    /// Removes leading and trailing silence in place, replacing `self`.
    ///
    /// In-place twin of [`trim_silence`](Self::trim_silence).
    ///
    /// # Errors
    /// See [`trim_silence`](Self::trim_silence).
    fn trim_silence_in_place(&mut self, threshold_db: f64) -> AudioSampleResult<()> {
        *self = self.trim_silence(threshold_db)?.into_owned();
        Ok(())
    }

    /// Returns a perturbed copy of the signal for data augmentation.
    ///
    /// Delegates to [`perturb_in_place`] on an owned clone.  The original signal
    /// is not modified.  Available only when the `random-generation`
    /// feature is enabled.
    ///
    /// # Arguments
    /// - `config` - perturbation configuration (method, parameters, and
    ///   optional deterministic seed). See [`PerturbationConfig`].
    ///
    /// # Returns
    /// A new [`AudioSamples`] with the perturbation applied.
    ///
    /// # Errors
    /// Propagates any error from validation or from the underlying
    /// perturbation method.
    ///
    /// [`perturb_in_place`]: Self::perturb_in_place
    #[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
    fn perturb<'b>(&self, config: &PerturbationConfig) -> AudioSampleResult<AudioSamples<'b, T>> {
        let mut owned = self.clone();
        owned.perturb_in_place(config)?;
        Ok(owned.into_owned())
    }

    /// Applies a perturbation to the signal in place.
    ///
    /// Available only when the `random-generation` feature is enabled.
    /// When a seed is set in `config` the operation is fully
    /// deterministic.
    ///
    /// # Arguments
    /// - `config` - perturbation configuration (method, parameters, and
    ///   optional deterministic seed). See [`PerturbationConfig`].
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - Validation errors from [`PerturbationConfig`] (e.g. cutoff
    ///   above Nyquist).
    /// - Errors from the underlying perturbation method (filtering,
    ///   pitch shift, etc.).
    #[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
    fn perturb_in_place(&mut self, config: &PerturbationConfig) -> AudioSampleResult<()> {
        config.validate(f64::from(self.sample_rate().get()))?;
        use rand::{SeedableRng, rngs::StdRng};
        // A generator from the seed, or seeded from thread-local randomness: one
        // generator type, so the perturbations are compiled once.
        let mut rng = match config.seed {
            Some(seed) => StdRng::seed_from_u64(seed),
            None => StdRng::from_rng(&mut rand::rng()),
        };
        apply_perturbation_with_rng(self, &config.method, &mut rng)
    }

    /// Removes all silence regions throughout the signal.
    ///
    /// The signal is scanned for runs of silent samples (amplitude at
    /// or below `threshold_db`; for multi-channel audio, a frame is silent
    /// when every channel is).  Any silence run at least
    /// `min_silence_duration_seconds` long is excised, including leading and
    /// trailing runs; everything else, including shorter silent gaps such as
    /// the near-zero samples around a waveform's zero crossings, is kept and
    /// concatenated in order.
    ///
    /// # Arguments
    /// - `threshold_db` - silence threshold in dB (typically negative).
    /// - `min_silence_duration_seconds` - minimum length of a silence
    ///   region (in seconds) before it is removed.
    ///
    /// # Returns
    /// A new [`AudioSamples`] with qualifying silence regions removed.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if the entire signal
    ///   consists of silence, resulting in an empty output.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    ///
    /// // loud(2) - silence(4)? - loud(2)  at 10 Hz
    /// let data = array![1.0f32, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0];
    /// let audio = AudioSamples::new_mono(data, sample_rate!(10))?;
    /// // Remove silence runs >= 0.3 s (3 samples at 10 Hz)
    /// let trimmed = audio.trim_all_silence(-10.0, 0.3)?;
    /// assert_eq!(trimmed.samples_per_channel().get(), 4);
    /// # Ok::<(), audio_samples::AudioSampleError>(())
    /// ```
    fn trim_all_silence(
        &self,
        threshold_db: f64,
        min_silence_duration_seconds: f64,
    ) -> AudioSampleResult<AudioSamples<'static, Self::Sample>> {
        let threshold_lin: f64 = 10.0f64.powf(threshold_db / 20.0);
        let sr = self.sample_rate().get();
        let min_silence_samples = (min_silence_duration_seconds * f64::from(sr)).round() as usize;
        let is_quiet = |x: T| -> bool {
            let value: f64 = x.convert_to();
            value.abs() <= threshold_lin
        };

        // A frame is silent when every channel is at or below the threshold.
        let silent: Vec<bool> = match self.data() {
            AudioData::Mono(arr) => arr.iter().map(|&x| is_quiet(x)).collect(),
            AudioData::Multi(arr) => arr
                .axis_iter(Axis(1))
                .map(|frame| frame.iter().all(|&x| is_quiet(x)))
                .collect(),
        };
        let segments = kept_segments(&silent, min_silence_samples);
        let total_len: usize = segments.iter().map(|(s, e)| e - s).sum();
        if total_len == 0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "threshold_db",
                format!(
                    "trim_all_silence: every sample is at or below {threshold_db} dB, \
                     so removing silence would leave no audio; lower threshold_db"
                ),
            )));
        }

        match self.data() {
            AudioData::Mono(arr) => {
                let mut result = Array1::<T>::zeros(total_len);
                let mut offset = 0usize;
                for (s, e) in segments {
                    let len = e - s;
                    result
                        .slice_mut(s![offset..offset + len])
                        .assign(&arr.slice(s![s..e]));
                    offset += len;
                }
                AudioSamples::new_mono(result, self.sample_rate())
            }
            AudioData::Multi(arr) => {
                let n_channels = arr.nrows().get();
                let mut result = Array2::<T>::zeros((n_channels, total_len));
                let mut offset = 0usize;
                for (s, e) in segments {
                    let len = e - s;
                    result
                        .slice_mut(s![.., offset..offset + len])
                        .assign(&arr.slice(s![.., s..e]));
                    offset += len;
                }
                AudioSamples::new_multi_channel(result, self.sample_rate())
            }
        }
    }

    /// Removes all qualifying silence regions in place, replacing `self`.
    ///
    /// In-place twin of [`trim_all_silence`](Self::trim_all_silence).
    ///
    /// # Errors
    /// See [`trim_all_silence`](Self::trim_all_silence).
    fn trim_all_silence_in_place(
        &mut self,
        threshold_db: f64,
        min_silence_duration_seconds: f64,
    ) -> AudioSampleResult<()> {
        *self = self
            .trim_all_silence(threshold_db, min_silence_duration_seconds)?
            .into_owned();
        Ok(())
    }

    /// Joins multiple owned audio segments end-to-end.
    ///
    /// Identical in behaviour to [`concatenate`] but accepts owned
    /// segments rather than borrowed ones.  All segments must share the
    /// same sample rate and channel count.
    ///
    /// # Arguments
    /// - `segments` - the owned segments to join, in order.
    ///
    /// # Returns
    /// A single [`AudioSamples`] containing all segments concatenated.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if any segment has a
    ///   different sample rate from the first.
    /// - [`crate::AudioSampleError::Layout`] if any segment has a different
    ///   channel count or layout from the first.
    ///
    /// [`concatenate`]: Self::concatenate
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, AudioEditing, sample_rate};
    /// use ndarray::array;
    /// use non_empty_slice::non_empty_vec;
    ///
    /// let a = AudioSamples::new_mono(array![1.0f32, 2.0], sample_rate!(44100))?;
    /// let b = AudioSamples::new_mono(array![3.0f32, 4.0], sample_rate!(44100))?;
    /// let segments = non_empty_vec![a, b];
    /// let joined = AudioSamples::concatenate_owned(segments)?;
    /// assert_eq!(joined.samples_per_channel().get(), 4);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn concatenate_owned<'b>(
        segments: NonEmptyVec<AudioSamples<'_, T>>,
    ) -> AudioSampleResult<AudioSamples<'b, T>>
    where
        Self: Sized,
    {
        // Validate all segments have the same sample rate and channel count
        let first_sample_rate = segments[0].sample_rate();
        let first_num_channels = segments[0].num_channels();
        for (idx, segment) in segments.iter().enumerate().skip(1) {
            if segment.sample_rate() != first_sample_rate {
                return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                    "segments",
                    format!(
                        "segment {idx} has sample rate {} Hz, but segment 0 has {first_sample_rate} Hz; resample the segments to one rate first",
                        segment.sample_rate()
                    ),
                )));
            }
            if segment.num_channels() != first_num_channels {
                return Err(LayoutError::channel_count_unsupported(
                    format!("concatenate_owned (segment {idx})"),
                    ChannelRequirement::Exactly(first_num_channels.get()),
                    segment.num_channels().get(),
                )
                .into());
            }
        }

        let first_sample_rate = segments[0].sample_rate();
        let first_is_mono = segments[0].is_mono();

        if first_is_mono {
            let mut all_samples = Vec::new();
            for segment in &segments {
                let owned_segment = segment.clone().into_owned();

                let segment = owned_segment.as_mono().ok_or_else(|| {
                    AudioSampleError::Layout(LayoutError::IncompatibleFormat {
                        operation: "concatenate_owned".to_string(),
                        reason: "segment 0 is mono but a later segment is one-channel multi-channel audio; give every segment the same layout".to_string(),
                    })
                })?;
                all_samples.extend_from_slice(segment.as_slice().ok_or_else(|| {
                    AudioSampleError::Layout(LayoutError::NonContiguous {
                        operation: "concatenate_owned".to_string(),
                        layout_type: "non-contiguous mono data".to_string(),
                    })
                })?);
            }

            let concatenated = Array1::from_vec(all_samples);
            AudioSamples::new_mono(concatenated, first_sample_rate)
        } else {
            let num_channels = segments[0].num_channels();
            let mut total_samples = 0;

            // Calculate total length
            for segment in &segments {
                total_samples += segment.samples_per_channel().get();
            }

            // Create concatenated array
            let mut concatenated_data: Vec<T> =
                Vec::with_capacity(num_channels.get() as usize * total_samples);

            // For each channel, concatenate all segments
            for channel_idx in 0..num_channels.get() as usize {
                for segment in &segments {
                    let owned_segment = segment.clone().into_owned();

                    let segment_multi = owned_segment.as_multi_channel().ok_or_else(|| {
                        AudioSampleError::Layout(LayoutError::IncompatibleFormat {
                            operation: "concatenate_owned".to_string(),
                            reason: "segment 0 is multi-channel but a later segment is mono; give every segment the same layout".to_string(),
                        })
                    })?;
                    let channel_data = segment_multi.row(channel_idx);
                    concatenated_data.extend_from_slice(channel_data.as_slice().ok_or_else(
                        || {
                            AudioSampleError::Layout(LayoutError::NonContiguous {
                                operation: "concatenate_owned".to_string(),
                                layout_type: "non-contiguous channel data".to_string(),
                            })
                        },
                    )?);
                }
            }

            let concatenated = Array2::from_shape_vec(
                (num_channels.get() as usize, total_samples),
                concatenated_data,
            )
            .map_err(|e| LayoutError::shape_error("concatenate_owned", e))?;

            AudioSamples::new_multi_channel(concatenated, first_sample_rate)
        }
    }
}

/// Apply perturbation with a given RNG
///
/// # Arguments
///
/// - `method` - the perturbation method and parameters to apply (see [`PerturbationMethod`]).
/// - `rng` - a random number generator to use for any stochastic perturbation methods.
///
/// # Errors
///
/// - Validation errors from the underlying perturbation method (e.g. cutoff above Nyquist).
#[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
fn apply_perturbation_with_rng<T, R>(
    audio: &mut AudioSamples<T>,
    method: &PerturbationMethod,
    rng: &mut R,
) -> AudioSampleResult<()>
where
    R: Rng,
    T: StandardSample,
{
    match method {
        PerturbationMethod::GaussianNoise {
            target_snr_db,
            noise_color,
        } => apply_gaussian_noise_(audio, *target_snr_db, *noise_color, rng),
        PerturbationMethod::RandomGain {
            min_gain_db,
            max_gain_db,
        } => {
            let _: () = apply_random_gain_(audio, *min_gain_db, *max_gain_db, rng);
            Ok(())
        }
        PerturbationMethod::HighPassFilter {
            cutoff_hz,
            slope_db_per_octave,
        } => {
            use crate::operations::{AudioIirFiltering, types::IirFilterDesign};

            let order = slope_db_per_octave.as_ref().map_or_else(
                || nzu!(2),
                // safety: .max(1) ensures non-zero
                |slope| unsafe {
                    NonZeroUsize::new_unchecked(((*slope / 6.02).ceil() as usize).max(1))
                },
            );
            let butterworth_filter = IirFilterDesign::butterworth_highpass(order, *cutoff_hz);

            audio.apply_iir_filter_in_place(&butterworth_filter)
        }
        PerturbationMethod::LowPassFilter {
            cutoff_hz,
            slope_db_per_octave,
        } => {
            use crate::operations::{AudioIirFiltering, types::IirFilterDesign};

            let order = slope_db_per_octave.as_ref().map_or_else(
                || nzu!(2),
                // safety: .max(1) ensures non-zero
                |slope| unsafe {
                    NonZeroUsize::new_unchecked(((*slope / 6.02).ceil() as usize).max(1))
                },
            );
            let butterworth_filter = IirFilterDesign::butterworth_lowpass(order, *cutoff_hz);

            audio.apply_iir_filter_in_place(&butterworth_filter)
        }
        #[cfg(all(feature = "transforms", feature = "channels"))]
        PerturbationMethod::PitchShift {
            semitones,
            preserve_formants,
        } => apply_pitch_shift_(audio, *semitones, *preserve_formants),
        #[cfg(not(all(feature = "transforms", feature = "channels")))]
        PerturbationMethod::PitchShift { .. } => Err(crate::AudioSampleError::unsupported(
            "apply_perturbation(PitchShift)",
            "PitchShift requires the `transforms` and `channels` features",
        )),
    }
}

/// Adds Gaussian noise of the requested colour at the requested SNR.
///
/// The signal power `P_s` is the mean square of all samples (all channels,
/// normalised `[-1, 1]` scale). Independent noise is generated for each
/// channel from zero-mean, unit-variance Gaussian white noise drawn from
/// `rng`, coloured as requested, and then scaled so that its mean square is
/// exactly `P_n = P_s / 10^(SNR/10)`. The realised SNR,
/// `10·log10(P_s/P_n)`, therefore equals `target_snr_db` before the final
/// rounding (and, for integer sample types, saturation) of the noisy signal.
///
/// Colours:
/// - `White`: the Gaussian samples unchanged (flat spectrum).
/// - `Pink`: Gaussian white noise through Paul Kellett's pink filter
///   (≈ −3 dB/octave, tuned for 44.1 kHz).
/// - `Brown`: Gaussian white noise through a leaky integrator
///   `y[n] = a·y[n−1] + w[n]`, `a = exp(−2π·5 Hz/fs)` (≈ −6 dB/octave above
///   about 5 Hz), with its mean removed.
///
/// # Arguments
///
/// - `target_snr_db` - desired signal-to-noise ratio in decibels (e.g. 20.0 for 20 dB SNR).
/// - `noise_color` - the color of noise to apply (white, pink, or brown).
/// - `rng` - a random number generator to use for noise generation.  When
///   a seed is set in `PerturbationConfig`, this RNG will be deterministic, ensuring reproducible results.
///
/// # Errors
///
/// Currently infallible; the `Result` is kept for API stability.
#[cfg(feature = "random-generation")]
pub fn apply_gaussian_noise_<T, R>(
    audio: &mut AudioSamples<T>,
    target_snr_db: f64,
    noise_color: NoiseColor,
    rng: &mut R,
) -> AudioSampleResult<()>
where
    R: Rng,
    T: StandardSample,
{
    use crate::utils::generation::KellettPinkFilter;
    use rand::RngExt;

    let n = audio.samples_per_channel().get();
    let n_channels = audio.num_channels().get() as usize;
    let fs = f64::from(audio.sample_rate().get());

    // Signal power on the normalised scale. `iter()` yields samples in
    // channel-major order (channel 0, then channel 1, ...), matching the
    // layout of `noise` below.
    let to_f64 = |x: &T| -> f64 { (*x).convert_to() };
    let signal_power = match audio.data() {
        AudioData::Mono(arr) => arr.iter().map(|x| to_f64(x).powi(2)).sum::<f64>(),
        AudioData::Multi(arr) => arr.iter().map(|x| to_f64(x).powi(2)).sum::<f64>(),
    } / (n * n_channels) as f64;
    let target_noise_power = signal_power / 10.0f64.powf(target_snr_db / 10.0);

    let brown_leak = (-2.0 * std::f64::consts::PI * 5.0 / fs).exp();
    let mut noise = vec![0.0f64; n * n_channels];
    for channel in noise.chunks_exact_mut(n) {
        // Standard normal samples via the Box-Muller transform.
        for v in channel.iter_mut() {
            let u1 = 1.0 - rng.random::<f64>(); // (0, 1], so ln(u1) is finite
            let u2: f64 = rng.random::<f64>();
            *v = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos();
        }
        match noise_color {
            NoiseColor::White => {}
            NoiseColor::Pink => {
                let mut filter = KellettPinkFilter::default();
                for v in channel.iter_mut() {
                    *v = filter.process(*v);
                }
            }
            NoiseColor::Brown => {
                let mut state = 0.0f64;
                for v in channel.iter_mut() {
                    state = brown_leak.mul_add(state, *v);
                    *v = state;
                }
                let mean = channel.iter().sum::<f64>() / n as f64;
                for v in channel.iter_mut() {
                    *v -= mean;
                }
            }
        }
    }

    // Scale the realised noise to the exact target power.
    let noise_power = noise.iter().map(|v| v * v).sum::<f64>() / noise.len() as f64;
    let gain = if noise_power > 0.0 {
        (target_noise_power / noise_power).sqrt()
    } else {
        0.0
    };

    let add = |x: &mut T, nv: f64| {
        let v: f64 = (*x).convert_to();
        *x = gain.mul_add(nv, v).convert_to();
    };
    match audio.data_mut() {
        AudioData::Mono(arr) => {
            for (x, &nv) in arr.iter_mut().zip(noise.iter()) {
                add(x, nv);
            }
        }
        AudioData::Multi(arr) => {
            for (x, &nv) in arr.iter_mut().zip(noise.iter()) {
                add(x, nv);
            }
        }
    }

    Ok(())
}

/// Apply random gain to audio samples
#[cfg(feature = "random-generation")]
pub fn apply_random_gain_<T, R>(
    audio: &mut AudioSamples<T>,
    min_gain_db: f64,
    max_gain_db: f64,
    rng: &mut R,
) where
    T: StandardSample,
    R: Rng,
{
    use rand::RngExt;

    let gain_db = rng.random_range(min_gain_db..=max_gain_db);
    let gain_linear: f64 = 10.0f64.powf(gain_db / 20.0);

    match audio.data_mut() {
        AudioData::Mono(arr) => {
            for sample in arr.iter_mut() {
                let sample_f: f64 = (*sample).convert_to();
                *sample = (sample_f * gain_linear).convert_to();
            }
        }
        AudioData::Multi(arr) => {
            for sample in arr.iter_mut() {
                let sample_f: f64 = (*sample).convert_to();
                *sample = (sample_f * gain_linear).convert_to();
            }
        }
    }
}

/// Apply pitch shift to audio samples using phase vocoder.
///
/// Implements high-quality pitch shifting via Short-Time Fourier Transform (STFT)
/// phase vocoder algorithm. This approach preserves audio duration while shifting
/// pitch, unlike naive time-domain methods that trade pitch for duration.
///
/// The algorithm:
/// 1. Decomposes audio into overlapping time-frequency frames via STFT
/// 2. Resamples each frame's frequency bins by the pitch ratio
/// 3. Adjusts phases to maintain horizontal phase coherence
/// 4. Reconstructs the time-domain signal via inverse STFT
///
/// # Arguments
/// - `audio` - The audio to pitch-shift (modified in-place).
/// - `semitones` - Pitch shift in semitones (±12 = ±1 octave). Positive = higher pitch.
/// - `preserve_formants` - When `true`, preserves spectral envelope (formants) for natural-sounding vocal pitch shifts.
///
/// # Formant Preservation
/// When `preserve_formants` is enabled, the algorithm extracts the spectral envelope
/// (formants) from each STFT frame using a moving average filter, applies pitch shifting
/// to the spectral detail (fine structure), then reapplies the original envelope. This
/// preserves vocal timbre characteristics when shifting pitch, preventing the "chipmunk"
/// or "monster" effect that occurs when formants shift with pitch.
///
/// # Performance
/// Phase vocoder pitch shifting is computationally expensive (requires 2 FFTs per frame).
/// For real-time applications or very long audio, consider chunking or using dedicated
/// pitch-shifting libraries.
///
/// # Limitations
/// - **Extreme shifts** (>±2 octaves) may produce artifacts
/// - **Transients** may be smeared due to windowing
/// - **Formant preservation** uses moving average smoothing; more sophisticated methods (LPC, cepstral) may yield better results
///
/// # Errors
/// - [crate::AudioSampleError::Processing] if STFT/ISTFT operations fail
/// - [crate::AudioSampleError::Processing] if channel extraction or reconstruction fails
///
/// # Example
///
/// ```
/// # #[cfg(all(feature = "transforms", feature = "channels"))] {
/// use audio_samples::{sine_wave, sample_rate};
/// use audio_samples::operations::editing::apply_pitch_shift_;
/// use std::time::Duration;
///
/// // Generate a 440 Hz (A4) sine wave (at least 100ms for STFT)
/// let mut audio = sine_wave::<f32>(440.0, Duration::from_millis(200), sample_rate!(44100), 0.5)?;
///
/// // Shift up by one octave (12 semitones) with formant preservation
/// apply_pitch_shift_(&mut audio, 12.0, true)?;
///
/// // Sample rate is preserved, duration approximately preserved (within STFT reconstruction tolerance)
/// assert_eq!(audio.sample_rate().get(), 44100);
/// assert!(audio.samples_per_channel().get() > 8000); // Approximately 200ms at 44.1kHz
/// # }
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[cfg(all(feature = "transforms", feature = "channels"))]
pub fn apply_pitch_shift_<T>(
    audio: &mut AudioSamples<T>,
    semitones: f64,
    preserve_formants: bool,
) -> AudioSampleResult<()>
where
    T: StandardSample,
{
    use crate::operations::traits::AudioChannelOps;
    use spectrograms::WindowType;

    if semitones.abs() < 1e-6 {
        return Ok(()); // No shift needed
    }

    let pitch_ratio = (semitones / 12.0).exp2();

    // STFT parameters optimized for pitch shifting
    // Larger FFT size = better frequency resolution but more smearing
    // Smaller hop size = better time resolution but more computation
    let n_fft = nzu!(2048);
    let hop_size = nzu!(512);
    let window = WindowType::Hanning;

    // Clone audio to owned version for processing
    let audio_owned = audio.clone().into_owned();

    // Perform pitch shifting and get the result
    let shifted: AudioSamples<'static, T> = match audio_owned.data() {
        AudioData::Mono(_) => {
            // Process mono audio directly
            phase_vocoder_pitch_shift(
                &audio_owned,
                pitch_ratio,
                n_fft,
                hop_size,
                window,
                preserve_formants,
            )?
        }
        AudioData::Multi(_) => {
            // Process each channel independently
            let num_channels = audio_owned.num_channels().get() as usize;
            let mut shifted_channels = Vec::with_capacity(num_channels);

            for ch_idx in 0..num_channels {
                let channel_audio = audio_owned.extract_channel(ch_idx)?;
                let shifted_channel = phase_vocoder_pitch_shift(
                    &channel_audio,
                    pitch_ratio,
                    n_fft,
                    hop_size,
                    window.clone(),
                    preserve_formants,
                )?;
                shifted_channels.push(shifted_channel);
            }

            // Find minimum length across all channels (STFT reconstruction may vary slightly)
            let min_len = shifted_channels
                .iter()
                .map(|ch| ch.samples_per_channel().get())
                .min()
                .unwrap_or(0);

            if min_len == 0 {
                return Err(AudioSampleError::empty_data("apply_pitch_shift"));
            }

            // Trim all channels to the same length for stacking
            let trimmed_channels: Vec<_> = shifted_channels
                .into_iter()
                .map(|ch| ch.trim(0.0, min_len as f64 / f64::from(ch.sample_rate().get())))
                .collect::<Result<Vec<_>, _>>()?;

            // Reconstruct multi-channel audio from trimmed channels
            let non_empty_channels = NonEmptyVec::new(trimmed_channels)
                .map_err(|_| AudioSampleError::empty_data("apply_pitch_shift"))?;

            AudioSamples::stack(&non_empty_channels)?
        }
    };

    // Replace audio data using replace_with_vec
    match shifted.into_data_borrowed() {
        AudioData::Mono(arr) => {
            let vec_data: Vec<T> = arr
                .as_slice()
                .ok_or_else(|| {
                    AudioSampleError::Layout(LayoutError::NonContiguous {
                        operation: "apply_pitch_shift".to_string(),
                        layout_type: "non-contiguous mono data".to_string(),
                    })
                })?
                .to_vec();

            let non_empty_vec = NonEmptyVec::new(vec_data)
                .map_err(|_| AudioSampleError::empty_data("apply_pitch_shift"))?;

            audio.replace_with_vec(&non_empty_vec)?;
        }
        AudioData::Multi(arr) => {
            // Planar (channels x samples) data: replace directly, which keeps
            // the channel order and allows the length to change.
            audio.replace_with_multi(arr.as_view().to_owned())?;
        }
    }

    Ok(())
}

/// Extracts the spectral envelope from a frame of STFT data.
///
/// Uses a moving average filter on the magnitude spectrum to smooth out
/// harmonic structure while preserving formant peaks (spectral envelope).
///
/// # Arguments
/// - `frame` - Complex STFT frame data.
/// - `num_bins` - Number of frequency bins.
///
/// # Returns
/// Vector of envelope magnitudes (same length as input).
#[cfg(all(feature = "transforms", feature = "channels"))]
fn extract_spectral_envelope(frame: &[num_complex::Complex<f64>], num_bins: usize) -> Vec<f64> {
    // Extract magnitudes
    let magnitudes: Vec<f64> = frame.iter().map(|c| c.norm()).collect();

    // Smoothing window size (in bins) - typically related to formant bandwidth
    // Larger window = smoother envelope (good for formants, removes harmonics)
    // For typical speech formants, ~20-40 bins at 44.1kHz with 2048 FFT works well
    let window_size = (num_bins / 50).clamp(10, 40);

    // Apply moving average filter to extract envelope
    let mut envelope = vec![0.0; num_bins];

    for (i, env_val) in envelope.iter_mut().enumerate().take(num_bins) {
        let start = i.saturating_sub(window_size / 2);
        let end = (i + window_size / 2 + 1).min(num_bins);

        let sum: f64 = magnitudes[start..end].iter().sum();
        let count = (end - start) as f64;
        *env_val = sum / count;
    }

    // Add small constant to avoid division by zero
    for val in &mut envelope {
        *val = val.max(1e-10);
    }

    envelope
}

/// Phase vocoder core implementation for pitch shifting.
///
/// # Arguments
/// - `audio` - Mono audio signal to shift.
/// - `pitch_ratio` - Frequency scaling factor (2.0 = up 1 octave, 0.5 = down 1 octave).
/// - `n_fft` - FFT window size.
/// - `hop_size` - Hop size between frames.
/// - `window` - Window function type.
/// - `preserve_formants` - If true, extracts and preserves spectral envelope (formants).
///
/// # Returns
/// Pitch-shifted mono audio with the same duration and sample rate.
#[cfg(all(feature = "transforms", feature = "channels"))]
fn phase_vocoder_pitch_shift<T>(
    audio: &AudioSamples<T>,
    pitch_ratio: f64,
    n_fft: NonZeroUsize,
    hop_size: NonZeroUsize,
    window: spectrograms::WindowType,
    preserve_formants: bool,
) -> AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    use crate::operations::traits::AudioTransforms;
    use num_complex::Complex;
    use num_traits::FloatConst;
    use spectrograms::StftParams;

    // Perform STFT
    let params = StftParams::new(n_fft, hop_size, window, true).map_err(|e| {
        AudioSampleError::Parameter(ParameterError::invalid_configuration("stft", e.to_string()))
    })?;

    let mut stft_result = audio.stft(&params)?;
    let num_bins = stft_result.data.nrows();
    let num_frames = stft_result.data.ncols();

    // Phase vocoder processing
    let hop_size_f64 = hop_size.get() as f64;

    // Expected phase advance per bin for a pure sinusoid
    let expected_phase_advance = 2.0 * f64::PI() * hop_size_f64 / n_fft.get() as f64;

    // Allocate output STFT matrix
    let mut output_stft = ndarray::Array2::<Complex<f64>>::zeros((num_bins, num_frames));

    // Phase of each input bin in the previous frame, and the running
    // (synthesis) phase of each output bin.
    let mut prev_phase = vec![0.0_f64; num_bins];
    let mut output_phase = vec![0.0_f64; num_bins];
    // Per-frame scratch: summed magnitude per output bin, and the shifted
    // frequency (in bins) and magnitude of its strongest contributor.
    let mut out_mag = vec![0.0_f64; num_bins];
    let mut out_freq = vec![0.0_f64; num_bins];
    let mut out_peak = vec![0.0_f64; num_bins];

    // Wrap an angle to [-pi, pi] (Rust's `%` keeps the sign of the dividend,
    // so `(x + pi) % 2pi - pi` does not wrap negative angles).
    let wrap = |x: f64| x - 2.0 * f64::PI() * (x / (2.0 * f64::PI())).round();

    // Process each frame
    for frame_idx in 0..num_frames {
        // Extract spectral envelope if formant preservation is enabled
        let envelope = if preserve_formants {
            extract_spectral_envelope(&stft_result.data.column(frame_idx).to_vec(), num_bins)
        } else {
            vec![1.0; num_bins] // Unity envelope (no formant preservation)
        };
        out_mag.fill(0.0);
        out_peak.fill(0.0);

        for bin_idx in 0..num_bins {
            let complex_val = stft_result.data[[bin_idx, frame_idx]];
            let magnitude = complex_val.norm();
            let phase = complex_val.arg();

            // Remove envelope to get spectral detail (if preserving formants)
            let detail_magnitude = if preserve_formants && envelope[bin_idx] > 1e-10 {
                magnitude / envelope[bin_idx]
            } else {
                magnitude
            };

            // Deviation of the measured phase advance from the advance
            // expected for this bin's centre frequency (k * 2pi * hop / n_fft),
            // wrapped to [-pi, pi]: the bin's frequency offset.
            let deviation =
                wrap(phase - prev_phase[bin_idx] - bin_idx as f64 * expected_phase_advance);
            prev_phase[bin_idx] = phase;

            // Instantaneous frequency (in bins)
            let true_freq_bin = bin_idx as f64 + deviation / expected_phase_advance;

            // Map to output bin according to pitch ratio
            let output_bin_f64 = true_freq_bin * pitch_ratio;
            if output_bin_f64 < -0.5 {
                continue;
            }
            let output_bin = output_bin_f64.round() as usize;
            if output_bin >= num_bins {
                continue;
            }

            // Apply original envelope at output bin (preserves formants)
            let output_magnitude = if preserve_formants {
                detail_magnitude * envelope[output_bin]
            } else {
                detail_magnitude
            };

            // Several input bins (e.g. a sinusoid's main lobe) may land on the
            // same output bin: add their magnitudes and take the frequency of
            // the strongest one, so the bin gets one coherent phase track.
            out_mag[output_bin] += output_magnitude;
            if output_magnitude > out_peak[output_bin] {
                out_peak[output_bin] = output_magnitude;
                out_freq[output_bin] = output_bin_f64;
            }
        }

        for out_bin in 0..num_bins {
            if out_mag[out_bin] > 0.0 {
                // Advance the synthesis phase by the shifted frequency.
                output_phase[out_bin] =
                    wrap(output_phase[out_bin] + expected_phase_advance * out_freq[out_bin]);
                output_stft[[out_bin, frame_idx]] =
                    Complex::from_polar(out_mag[out_bin], output_phase[out_bin]);
            }
        }

        // Ensure Nyquist bin (last bin) is real for conjugate symmetry
        // This is required for real-valued IFFT output
        let nyquist_idx = num_bins - 1;
        let nyquist_val = output_stft[[nyquist_idx, frame_idx]];
        output_stft[[nyquist_idx, frame_idx]] = Complex::new(nyquist_val.re, 0.0);

        // DC bin (bin 0) should also be real
        let dc_val = output_stft[[0, frame_idx]];
        output_stft[[0, frame_idx]] = Complex::new(dc_val.re, 0.0);
    }

    // Replace STFT data with pitch-shifted version
    stft_result.data = output_stft;

    // Inverse STFT, then trim / zero-pad to the input length (the inverse
    // transform covers whole hops only).
    let shifted = AudioSamples::<T>::istft(stft_result)?;
    let n = audio.samples_per_channel().get();
    let mut samples: Vec<T> = shifted
        .as_mono()
        .ok_or_else(|| AudioSampleError::empty_data("phase_vocoder_pitch_shift"))?
        .iter()
        .copied()
        .take(n)
        .collect();
    samples.resize(n, T::default());
    AudioSamples::new_mono(Array1::from(samples), audio.sample_rate())
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::AudioSamples;
    use crate::sample_rate;
    use ndarray::Array1;

    #[test]
    fn test_reverse_mono_audio() {
        let samples = Array1::from(vec![1.0f32, 2.0, 3.0, 4.0, 5.0]);
        let audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let reversed = audio.reverse();

        if let AudioData::Mono(arr) = reversed.data() {
            let expected = vec![5.0, 4.0, 3.0, 2.0, 1.0];
            // Convert to vec for comparison since array might not be contiguous
            let actual: Vec<f32> = arr.iter().cloned().collect();
            assert_eq!(actual, expected);
        } else {
            panic!("Expected mono data");
        }
    }

    #[test]
    fn test_trim_with_time_bounds() {
        let samples = Array1::from(vec![1.0f32; 44100]); // 1 second at 44.1kHz
        let audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let trimmed = audio.trim(0.25, 0.75).unwrap();

        // Should be 0.5 seconds = 22050 samples
        assert_eq!(trimmed.samples_per_channel().get(), 22050);
    }

    #[test]
    fn test_pad_with_silence() {
        let samples = Array1::from(vec![1.0f32; 1000]);
        let audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let padded = audio.pad(0.1, 0.1, 0.0).unwrap(); // 0.1s = 4410 samples each side

        assert_eq!(padded.samples_per_channel().get(), 1000 + 4410 + 4410);

        if let AudioData::Mono(arr) = padded.data() {
            // Check padding is zeros
            assert_eq!(arr[0], 0.0);
            assert_eq!(arr[arr.len().get() - 1], 0.0);
            // Check original data is preserved
            assert_eq!(arr[4410], 1.0);
        }
    }

    #[test]
    fn test_split_into_segments() {
        let samples = Array1::from(vec![1.0f32; 8820]); // 0.2 seconds at 44.1kHz
        let audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let segments = audio.split(0.05).unwrap(); // Split into 0.05s segments

        assert_eq!(segments.len(), 4); // 0.2s / 0.05s = 4 segments
        assert_eq!(
            segments[0].samples_per_channel(),
            NonZeroUsize::new(2205).unwrap()
        ); // 0.05s * 44100
    }

    #[test]
    fn test_concatenate_segments() {
        let samples1 = Array1::from(vec![1.0f32; 1000]);
        let samples2 = Array1::from(vec![2.0f32; 1000]);
        let audio1 = AudioSamples::new_mono(samples1, sample_rate!(44100)).unwrap();
        let audio2 = AudioSamples::new_mono(samples2, sample_rate!(44100)).unwrap();
        let audio = vec![audio1, audio2];
        let audio = NonEmptyVec::new(audio).unwrap();
        let concatenated = AudioSamples::concatenate(&audio).unwrap();

        assert_eq!(concatenated.samples_per_channel().get(), 2000);

        if let AudioData::Mono(arr) = concatenated.data() {
            assert_eq!(arr[500], 1.0); // First segment
            assert_eq!(arr[1500], 2.0); // Second segment
        }
    }

    #[test]
    fn test_mix_two_sources() {
        let samples1 = Array1::from(vec![1.0f32; 1000]);
        let samples2 = Array1::from(vec![2.0f32; 1000]);
        let audio1 = AudioSamples::new_mono(samples1, sample_rate!(44100)).unwrap();
        let audio2 = AudioSamples::new_mono(samples2, sample_rate!(44100)).unwrap();
        let v = NonEmptyVec::new(vec![audio1, audio2]).unwrap();
        let mixed = AudioSamples::mix(&v, None).unwrap();

        if let AudioData::Mono(arr) = mixed.data() {
            // Equal weighting: (1.0 + 2.0) / 2 = 1.5
            assert!((arr[0] - 1.5).abs() < 1e-6);
        }
    }

    #[test]
    fn test_fade_operations() {
        let samples = Array1::from(vec![1.0f32; 1000]);
        let mut audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        // Test fade in
        audio.fade_in_in_place(0.01, FadeCurve::Linear).unwrap(); // 0.01s fade = 441 samples

        if let AudioData::Mono(arr) = audio.data() {
            assert_eq!(arr[0], 0.0); // Should start at 0
            assert!(arr[220] > 0.0 && arr[220] < 1.0); // Should be partially faded (middle of fade)
            // The fade applies to indices 0..441, so arr[440] should be close to but not exactly 1.0
            assert!(arr[440] > 0.99); // Should be nearly full at end of fade
        }

        // Reset and test fade out
        let samples = Array1::from(vec![1.0f32; 1000]);
        let mut audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        audio.fade_out_in_place(0.01, FadeCurve::Linear).unwrap();

        if let AudioData::Mono(arr) = audio.data() {
            // The last sample should be very close to 0 but not exactly 0 due to discrete sampling
            assert!(arr[arr.len().get() - 1] < 0.01); // Should end very close to 0
            let fade_start = arr.len().get() - 441;
            assert!(arr[fade_start + 220] > 0.0 && arr[fade_start + 220] < 1.0);
            // Should be partially faded
        }
    }

    #[test]
    fn test_fade_in_dual_variant_equivalence() {
        // Non-mutating fade_in must equal the in-place variant, and must
        // leave the original untouched.
        let samples = Array1::from(vec![1.0f32; 1000]);
        let original = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        // Non-mutating variant returns a new copy.
        let faded = original.fade_in(0.01, FadeCurve::Linear).unwrap();

        // In-place variant mutates a clone.
        let mut in_place = original.clone();
        in_place.fade_in_in_place(0.01, FadeCurve::Linear).unwrap();

        assert_eq!(
            faded.as_slice().unwrap(),
            in_place.as_slice().unwrap(),
            "fade_in and fade_in_in_place must produce identical output"
        );

        // The original must be unchanged by the non-mutating call.
        assert!(
            original.as_slice().unwrap().iter().all(|&x| x == 1.0),
            "non-mutating fade_in must leave the original intact"
        );
    }

    #[test]
    fn test_pad_dual_variant_equivalence() {
        // pad is the non-mutating primitive, pad_in_place the provided
        // default twin.
        let samples = Array1::from(vec![1.0f32; 1000]);
        let original = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let padded = original.pad(0.1, 0.1, 0.0).unwrap();

        let mut in_place = original.clone();
        in_place.pad_in_place(0.1, 0.1, 0.0).unwrap();

        assert_eq!(
            padded.as_slice().unwrap(),
            in_place.as_slice().unwrap(),
            "pad and pad_in_place must produce identical output"
        );

        // Original unchanged: still 1000 samples all 1.0.
        assert_eq!(original.samples_per_channel().get(), 1000);
        assert!(
            original.as_slice().unwrap().iter().all(|&x| x == 1.0),
            "non-mutating pad must leave the original intact"
        );
    }

    #[test]
    fn test_repeat_audio() {
        let samples = Array1::from(vec![1.0f32, 2.0]);
        let audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();
        let repeated = audio.repeat(3).unwrap();

        assert_eq!(
            repeated.samples_per_channel(),
            NonZeroUsize::new(6).unwrap()
        ); // 2 * 3

        if let AudioData::Mono(arr) = repeated.data() {
            let expected = vec![1.0, 2.0, 1.0, 2.0, 1.0, 2.0];
            assert_eq!(arr.as_slice().unwrap(), &expected);
        }
    }

    #[test]
    fn test_trim_silence() {
        let mut samples = vec![0.0f32; 1000];
        // Add some signal in the middle
        for s in samples.iter_mut().take(600).skip(400) {
            *s = 1.0;
        }
        let audio = AudioSamples::new_mono(Array1::from(samples), sample_rate!(44100)).unwrap();

        let trimmed = audio.trim_silence(-10.0).unwrap();

        // Should trim silent portions at start and end
        assert_eq!(
            trimmed.samples_per_channel(),
            NonZeroUsize::new(200).unwrap()
        ); // Samples 400-599

        if let AudioData::Mono(arr) = trimmed.data() {
            assert!(arr.iter().all(|&x| x == 1.0));
        }
    }

    /// Multichannel silence detection must compare the sample magnitude, not the
    /// signed value, with the positive linear threshold. Otherwise large negative
    /// samples are misclassified as silence (e.g. `-0.9 <= threshold_lin` is
    /// true) and trimmed away.
    #[test]
    fn test_trim_silence_multichannel_negative_not_silent() {
        use ndarray::Array2;

        // Two channels, all loud NEGATIVE samples. None of this is silence.
        let arr = Array2::from_shape_fn((2, 100), |_| -0.9f32);
        let audio = AudioSamples::new_multi_channel(arr, sample_rate!(44100)).unwrap();

        // Threshold well below the signal magnitude.
        let trimmed = audio.trim_silence(-10.0).unwrap();

        // Nothing should be trimmed: all 100 frames are loud.
        assert_eq!(trimmed.samples_per_channel().get(), 100);

        // And genuinely quiet leading/trailing regions ARE trimmed:
        // silent ends (|x| < threshold) around a loud negative middle.
        let mut data = Array2::<f32>::zeros((2, 300));
        for f in 100..200 {
            for c in 0..2 {
                data[[c, f]] = -0.9; // loud middle (negative)
            }
        }
        let audio2 = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();
        let trimmed2 = audio2.trim_silence(-10.0).unwrap();
        // Frames 100..=199 -> 100 frames retained.
        assert_eq!(trimmed2.samples_per_channel().get(), 100);
    }

    /// The same check for `trim_all_silence`'s multichannel path.
    #[test]
    fn test_trim_all_silence_multichannel_negative_not_silent() {
        use ndarray::Array2;

        // All loud negative samples: nothing should be removed.
        let arr = Array2::from_shape_fn((2, 200), |_| -0.9f32);
        let audio = AudioSamples::new_multi_channel(arr, sample_rate!(44100)).unwrap();

        let trimmed = audio.trim_all_silence(-10.0, 0.0001).unwrap();
        assert_eq!(trimmed.samples_per_channel().get(), 200);
    }

    /// 440 Hz cosine: starts and (for the lengths used here) ends loud, so the
    /// tone's own edge samples never merge into adjacent silence.
    fn tone(n: usize, sr: f64, amp: f64) -> Vec<f64> {
        (0..n)
            .map(|i| amp * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr).cos())
            .collect()
    }

    /// Short silent runs (the near-zero samples around each zero crossing of
    /// a sine) do not split or drop the surrounding audio: a 1 s tone comes
    /// back whole.
    #[test]
    fn test_trim_all_silence_keeps_continuous_tone() {
        let x = tone(22050, 22050.0, 0.5);
        let audio = AudioSamples::new_mono(Array1::from(x.clone()), sample_rate!(22050)).unwrap();
        let trimmed = audio.trim_all_silence(-40.0, 0.1).unwrap();
        assert_eq!(trimmed.samples_per_channel().get(), 22050);
        assert_eq!(trimmed.as_mono().unwrap().to_vec(), x);
    }

    #[test]
    fn test_trim_all_silence_tone_silence_tone() {
        let sr = 22050usize;
        let a = tone(sr / 4, sr as f64, 0.5);
        let b = tone(sr / 4, sr as f64, 0.3);
        let mut x = vec![0.0; sr / 10];
        x.extend(&a);
        x.extend(vec![0.0; sr / 4]);
        x.extend(&b);
        x.extend(vec![0.0; sr / 10]);
        let audio = AudioSamples::new_mono(Array1::from(x), sample_rate!(22050)).unwrap();
        // Leading, middle and trailing silences are all >= 0.05 s: removed.
        let trimmed = audio.trim_all_silence(-40.0, 0.05).unwrap();
        let mut expected = a.clone();
        expected.extend(&b);
        assert_eq!(trimmed.as_mono().unwrap().to_vec(), expected);

        // A gap shorter than the minimum is kept intact.
        let mut y = a.clone();
        y.extend(vec![0.0; 50]);
        y.extend(&b);
        let audio = AudioSamples::new_mono(Array1::from(y.clone()), sample_rate!(22050)).unwrap();
        let trimmed = audio.trim_all_silence(-40.0, 0.1).unwrap();
        assert_eq!(trimmed.as_mono().unwrap().to_vec(), y);

        // Stereo: a frame is silent only when every channel is.
        let n = a.len() * 2 + 4000;
        let mut data = Array2::<f64>::zeros((2, n));
        for (i, v) in a.iter().enumerate() {
            data[[0, i]] = *v;
            data[[1, n - a.len() + i]] = *v;
        }
        let audio = AudioSamples::new_multi_channel(data, sample_rate!(22050)).unwrap();
        let trimmed = audio.trim_all_silence(-40.0, 0.1).unwrap();
        assert_eq!(trimmed.samples_per_channel().get(), 2 * a.len());
        assert_eq!(trimmed.num_channels().get(), 2);
    }

    #[test]
    fn test_trim_all_silence_all_silent_errors() {
        let audio = AudioSamples::new_mono(Array1::<f32>::zeros(100), sample_rate!(100)).unwrap();
        assert!(audio.trim_all_silence(-40.0, 0.1).is_err());
    }

    /// Frequency (Hz) of the strongest component of `x` in `[lo, hi]`, by a
    /// Hann-windowed DFT scan at 0.25 Hz steps.
    #[cfg(all(feature = "transforms", feature = "channels"))]
    fn peak_frequency(x: &[f64], sr: f64, lo: f64, hi: f64) -> (f64, Vec<(f64, f64)>) {
        let n = x.len();
        let w: Vec<f64> = (0..n)
            .map(|i| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos())
            .collect();
        let mut spectrum = Vec::new();
        let mut f = lo;
        while f <= hi {
            let (mut re, mut im) = (0.0, 0.0);
            for i in 0..n {
                let ph = 2.0 * std::f64::consts::PI * f * i as f64 / sr;
                re += x[i] * w[i] * ph.cos();
                im -= x[i] * w[i] * ph.sin();
            }
            spectrum.push((f, (re * re + im * im).sqrt()));
            f += 0.25;
        }
        let best = spectrum
            .iter()
            .copied()
            .fold((0.0, -1.0), |b, c| if c.1 > b.1 { c } else { b });
        (best.0, spectrum)
    }

    /// The perturbation pitch shift moves a 440 Hz tone up 2 semitones to
    /// within one STFT bin of 493.88 Hz with sidebands below -30 dB, and
    /// shifts each channel of stereo input independently.
    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_perturbation_frequency_and_stereo() {
        use crate::operations::types::{PerturbationConfig, PerturbationMethod};
        let sr = 22050usize;
        let tone: Vec<f64> = (0..2 * sr)
            .map(|i| 0.5 * (2.0 * std::f64::consts::PI * 440.0 * i as f64 / sr as f64).sin())
            .collect();
        let target = 440.0 * 2f64.powf(2.0 / 12.0); // 493.88 Hz
        let bin = sr as f64 / 2048.0; // STFT bin width, 10.77 Hz
        let config = PerturbationConfig::new(PerturbationMethod::pitch_shift(2.0, false));

        let audio =
            AudioSamples::new_mono(Array1::from(tone.clone()), sample_rate!(22050)).unwrap();
        let shifted = audio.perturb(&config).unwrap();
        assert_eq!(shifted.samples_per_channel().get(), 2 * sr);
        let y = shifted.as_mono().unwrap().to_vec();
        let mid = &y[sr / 2..sr / 2 + sr];
        let (peak, spectrum) = peak_frequency(mid, sr as f64, 380.0, 620.0);
        assert!(
            (peak - target).abs() <= bin,
            "peak {peak} Hz, expected {target}"
        );
        // Sidebands: nothing more than 1.5 bins from the target within 30 dB
        // of the peak.
        let max_mag = spectrum.iter().map(|p| p.1).fold(0.0, f64::max);
        let side = spectrum
            .iter()
            .filter(|p| (p.0 - target).abs() > 1.5 * bin)
            .map(|p| p.1)
            .fold(0.0, f64::max);
        let side_db = 20.0 * (side / max_mag).log10();
        assert!(side_db < -30.0, "sideband level {side_db:.1} dB");

        // Stereo input works and each channel is shifted independently.
        let mut data = Array2::<f64>::zeros((2, 2 * sr));
        for i in 0..2 * sr {
            data[[0, i]] = tone[i];
            data[[1, i]] = 0.5 * tone[i];
        }
        let stereo = AudioSamples::new_multi_channel(data, sample_rate!(22050)).unwrap();
        let shifted = stereo.perturb(&config).unwrap();
        assert_eq!(shifted.num_channels().get(), 2);
        assert_eq!(shifted.samples_per_channel().get(), 2 * sr);
        let multi = shifted.as_multi_channel().unwrap();
        for ch in 0..2 {
            let row = multi.row(ch).to_vec();
            let (peak, _) = peak_frequency(&row[sr / 2..sr / 2 + sr], sr as f64, 380.0, 620.0);
            assert!((peak - target).abs() <= bin, "channel {ch}: peak {peak} Hz");
        }
        let l = multi.row(0).to_vec();
        let r = multi.row(1).to_vec();
        for i in (0..2 * sr).step_by(97) {
            assert!((r[i] - 0.5 * l[i]).abs() < 1e-9, "channel scaling at {i}");
        }
    }

    /// `pad_samples_right` must produce exactly the requested length (a round
    /// trip through seconds would truncate twice and can come out short).
    #[test]
    fn test_pad_samples_right_exact_length() {
        for sr in [22050u32, 44100, 48000, 16000, 11025] {
            let rate = std::num::NonZeroU32::new(sr).unwrap();
            let audio = AudioSamples::new_mono(Array1::from(vec![0.5f64; 7]), rate).unwrap();
            for target in (8..5000).chain([sr as usize * 3 + 1, 96001]) {
                let padded = audio.pad_samples_right(target, 0.0).unwrap();
                assert_eq!(
                    padded.samples_per_channel().get(),
                    target,
                    "sr {sr} target {target}"
                );
            }
            // Shorter or equal target: returned unchanged (documented).
            assert_eq!(
                audio
                    .pad_samples_right(3, 0.0)
                    .unwrap()
                    .samples_per_channel()
                    .get(),
                7
            );
        }
    }

    #[test]
    fn test_multi_source_mixing_with_weights() {
        let samples1 = Array1::from(vec![1.0f32; 100]);
        let samples2 = Array1::from(vec![2.0f32; 100]);
        let samples3 = Array1::from(vec![3.0f32; 100]);
        let audio1 = AudioSamples::new_mono(samples1, sample_rate!(44100)).unwrap();
        let audio2 = AudioSamples::new_mono(samples2, sample_rate!(44100)).unwrap();
        let audio3 = AudioSamples::new_mono(samples3, sample_rate!(44100)).unwrap();

        let weights = NonEmptyVec::new(vec![0.5, 0.3, 0.2]).unwrap();
        let v = NonEmptyVec::new(vec![audio1, audio2, audio3]).unwrap();
        let mixed = AudioSamples::mix(&v, Some(&weights)).unwrap();

        if let AudioData::Mono(arr) = mixed.data() {
            // 1.0*0.5 + 2.0*0.3 + 3.0*0.2 = 0.5 + 0.6 + 0.6 = 1.7
            assert!((arr[0] - 1.7).abs() < 1e-6);
        }
    }

    #[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
    #[test]
    fn test_perturbation_gaussian_noise() {
        use crate::operations::types::*;

        let samples = Array1::from(vec![1.0f32; 1000]);
        let audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let config = PerturbationConfig::with_seed(
            PerturbationMethod::gaussian_noise(20.0, NoiseColor::White),
            12345,
        );

        let noisy_audio = audio.perturb(&config).unwrap();

        // The original signal should be different from the noisy signal
        if let (AudioData::Mono(original), AudioData::Mono(noisy)) =
            (audio.data(), noisy_audio.data())
        {
            assert_ne!(original[0], noisy[0]);
            assert_eq!(original.len(), noisy.len());
        }
    }

    #[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
    #[test]
    fn test_perturbation_random_gain() {
        use crate::operations::types::*;

        let samples = Array1::from(vec![1.0f32; 100]);
        let mut audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let config =
            PerturbationConfig::with_seed(PerturbationMethod::random_gain(-3.0, 3.0), 54321);

        let original_sample = if let AudioData::Mono(arr) = audio.data() {
            arr[0]
        } else {
            panic!("Expected mono audio");
        };

        audio.perturb_in_place(&config).unwrap();

        let gained_sample = if let AudioData::Mono(arr) = audio.data() {
            arr[0]
        } else {
            panic!("Expected mono audio");
        };

        // Sample should be modified by gain
        assert_ne!(original_sample, gained_sample);
    }

    #[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
    #[test]
    fn test_perturbation_high_pass_filter() {
        use crate::operations::types::*;

        let samples = Array1::from(vec![1.0f32; 100]);
        let mut audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let config = PerturbationConfig::new(PerturbationMethod::high_pass_filter(80.0));

        audio.perturb_in_place(&config).unwrap();

        // After high-pass filtering, the signal should be modified
        // This is more of a smoke test to ensure no crashes
        if let AudioData::Mono(arr) = audio.data() {
            assert_eq!(arr.len(), NonZeroUsize::new(100).unwrap());
        }
    }

    #[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
    #[test]
    fn test_perturbation_deterministic() {
        let samples = Array1::from(vec![1.0f32; 100]);
        let audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        let config = PerturbationConfig::with_seed(PerturbationMethod::random_gain(-1.0, 1.0), 42);

        let result1 = audio.perturb(&config).unwrap();
        let result2 = audio.perturb(&config).unwrap();

        // Results should be identical due to fixed seed
        if let (AudioData::Mono(arr1), AudioData::Mono(arr2)) = (result1.data(), result2.data()) {
            for (a, b) in arr1.iter().zip(arr2.iter()) {
                assert_eq!(a, b);
            }
        }
    }

    #[cfg(all(feature = "random-generation", feature = "iir-filtering"))]
    #[test]
    fn test_perturbation_validation() {
        let samples = Array1::from(vec![1.0f32; 100]);
        let mut audio = AudioSamples::new_mono(samples, sample_rate!(44100)).unwrap();

        // Test invalid high-pass filter cutoff
        let invalid_config = PerturbationConfig::new(
            PerturbationMethod::high_pass_filter(50000.0), // Above Nyquist frequency
        );

        let result = audio.perturb_in_place(&invalid_config);
        assert!(result.is_err());
    }

    // ========================================================================
    // Pitch shifting tests (require transforms feature for STFT)
    // ========================================================================

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_up_mono() {
        use crate::sine_wave;
        use std::time::Duration;

        // Generate a 440 Hz sine wave
        let audio =
            sine_wave::<f32>(440.0, Duration::from_millis(200), sample_rate!(44100), 0.5).unwrap();
        let original_len = audio.samples_per_channel().get();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, 12.0, false); // +1 octave

        assert!(
            result.is_ok(),
            "Pitch shift up should succeed: {:?}",
            result.err()
        );
        // Duration should be approximately preserved (within STFT reconstruction tolerance)
        let len_diff = (shifted.samples_per_channel().get() as isize - original_len as isize).abs();
        assert!(
            len_diff < 200,
            "Duration should be approximately preserved (diff: {} samples)",
            len_diff
        );
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_down_mono() {
        use crate::sine_wave;
        use std::time::Duration;

        // Generate a 880 Hz sine wave
        let audio =
            sine_wave::<f32>(880.0, Duration::from_millis(200), sample_rate!(44100), 0.5).unwrap();
        let original_len = audio.samples_per_channel().get();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, -12.0, false); // -1 octave

        assert!(result.is_ok(), "Pitch shift down should succeed");
        let len_diff = (shifted.samples_per_channel().get() as isize - original_len as isize).abs();
        assert!(
            len_diff < 200,
            "Duration should be approximately preserved (diff: {} samples)",
            len_diff
        );
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_no_change() {
        use crate::sine_wave;
        use std::time::Duration;

        let audio =
            sine_wave::<f32>(440.0, Duration::from_millis(100), sample_rate!(44100), 0.5).unwrap();
        let original_data: Vec<f32> = audio.as_slice().unwrap().to_vec();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, 0.0, false); // No shift

        assert!(result.is_ok(), "Zero semitone shift should succeed");

        // With zero shift, data should be unchanged (no processing)
        let shifted_data: Vec<f32> = shifted.as_slice().unwrap().to_vec();
        assert_eq!(
            shifted_data, original_data,
            "Zero shift should not modify audio"
        );
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_multi_channel() {
        use crate::sine_wave;
        use non_empty_slice::NonEmptyVec;
        use std::time::Duration;

        // Generate two mono sine waves
        let left_data =
            sine_wave::<f32>(440.0, Duration::from_millis(200), sample_rate!(44100), 0.5).unwrap();
        let right_data =
            sine_wave::<f32>(440.0, Duration::from_millis(200), sample_rate!(44100), 0.5).unwrap();

        // Extract raw vectors
        let left_vec = NonEmptyVec::new(left_data.as_slice().unwrap().to_vec()).unwrap();
        let right_vec = NonEmptyVec::new(right_data.as_slice().unwrap().to_vec()).unwrap();

        let channels = NonEmptyVec::new(vec![left_vec, right_vec]).unwrap();
        let audio: super::AudioSamples<'static, f32> =
            super::AudioSamples::from_channels(channels, sample_rate!(44100)).unwrap();
        assert_eq!(audio.num_channels().get(), 2);

        let original_len = audio.samples_per_channel().get();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, 5.0, false); // +5 semitones

        assert!(
            result.is_ok(),
            "Multi-channel pitch shift should succeed: {:?}",
            result.err()
        );
        assert_eq!(
            shifted.num_channels().get(),
            2,
            "Channel count should be preserved"
        );
        let len_diff = (shifted.samples_per_channel().get() as isize - original_len as isize).abs();
        assert!(
            len_diff < 200,
            "Duration should be approximately preserved (diff: {} samples)",
            len_diff
        );
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_small_shift() {
        use crate::sine_wave;
        use std::time::Duration;

        let audio =
            sine_wave::<f32>(440.0, Duration::from_millis(150), sample_rate!(44100), 0.5).unwrap();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, 0.5, false); // Small shift

        assert!(result.is_ok(), "Small pitch shift should succeed");
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_large_shift() {
        use crate::sine_wave;
        use std::time::Duration;

        let audio =
            sine_wave::<f32>(440.0, Duration::from_millis(150), sample_rate!(44100), 0.5).unwrap();

        let mut shifted = audio.clone();
        // Large shift (2 octaves up) may produce artifacts but shouldn't fail
        let result = super::apply_pitch_shift_(&mut shifted, 24.0, false);

        assert!(
            result.is_ok(),
            "Large pitch shift should succeed even if quality degrades"
        );
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_preserves_sample_rate() {
        use crate::sine_wave;
        use std::time::Duration;

        let audio =
            sine_wave::<f32>(440.0, Duration::from_millis(100), sample_rate!(48000), 0.5).unwrap();
        let original_sr = audio.sample_rate();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, 7.0, false);

        assert!(result.is_ok());
        assert_eq!(
            shifted.sample_rate(),
            original_sr,
            "Sample rate should be preserved"
        );
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_short_audio() {
        use crate::sine_wave;
        use std::time::Duration;

        // Very short audio (50ms) - edge case for STFT window size
        let audio =
            sine_wave::<f32>(440.0, Duration::from_millis(50), sample_rate!(44100), 0.5).unwrap();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, 3.0, false);

        // Should handle short audio gracefully
        assert!(result.is_ok(), "Pitch shift should handle short audio");
    }

    #[cfg(all(feature = "transforms", feature = "channels"))]
    #[test]
    fn test_pitch_shift_with_formant_preservation() {
        use crate::sine_wave;
        use std::time::Duration;

        // Generate a 440 Hz sine wave
        let audio =
            sine_wave::<f32>(440.0, Duration::from_millis(200), sample_rate!(44100), 0.5).unwrap();
        let original_len = audio.samples_per_channel().get();

        let mut shifted = audio.clone();
        let result = super::apply_pitch_shift_(&mut shifted, 12.0, true); // +1 octave with formants

        assert!(
            result.is_ok(),
            "Pitch shift with formant preservation should succeed"
        );
        let len_diff = (shifted.samples_per_channel().get() as isize - original_len as isize).abs();
        assert!(
            len_diff < 200,
            "Duration should be approximately preserved (diff: {} samples)",
            len_diff
        );
    }
}
