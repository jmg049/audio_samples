//! Channel operations: mono and stereo conversion, duplicating, extracting,
//! borrowing and swapping channels, panning, balance, per-channel processing,
//! and interleaving, as the methods of [`AudioChannelOps`].
//!
//! ```
//! use audio_samples::{AudioChannelOps, AudioSamples, sample_rate};
//! use non_empty_slice::NonEmptyVec;
//!
//! let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5, -1.0]).unwrap();
//! let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
//! let stereo = audio.duplicate_to_channels(2).unwrap();
//! assert_eq!(stereo.num_channels().get(), 2);
//! ```

use crate::{
    AudioChannelOps, AudioData, AudioSample, AudioSampleError, AudioSampleResult, AudioSamples,
    ChannelRequirement, ConvertTo, LayoutError, ParameterError, SampleType, StandardSample,
    operations::types::{MonoConversionMethod, StereoConversionMethod},
    repr::MonoData,
};
use ndarray::{Array1, Array2, Axis};

use non_empty_slice::NonEmptySlice;
use num_traits::FloatConst;

use crate::traits::raw_f64_to_sample;

/// Multiplies one sample by a channel gain (pan, balance).
///
/// Float sample types are multiplied in `f64` on their raw values and cast
/// back. Integer sample types are taken to the normalised
/// `[-1, 1]` scale with the audio-aware conversion, multiplied in `f64`, and
/// converted back (rounded to nearest and saturated); for `u8` this scales
/// around the mid-scale value 128.
#[inline]
/// The samples of `(2, frames)` audio whose frames are interleaved in memory,
/// in memory order (left, right, left, right, ...).
fn interleaved_stereo<'a, T>(view: ndarray::ArrayView2<'a, T>) -> Option<&'a [T]> {
    if view.strides() == [1, 2] {
        view.to_slice_memory_order()
    } else {
        None
    }
}

fn apply_channel_gain<T>(x: T, gain: f64) -> T
where
    T: StandardSample,
{
    if T::SAMPLE_TYPE.is_float() {
        let v: f64 = x.cast_into();
        T::cast_from(v * gain)
    } else {
        let v: f64 = x.convert_to();
        (v * gain).convert_to()
    }
}

impl<T> AudioChannelOps for AudioSamples<'_, T>
where
    T: StandardSample,
{
    /// Convert multi-channel audio to mono using the specified method.
    ///
    /// If the audio is already mono, a clone is returned without
    /// applying the conversion method.
    ///
    /// # Arguments
    /// - `method` - The downmix strategy.  Available variants:
    ///   - `Average` - arithmetic mean of all channels (`(L + R)/2` for
    ///     stereo: identical channels keep their level, while a mono source
    ///     panned to the centre with the equal-power `to_stereo(Pan(0.0))`
    ///     comes back 3 dB quieter).
    ///   - `Left` - channel 0 only.
    ///   - `Right` - channel 1 only.
    ///   - `Weighted(weights)` - user-supplied per-channel weights.
    ///   - `Center` - surround center channel (≥ 6 ch), or average
    ///     of left and right for stereo.
    ///
    /// For integer sample types `Average` and `Center` average the raw
    /// sample values and `Weighted` sums on the normalised `[-1, 1]` scale,
    /// both in `f64`; the result is rounded to nearest and saturated at the
    /// type's range.
    ///
    /// # Returns
    /// An owned mono [`AudioSamples`] at the same sample rate.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `method` is `Weighted`
    ///   and the weights vector length does not match the channel count.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use audio_samples::operations::types::MonoConversionMethod;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5, -1.0]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let stereo = audio.duplicate_to_channels(2).unwrap();
    /// let mono = stereo.to_mono(MonoConversionMethod::Average).unwrap();
    /// assert!(mono.is_mono());
    /// ```
    fn to_mono(
        &self,
        method: MonoConversionMethod,
    ) -> AudioSampleResult<AudioSamples<'static, Self::Sample>> {
        if self.num_channels().get() == 1 {
            // return a borrowed version of self to avoid cloning
            return Ok(AudioSamples::from_borrowed(
                self.data().clone().into_owned(),
                self.sample_rate(),
            ));
        }

        match method {
            MonoConversionMethod::Average => match self.data() {
                AudioData::Mono(_) => {
                    unreachable!("We check for mono at the start of the function")
                }
                AudioData::Multi(data) => {
                    if data.dim().0.get() == 2
                        && (T::BITS <= 24 || T::SAMPLE_TYPE == SampleType::F32)
                    {
                        // Stereo fast path: (L+R)*0.5 with f32 arithmetic so
                        // LLVM can emit vaddps+vmulps (8-wide) rather than the
                        // 4-wide f64 vaddpd+vmulpd path. Only used where it is
                        // exact: f32 samples (an f32 sum is what f32 averaging
                        // means) and integers of at most 24 bits, whose sum
                        // fits the 24-bit f32 mantissa. f64 and i32 samples
                        // take the f64 path below.
                        let left = data.index_axis(Axis(0), 0);
                        let right = data.index_axis(Axis(0), 1);
                        let n = left.len();
                        let mut mono_vec: Vec<T> = Vec::with_capacity(n);
                        // SAFETY: we write exactly n elements before set_len.
                        let dst = mono_vec.as_mut_ptr();
                        if let (Some(ls), Some(rs)) = (left.as_slice(), right.as_slice()) {
                            // Contiguous path: direct slice loop - vectorisable.
                            for i in 0..n {
                                let lf: f32 = ls[i].cast_into();
                                let rf: f32 = rs[i].cast_into();
                                let avg: f64 = ((lf + rf) * 0.5f32) as f64;
                                // SAFETY: i < n and mono_vec was allocated with
                                // capacity n, so dst.add(i) is in bounds and the
                                // slot is uninitialised until this write.
                                unsafe {
                                    dst.add(i).write(raw_f64_to_sample::<T>(avg));
                                }
                            }
                        } else if let Some(pairs) = interleaved_stereo(data.as_view()) {
                            // Interleaved frames, as files decode: one pass over
                            // memory in order.
                            for (i, pair) in pairs.as_chunks::<2>().0.iter().enumerate() {
                                let lf: f32 = pair[0].cast_into();
                                let rf: f32 = pair[1].cast_into();
                                let avg: f64 = ((lf + rf) * 0.5f32) as f64;
                                // SAFETY: `pairs` holds n frames, so i < n and
                                // mono_vec was allocated with capacity n.
                                unsafe {
                                    dst.add(i).write(raw_f64_to_sample::<T>(avg));
                                }
                            }
                        } else {
                            // Non-contiguous fallback: iterator path.
                            for (i, (&l, &r)) in left.iter().zip(right.iter()).enumerate() {
                                let lf: f32 = l.cast_into();
                                let rf: f32 = r.cast_into();
                                let avg: f64 = ((lf + rf) * 0.5f32) as f64;
                                // SAFETY: the enumerate runs at most n iterations
                                // and mono_vec was allocated with capacity n, so
                                // dst.add(i) is in bounds for every write.
                                unsafe {
                                    dst.add(i).write(raw_f64_to_sample::<T>(avg));
                                }
                            }
                        }
                        // SAFETY: both branches above write exactly n elements
                        // into the first n slots of mono_vec, so all n are now
                        // initialised and within the allocated capacity.
                        unsafe {
                            mono_vec.set_len(n);
                        }
                        let mono = Array1::from(mono_vec);
                        Ok(AudioSamples::new_mono(mono, self.sample_rate())?)
                    } else {
                        // General path: sum the raw values in f64 and divide by
                        // the channel count (no overflow for integer samples,
                        // full precision for f64 and i32).
                        let n_ch = data.dim().0.get() as f64;
                        let mut sums = vec![0.0f64; data.ncols().get()];
                        for row in data.as_view().outer_iter() {
                            for (acc, &x) in sums.iter_mut().zip(row.iter()) {
                                let v: f64 = x.cast_into();
                                *acc += v;
                            }
                        }
                        let mono_data: Array1<T> = sums
                            .into_iter()
                            .map(|s| raw_f64_to_sample(s / n_ch))
                            .collect();
                        Ok(AudioSamples::new_mono(mono_data, self.sample_rate())?)
                    }
                }
            },
            MonoConversionMethod::Left => match self.data() {
                AudioData::Mono(_) => {
                    // This should not happen as we check for mono above
                    unreachable!("We check for mono at the start of the function")
                }
                AudioData::Multi(data) => {
                    let left_channel = data.index_axis(Axis(0), 0).to_owned();
                    Ok(AudioSamples::new_mono(left_channel, self.sample_rate())?)
                }
            },
            MonoConversionMethod::Right => match self.data() {
                AudioData::Mono(_) => {
                    // This should not happen as we check for mono above
                    unreachable!("We check for mono at the start of the function")
                }
                AudioData::Multi(data) => {
                    let right_channel = data.index_axis(Axis(0), 1).to_owned();
                    Ok(AudioSamples::new_mono(right_channel, self.sample_rate())?)
                }
            },
            MonoConversionMethod::Weighted(weights) => {
                match self.data() {
                    AudioData::Mono(_) => Ok(self.clone().into_owned()),
                    AudioData::Multi(multi) => {
                        if weights.len() != multi.nrows().get() {
                            return Err(AudioSampleError::Parameter(
                                ParameterError::invalid_value(
                                    "weights",
                                    format!(
                                        "got {} weights for {} channels; give one weight per channel",
                                        weights.len(),
                                        multi.nrows()
                                    ),
                                ),
                            ));
                        }

                        let samples_per_channel = multi.ncols().get();
                        let mut mono_samples = vec![T::default(); samples_per_channel];

                        // Apply weighted average across channels
                        for sample_idx in 0..samples_per_channel {
                            let mut weighted_sum = 0.0;
                            for (channel_idx, &weight) in weights.iter().enumerate() {
                                let sample_value: f64 =
                                    multi[(channel_idx, sample_idx)].convert_to();
                                weighted_sum += sample_value * weight;
                            }
                            mono_samples[sample_idx] = weighted_sum.convert_to();
                        }

                        Ok(AudioSamples::new_mono(
                            Array1::from(mono_samples),
                            self.sample_rate(),
                        )?)
                    }
                }
            }
            MonoConversionMethod::Center => {
                match self.data() {
                    AudioData::Mono(_) => Ok(self.clone().into_owned()),
                    AudioData::Multi(multi) => {
                        let num_channels = multi.nrows().get();
                        let samples_per_channel = multi.ncols().get();

                        // Check if we have a center channel (5.1, 7.1 layouts typically have center as 3rd channel)
                        let mono_samples = if num_channels >= 6 {
                            // Assume 5.1+ surround: center channel is typically channel 2 (0-indexed)
                            (0..samples_per_channel).map(|i| multi[(2, i)]).collect()
                        } else if num_channels == 2 {
                            // Stereo: average left and right
                            let two: f64 = 2.0;
                            let mut mono_samples = vec![T::default(); samples_per_channel];
                            for sample_idx in 0..samples_per_channel {
                                let left: f64 = multi[(0, sample_idx)].cast_into();
                                let right: f64 = multi[(1, sample_idx)].cast_into();
                                let avg = (left + right) / two;
                                mono_samples[sample_idx] = raw_f64_to_sample(avg);
                            }
                            mono_samples
                        } else {
                            // Multi-channel but not stereo/surround: average all channels
                            let mut mono_samples = vec![T::default(); samples_per_channel];
                            for sample_idx in 0..samples_per_channel {
                                let mut sum = 0.0;
                                for channel_idx in 0..num_channels {
                                    let sample_value: f64 =
                                        multi[(channel_idx, sample_idx)].cast_into();
                                    sum += sample_value;
                                }
                                let avg = sum / num_channels as f64;
                                mono_samples[sample_idx] = raw_f64_to_sample(avg);
                            }
                            mono_samples
                        };

                        Ok(AudioSamples::new_mono(
                            Array1::from(mono_samples),
                            self.sample_rate(),
                        )?)
                    }
                }
            }
        }
    }

    /// Convert this audio to mono in place, replacing `self`.
    ///
    /// In-place twin of [`AudioChannelOps::to_mono`]. See that method for the
    /// available downmix strategies and error conditions.
    ///
    /// # Errors
    /// See [`AudioChannelOps::to_mono`].
    fn to_mono_in_place(&mut self, method: MonoConversionMethod) -> AudioSampleResult<()> {
        *self = self.to_mono(method)?.into_owned();
        Ok(())
    }

    /// Convert audio to a different stereo.
    ///
    /// Behaviour depends on the chosen method:
    /// - `Duplicate` - copies mono audio to both channels; multi-channel
    ///   input is returned unchanged.
    /// - `Pan(value)` - applies equal-power panning to mono input.
    ///   The value is clamped to \[-1, 1\]: -1 is hard left, 0 is
    ///   centre, +1 is hard right.  Multi-channel input is returned
    ///   unchanged. For integer sample types the gains are applied on the
    ///   normalised `[-1, 1]` scale and the result is rounded and saturated.
    /// - `Left` - routes mono input to the left channel and fills the
    ///   right with silence (`[m, 0]`). For multi-channel input, extracts
    ///   channel 0 as a mono signal (prefer
    ///   [`extract_channel`](AudioChannelOps::extract_channel) for that).
    /// - `Right` - routes mono input to the right channel and fills the
    ///   left with silence (`[0, m]`). For multi-channel input, extracts
    ///   channel 1 as a mono signal.
    ///
    /// # Arguments
    /// - `method` - The conversion strategy.
    ///
    /// # Returns
    /// An owned [`AudioSamples`] at the same sample rate: two channels for
    /// mono input; for multi-channel input, the input unchanged
    /// (`Duplicate`, `Pan`) or one extracted channel (`Left`, `Right`).
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Layout] - only if the internal stereo
    ///   buffer cannot be built (not expected for valid input).
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use audio_samples::operations::types::StereoConversionMethod;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5, -1.0]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let stereo = audio.to_stereo(StereoConversionMethod::Duplicate).unwrap();
    /// assert_eq!(stereo.num_channels().get(), 2);
    /// ```
    fn to_stereo(
        &self,
        method: StereoConversionMethod,
    ) -> AudioSampleResult<AudioSamples<'static, T>> {
        match method {
            StereoConversionMethod::Duplicate => match self.data() {
                AudioData::Mono(mono_data) => {
                    let stereo_data = match mono_data.as_slice() {
                        // Two copies of a contiguous channel: plain memory copies.
                        Some(x) => {
                            let mut flat = Vec::with_capacity(2 * x.len());
                            flat.extend_from_slice(x);
                            flat.extend_from_slice(x);
                            Array2::from_shape_vec((2, x.len()), flat)
                        }
                        None => ndarray::stack(Axis(0), &[mono_data.view(), mono_data.view()]),
                    }
                    .map_err(|e| {
                        AudioSampleError::Layout(LayoutError::shape_error("to_stereo", e))
                    })?;

                    let stereo_data = AudioData::try_from(stereo_data)?;

                    Ok(AudioSamples::new(stereo_data, self.sample_rate()))
                }
                AudioData::Multi(_) => Ok(self.clone().into_owned()),
            },
            StereoConversionMethod::Pan(pan) => {
                // Clamp pan value to [-1.0, 1.0]
                let pan = pan.clamp(-1.0, 1.0);

                // Calculate left and right gains using equal power panning
                let pan_radians = (pan + 1.0) * f64::PI() / 4.0;
                let left_gain = num_traits::Float::cos(pan_radians);
                let right_gain = num_traits::Float::sin(pan_radians);

                match self.data() {
                    AudioData::Mono(mono) => {
                        let samples_per_channel = mono.len().get();
                        let mut left_channel = vec![T::default(); samples_per_channel];
                        let mut right_channel = vec![T::default(); samples_per_channel];

                        for (i, &sample) in mono.iter().enumerate() {
                            left_channel[i] = apply_channel_gain(sample, left_gain);
                            right_channel[i] = apply_channel_gain(sample, right_gain);
                        }

                        let mut stereo_matrix = Array2::<T>::zeros((2, samples_per_channel));
                        for (i, &sample) in left_channel.iter().enumerate() {
                            stereo_matrix[(0, i)] = sample;
                        }
                        for (i, &sample) in right_channel.iter().enumerate() {
                            stereo_matrix[(1, i)] = sample;
                        }

                        Ok(AudioSamples::new(
                            AudioData::Multi(stereo_matrix.try_into()?),
                            self.sample_rate(),
                        ))
                    }
                    AudioData::Multi(_) => {
                        // Already multi-channel, return as-is
                        Ok(self.clone().into_owned())
                    }
                }
            }
            StereoConversionMethod::Left | StereoConversionMethod::Right => match self.data() {
                AudioData::Mono(mono) => {
                    let n = mono.len().get();
                    let mut stereo = Array2::<T>::zeros((2, n));
                    let row = usize::from(matches!(method, StereoConversionMethod::Right));
                    stereo.row_mut(row).assign(&mono.as_view());
                    Ok(AudioSamples::new(
                        AudioData::Multi(stereo.try_into()?),
                        self.sample_rate(),
                    ))
                }
                // Multi-channel input: extract channel 0 / 1 as a mono signal.
                AudioData::Multi(_) => {
                    let channel = usize::from(matches!(method, StereoConversionMethod::Right));
                    self.extract_channel(channel)
                }
            },
        }
    }

    /// Convert this audio to stereo in place, replacing `self`.
    ///
    /// In-place twin of [`AudioChannelOps::to_stereo`]. See that method for the
    /// available conversion strategies and error conditions.
    ///
    /// # Errors
    /// See [`AudioChannelOps::to_stereo`].
    fn to_stereo_in_place(&mut self, method: StereoConversionMethod) -> AudioSampleResult<()> {
        *self = self.to_stereo(method)?.into_owned();
        Ok(())
    }

    /// Duplicate audio into an n-channel signal.
    ///
    /// For mono input the single channel is replicated into all output
    /// channels.  For multi-channel input only channel 0 is used as the
    /// source; the remaining input channels are ignored.
    ///
    /// # Arguments
    /// - `n_channels` - Target channel count; must be ≥ 1.
    ///
    /// # Returns
    /// An owned [`AudioSamples`] with `n_channels` identical channels
    /// at the same sample rate.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `n_channels` is 0.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let quad = audio.duplicate_to_channels(4).unwrap();
    /// assert_eq!(quad.num_channels().get(), 4);
    /// ```
    fn duplicate_to_channels(
        &self,
        n_channels: usize,
    ) -> AudioSampleResult<AudioSamples<'static, T>> {
        if n_channels == 0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "n_channels",
                "got 0; ask for at least 1 channel",
            )));
        }

        // Get mono data (either directly or by extracting first channel)
        let mono_data = match self.data() {
            AudioData::Mono(data) => data.as_view().to_owned(),
            AudioData::Multi(data) => {
                // For multi-channel input, use first channel
                data.index_axis(Axis(0), 0).to_owned()
            }
        };

        if n_channels == 1 {
            return AudioSamples::new_mono(mono_data, self.sample_rate());
        }

        // Stack the mono data n_channels times
        let views: Vec<_> = (0..n_channels).map(|_| mono_data.view()).collect();
        let multi_data: AudioData<T> = ndarray::stack(Axis(0), &views)
            .map_err(|e| {
                AudioSampleError::Layout(LayoutError::shape_error("duplicate_to_channels", e))
            })?
            .try_into()?;

        Ok(AudioSamples::new(multi_data, self.sample_rate()))
    }

    /// Duplicate audio into an n-channel signal in place, replacing `self`.
    ///
    /// In-place twin of [`AudioChannelOps::duplicate_to_channels`]. See that
    /// method for argument semantics and error conditions.
    ///
    /// # Errors
    /// See [`AudioChannelOps::duplicate_to_channels`].
    fn duplicate_to_channels_in_place(&mut self, n_channels: usize) -> AudioSampleResult<()> {
        *self = self.duplicate_to_channels(n_channels)?.into_owned();
        Ok(())
    }

    /// Extract a single channel as an owned mono signal.
    ///
    /// If the audio is already mono, a clone is returned (only
    /// `channel_index` 0 is valid in that case).
    ///
    /// # Arguments
    /// - `channel_index` - Zero-based index of the channel to extract;
    ///   must be less than the number of channels.
    ///
    /// # Returns
    /// An owned mono [`AudioSamples`] at the same sample rate.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `channel_index` is ≥ the
    ///   number of channels.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let stereo = audio.duplicate_to_channels(2).unwrap();
    /// let ch0 = stereo.extract_channel(0).unwrap();
    /// assert!(ch0.is_mono());
    /// ```
    fn extract_channel(&self, channel_index: usize) -> AudioSampleResult<AudioSamples<'static, T>> {
        if channel_index >= self.num_channels().get() as usize {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "channel_index",
                channel_index.to_string(),
                "0",
                (self.num_channels().get() - 1).to_string(),
                "Channel index must be within available channels",
            )));
        }
        match self.data() {
            AudioData::Mono(_) => Ok(self.clone().into_owned()),
            AudioData::Multi(data) => {
                let channel: Array1<T> = data.index_axis(Axis(0), channel_index).to_owned();
                Ok(AudioSamples::new(
                    AudioData::Mono(channel.try_into()?),
                    self.sample_rate(),
                ))
            }
        }
    }

    /// Borrow a single channel as a zero-copy view.
    ///
    /// The returned [`AudioSamples`] shares memory with `self`; its
    /// lifetime is tied to the borrow of `self`.
    ///
    /// # Arguments
    /// - `channel_index` - Zero-based index of the channel to borrow;
    ///   must be less than the number of channels.
    ///
    /// # Returns
    /// A borrowed mono [`AudioSamples`] at the same sample rate.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `channel_index` is ≥ the
    ///   number of channels.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let stereo = audio.duplicate_to_channels(2).unwrap();
    /// let ch1 = stereo.borrow_channel(1).unwrap();
    /// assert!(ch1.is_mono());
    /// ```
    fn borrow_channel(&self, channel_index: usize) -> AudioSampleResult<AudioSamples<'_, T>> {
        if channel_index >= self.num_channels().get() as usize {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "channel_index",
                channel_index.to_string(),
                "0",
                (self.num_channels().get() - 1).to_string(),
                "Channel index must be within available channels",
            )));
        }
        match self.data() {
            AudioData::Mono(data) => {
                let channel = data.view();
                Ok(AudioSamples::new(
                    AudioData::Mono(MonoData::from_view(channel)?),
                    self.sample_rate(),
                ))
            }
            AudioData::Multi(data) => {
                let channel = data.index_axis(Axis(0), channel_index);
                Ok(AudioSamples::new(
                    AudioData::Mono(MonoData::from_view(channel)?),
                    self.sample_rate(),
                ))
            }
        }
    }

    /// Swap two channels in place.
    ///
    /// For mono audio the only valid index is 0, making the swap a
    /// no-op.  Passing any other index for mono audio will trigger
    /// the out-of-range error below.
    ///
    /// # Arguments
    /// - `channel1` - Zero-based index of the first channel.
    /// - `channel2` - Zero-based index of the second channel.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if either index is ≥ the
    ///   number of channels.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let mut stereo = audio.duplicate_to_channels(2).unwrap();
    /// assert!(stereo.swap_channels_in_place(0, 1).is_ok());
    /// ```
    fn swap_channels_in_place(
        &mut self,
        channel1: usize,
        channel2: usize,
    ) -> AudioSampleResult<()> {
        let n = self.num_channels().get() as usize;
        if channel1 >= n || channel2 >= n {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "channel_indices",
                format!("{channel1}, {channel2}"),
                "0",
                (self.num_channels().get() - 1).to_string(),
                "Channel indices must be within available channels",
            )));
        }

        match self.data_mut() {
            AudioData::Mono(_) => Ok(()), // No channels to swap in mono
            AudioData::Multi(data) => {
                // Swap the two channel rows element-wise. NOT `swap_axes`, which
                // would transpose the (channels x samples) array and corrupt its
                // shape rather than exchange the two channels.
                if channel1 != channel2 {
                    let mut view = data.view_mut();
                    let cols = view.ncols();
                    for c in 0..cols {
                        view.swap((channel1, c), (channel2, c));
                    }
                }
                Ok(())
            }
        }
    }

    /// Apply a linear balance-with-boost to a stereo signal in place.
    ///
    /// The left channel is scaled by `1 - p` and the right channel by
    /// `1 + p`, where `p` is `pan_value` clamped to \[-1, 1\].  A value
    /// of 0 leaves both channels unchanged; -1 silences the right
    /// channel and doubles the left (+6 dB, which can clip); +1 silences
    /// the left channel and doubles the right.  The total power changes
    /// with `p` (it is not a constant-power pan law); for a −3 dB-centre
    /// equal-power pan of a mono source use
    /// `to_stereo(StereoConversionMethod::Pan(p))`.
    ///
    /// For integer sample types the gains are applied on the normalised
    /// `[-1, 1]` scale in `f64`, and the result is rounded to nearest and
    /// saturated at the type's range (for `u8` the gain scales the distance
    /// from the mid-scale value 128).
    ///
    /// # Arguments
    /// - `pan_value` - Panning position in the range \[-1, 1\].
    ///   Values outside this range are clamped.  -1 is hard left,
    ///   0 is centre, +1 is hard right.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Layout] - if the audio is mono or
    ///   has a channel count other than 2.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let mut stereo = audio.duplicate_to_channels(2).unwrap();
    /// stereo.pan_in_place(0.5).unwrap();
    /// ```
    fn pan_in_place(&mut self, pan_value: f64) -> AudioSampleResult<()> {
        match self.data_mut() {
            AudioData::Mono(_) => {
                Err(
                    LayoutError::channel_count_unsupported("pan", ChannelRequirement::Stereo, 1)
                        .into(),
                )
            }
            AudioData::Multi(data) => {
                if data.shape()[0] != 2 {
                    return Err(LayoutError::channel_count_unsupported(
                        "pan",
                        ChannelRequirement::Stereo,
                        data.shape()[0] as u32,
                    )
                    .into());
                }
                // left
                {
                    let left = &mut data.index_axis_mut(Axis(0), 0);
                    let left_gain = 1.0 - pan_value.clamp(-1.0, 1.0);
                    left.mapv_inplace(|x| apply_channel_gain(x, left_gain));
                }

                // right
                {
                    let right = &mut data.index_axis_mut(Axis(0), 1);
                    let right_gain = 1.0 + pan_value.clamp(-1.0, 1.0);
                    right.mapv_inplace(|x| apply_channel_gain(x, right_gain));
                }

                Ok(())
            }
        }
    }

    /// Adjust the left/right balance of a stereo signal in place.
    ///
    /// The formula applied is identical to [`AudioChannelOps::pan`]:
    /// the left channel is scaled by `1 - balance` and the right
    /// channel by `1 + balance`, after clamping to \[-1, 1\].  The
    /// favoured channel is boosted by up to +6 dB (gain 2), so this is
    /// not a constant-power law.
    ///
    /// For integer sample types the gains are applied on the normalised
    /// `[-1, 1]` scale in `f64`, and the result is rounded to nearest and
    /// saturated at the type's range (for `u8` the gain scales the distance
    /// from the mid-scale value 128).
    ///
    /// # Arguments
    /// - `balance` - Balance position in the range \[-1, 1\].
    ///   Values outside this range are clamped.  -1 is full left,
    ///   0 is centre, +1 is full right.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Layout] - if the audio is mono or
    ///   has a channel count other than 2.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let mut stereo = audio.duplicate_to_channels(2).unwrap();
    /// stereo.balance_in_place(-0.3).unwrap();
    /// ```
    fn balance_in_place(&mut self, balance: f64) -> AudioSampleResult<()> {
        match self.data_mut() {
            AudioData::Mono(_) => Err(LayoutError::channel_count_unsupported(
                "balance",
                ChannelRequirement::Stereo,
                1,
            )
            .into()),
            AudioData::Multi(data) => {
                if data.shape()[0] != 2 {
                    return Err(LayoutError::channel_count_unsupported(
                        "balance",
                        ChannelRequirement::Stereo,
                        data.shape()[0] as u32,
                    )
                    .into());
                }

                // left
                {
                    let left = &mut data.index_axis_mut(Axis(0), 0);
                    let left_gain = 1.0 - balance.clamp(-1.0, 1.0);
                    left.mapv_inplace(|x| apply_channel_gain(x, left_gain));
                }

                // right
                {
                    let right = &mut data.index_axis_mut(Axis(0), 1);
                    let right_gain = 1.0 + balance.clamp(-1.0, 1.0);
                    right.mapv_inplace(|x| apply_channel_gain(x, right_gain));
                }

                Ok(())
            }
        }
    }

    /// Apply a closure to every sample in a single channel.
    ///
    /// For mono audio the closure is applied to the single channel
    /// and `channel_index` is ignored.  For multi-channel audio
    /// `channel_index` is validated and must be less than the number
    /// of channels.
    ///
    /// # Arguments
    /// - `channel_index` - Zero-based index of the target channel.
    ///   Ignored for mono audio.
    /// - `func` - A closure that maps each sample to a new value.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the audio is
    ///   multi-channel and `channel_index` is ≥ the number of
    ///   channels.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let mut stereo = audio.duplicate_to_channels(2).unwrap();
    /// stereo.apply_to_channel_in_place(1, |s| s * 0.5).unwrap();
    /// ```
    fn apply_to_channel_in_place<F>(
        &mut self,
        channel_index: usize,
        func: F,
    ) -> AudioSampleResult<()>
    where
        F: FnMut(T) -> T,
    {
        match self.data_mut() {
            AudioData::Mono(array_base) => {
                array_base.mapv_inplace(func);
            }
            AudioData::Multi(array_base) => {
                if channel_index >= array_base.shape()[0] {
                    return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                        "channel_index",
                        channel_index.to_string(),
                        "0",
                        (array_base.shape()[0] - 1).to_string(),
                        "Channel index must be within available channels",
                    )));
                }
                let mut channel = array_base.index_axis_mut(Axis(0), channel_index);
                channel.mapv_inplace(func);
            }
        }

        Ok(())
    }

    /// Combine multiple mono signals into a single multi-channel signal.
    ///
    /// All input signals must have the same number of samples.  The
    /// first signal becomes channel 0, the second becomes channel 1,
    /// and so on.  The output sample rate is taken from the first
    /// input signal.
    ///
    /// # Arguments
    /// - `channels` - A non-empty slice of mono [`AudioSamples`].
    ///   All elements must share the same sample count.
    ///
    /// # Returns
    /// An owned multi-channel [`AudioSamples`] with one channel per
    /// input signal.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the input signals do
    ///   not all have the same sample count.
    /// - [crate::AudioSampleError::Layout] - if an input has more than one
    ///   channel. One-channel multi-channel inputs are accepted.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::{NonEmptySlice, NonEmptyVec};
    ///
    /// let s0 = NonEmptyVec::new(vec![1.0f32, 0.5]).unwrap();
    /// let s1 = NonEmptyVec::new(vec![-1.0f32, -0.5]).unwrap();
    /// let ch0: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(s0, sample_rate!(44100));
    /// let ch1: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(s1, sample_rate!(44100));
    /// let arr = [ch0, ch1];
    /// let channels = NonEmptySlice::new(&arr).unwrap();
    /// let stereo = <AudioSamples<'_, f32> as AudioChannelOps>::interleave_channels(channels).unwrap();
    /// assert_eq!(stereo.num_channels().get(), 2);
    /// ```
    fn interleave_channels(
        channels: &NonEmptySlice<AudioSamples<'_, T>>,
    ) -> AudioSampleResult<AudioSamples<'static, T>> {
        #[cfg(feature = "simd")]
        {
            interleave_channels_simd(channels)
        }

        #[cfg(not(feature = "simd"))]
        {
            interleave_channels_base(channels)
        }
    }

    /// Split a multi-channel signal into individual mono signals.
    ///
    /// Each output signal contains the samples from a single input
    /// channel.  Channel 0 becomes element 0, channel 1 becomes
    /// element 1, and so on.  For mono input a single-element vector
    /// is returned.
    ///
    /// # Returns
    /// A vector of owned mono [`AudioSamples`], one per input channel.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioChannelOps;
    /// use non_empty_slice::NonEmptyVec;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5]).unwrap();
    /// let audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let stereo = audio.duplicate_to_channels(2).unwrap();
    /// let channels = stereo.deinterleave_channels().unwrap();
    /// assert_eq!(channels.len(), 2);
    /// assert!(channels[0].is_mono());
    /// ```
    fn deinterleave_channels(&self) -> AudioSampleResult<Vec<AudioSamples<'static, T>>> {
        let num_channels = self.num_channels().get();
        let mut result = Vec::with_capacity(num_channels as usize);

        for ch in 0..num_channels {
            let channel = self.extract_channel(ch as usize)?;
            result.push(channel);
        }

        Ok(result)
    }
}

fn interleave_channels_base<'b, T>(
    channels: &NonEmptySlice<AudioSamples<'_, T>>,
) -> AudioSampleResult<AudioSamples<'b, T>>
where
    T: StandardSample,
{
    let num_channels = channels.len();
    let samples_per_channel = channels[0].samples_per_channel().get();
    for (idx, ch) in channels.iter().enumerate() {
        if ch.samples_per_channel().get() != samples_per_channel {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "channels",
                format!(
                    "channel {idx} has {} samples, but channel 0 has {samples_per_channel}; pad or trim the channels to the same length",
                    ch.samples_per_channel()
                ),
            )));
        }
    }

    // Row `idx` of the (channels, samples) output holds input `idx`.
    let mut planar = Vec::with_capacity(num_channels.get() * samples_per_channel);
    for (idx, ch) in channels.iter().enumerate() {
        let view = match ch.data() {
            AudioData::Mono(m) => m.as_view(),
            AudioData::Multi(m) => {
                if m.nrows().get() != 1 {
                    return Err(AudioSampleError::Layout(
                        LayoutError::channel_count_unsupported(
                            format!("interleave_channels (input {idx})"),
                            ChannelRequirement::Mono,
                            ch.num_channels().get(),
                        ),
                    ));
                }
                m.row(0)
            }
        };
        match view.as_slice() {
            Some(slice) => planar.extend_from_slice(slice),
            None => planar.extend(view.iter().copied()),
        }
    }

    let array = ndarray::Array2::from_shape_vec((num_channels.get(), samples_per_channel), planar)?;
    AudioSamples::new_multi_channel(array, channels[0].sample_rate())
}

/// Channel interleave under the `simd` feature.
///
/// Interleaving is pure data movement with no arithmetic, and `wide` has no
/// interleave shuffle that would beat LLVM's auto-vectorisation of the
/// contiguous scalar copies in `interleave_channels_base`, so this uses that
/// implementation directly.
#[cfg(feature = "simd")]
#[inline]
fn interleave_channels_simd<'b, T>(
    channels: &NonEmptySlice<AudioSamples<'_, T>>,
) -> AudioSampleResult<AudioSamples<'b, T>>
where
    T: StandardSample,
{
    interleave_channels_base(channels)
}

/// Rearrange an interleaved sample buffer into planar layout in place.
///
/// An interleaved buffer stores frames contiguously:
/// `[L₀, R₀, L₁, R₁, …]`.  After deinterleaving the layout is
/// planar (channel-major): `[L₀, L₁, …, R₀, R₁, …]`.
///
/// # Arguments
/// - `samples` - Mutable buffer of interleaved audio samples.  Its
///   length must be a non-zero multiple of `num_channels`.
/// - `num_channels` - Number of channels in the interleaved data;
///   must be ≥ 1.  A value of 1 is a no-op.
///
/// # Returns
/// `Ok(())` on success.  The buffer is reordered in place.
///
/// # Errors
/// - [crate::AudioSampleError::Parameter] - if `samples` is empty,
///   `num_channels` is 0, or `samples.len()` is not evenly
///   divisible by `num_channels`.
///
/// # Examples
/// ```
/// use audio_samples::operations::channels::deinterleave;
///
/// // Stereo interleaved: [L0, R0, L1, R1, L2, R2]
/// let mut buf = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
/// deinterleave(&mut buf, 2).unwrap();
/// // Planar: [L0, L1, L2, R0, R1, R2]
/// assert_eq!(buf, [1.0, 3.0, 5.0, 2.0, 4.0, 6.0]);
/// ```
#[inline]
pub fn deinterleave<T: AudioSample + 'static>(
    samples: &mut [T],
    num_channels: usize,
) -> AudioSampleResult<()> {
    if samples.is_empty() {
        return Err(AudioSampleError::empty_data("deinterleave"));
    }

    if num_channels == 0 {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "num_channels",
            "got 0; the buffer must have at least 1 channel",
        )));
    }

    if !samples.len().is_multiple_of(num_channels) {
        return Err(AudioSampleError::invalid_number_of_samples(
            samples.len(),
            u32::try_from(num_channels).unwrap_or(u32::MAX),
        ));
    }

    let num_frames = samples.len() / num_channels;

    // Fast path: already effectively mono
    if num_channels == 1 {
        return Ok(());
    }

    // Allocate a single contiguous temp buffer
    let mut tmp = vec![T::zero(); samples.len()];

    // Transpose (interleaved -> planar)
    for frame in 0..num_frames {
        let frame_base = frame * num_channels;
        for ch in 0..num_channels {
            tmp[ch * num_frames + frame] = samples[frame_base + ch];
        }
    }

    // Copy back
    samples.copy_from_slice(&tmp);

    Ok(())
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    /// Each input becomes one channel, whether or not its samples are contiguous.
    #[test]
    fn interleave_channels_puts_each_input_in_its_own_channel() {
        let rate = crate::sample_rate!(8000);
        let left = AudioSamples::new_mono(ndarray::array![1.0f32, 2.0, 3.0], rate).unwrap();
        let strided = Array1::from_vec(vec![10.0f32, 0.0, 20.0, 0.0, 30.0]);
        let right = AudioSamples::new_mono(strided.slice_move(ndarray::s![..;2]), rate).unwrap();
        let one_channel =
            AudioSamples::new_multi_channel(ndarray::array![[7.0f32, 8.0, 9.0]], rate).unwrap();
        let inputs = [left, right, one_channel];
        let out = AudioSamples::interleave_channels(NonEmptySlice::new(&inputs).unwrap()).unwrap();
        let m = out.as_multi_channel().unwrap();
        assert_eq!(m.shape(), &[3, 3]);
        assert_eq!(
            m.as_view(),
            ndarray::array![[1.0f32, 2.0, 3.0], [10.0, 20.0, 30.0], [7.0, 8.0, 9.0]]
        );
    }

    /// An input with more than one channel is an error, not mixed into the output.
    #[test]
    fn interleave_channels_rejects_multi_channel_input() {
        let rate = crate::sample_rate!(8000);
        let stereo =
            AudioSamples::new_multi_channel(ndarray::array![[1.0f32, 2.0], [3.0, 4.0]], rate)
                .unwrap();
        let mono = AudioSamples::new_mono(ndarray::array![5.0f32, 6.0], rate).unwrap();
        let inputs = [mono, stereo];
        let err =
            AudioSamples::interleave_channels(NonEmptySlice::new(&inputs).unwrap()).unwrap_err();
        assert!(matches!(
            err,
            AudioSampleError::Layout(LayoutError::ChannelCountUnsupported { .. })
        ));
    }

    /// Interleaved stereo averages to the same bits as separate channels.
    #[test]
    fn to_mono_of_interleaved_stereo_matches_planar() {
        let frames = 1003;
        let planar = Array2::from_shape_fn((2, frames), |(c, n)| {
            ((n as f32 * (0.013 + c as f32 * 0.07)).sin() * 0.7) * (1.0 + c as f32 * 1e-3)
        });
        let mut v = Vec::with_capacity(2 * frames);
        for n in 0..frames {
            v.push(planar[[0, n]]);
            v.push(planar[[1, n]]);
        }
        let interleaved = Array2::from_shape_vec(ndarray::ShapeBuilder::f((2, frames)), v).unwrap();
        assert!(interleaved_stereo(interleaved.view()).is_some());
        let sr = crate::sample_rate!(8000);
        let a = AudioSamples::new_multi_channel(planar, sr)
            .unwrap()
            .to_mono(MonoConversionMethod::Average)
            .unwrap();
        let b = AudioSamples::new_multi_channel(interleaved, sr)
            .unwrap()
            .to_mono(MonoConversionMethod::Average)
            .unwrap();
        assert_eq!(a.as_slice().unwrap(), b.as_slice().unwrap());
    }

    use super::*;
    use crate::sample_rate;
    use ndarray::Array1;

    #[test]
    fn test_duplicate_to_channels_mono_to_stereo() {
        let mono = AudioSamples::new_mono(
            Array1::from(vec![0.1f32, 0.2, 0.3, 0.4]),
            sample_rate!(44100),
        )
        .unwrap();

        let stereo = mono.duplicate_to_channels(2).unwrap();

        assert_eq!(stereo.num_channels().get(), 2);
        assert_eq!(stereo.samples_per_channel(), NonZeroUsize::new(4).unwrap());

        // Both channels should have the same data via interleaved
        let interleaved = stereo.to_interleaved_vec();
        // For stereo interleaved: [L0, R0, L1, R1, L2, R2, L3, R3]
        assert_eq!(interleaved.len().get(), 8);
        // First check that L and R values at each position match
        for i in 0..4 {
            assert_eq!(interleaved[i * 2], interleaved[i * 2 + 1]);
        }
    }

    #[test]
    fn test_duplicate_to_channels_mono_to_surround() {
        let mono =
            AudioSamples::new_mono(Array1::from(vec![1.0f32, 2.0, 3.0]), sample_rate!(48000))
                .unwrap();

        let surround = mono.duplicate_to_channels(6).unwrap(); // 5.1

        assert_eq!(surround.num_channels().get(), 6);
        assert_eq!(
            surround.samples_per_channel(),
            NonZeroUsize::new(3).unwrap()
        );

        // Access via underlying array
        let multi = surround.as_multi_channel().unwrap();
        let expected = [1.0f32, 2.0, 3.0];
        for ch_idx in 0..6 {
            for (s_idx, &exp) in expected.iter().enumerate() {
                assert_eq!(multi[(ch_idx, s_idx)], exp);
            }
        }
    }

    #[test]
    fn test_duplicate_to_channels_single_channel() {
        let mono =
            AudioSamples::new_mono(Array1::from(vec![0.5f32, 0.6]), sample_rate!(44100)).unwrap();

        let result = mono.duplicate_to_channels(1).unwrap();

        assert_eq!(result.num_channels().get(), 1);
        assert!(result.is_mono());
    }

    #[test]
    fn test_duplicate_to_channels_zero_channels_error() {
        let mono =
            AudioSamples::new_mono(Array1::from(vec![0.1f32, 0.2]), sample_rate!(44100)).unwrap();

        let result = mono.duplicate_to_channels(0);
        assert!(result.is_err());
    }

    #[test]
    fn test_swap_channels_dual_variant_equivalence() {
        // Build a stereo signal with distinct channels.
        let mut data = ndarray::Array2::zeros((2, 3));
        data[[0, 0]] = 1.0f32;
        data[[0, 1]] = 2.0;
        data[[0, 2]] = 3.0;
        data[[1, 0]] = 10.0;
        data[[1, 1]] = 20.0;
        data[[1, 2]] = 30.0;
        let original = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();

        // Non-mutating variant returns a swapped copy and leaves `original` intact.
        let borrowed = original.swap_channels(0, 1).unwrap();

        // Non-mutating variant leaves `original` untouched.
        let orig_multi = original.as_multi_channel().unwrap();
        assert_eq!(orig_multi[(0, 0)], 1.0);
        assert_eq!(orig_multi[(1, 0)], 10.0);

        // In-place variant mutates a clone the same way the borrowing variant
        // returned a fresh copy.
        let mut in_place = original.clone();
        in_place.swap_channels_in_place(0, 1).unwrap();

        // Both variants produce identical results.
        let b = borrowed.as_multi_channel().unwrap();
        let p = in_place.as_multi_channel().unwrap();
        assert_eq!(b.shape(), p.shape());
        for ch in 0..b.shape()[0] {
            for s in 0..b.shape()[1] {
                assert_eq!(b[(ch, s)], p[(ch, s)]);
            }
        }
    }

    #[test]
    fn test_swap_channels_actually_swaps() {
        // swap_channels must exchange rows; swap_axes (a transpose) would
        // corrupt the (channels x samples) shape.
        let mut data = ndarray::Array2::zeros((2, 3));
        data[[0, 0]] = 1.0f32;
        data[[0, 1]] = 2.0;
        data[[0, 2]] = 3.0;
        data[[1, 0]] = 10.0;
        data[[1, 1]] = 20.0;
        data[[1, 2]] = 30.0;
        let mut audio = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();
        audio.swap_channels_in_place(0, 1).unwrap();

        let m = audio.as_multi_channel().unwrap();
        // Shape must be preserved (2 channels x 3 samples), NOT transposed.
        assert_eq!(m.shape(), &[2, 3]);
        // Channel 0 now holds the old channel-1 data and vice versa.
        assert_eq!([m[(0, 0)], m[(0, 1)], m[(0, 2)]], [10.0f32, 20.0, 30.0]);
        assert_eq!([m[(1, 0)], m[(1, 1)], m[(1, 2)]], [1.0f32, 2.0, 3.0]);
    }

    #[test]
    fn test_to_mono_dual_variant_equivalence() {
        let mut data = ndarray::Array2::zeros((2, 3));
        data[[0, 0]] = 1.0f32;
        data[[0, 1]] = 3.0;
        data[[0, 2]] = 5.0;
        data[[1, 0]] = 3.0;
        data[[1, 1]] = 5.0;
        data[[1, 2]] = 7.0;
        let original = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();

        // Non-mutating variant returns a mono copy, leaving `original` stereo.
        let borrowed = original.to_mono(MonoConversionMethod::Average).unwrap();
        assert!(borrowed.is_mono());
        assert_eq!(original.num_channels().get(), 2); // original intact

        // In-place variant mutates a clone to mono.
        let mut in_place = original.clone();
        in_place
            .to_mono_in_place(MonoConversionMethod::Average)
            .unwrap();
        assert!(in_place.is_mono());

        // Both variants produce identical samples.
        let b = borrowed.as_slice().unwrap();
        let p = in_place.as_slice().unwrap();
        assert_eq!(b, p);
        // Average of (1,3),(3,5),(5,7) = 2,4,6.
        assert_eq!(b[0], 2.0);
        assert_eq!(b[1], 4.0);
        assert_eq!(b[2], 6.0);
    }

    #[test]
    fn test_duplicate_to_channels_from_multi() {
        // When starting with multi-channel, it should use the first channel
        let mut data = ndarray::Array2::zeros((2, 3));
        data[[0, 0]] = 1.0f32;
        data[[0, 1]] = 2.0;
        data[[0, 2]] = 3.0;
        data[[1, 0]] = 10.0; // Different data in channel 1
        data[[1, 1]] = 20.0;
        data[[1, 2]] = 30.0;

        let stereo = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();
        let quad = stereo.duplicate_to_channels(4).unwrap();

        assert_eq!(quad.num_channels().get(), 4);
        // All channels should have data from channel 0
        let multi = quad.as_multi_channel().unwrap();
        let expected = [1.0f32, 2.0, 3.0];
        for ch_idx in 0..4 {
            for (s_idx, &exp) in expected.iter().enumerate() {
                assert_eq!(multi[(ch_idx, s_idx)], exp);
            }
        }
    }

    /// The stereo average of f64 input is computed in f64: [1.0, 1e-9]
    /// averages to (1 + 1e-9) / 2, not the f32 result 0.5.
    #[test]
    fn test_to_mono_average_f64_full_precision() {
        let data = ndarray::array![[1.0f64, 0.1], [1e-9, 0.2]];
        let audio = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();
        let mono = audio.to_mono(MonoConversionMethod::Average).unwrap();
        assert_eq!(mono[0], (1.0 + 1e-9) * 0.5);
        assert_eq!(mono[1], (0.1 + 0.2) * 0.5);
    }

    #[test]
    fn test_to_mono_average_i32_exact() {
        let data = ndarray::array![[i32::MAX - 1, -7], [i32::MAX - 3, 9]];
        let audio = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();
        let mono = audio.to_mono(MonoConversionMethod::Average).unwrap();
        assert_eq!(mono[0], i32::MAX - 2);
        assert_eq!(mono[1], 1);
    }

    /// The N-channel average of integer samples does not overflow: three
    /// channels of 30000 (i16) average to 30000.
    #[test]
    fn test_to_mono_average_multichannel_integer_no_overflow() {
        let data = ndarray::array![[30000i16], [30000], [30000]];
        let audio = AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap();
        let mono = audio.to_mono(MonoConversionMethod::Average).unwrap();
        assert_eq!(mono[0], 30000);
    }

    /// `Left` and `Right` on mono input give the documented [m, 0] and
    /// [0, m].
    #[test]
    fn test_to_stereo_left_right_on_mono() {
        let audio =
            AudioSamples::new_mono(ndarray::array![0.5f32, -0.25], sample_rate!(44100)).unwrap();
        let left = audio.to_stereo(StereoConversionMethod::Left).unwrap();
        let l = left.as_multi_channel().unwrap();
        assert_eq!(l.row(0).to_vec(), vec![0.5, -0.25]);
        assert_eq!(l.row(1).to_vec(), vec![0.0, 0.0]);
        let right = audio.to_stereo(StereoConversionMethod::Right).unwrap();
        let r = right.as_multi_channel().unwrap();
        assert_eq!(r.row(0).to_vec(), vec![0.0, 0.0]);
        assert_eq!(r.row(1).to_vec(), vec![0.5, -0.25]);
    }

    /// On multi-channel input `Left` / `Right` extract channel 0 / 1 as mono.
    #[test]
    fn test_to_stereo_left_right_on_multichannel_extracts_channel() {
        let stereo = AudioSamples::new_multi_channel(
            ndarray::array![[1.0f32, 2.0], [3.0, 4.0]],
            sample_rate!(44100),
        )
        .unwrap();
        let left = stereo.to_stereo(StereoConversionMethod::Left).unwrap();
        assert!(left.is_mono());
        assert_eq!(left.as_mono().unwrap().to_vec(), vec![1.0, 2.0]);
        let right = stereo.to_stereo(StereoConversionMethod::Right).unwrap();
        assert!(right.is_mono());
        assert_eq!(right.as_mono().unwrap().to_vec(), vec![3.0, 4.0]);
        // Duplicate returns multi-channel input unchanged.
        let same = stereo.to_stereo(StereoConversionMethod::Duplicate).unwrap();
        assert_eq!(same.num_channels().get(), 2);
    }
}
