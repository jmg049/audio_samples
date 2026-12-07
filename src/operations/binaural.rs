//! Binaural spectrograms of stereo audio through the [`spectrograms`] crate: the
//! [`AudioBinaural`] trait. Each method compares the left channel (channel 0)
//! with the right channel (channel 1), bin by bin, over a frequency range:
//!
//! - [`itd_spectrogram`](AudioBinaural::itd_spectrogram): interaural time
//!   difference, in seconds. The main localisation cue below about 1.5 kHz.
//! - [`ipd_spectrogram`](AudioBinaural::ipd_spectrogram): interaural phase
//!   difference, in radians.
//! - [`ild_spectrogram`](AudioBinaural::ild_spectrogram): interaural level
//!   difference, in dB. The main localisation cue above about 1.5 kHz.
//! - [`ilr_spectrogram`](AudioBinaural::ilr_spectrogram): interaural level
//!   ratio, between -1 and 1.
//!
//! [`itd_spectrogram_diff`](AudioBinaural::itd_spectrogram_diff) and
//! [`ilr_spectrogram_diff`](AudioBinaural::ilr_spectrogram_diff) compare the
//! cues of a test signal with those of a reference signal.
//!
//! The maths is in [`spectrograms::binaural`]; this module checks the input and
//! passes it on. Samples are converted to `f64` in units of full scale, as in
//! [`AudioTransforms`](crate::AudioTransforms).
//!
//! ```rust
//! use audio_samples::{AudioBinaural, AudioSamples, nzu, sample_rate};
//! use ndarray::Array2;
//! use spectrograms::{SpectrogramParams, StftParams, WindowType};
//!
//! // A 500 Hz tone that reaches the right ear 4 samples after the left ear.
//! let sr = 16_000.0;
//! let tone = |i: usize| (2.0 * std::f64::consts::PI * 500.0 * i as f64 / sr).sin();
//! let data = Array2::from_shape_fn((2, 8000), |(ch, i)| {
//!     if ch == 0 { tone(i) } else { tone(i.saturating_sub(4)) }
//! });
//! let audio = AudioSamples::new_multi_channel(data, sample_rate!(16000))?;
//!
//! let stft = StftParams::new(nzu!(1024), nzu!(256), WindowType::Hanning, true)?;
//! let params = SpectrogramParams::new(stft, audio.sample_rate_hz())?;
//! let itd = audio.itd_spectrogram(&params, 400.0, 600.0, None)?;
//!
//! // The bin at 500 Hz shows the right channel 4 samples (0.25 ms) behind.
//! let row = itd.frequencies().iter().position(|&f| f == 500.0).ok_or("not found")?;
//! let mid = itd.data.ncols() / 2;
//! assert!((itd.data[[row, mid]] - 4.0 / sr).abs() < 1e-6);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::num::NonZeroUsize;

use non_empty_slice::NonEmptySlice;
use spectrograms::binaural::{
    ILDSpectrogramParams, ILRSpectrogramParams, IPDSpectrogramParams, ITDSpectrogramParams,
    IldSpectrogram, IlrSpectrogram, IpdSpectrogram, ItdSpectrogram, compute_ild_spectrogram,
    compute_ilr_spectrogram, compute_ilr_spectrogram_diff, compute_ipd_spectrogram,
    compute_itd_spectrogram, compute_itd_spectrogram_diff,
};
use spectrograms::{SpectrogramParams, StftPlan};

use ndarray::Array1;

use crate::{
    AudioSampleError, AudioSampleResult, AudioSamples, AudioTypeConversion, ChannelRequirement,
    LayoutError, ParameterError, StandardSample,
};

/// Binaural spectrograms of stereo audio.
///
/// Every method needs exactly two channels: channel 0 is the left ear and
/// channel 1 the right ear. `params` must use the sample rate of the audio.
/// The frequency range runs from `start_hz` to `stop_hz`, rounded to the
/// nearest STFT bins (bin `k` is at `k × sample_rate / n_fft` Hz), and must
/// cover at least one bin.
///
/// Results are the [`spectrograms::binaural`] types. Each has `data` with shape
/// `(bins, frames)` plus `frequencies()` and `times()` axes.
///
/// # Errors
/// Every method returns:
/// - [`LayoutError::ChannelCountUnsupported`] if the audio does not have two
///   channels.
/// - [`ParameterError`] if `params` has a different sample rate from the audio,
///   if the frequency range is not positive, not increasing or above the
///   Nyquist frequency, or if it rounds to no bins.
/// - [`AudioSampleError::Spectrogram`] if the STFT fails, for example when the
///   signal is shorter than one frame without centring.
pub trait AudioBinaural {
    /// Computes the interaural time difference (ITD) in seconds.
    ///
    /// Each value is the phase difference between left and right, wrapped to
    /// (-π, π], divided by 2π times the bin frequency. A positive value means
    /// the right channel lags the left. Bins where both channels are silent are
    /// 0. Above about 1.5 kHz the phase wraps and the ITD is ambiguous.
    ///
    /// # Arguments
    /// - `params` - STFT parameters, at the sample rate of the audio.
    /// - `start_hz`, `stop_hz` - the frequency range. `start_hz` must round to
    ///   bin 1 or above, because bin 0 has no phase.
    /// - `magphase_power` - power the magnitudes are raised to. `None` means 1.
    ///   The ITD itself does not depend on it.
    ///
    /// # Errors
    /// See the [trait documentation](AudioBinaural#errors).
    ///
    /// # Examples
    /// See the [module documentation](crate::operations::binaural).
    fn itd_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
        magphase_power: Option<NonZeroUsize>,
    ) -> AudioSampleResult<ItdSpectrogram<f64>>;

    /// Computes the interaural phase difference (IPD) in radians.
    ///
    /// # Arguments
    /// - `params` - STFT parameters, at the sample rate of the audio.
    /// - `start_hz`, `stop_hz` - the frequency range.
    /// - `wrapped` - `true` wraps the difference to [-π, π]; `false` returns
    ///   the raw difference of the two phase angles.
    ///
    /// # Errors
    /// See the [trait documentation](AudioBinaural#errors).
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioBinaural, AudioSamples, nzu, sample_rate};
    /// use ndarray::Array2;
    /// use spectrograms::{SpectrogramParams, StftParams, WindowType};
    ///
    /// let data = Array2::from_shape_fn((2, 4096), |(ch, i)| ((i + ch) as f64 * 0.2).sin());
    /// let audio = AudioSamples::new_multi_channel(data, sample_rate!(16000))?;
    /// let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true)?;
    /// let params = SpectrogramParams::new(stft, audio.sample_rate_hz())?;
    /// let ipd = audio.ipd_spectrogram(&params, 100.0, 4000.0, true)?;
    /// assert!(ipd.data.iter().all(|v| v.abs() <= std::f64::consts::PI));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn ipd_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
        wrapped: bool,
    ) -> AudioSampleResult<IpdSpectrogram<f64>>;

    /// Computes the interaural level difference (ILD) in dB.
    ///
    /// Each value is `-20 × log10(|right| / |left|)`: positive when the left
    /// channel is louder, negative when the right channel is louder.
    ///
    /// # Arguments
    /// - `params` - STFT parameters, at the sample rate of the audio.
    /// - `start_hz`, `stop_hz` - the frequency range.
    ///
    /// # Errors
    /// See the [trait documentation](AudioBinaural#errors).
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioBinaural, AudioSamples, nzu, sample_rate};
    /// use ndarray::Array2;
    /// use spectrograms::{SpectrogramParams, StftParams, WindowType};
    ///
    /// // The right channel is the left channel at half the amplitude.
    /// let data = Array2::from_shape_fn((2, 4096), |(ch, i)| {
    ///     let x = (i as f64 * 0.7).sin() + (i as f64 * 1.3).sin();
    ///     if ch == 0 { x } else { 0.5 * x }
    /// });
    /// let audio = AudioSamples::new_multi_channel(data, sample_rate!(16000))?;
    /// let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true)?;
    /// let params = SpectrogramParams::new(stft, audio.sample_rate_hz())?;
    /// let ild = audio.ild_spectrogram(&params, 1700.0, 4600.0)?;
    /// // 20 × log10(2) ≈ 6.02 dB wherever there is signal.
    /// assert!(ild.data.iter().any(|v| (v - 6.0206).abs() < 1e-3));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn ild_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
    ) -> AudioSampleResult<IldSpectrogram<f64>>;

    /// Computes the interaural level ratio (ILR), between -1 and 1.
    ///
    /// With `r = |right| / |left|`, each value is `1 - r` when `r < 1` (left
    /// louder) and `-(1 - 1/r)` otherwise (right louder).
    ///
    /// # Arguments
    /// - `params` - STFT parameters, at the sample rate of the audio.
    /// - `start_hz`, `stop_hz` - the frequency range.
    ///
    /// # Errors
    /// See the [trait documentation](AudioBinaural#errors).
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioBinaural, AudioSamples, nzu, sample_rate};
    /// use ndarray::Array2;
    /// use spectrograms::{SpectrogramParams, StftParams, WindowType};
    ///
    /// let data = Array2::from_shape_fn((2, 4096), |(_, i)| (i as f64 * 0.7).sin());
    /// let audio = AudioSamples::new_multi_channel(data, sample_rate!(16000))?;
    /// let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true)?;
    /// let params = SpectrogramParams::new(stft, audio.sample_rate_hz())?;
    /// let ilr = audio.ilr_spectrogram(&params, 100.0, 4000.0)?;
    /// assert!(ilr.data.iter().all(|v| v.is_nan() || (-1.0..=1.0).contains(v)));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn ilr_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
    ) -> AudioSampleResult<IlrSpectrogram<f64>>;

    /// Compares the ITD of `test` with the ITD of `self`, the reference.
    ///
    /// # Arguments
    /// - `test` - stereo audio with the same sample rate and length as `self`.
    /// - `params`, `start_hz`, `stop_hz`, `magphase_power` - as for
    ///   [`itd_spectrogram`](Self::itd_spectrogram).
    ///
    /// # Returns
    /// `(per_frame, mean_degrees, median)`: the mean ITD difference (test minus
    /// reference) over the bins of each frame, in seconds; the mean absolute
    /// per-frame difference as an angle in degrees, taking 0.86 ms as 90°; and
    /// the median per-frame difference, in seconds.
    ///
    /// # Errors
    /// As for [`itd_spectrogram`](Self::itd_spectrogram), and
    /// [`ParameterError`] if `test` has a different sample rate or length.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioBinaural, AudioSamples, nzu, sample_rate};
    /// use ndarray::Array2;
    /// use spectrograms::{SpectrogramParams, StftParams, WindowType};
    ///
    /// let data = Array2::from_shape_fn((2, 4096), |(ch, i)| ((i + ch) as f64 * 0.2).sin());
    /// let audio = AudioSamples::new_multi_channel(data, sample_rate!(16000))?;
    /// let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true)?;
    /// let params = SpectrogramParams::new(stft, audio.sample_rate_hz())?;
    /// let (per_frame, degrees, _) =
    ///     audio.itd_spectrogram_diff(&audio, &params, 100.0, 1500.0, None)?;
    /// assert!(per_frame.iter().all(|&d| d == 0.0));
    /// assert_eq!(degrees, 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn itd_spectrogram_diff(
        &self,
        test: &Self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
        magphase_power: Option<NonZeroUsize>,
    ) -> AudioSampleResult<(Array1<f64>, f64, f64)>;

    /// Compares the ILR of `test` with the ILR of `self`, the reference.
    ///
    /// # Arguments
    /// - `test` - stereo audio with the same sample rate and length as `self`.
    /// - `params`, `start_hz`, `stop_hz` - as for
    ///   [`ilr_spectrogram`](Self::ilr_spectrogram).
    ///
    /// # Returns
    /// `(per_frame, mean)`: the mean ILR difference (test minus reference) over
    /// the bins of each frame, skipping NaN bins, and the mean absolute
    /// per-frame difference. A frame with no valid bins is NaN.
    ///
    /// # Errors
    /// As for [`ilr_spectrogram`](Self::ilr_spectrogram), and
    /// [`ParameterError`] if `test` has a different sample rate or length.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioBinaural, AudioSamples, nzu, sample_rate};
    /// use ndarray::Array2;
    /// use spectrograms::{SpectrogramParams, StftParams, WindowType};
    ///
    /// let data = Array2::from_shape_fn((2, 4096), |(ch, i)| ((i + ch) as f64 * 0.2).sin());
    /// let audio = AudioSamples::new_multi_channel(data, sample_rate!(16000))?;
    /// let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true)?;
    /// let params = SpectrogramParams::new(stft, audio.sample_rate_hz())?;
    /// let (_, mean) = audio.ilr_spectrogram_diff(&audio, &params, 100.0, 4000.0)?;
    /// assert_eq!(mean, 0.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn ilr_spectrogram_diff(
        &self,
        test: &Self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
    ) -> AudioSampleResult<(Array1<f64>, f64)>;
}

/// The left and right channels as `f64`, in one contiguous buffer.
struct StereoF64 {
    data: Vec<f64>,
    len: usize,
}

impl StereoF64 {
    fn channels(&self) -> [&NonEmptySlice<f64>; 2] {
        let (left, right) = self.data.split_at(self.len);
        // safety: audio is never empty, so each channel has at least one sample
        unsafe {
            [
                NonEmptySlice::new_unchecked(left),
                NonEmptySlice::new_unchecked(right),
            ]
        }
    }
}

/// Checks that `audio` is stereo at the sample rate of `params` and returns its
/// channels as `f64`.
fn stereo_f64<T: StandardSample>(
    audio: &AudioSamples<'_, T>,
    params: &SpectrogramParams,
    operation: &str,
) -> AudioSampleResult<StereoF64> {
    let channels = audio.num_channels().get();
    if channels != 2 {
        return Err(AudioSampleError::Layout(
            LayoutError::channel_count_unsupported(operation, ChannelRequirement::Stereo, channels),
        ));
    }
    if params.sample_rate_hz() != audio.sample_rate_hz() {
        return Err(ParameterError::invalid_value(
            "params",
            format!(
                "params use a sample rate of {} Hz but the audio is at {} Hz; build the \
                 SpectrogramParams with audio.sample_rate_hz()",
                params.sample_rate_hz(),
                audio.sample_rate_hz()
            ),
        )
        .into());
    }
    let len = audio.samples_per_channel().get();
    let converted = audio.as_f64();
    let data = match converted.as_slice() {
        Some(slice) => slice.to_vec(),
        // `iter` walks a (channels, samples) view in row order whatever its strides.
        None => converted
            .as_multi_channel()
            .map(|m| m.as_view().iter().copied().collect())
            .unwrap_or_default(),
    };
    Ok(StereoF64 { data, len })
}

/// Checks that `test` can be compared with `reference`.
fn check_same_shape<T: StandardSample>(
    reference: &AudioSamples<'_, T>,
    test: &AudioSamples<'_, T>,
) -> AudioSampleResult<()> {
    if reference.sample_rate() != test.sample_rate() {
        return Err(ParameterError::invalid_value(
            "test",
            format!(
                "test is at {} Hz but the reference is at {} Hz; resample one to match",
                test.sample_rate_hz(),
                reference.sample_rate_hz()
            ),
        )
        .into());
    }
    if reference.samples_per_channel() != test.samples_per_channel() {
        return Err(ParameterError::invalid_value(
            "test",
            format!(
                "test has {} samples per channel but the reference has {}; trim or pad one to match",
                test.samples_per_channel(),
                reference.samples_per_channel()
            ),
        )
        .into());
    }
    Ok(())
}

/// Checks that `start_hz..stop_hz` covers at least one STFT bin, and bin 1 or
/// above when `skip_dc` is set.
///
/// The `spectrograms` crate rounds both ends to the nearest bin and needs a
/// non-empty range; the ITD divides by the bin frequency, so it cannot use bin 0.
fn check_bins(
    params: &SpectrogramParams,
    start_hz: f64,
    stop_hz: f64,
    skip_dc: bool,
) -> AudioSampleResult<()> {
    if !(start_hz.is_finite() && stop_hz.is_finite()) {
        return Err(ParameterError::invalid_value(
            "start_hz, stop_hz",
            format!("the frequency range must be finite, got {start_hz} to {stop_hz} Hz"),
        )
        .into());
    }
    let bin_width = params.sample_rate_hz() / params.stft().n_fft().get() as f64;
    let start_bin = (start_hz / bin_width).round();
    let stop_bin = (stop_hz / bin_width).round();
    if skip_dc && start_bin < 1.0 {
        return Err(ParameterError::out_of_range(
            "start_hz",
            start_hz,
            bin_width / 2.0,
            params.sample_rate_hz() / 2.0,
            format!(
                "start_hz rounds to bin 0 (0 Hz), which has no phase; use at least half the \
                 bin width of {bin_width} Hz"
            ),
        )
        .into());
    }
    if stop_bin <= start_bin {
        return Err(ParameterError::invalid_value(
            "start_hz, stop_hz",
            format!(
                "{start_hz} to {stop_hz} Hz rounds to no STFT bins (bin width {bin_width} Hz); \
                 widen the range or use a larger n_fft"
            ),
        )
        .into());
    }
    Ok(())
}

fn itd_params(
    params: &SpectrogramParams,
    start_hz: f64,
    stop_hz: f64,
    magphase_power: Option<NonZeroUsize>,
) -> AudioSampleResult<ITDSpectrogramParams> {
    let itd = ITDSpectrogramParams::new(params.clone(), start_hz, stop_hz, magphase_power)?;
    check_bins(params, start_hz, stop_hz, true)?;
    Ok(itd)
}

fn ilr_params(
    params: &SpectrogramParams,
    start_hz: f64,
    stop_hz: f64,
) -> AudioSampleResult<ILRSpectrogramParams> {
    let ilr = ILRSpectrogramParams::new(params.clone(), start_hz, stop_hz)?;
    check_bins(params, start_hz, stop_hz, false)?;
    Ok(ilr)
}

impl<T> AudioBinaural for AudioSamples<'_, T>
where
    T: StandardSample,
{
    fn itd_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
        magphase_power: Option<NonZeroUsize>,
    ) -> AudioSampleResult<ItdSpectrogram<f64>> {
        let stereo = stereo_f64(self, params, "itd_spectrogram")?;
        let itd = itd_params(params, start_hz, stop_hz, magphase_power)?;
        let mut plan = StftPlan::new(params)?;
        compute_itd_spectrogram(stereo.channels(), &itd, &mut plan).map_err(Into::into)
    }

    fn ipd_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
        wrapped: bool,
    ) -> AudioSampleResult<IpdSpectrogram<f64>> {
        let stereo = stereo_f64(self, params, "ipd_spectrogram")?;
        let ipd = IPDSpectrogramParams::new(params.clone(), start_hz, stop_hz, wrapped)?;
        check_bins(params, start_hz, stop_hz, false)?;
        let mut plan = StftPlan::new(params)?;
        compute_ipd_spectrogram(stereo.channels(), &ipd, &mut plan).map_err(Into::into)
    }

    fn ild_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
    ) -> AudioSampleResult<IldSpectrogram<f64>> {
        let stereo = stereo_f64(self, params, "ild_spectrogram")?;
        let ild = ILDSpectrogramParams::new(params.clone(), start_hz, stop_hz)?;
        check_bins(params, start_hz, stop_hz, false)?;
        let mut plan = StftPlan::new(params)?;
        compute_ild_spectrogram(stereo.channels(), &ild, &mut plan).map_err(Into::into)
    }

    fn ilr_spectrogram(
        &self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
    ) -> AudioSampleResult<IlrSpectrogram<f64>> {
        let stereo = stereo_f64(self, params, "ilr_spectrogram")?;
        let ilr = ilr_params(params, start_hz, stop_hz)?;
        let mut plan = StftPlan::new(params)?;
        compute_ilr_spectrogram(stereo.channels(), &ilr, &mut plan).map_err(Into::into)
    }

    fn itd_spectrogram_diff(
        &self,
        test: &Self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
        magphase_power: Option<NonZeroUsize>,
    ) -> AudioSampleResult<(Array1<f64>, f64, f64)> {
        let reference = stereo_f64(self, params, "itd_spectrogram_diff")?;
        let tested = stereo_f64(test, params, "itd_spectrogram_diff")?;
        check_same_shape(self, test)?;
        let itd = itd_params(params, start_hz, stop_hz, magphase_power)?;
        let mut plan = StftPlan::new(params)?;
        compute_itd_spectrogram_diff(reference.channels(), tested.channels(), &itd, &mut plan)
            .map_err(Into::into)
    }

    fn ilr_spectrogram_diff(
        &self,
        test: &Self,
        params: &SpectrogramParams,
        start_hz: f64,
        stop_hz: f64,
    ) -> AudioSampleResult<(Array1<f64>, f64)> {
        let reference = stereo_f64(self, params, "ilr_spectrogram_diff")?;
        let tested = stereo_f64(test, params, "ilr_spectrogram_diff")?;
        check_same_shape(self, test)?;
        let ilr = ilr_params(params, start_hz, stop_hz)?;
        let mut plan = StftPlan::new(params)?;
        compute_ilr_spectrogram_diff(reference.channels(), tested.channels(), &ilr, &mut plan)
            .map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sample_rate;
    use ndarray::Array2;
    use spectrograms::{StftParams, WindowType};

    const SR: f64 = 16_000.0;

    fn params(n_fft: usize) -> SpectrogramParams {
        let stft = StftParams::new(
            NonZeroUsize::new(n_fft).unwrap(),
            nzu!(256),
            WindowType::Hanning,
            true,
        )
        .unwrap();
        SpectrogramParams::new(stft, SR).unwrap()
    }

    /// Two decorrelated channels.
    fn stereo() -> AudioSamples<'static, f64> {
        let data = Array2::from_shape_fn((2, 4096), |(ch, i)| {
            (i as f64 * 0.05 + ch as f64 * 0.3).sin()
        });
        AudioSamples::new_multi_channel(data, sample_rate!(16000)).unwrap()
    }

    fn reference_channels(audio: &AudioSamples<'_, f64>) -> (Vec<f64>, Vec<f64>) {
        let view = audio.as_multi_channel().unwrap().as_view();
        (view.row(0).to_vec(), view.row(1).to_vec())
    }

    #[test]
    fn itd_matches_spectrograms() {
        let audio = stereo();
        let p = params(512);
        let ours = audio.itd_spectrogram(&p, 100.0, 4000.0, None).unwrap();

        let (l, r) = reference_channels(&audio);
        let itd = ITDSpectrogramParams::new(p.clone(), 100.0, 4000.0, None).unwrap();
        let mut plan = StftPlan::new(&p).unwrap();
        let expected = compute_itd_spectrogram(
            [
                NonEmptySlice::new(&l).unwrap(),
                NonEmptySlice::new(&r).unwrap(),
            ],
            &itd,
            &mut plan,
        )
        .unwrap();
        assert_eq!(ours.data, expected.data);
        assert_eq!(ours.frequencies(), expected.frequencies());
    }

    #[test]
    fn ipd_ild_ilr_match_spectrograms() {
        let audio = stereo();
        let p = params(512);
        let (l, r) = reference_channels(&audio);
        let ch = [
            NonEmptySlice::new(&l).unwrap(),
            NonEmptySlice::new(&r).unwrap(),
        ];
        let mut plan = StftPlan::new(&p).unwrap();

        let ipd = audio.ipd_spectrogram(&p, 100.0, 4000.0, true).unwrap();
        let ipd_ref = IPDSpectrogramParams::new(p.clone(), 100.0, 4000.0, true).unwrap();
        assert_eq!(
            ipd.data,
            compute_ipd_spectrogram(ch, &ipd_ref, &mut plan)
                .unwrap()
                .data
        );

        let ild = audio.ild_spectrogram(&p, 1700.0, 4600.0).unwrap();
        let ild_ref = ILDSpectrogramParams::new(p.clone(), 1700.0, 4600.0).unwrap();
        let ild_expected = compute_ild_spectrogram(ch, &ild_ref, &mut plan).unwrap();
        assert!(
            ild.data
                .iter()
                .zip(ild_expected.data.iter())
                .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        );

        let ilr = audio.ilr_spectrogram(&p, 100.0, 4000.0).unwrap();
        let ilr_ref = ILRSpectrogramParams::new(p, 100.0, 4000.0).unwrap();
        let ilr_expected = compute_ilr_spectrogram(ch, &ilr_ref, &mut plan).unwrap();
        assert!(
            ilr.data
                .iter()
                .zip(ilr_expected.data.iter())
                .all(|(a, b)| a == b || (a.is_nan() && b.is_nan()))
        );
    }

    #[test]
    fn integer_audio_is_scaled_to_full_scale() {
        let ints = stereo().to_format::<i16>();
        let float = ints.to_format::<f64>();
        let p = params(512);
        let a = float.ilr_spectrogram(&p, 100.0, 4000.0).unwrap();
        let b = ints.ilr_spectrogram(&p, 100.0, 4000.0).unwrap();
        assert_eq!(a.data.dim(), b.data.dim());
        assert!(
            a.data
                .iter()
                .zip(b.data.iter())
                .all(|(x, y)| x == y || (x.is_nan() && y.is_nan()))
        );
    }

    #[test]
    fn diff_against_itself_is_zero() {
        let audio = stereo();
        let p = params(512);
        let (frames, degrees, median) = audio
            .itd_spectrogram_diff(&audio, &p, 100.0, 1500.0, None)
            .unwrap();
        assert!(frames.iter().all(|&d| d == 0.0));
        assert_eq!(degrees, 0.0);
        assert_eq!(median, 0.0);
        let (frames, mean) = audio
            .ilr_spectrogram_diff(&audio, &p, 100.0, 4000.0)
            .unwrap();
        assert!(frames.iter().all(|&d| d == 0.0 || d.is_nan()));
        assert_eq!(mean, 0.0);
    }

    #[test]
    fn rejects_mono_and_three_channels() {
        let p = params(512);
        let mono = AudioSamples::new_mono(ndarray::Array1::<f64>::zeros(4096), sample_rate!(16000))
            .unwrap();
        let three =
            AudioSamples::new_multi_channel(Array2::<f64>::zeros((3, 4096)), sample_rate!(16000))
                .unwrap();
        for audio in [mono, three] {
            let err = audio.ild_spectrogram(&p, 1700.0, 4600.0).unwrap_err();
            assert!(matches!(
                err,
                AudioSampleError::Layout(LayoutError::ChannelCountUnsupported { .. })
            ));
        }
    }

    #[test]
    fn rejects_sample_rate_mismatch() {
        let audio = stereo();
        let stft = StftParams::new(nzu!(512), nzu!(256), WindowType::Hanning, true).unwrap();
        let p = SpectrogramParams::new(stft, 44_100.0).unwrap();
        let err = audio.ilr_spectrogram(&p, 100.0, 4000.0).unwrap_err();
        assert!(matches!(err, AudioSampleError::Parameter(_)));
    }

    #[test]
    fn rejects_range_that_rounds_to_no_bins() {
        // Bin width is 31.25 Hz; 100 and 101 Hz both round to bin 3.
        let audio = stereo();
        let p = params(512);
        assert!(matches!(
            audio.ild_spectrogram(&p, 100.0, 101.0).unwrap_err(),
            AudioSampleError::Parameter(_) | AudioSampleError::Spectrogram(_)
        ));
        assert!(matches!(
            audio.ipd_spectrogram(&p, 100.0, 101.0, true).unwrap_err(),
            AudioSampleError::Parameter(_) | AudioSampleError::Spectrogram(_)
        ));
        assert!(matches!(
            audio
                .ilr_spectrogram_diff(&audio, &p, 100.0, 101.0)
                .unwrap_err(),
            AudioSampleError::Parameter(_) | AudioSampleError::Spectrogram(_)
        ));
    }

    #[test]
    fn itd_rejects_bin_zero() {
        // 10 Hz rounds to bin 0 with a 31.25 Hz bin width.
        let audio = stereo();
        let p = params(512);
        let err = audio.itd_spectrogram(&p, 10.0, 1000.0, None).unwrap_err();
        assert!(matches!(
            err,
            AudioSampleError::Parameter(_) | AudioSampleError::Spectrogram(_)
        ));
    }

    #[test]
    fn rejects_invalid_range_from_spectrograms() {
        let audio = stereo();
        let p = params(512);
        for (start, stop) in [(-1.0, 100.0), (500.0, 100.0), (100.0, 9000.0)] {
            assert!(audio.ild_spectrogram(&p, start, stop).is_err());
        }
    }

    #[test]
    fn diff_rejects_mismatched_test_signal() {
        let audio = stereo();
        let p = params(512);
        let shorter =
            AudioSamples::new_multi_channel(Array2::<f64>::zeros((2, 2048)), sample_rate!(16000))
                .unwrap();
        assert!(matches!(
            audio
                .ilr_spectrogram_diff(&shorter, &p, 100.0, 4000.0)
                .unwrap_err(),
            AudioSampleError::Parameter(_)
        ));
        let other_rate =
            AudioSamples::new_multi_channel(Array2::<f64>::zeros((2, 4096)), sample_rate!(8000))
                .unwrap();
        assert!(
            audio
                .itd_spectrogram_diff(&other_rate, &p, 100.0, 1500.0, None)
                .is_err()
        );
    }
}
