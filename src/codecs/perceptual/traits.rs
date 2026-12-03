//! [`AudioPerceptualAnalysis`]: psychoacoustic analysis as a method of
//! [`AudioSamples`](crate::AudioSamples).

use spectrograms::WindowType;

use crate::{AudioSampleResult, AudioSamples, StandardSample};

use super::{BandLayout, PerceptualAnalysisResult, PsychoacousticConfig};

/// Psychoacoustic analysis operations on [`AudioSamples`].
///
/// This trait exposes the [`analyse_psychoacoustic`](AudioPerceptualAnalysis::analyse_psychoacoustic)
/// method, which drives the full psychoacoustic model pipeline:
///
/// 1. Compute MDCT coefficients of the signal.
/// 2. Derive per-bin energies from the MDCT power spectrum.
/// 3. Map bins to perceptual bands via [`BandLayout`].
/// 4. Compute masking thresholds and signal-to-mask ratios using the
///    psychoacoustic model in [`PsychoacousticConfig`].
///
/// The result contains the raw MDCT coefficients (useful for downstream
/// quantisation), the per-bin energies, and the per-band [`BandMetrics`] that
/// summarise audibility, masking, and allowed quantisation noise.
///
/// ## Usage
///
/// Bring the trait into scope and call the method on any mono [`AudioSamples`]:
///
/// ```rust
/// # use audio_samples::nzu;
/// # #[cfg(feature = "psychoacoustic")] {
/// use audio_samples::{
///     AudioPerceptualAnalysis, BandLayout, PsychoacousticConfig,
///     sine_wave, sample_rate,
/// };
/// use spectrograms::WindowType;
/// use non_empty_slice::NonEmptySlice;
/// use std::num::NonZeroUsize;
/// use std::time::Duration;
///
/// let signal = sine_wave::<f32>(440.0, Duration::from_millis(100), sample_rate!(44100), 0.5)?;
///
/// let n_bins = nzu!(1024);
/// let layout = BandLayout::bark(nzu!(24), 44100.0, n_bins);
///
/// // Build a minimal config (24 uniform weights, standard masking parameters).
/// let weights: Vec<f32> = vec![1.0; 24];
/// let weights_slice = NonEmptySlice::from_slice(&weights).ok_or("no band weights")?;
/// let config = PsychoacousticConfig::new(
///     -60.0,  // noise_floor dB
///     14.5,   // masking_gain dB (tonal; constant simplification of Johnston's 14.5 + z)
///     5.5,    // noise_masking_gain dB
///     25.0,   // upward_spread dB/Bark
///     6.0,    // downward_spread dB/Bark
///     weights_slice,
///     1e-10,  // epsilon
/// );
///
/// let result = signal.analyse_psychoacoustic(WindowType::Hanning, &layout, &config)?;
/// assert_eq!(result.band_metrics.len().get(), 24);
/// # }
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
///
/// [`BandMetrics`]: super::BandMetrics
pub trait AudioPerceptualAnalysis {
    /// Runs the psychoacoustic analysis pipeline on this signal.
    ///
    /// Requires **mono** input. Multi-channel signals must be mixed down or a
    /// single channel extracted before calling this method.
    ///
    /// The MDCT window size is chosen automatically as the largest **even** value
    /// ≤ `min(2048, signal_length)` (at least 4 samples); it need not be a power of two.
    ///
    /// # Arguments
    /// - `window` - **Ignored**: the MDCT always uses the sine (Princen-Bradley)
    ///   window `sin(π(k + ½)/W)` so that TDAC reconstruction is exact.
    /// - `band_layout` - Frequency-band partitioning to analyse.
    ///   Use [`BandLayout::bark`] or [`BandLayout::mel`] for standard presets.
    /// - `config` - Psychoacoustic model parameters. The number of perceptual
    ///   weights in `config` must equal `band_layout.len()`.
    ///
    /// # Returns
    /// A [`PerceptualAnalysisResult`] containing:
    /// - `coefficients` - flattened MDCT coefficients (shape: `n_coefficients × n_frames`).
    /// - `bin_energies` - average power per MDCT bin across frames.
    /// - `band_metrics` - per-band energy, masking threshold, SMR, importance,
    ///   and allowed noise.
    ///
    /// # Errors
    /// - [`crate::AudioSampleError::Parameter`] if the signal is not mono, is too short
    ///   (< 4 samples), or if `config` is incompatible with `band_layout`.
    fn analyse_psychoacoustic(
        &self,
        window: WindowType,
        band_layout: &BandLayout,
        config: &PsychoacousticConfig,
    ) -> AudioSampleResult<PerceptualAnalysisResult>;
}

impl<T> AudioPerceptualAnalysis for AudioSamples<'_, T>
where
    T: StandardSample,
{
    #[inline]
    fn analyse_psychoacoustic(
        &self,
        window: WindowType,
        band_layout: &BandLayout,
        config: &PsychoacousticConfig,
    ) -> AudioSampleResult<PerceptualAnalysisResult> {
        super::analyse_signal(self, window, band_layout, config)
    }
}
