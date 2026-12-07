//! Onset detection with constant-Q detection functions: [`AudioOnsetDetection`]
//! and its configurations.
//!
//! An onset is the start of a note, a percussive hit or another transient. Each
//! detector computes an onset detection function (ODF), one value per analysis
//! frame that rises sharply at an onset, then picks its peaks ([`pick_peaks`]) and
//! returns onset times in seconds. For most uses,
#![cfg_attr(
    feature = "beat-tracking",
    doc = r#" [`AudioRhythm::onset_detect`](crate::AudioRhythm::onset_detect) is the recommended"#
)]
#![cfg_attr(
    not(feature = "beat-tracking"),
    doc = r#" `AudioRhythm::onset_detect` (feature `beat-tracking`) is the recommended"#
)]
//! detector (see [Choosing between overlapping APIs](crate::operations#choosing-between-overlapping-apis)).
//!
//! Three configurations select the detection function: [`OnsetDetectionConfig`]
//! (the energy ODF of the CQT magnitude), [`SpectralFluxConfig`] (the
//! [`SpectralFluxMethod`] variants) and [`ComplexOnsetConfig`] (magnitude and
//! phase). `OnsetDetectionConfig` and `ComplexOnsetConfig` have `percussive`,
//! `musical` and `speech` presets; `SpectralFluxConfig` has `percussive` and
//! `musical`. Each preset takes the sample rate, because its peak-picking windows
//! are set in seconds and converted to frames at the preset's hop size.
//!
//! ```
//! use audio_samples::{AudioSamples, sample_rate};
//! use audio_samples::operations::traits::AudioOnsetDetection;
//! use audio_samples::operations::onset::OnsetDetectionConfig;
//! use ndarray::Array1;
//! use std::num::NonZeroUsize;
//! use audio_samples::nzu;
//!
//! // Four short noise bursts ("clicks") at 0.25, 0.75, 1.25 and 1.75 s.
//! let sr = 44_100usize;
//! let mut x = vec![0.0f64; 2 * sr];
//! let mut seed = 0x2545_F491_4F6C_DD1Du64;
//! for k in 0..4 {
//!     let start = (0.25 + 0.5 * k as f64) * sr as f64;
//!     for i in 0..256 {
//!         seed ^= seed << 13;
//!         seed ^= seed >> 7;
//!         seed ^= seed << 17;
//!         let r = (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
//!         x[start as usize + i] = 0.9 * (-(i as f64) / 24.0).exp() * r;
//!     }
//! }
//! let audio = AudioSamples::new_mono(Array1::from_vec(x), sample_rate!(44100))?;
//!
//! // Peak-picking lengths are in frames (hop 512 → 11.6 ms per frame).
//! let mut config = OnsetDetectionConfig::default();
//! config.peak_picking.median_filter = false; // keep one-frame peaks
//! config.peak_picking.adaptive_threshold.window_size = 11; // ≈ 0.13 s
//! config.peak_picking.min_peak_separation = nzu!(5); // ≈ 58 ms
//!
//! let onsets = audio.detect_onsets(&config)?;
//! assert_eq!(onsets.len(), 4);
//! for (k, t) in onsets.iter().enumerate() {
//!     let truth = 0.25 + 0.5 * k as f64;
//!     assert!((t - truth).abs() < 0.009, "onset {t:.3} s vs {truth} s");
//! }
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Definitions
//!
//! All detectors use a constant-Q transform (CQT) of frames of `window_size`
//! samples (by default four periods of the lowest CQT frequency) with hop H
//! samples, zero-padded at both ends so that frame t is centred at `t·H/f_s`
//! seconds. Write X\[b,t\] for the CQT value of bin b in frame t and φ\[b,t\] for
//! its phase. The ODFs below are computed exactly as written (all sums over
//! bins b, `ODF[0] = 0`):
//!
//! - [`AudioOnsetDetection::onset_detection_function`] ("energy" ODF) and
//!   [`SpectralFluxMethod::Energy`]: `Σ max(0, |X[b,t]| − |X[b,t−1]|)`
//!   (no squaring);
//! - [`SpectralFluxMethod::Magnitude`]: `Σ abs(|X[b,t]| − |X[b,t−1]|)`
//!   (not rectified: decreases count too);
//! - [`SpectralFluxMethod::Complex`]: `Σ |X[b,t] − X̂[b,t]|` with the
//!   prediction `X̂[b,t] = |X[b,t−1]|·e^{i(2φ[b,t−1] − φ[b,t−2])}` (the
//!   complex-domain ODF of Duxbury et al., 2003 and Bello et al., 2004);
//! - [`SpectralFluxMethod::RectifiedComplex`]: the same sum over the bins with
//!   `|X[b,t]| ≥ |X[b,t−1]|` (Dixon, 2006);
//! - [`AudioOnsetDetection::onset_detection_function_complex`]:
//!   `w_m·Σ R(|X[b,t]| − |X[b,t−1]|) + w_p·Σ |X[b,t]|·|princarg(φ[b,t] − 2φ[b,t−1] + φ[b,t−2])|`,
//!   optionally log-compressed.
//!
//! The half-wave-rectified magnitude difference is the standard *spectral flux*:
//! only increases in level count, so note offsets do not create onsets. The
//! "Energy" variants do **not** square the magnitudes; pass a power
//! spectrogram to [`flux::energy_flux`] if a true energy flux is wanted. In the
//! complex method, R is rectification or absolute value and the phase term is
//! the magnitude-weighted phase deviation of Dixon (2006)
//! ([`complex::weighted_phase_deviation`]): the second difference of the phase
//! is zero for any steady tone, and the weighting stops bins without signal,
//! whose phase is noise, from contributing. A prediction from two frames back
//! means the complex-domain functions are zero for the first two frames.
//!
//! Post-processing: the energy ODF optionally zeroes values below
//! `adaptive_threshold_multiplier × running median` (length
//! `median_filter_length` frames); the spectral-flux ODF is optionally
//! rectified and log-compressed (`ln(1 + C·x)`; the presets do not compress).
//! Peak picking then applies [`PeakPickingConfig`]: optional pre-emphasis (off
//! in the default and the presets), an optional running median,
//! normalisation, an adaptive threshold, local-maximum detection and a
//! minimum separation, **all measured in frames**. Onset frame indices are
//! converted to seconds as `t·H/f_s`.
//!
//! ## Limitations
//!
//! - The default [`PeakPickingConfig`] is sized in frames (9-frame threshold
//!   window, 3-frame separation, no median filter) and finds the onsets of a
//!   clean click track, but its threshold never drops below 0.1 of the
//!   strongest (normalised) ODF peak, so much weaker onsets in the same clip
//!   are missed; lower `adaptive_threshold.min_threshold` for material with a
//!   wide dynamic range.
//! - A bin whose kernel (`Q·f_s/f_b` samples, see [`onset_cqt_params`]) is
//!   shorter than the hop sees only part of each hop, so the response to a
//!   short click depends on where it falls relative to the frame grid. With
//!   the defaults at 44.1 kHz (bins above about 2.9 kHz) the ODF peaks of eight
//!   similar noise bursts differ by a factor of about 3.
//! - Reported times are frame centres. The longest kernels span the analysis
//!   window (four periods of `f_min`) and start to respond before an onset, so
//!   the largest increase usually falls in the last frame before it. On the
//!   click track above every reported time is within 9 ms of its burst, less
//!   than one hop.
//! - Log compression (`log_compression`) acts on the detection function in the
//!   units of the spectrogram, so its effect depends on the signal level. It
//!   lifts the ripple between onsets towards the strongest peak, past the peak
//!   picker's floor, and adds spurious onsets; the presets leave it off.
//!

pub mod complex;
pub mod filters;
pub mod flux;
pub mod kernels;

use std::{num::NonZeroUsize, str::FromStr};

use crate::repr::SampleRate;

use ndarray::Array2;
use non_empty_slice::{NonEmptySlice, NonEmptyVec, non_empty_vec};
use num_complex::Complex;
use spectrograms::{CqtParams, SpectrogramParams, StftParams};

use crate::{
    AudioSampleError, AudioSampleResult, AudioSamples, AudioTransforms, AudioTypeConversion,
    ChannelRequirement, EnumParseError, LayoutError, ParameterError, StandardSample,
    operations::{
        onset::{
            complex::{
                combine_complex_odf, cqt_frames, magnitude_difference, weighted_phase_deviation,
            },
            filters::{log_compress_inplace, median_filter, rectify_inplace},
            flux::{complex_flux, energy_flux, magnitude_flux, rectified_complex_flux},
            kernels::{apply_adaptive_threshold, energy_odf},
        },
        peak_picking::pick_peaks,
        traits::AudioOnsetDetection,
        types::{FrameRate, PeakPickingConfig},
    },
};

/// Returns the CQT parameters of the default onset configurations.
///
/// 144 bins, 24 per octave over six octaves from 55 Hz (A1), with Hann kernels
/// normalised to unit energy and coefficients below 2% of a kernel's peak dropped.
/// The quality factor is the constant Q of the bin spacing, `1/(2^(1/24) − 1) ≈ 34.1`,
/// at which adjacent bins' bandwidths meet; a bin's kernel spans Q periods of its
/// centre frequency, shortened to the analysis window (by default four periods of
/// 55 Hz). [`OnsetDetectionConfig::default`], [`OnsetDetectionConfig::speech`], the
/// [`SpectralFluxConfig`] presets other than `percussive` and every
/// [`ComplexOnsetConfig`] preset use these parameters.
///
/// A kernel shorter than a few periods of its centre frequency has almost no
/// frequency selectivity and gives magnitudes that depend on the phase of the
/// signal, so a steady tone produces a fluctuating ODF; a much lower `q_factor`
/// than this one is not suitable for onset detection.
///
/// # Example
///
/// ```
/// use audio_samples::operations::onset::{OnsetDetectionConfig, onset_cqt_params};
///
/// let params = onset_cqt_params();
/// assert_eq!(params.num_bins().get(), 144);
/// assert!((params.q_factor - 34.127).abs() < 1e-3);
/// assert_eq!(OnsetDetectionConfig::default().cqt_params, params);
/// ```
#[inline]
#[must_use]
pub fn onset_cqt_params() -> CqtParams {
    with_constant_q(CqtParams::onset_detection())
}

/// The analysis window used when a configuration leaves `window_size` unset: four periods
/// of the lowest CQT frequency.
fn default_window_size(params: &CqtParams, sample_rate: f64) -> NonZeroUsize {
    // `as usize` saturates; the minimum keeps the window non-empty.
    NonZeroUsize::new((4.0 * sample_rate / params.f_min) as usize).unwrap_or(NonZeroUsize::MIN)
}

/// The complex CQT of mono `audio` on centred frames ([`cqt_frames`]), with the time of
/// each frame.
fn complex_cqt<T: StandardSample>(
    audio: &AudioSamples<'_, T>,
    params: &CqtParams,
    window_size: Option<NonZeroUsize>,
    hop_size: NonZeroUsize,
) -> AudioSampleResult<(Array2<Complex<f64>>, NonEmptyVec<f64>)> {
    if audio.is_multi_channel() {
        return Err(AudioSampleError::Layout(
            LayoutError::channel_count_unsupported(
                "complex onset detection",
                ChannelRequirement::Mono,
                audio.num_channels().get(),
            ),
        ));
    }
    let sample_rate = audio.sample_rate_hz();
    let window_size = window_size.unwrap_or_else(|| default_window_size(params, sample_rate));
    let samples = audio.as_f64();
    let slice = samples.as_slice().ok_or_else(|| {
        AudioSampleError::Layout(LayoutError::NonContiguous {
            operation: "complex onset detection".to_string(),
            layout_type: "mono samples".to_string(),
        })
    })?;
    // safety: audio samples are never empty
    let slice = unsafe { NonEmptySlice::new_unchecked(slice) };
    let spec = cqt_frames(slice, sample_rate, params, window_size, hop_size)?;
    let hop = hop_size.get() as f64;
    let times: Vec<f64> = (0..spec.ncols())
        .map(|t| t as f64 * hop / sample_rate)
        .collect();
    // safety: `cqt_frames` returns at least one frame
    let times = unsafe { NonEmptyVec::new_unchecked(times) };
    Ok((spec, times))
}

/// Sets `q_factor` to the constant Q of the bin spacing, `1/(2^(1/b) − 1)` for `b`
/// bins per octave.
fn with_constant_q(mut params: CqtParams) -> CqtParams {
    let b = params.bins_per_octave.get() as f64;
    params.q_factor = 1.0 / ((1.0 / b).exp2() - 1.0);
    params
}

/// Configuration parameters for energy-based onset detection using CQT magnitude spectrograms.
///
/// # Purpose
///
/// Encapsulates all settings required for energy-based onset detection, including CQT parameters,
/// hop size, thresholding strategy, and peak picking configuration. This method detects onsets by
/// analysing sudden increases in spectral energy across frequency bands.
///
/// # Intended Usage
///
/// Construct via preset methods ([`percussive()`](Self::percussive), [`musical()`](Self::musical),
/// [`speech()`](Self::speech)) for common use
/// cases, or use [`new()`](Self::new) for custom configurations. Pass to [`AudioOnsetDetection::detect_onsets`]
/// to detect onset times.
///
/// # Invariants
///
/// - `hop_size` must be positive (enforced by NonZeroUsize)
/// - `median_filter_length` must be odd when `adaptive_threshold` is set
///
/// The global threshold, the minimum spacing between onsets and the pre-emphasis of the
/// detection function are set in [`peak_picking`](Self::peak_picking)
/// ([`PeakPickingConfig::adaptive_threshold`], [`PeakPickingConfig::min_peak_separation`],
/// [`PeakPickingConfig::pre_emphasis`]).
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct OnsetDetectionConfig {
    /// CQT (Constant-Q Transform) parameters controlling frequency resolution and range.
    pub cqt_params: CqtParams,
    /// Hop size in samples between successive analysis frames. Smaller values provide finer
    /// temporal resolution at the cost of more computation.
    pub hop_size: NonZeroUsize,
    /// Window size in samples for CQT analysis. If `None`, auto-calculated based on the lowest
    /// frequency (4 periods for good resolution).
    pub window_size: Option<NonZeroUsize>,
    /// If `true`, ODF values below `adaptive_threshold_multiplier × running median` are set to
    /// zero before peak picking (values above it are left unchanged).
    pub adaptive_threshold: bool,
    /// Length, in frames, of the running median used by `adaptive_threshold`; must be odd
    /// (an even length makes [`AudioOnsetDetection::onset_detection_function`] return an
    /// error). Typical values: 3-11.
    pub median_filter_length: NonZeroUsize,
    /// Multiplier m for the adaptive threshold `m × median[t]`. Typical range: 1.0-2.0.
    pub adaptive_threshold_multiplier: f64,
    /// Peak picking configuration for identifying onset peaks in the detection function.
    /// Its lengths are in frames (see [`PeakPickingConfig`]).
    pub peak_picking: PeakPickingConfig,
}

impl OnsetDetectionConfig {
    /// Creates a new onset detection configuration with explicit parameters.
    ///
    /// For common use cases, prefer the preset methods ([`percussive()`](Self::percussive),
    /// [`musical()`](Self::musical),
    /// [`speech()`](Self::speech)) which provide sensible defaults. Use this constructor for fine-grained
    /// control over all parameters.
    ///
    /// # Arguments
    ///
    /// * `cqt_params` - CQT configuration (frequency range, bins, window type)
    /// * `hop_size` - Hop size in samples between analysis frames
    /// * `window_size` - Optional window size (None = auto-calculate from lowest frequency)
    /// * `adaptive_threshold` - Enable adaptive thresholding via median filtering
    /// * `median_filter_length` - Median filter kernel length (odd values recommended)
    /// * `adaptive_threshold_multiplier` - Multiplier for adaptive threshold (1.0-2.0)
    /// * `peak_picking` - Peak picking configuration
    ///
    /// # Returns
    ///
    /// A new [`OnsetDetectionConfig`] instance.
    #[inline]
    #[must_use]
    pub const fn new(
        cqt_params: CqtParams,
        hop_size: NonZeroUsize,
        window_size: Option<NonZeroUsize>,
        adaptive_threshold: bool,
        median_filter_length: NonZeroUsize,
        adaptive_threshold_multiplier: f64,
        peak_picking: PeakPickingConfig,
    ) -> Self {
        Self {
            cqt_params,
            hop_size,
            window_size,
            adaptive_threshold,
            median_filter_length,
            adaptive_threshold_multiplier,
            peak_picking,
        }
    }

    /// Returns the effective window size for CQT analysis.
    ///
    /// If `window_size` is explicitly set, returns that value. Otherwise, auto-calculates based
    /// on the lowest frequency in the CQT configuration (4 periods for good resolution).
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Audio sample rate in Hz
    ///
    /// # Returns
    ///
    /// Window size in samples.
    #[inline]
    #[must_use]
    pub fn effective_window_size(&self, sample_rate: f64) -> NonZeroUsize {
        self.window_size.unwrap_or_else(|| {
            // Auto-calculate based on lowest frequency (4 periods for good resolution)
            let min_period = sample_rate / self.cqt_params.f_min;
            // safety: sample_rate is positive and f_min is positive, so min_period is positive
            unsafe { NonZeroUsize::new_unchecked((min_period * 4.0) as usize) }
        })
    }

    /// Converts onset frame index to time in seconds.
    ///
    /// # Arguments
    ///
    /// * `frame_index` - Frame index from onset detection (0-based)
    /// * `sample_rate` - Audio sample rate in Hz
    ///
    /// # Returns
    ///
    /// Time in seconds corresponding to the frame index.
    #[inline]
    #[must_use]
    pub fn frame_to_seconds(&self, frame_index: usize, sample_rate: f64) -> f64 {
        (frame_index as f64 * self.hop_size.get() as f64) / sample_rate
    }

    /// Creates a configuration optimised for percussive onset detection.
    ///
    /// Optimised for detecting drum hits, percussion, and other sharp transient events.
    ///
    /// # Configuration Details
    ///
    /// - CQT: Percussive preset (higher frequency resolution)
    /// - Hop size: 256 samples
    /// - Adaptive threshold: Enabled (running median over 0.1 s, 17 frames at 44.1 kHz,
    ///   multiplier 2.0). A peak survives if it is at least twice the running median, which
    ///   needs a median longer than the peak: the 122 ms analysis window (four periods of
    ///   32.7 Hz) spreads each onset over several frames.
    /// - Peak picking: [`PeakPickingConfig::drums`] (minimum spacing 30 ms)
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   median length and the peak picker's durations are converted to frames at
    ///   `sample_rate / hop_size` (see [`PeakPickingConfig::drums`]).
    ///
    /// # Returns
    ///
    /// A [`OnsetDetectionConfig`] instance optimised for percussive content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::sample_rate;
    /// use audio_samples::operations::onset::OnsetDetectionConfig;
    ///
    /// let config = OnsetDetectionConfig::percussive(sample_rate!(44100));
    /// ```
    #[inline]
    #[must_use]
    pub fn percussive(sample_rate: SampleRate) -> Self {
        let cqt_config = CqtParams::percussive();
        let hop_size = crate::nzu!(256);
        let window = None;
        let adaptive_threshold = true;
        let median_filter_length = FrameRate::new(sample_rate, hop_size).odd(0.1);
        let adaptive_threshold_multiplier = 2.0;
        let peak_picking = PeakPickingConfig::drums(sample_rate, hop_size);
        Self::new(
            cqt_config,
            hop_size,
            window,
            adaptive_threshold,
            median_filter_length,
            adaptive_threshold_multiplier,
            peak_picking,
        )
    }

    /// Creates a configuration optimised for musical onset detection.
    ///
    /// Optimised for detecting note onsets in tonal musical instruments (piano, guitar, strings).
    ///
    /// # Configuration Details
    ///
    /// - CQT: Musical preset (balanced frequency coverage)
    /// - Hop size: 512 samples
    /// - Adaptive threshold: Enabled (running median over 80 ms, 7 frames at 44.1 kHz,
    ///   multiplier 1.2)
    /// - Peak picking: [`PeakPickingConfig::music`] (minimum spacing 100 ms)
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   median length and the peak picker's durations are converted to frames at
    ///   `sample_rate / hop_size` (see [`PeakPickingConfig::music`]).
    ///
    /// # Returns
    ///
    /// A [`OnsetDetectionConfig`] instance optimised for musical content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::sample_rate;
    /// use audio_samples::operations::onset::OnsetDetectionConfig;
    ///
    /// let config = OnsetDetectionConfig::musical(sample_rate!(44100));
    /// ```
    #[inline]
    #[must_use]
    pub fn musical(sample_rate: SampleRate) -> Self {
        let cqt_config = with_constant_q(CqtParams::musical());
        let hop_size = crate::nzu!(512);
        let window = None;
        let adaptive_threshold = true;
        let median_filter_length = FrameRate::new(sample_rate, hop_size).odd(0.08);
        let adaptive_threshold_multiplier = 1.2;
        let peak_picking = PeakPickingConfig::music(sample_rate, hop_size);
        Self::new(
            cqt_config,
            hop_size,
            window,
            adaptive_threshold,
            median_filter_length,
            adaptive_threshold_multiplier,
            peak_picking,
        )
    }

    /// Creates a configuration optimised for speech onset detection.
    ///
    /// Optimised for detecting word and syllable onsets in speech.
    ///
    /// # Configuration Details
    ///
    /// - CQT: Onset detection preset (balanced frequency coverage)
    /// - Hop size: 256 samples
    /// - Adaptive threshold: Enabled (running median over 50 ms, 9 frames at 44.1 kHz,
    ///   multiplier 1.1)
    /// - Peak picking: [`PeakPickingConfig::speech`] (minimum spacing 80 ms)
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   median length and the peak picker's durations are converted to frames at
    ///   `sample_rate / hop_size` (see [`PeakPickingConfig::speech`]).
    ///
    /// # Returns
    ///
    /// A [`OnsetDetectionConfig`] instance optimised for speech content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::sample_rate;
    /// use audio_samples::operations::onset::OnsetDetectionConfig;
    ///
    /// let config = OnsetDetectionConfig::speech(sample_rate!(44100));
    /// ```
    #[inline]
    #[must_use]
    pub fn speech(sample_rate: SampleRate) -> Self {
        let cqt_config = onset_cqt_params();
        let hop_size = crate::nzu!(256);
        let window = None;
        let adaptive_threshold = true;
        let median_filter_length = FrameRate::new(sample_rate, hop_size).odd(0.05);
        let adaptive_threshold_multiplier = 1.1;
        let peak_picking = PeakPickingConfig::speech(sample_rate, hop_size);
        Self::new(
            cqt_config,
            hop_size,
            window,
            adaptive_threshold,
            median_filter_length,
            adaptive_threshold_multiplier,
            peak_picking,
        )
    }
}

impl Default for OnsetDetectionConfig {
    #[inline]
    fn default() -> Self {
        Self::new(
            onset_cqt_params(),
            crate::nzu!(512),
            None,
            true,
            crate::nzu!(5),
            1.5,
            PeakPickingConfig::default(),
        )
    }
}

/// Spectral flux method variants for onset detection.
///
/// # Purpose
///
/// Defines different approaches for computing spectral flux-the rate of change in a signal's
/// frequency spectrum over time. Each method offers different trade-offs between computational
/// cost, sensitivity, and robustness to noise.
///
/// # Intended Usage
///
/// Select a method based on the audio content type and detection requirements:
/// - [`Energy`](Self::Energy), the standard rectified spectral flux, for most material
/// - [`Magnitude`](Self::Magnitude) when decreases of level matter as well as increases
/// - [`RectifiedComplex`](Self::RectifiedComplex) for soft onsets that change the phase
///   more than the level (a change of pitch at a constant level)
/// - [`Complex`](Self::Complex) for the same with decays counted as well
///
/// # Invariants
///
/// - All methods produce non-negative flux values
/// - The first frame always has zero flux (no previous frame to compare), and the
///   complex-domain methods' first two
/// - None of the variants squares the magnitudes
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum SpectralFluxMethod {
    /// Half-wave-rectified magnitude flux (named "energy", but not squared).
    ///
    /// Computes `Σ_k max(0, |X[k,n]| − |X[k,n−1]|)` on the CQT magnitude across all
    /// frequency bins: only level increases count. This is the standard spectral flux.
    Energy,
    /// Unrectified absolute magnitude difference.
    ///
    /// Computes `Σ_k abs(|X[k,n]| − |X[k,n−1]|)` across all frequency bins. Level
    /// decreases (note offsets) count as much as increases, and the `rectify` option has
    /// no effect because the values are already non-negative.
    Magnitude,
    /// Complex-domain flux (Duxbury et al., 2003; Bello et al., 2004).
    ///
    /// Computes `Σ_k |X[k,n] − X̂[k,n]|` on the complex CQT, where `X̂` predicts each bin as
    /// a stationary sinusoid from the two previous frames: the previous magnitude with the
    /// previous phase advance (see [`flux::complex_flux`]). Steady tones give nothing; changes
    /// of level, including decays, and of phase advance count.
    Complex,
    /// Rectified complex-domain flux (Dixon, 2006).
    ///
    /// The [`Complex`](Self::Complex) sum over the bins whose magnitude has not fallen, so
    /// decays do not count (see [`flux::rectified_complex_flux`]).
    RectifiedComplex,
}

impl FromStr for SpectralFluxMethod {
    type Err = AudioSampleError;

    #[inline]
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "energy" => Ok(Self::Energy),
            "magnitude" => Ok(Self::Magnitude),
            "complex" => Ok(Self::Complex),
            "rectified_complex" => Ok(Self::RectifiedComplex),
            _ => Err(EnumParseError::new(
                "SpectralFluxMethod",
                s,
                &["energy", "magnitude", "complex", "rectified_complex"],
            )
            .into()),
        }
    }
}

/// Configuration for spectral flux-based onset detection.
///
/// # Purpose
///
/// Encapsulates settings for onset detection using spectral flux-the rate of spectral change
/// between consecutive frames. This approach is effective for detecting both percussive attacks
/// and tonal note onsets across a wide range of musical content.
///
/// # Intended Usage
///
/// Construct via preset methods ([`percussive()`](Self::percussive), [`musical()`](Self::musical),
/// [`complex()`](Self::complex)) for common
/// scenarios, or use [`new()`](Self::new) for custom configurations. Pass to
/// [`AudioOnsetDetection::detect_onsets_spectral_flux`] to detect onset times.
///
/// # Invariants
///
/// - `hop_size` must be positive (enforced by NonZeroUsize)
/// - `log_compression` must be non-negative for valid compression
/// - `flux_method` determines computational cost and detection characteristics
/// - `rectify` should typically be `true` to focus on spectral increases
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct SpectralFluxConfig {
    /// CQT parameters controlling frequency resolution and range for spectral analysis.
    pub cqt_params: CqtParams,
    /// Hop size in samples between successive analysis frames. Smaller values provide finer
    /// temporal resolution at the cost of more computation.
    pub hop_size: NonZeroUsize,
    /// Window size in samples for CQT analysis. If `None`, auto-calculated based on the lowest
    /// frequency (4 periods for good resolution).
    pub window_size: Option<NonZeroUsize>,
    /// Spectral flux computation method. Different methods offer different trade-offs between
    /// sensitivity, robustness, and computational cost.
    pub flux_method: SpectralFluxMethod,
    /// Peak picking configuration for identifying onset peaks in the flux signal.
    pub peak_picking: PeakPickingConfig,
    /// If `true`, rectifies the flux signal (keeps only positive values), emphasizing spectral
    /// increases over decreases. Recommended for most onset detection tasks.
    pub rectify: bool,
    /// Logarithmic compression factor applied to flux values: `ln(1 + C·flux)` with C this
    /// parameter; 0.0 disables it. Higher values reduce the dynamic range, so weak onsets
    /// next to strong ones are easier to pick.
    ///
    /// The presets leave it at 0. The detection function is in the units of the
    /// spectrogram, so the compression depends on the signal level, and the compressed
    /// ripple between onsets rises above the peak picker's floor (0.1 of the strongest
    /// peak) and is reported as onsets.
    pub log_compression: f64,
}

impl SpectralFluxConfig {
    /// Creates a new spectral flux configuration with explicit parameters.
    ///
    /// For common use cases, prefer the preset methods ([`percussive()`](Self::percussive),
    /// [`musical()`](Self::musical),
    /// [`complex()`](Self::complex)) which provide sensible defaults. Use this constructor for fine-grained
    /// control over all parameters.
    ///
    /// # Arguments
    ///
    /// * `cqt_params` - CQT configuration (frequency range, bins, window type)
    /// * `hop_size` - Hop size in samples between analysis frames
    /// * `window_size` - Optional window size (None = auto-calculate from lowest frequency)
    /// * `flux_method` - Spectral flux computation method
    /// * `peak_picking` - Peak picking configuration
    /// * `rectify` - Enable rectification (keep only positive flux values)
    /// * `log_compression` - Logarithmic compression factor (0.0 = disabled)
    ///
    /// # Returns
    ///
    /// A new [`SpectralFluxConfig`] instance.
    #[inline]
    #[must_use]
    pub const fn new(
        cqt_params: CqtParams,
        hop_size: NonZeroUsize,
        window_size: Option<NonZeroUsize>,
        flux_method: SpectralFluxMethod,
        peak_picking: PeakPickingConfig,
        rectify: bool,
        log_compression: f64,
    ) -> Self {
        Self {
            cqt_params,
            hop_size,
            window_size,
            flux_method,
            peak_picking,
            rectify,
            log_compression,
        }
    }

    /// Creates a configuration optimised for percussive onset detection.
    ///
    /// Uses the half-wave-rectified flux on [`CqtParams::percussive`] (hop 256), no log
    /// compression and [`PeakPickingConfig::drums`].
    ///
    /// The low bins' kernels span most of the 4-period analysis window, so they start to
    /// respond to a hit about a quarter of the window before it; log compression raises
    /// that early rise to a peak of its own, and each hit is reported twice.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   peak picker's durations are converted to frames at `sample_rate / hop_size`
    ///   (see [`PeakPickingConfig::drums`]).
    ///
    /// # Returns
    ///
    /// A [`SpectralFluxConfig`] instance optimised for percussive content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioOnsetDetection;
    /// use audio_samples::operations::onset::SpectralFluxConfig;
    /// use ndarray::Array1;
    ///
    /// // Clicks (decaying 3 kHz bursts) at 0.25, 0.75, 1.25 and 1.75 s.
    /// let sr = 44_100;
    /// let mut x = vec![0.0f64; 2 * sr];
    /// for k in 0..4 {
    ///     let start = sr / 4 + k * sr / 2;
    ///     for i in 0..512 {
    ///         x[start + i] = 0.9 * (-(i as f64) / 48.0).exp() * (0.43 * i as f64).sin();
    ///     }
    /// }
    /// let audio = AudioSamples::new_mono(Array1::from_vec(x), sample_rate!(44100))?;
    ///
    /// let config = SpectralFluxConfig::percussive(audio.sample_rate());
    /// assert_eq!(config.log_compression, 0.0);
    /// let onset_times = audio.detect_onsets_spectral_flux(&config)?;
    /// assert_eq!(onset_times.len(), 4);
    /// for (k, t) in onset_times.iter().enumerate() {
    ///     assert!((t - (0.25 + 0.5 * k as f64)).abs() < 0.005);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    #[must_use]
    pub fn percussive(sample_rate: SampleRate) -> Self {
        let hop_size = crate::nzu!(256);
        Self {
            cqt_params: CqtParams::percussive(),
            hop_size,
            window_size: None,
            flux_method: SpectralFluxMethod::Energy,
            peak_picking: PeakPickingConfig::drums(sample_rate, hop_size),
            rectify: true,
            log_compression: 0.0,
        }
    }

    /// Creates a configuration optimised for musical onset detection.
    ///
    /// Uses the half-wave-rectified flux ([`SpectralFluxMethod::Energy`]) on
    /// [`onset_cqt_params`] (hop 512), no log compression and [`PeakPickingConfig::music`],
    /// for note onsets in tonal instruments. Only increases in level count, so the decay of
    /// a note does not move its onset later.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   peak picker's durations are converted to frames at `sample_rate / hop_size`
    ///   (see [`PeakPickingConfig::music`]).
    ///
    /// # Returns
    ///
    /// A [`SpectralFluxConfig`] instance optimised for musical content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::sample_rate;
    /// use audio_samples::operations::onset::SpectralFluxConfig;
    ///
    /// let config = SpectralFluxConfig::musical(sample_rate!(44100));
    /// ```
    #[inline]
    #[must_use]
    pub fn musical(sample_rate: SampleRate) -> Self {
        let hop_size = crate::nzu!(512);
        Self {
            cqt_params: onset_cqt_params(),
            hop_size,
            window_size: None,
            flux_method: SpectralFluxMethod::Energy,
            peak_picking: PeakPickingConfig::music(sample_rate, hop_size),
            rectify: true,
            log_compression: 0.0,
        }
    }

    /// Creates a configuration optimised for complex domain onset detection.
    ///
    /// Uses the rectified complex-domain flux ([`SpectralFluxMethod::RectifiedComplex`]) on
    /// [`onset_cqt_params`] (hop 512), no log compression and [`PeakPickingConfig::default`].
    /// It responds to changes of phase as well as of level, so it also finds soft onsets
    /// such as a change of pitch at a constant level, and it ignores the bins whose level
    /// is falling, so decays do not delay the reported times. [`SpectralFluxMethod::Complex`]
    /// counts the decays too and reports clicks 10 to 20 ms late.
    ///
    /// # Returns
    ///
    /// A [`SpectralFluxConfig`] instance optimised for complex domain analysis.
    ///
    /// # Example
    ///
    /// ```rust
    /// use audio_samples::operations::onset::{SpectralFluxConfig, SpectralFluxMethod};
    ///
    /// let config = SpectralFluxConfig::complex();
    /// assert_eq!(config.flux_method, SpectralFluxMethod::RectifiedComplex);
    /// assert!(!config.rectify);
    /// ```
    #[inline]
    #[must_use]
    pub fn complex() -> Self {
        Self {
            cqt_params: onset_cqt_params(),
            hop_size: crate::nzu!(512),
            window_size: None,
            flux_method: SpectralFluxMethod::RectifiedComplex,
            peak_picking: PeakPickingConfig::default(),
            rectify: false,
            log_compression: 0.0,
        }
    }

    /// Validates the spectral flux configuration for correctness.
    ///
    /// Checks that all parameters are within valid ranges. Should be called before using the
    /// configuration for onset detection if parameters were manually modified.
    ///
    /// # Returns
    ///
    /// `Ok(())` if all parameters are valid, otherwise returns an error describing the first
    /// validation failure encountered.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Parameter] if `log_compression` is negative, NaN or infinite
    /// - [crate::AudioSampleError::Parameter] if `peak_picking` configuration is invalid
    #[inline]
    pub fn validate(&self) -> AudioSampleResult<()> {
        self.peak_picking.validate()?;
        if !(self.log_compression.is_finite() && self.log_compression >= 0.0) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "log_compression",
                format!(
                    "got {}; the log compression factor must be a finite number, 0 or more",
                    self.log_compression
                ),
            )));
        }

        Ok(())
    }
}

/// Configuration for complex domain onset detection combining magnitude and phase analysis.
///
/// # Purpose
///
/// Encapsulates settings for onset detection using both magnitude differences and phase
/// deviations from the Complex CQT. This dual approach provides superior accuracy compared to
/// magnitude-only methods, especially for polyphonic music with complex timbres where phase
/// information reveals subtle spectral changes.
///
/// # Intended Usage
///
/// Construct via preset methods ([`percussive()`](Self::percussive), [`musical()`](Self::musical),
/// [`speech()`](Self::speech)) for common
/// scenarios, or use [`new()`](Self::new) for custom configurations. Pass to
/// [`AudioOnsetDetection::complex_onset_detection`] to detect onset times. Adjust
/// `magnitude_weight` and `phase_weight` to balance the contribution of each component.
///
/// # Invariants
///
/// - `hop_size` must be positive (enforced by NonZeroUsize)
/// - `magnitude_weight` and `phase_weight` must be in range [0.0, 1.0]
/// - At least one weight must be greater than 0.0
/// - `log_compression` must be non-negative
/// - Weights do not need to sum to 1.0 (linear combination, not convex)
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ComplexOnsetConfig {
    /// CQT parameters controlling frequency resolution and range for complex spectral analysis.
    pub cqt_config: CqtParams,
    /// Hop size in samples between successive analysis frames. Smaller values provide finer
    /// temporal resolution at the cost of more computation.
    pub hop_size: NonZeroUsize,
    /// Window size in samples for CQT analysis. If `None`, auto-calculated based on the lowest
    /// frequency (4 periods for good resolution).
    pub window_size: Option<NonZeroUsize>,
    /// Peak picking configuration for identifying onset peaks in the combined detection function.
    pub peak_picking: PeakPickingConfig,
    /// Weight for magnitude-based onset detection component. Higher values emphasize energy
    /// changes. Must be in range [0.0, 1.0].
    pub magnitude_weight: f64,
    /// Weight for phase-based onset detection component. Higher values emphasize phase deviations
    /// which can capture subtle timbral changes. Must be in range [0.0, 1.0].
    pub phase_weight: f64,
    /// If `true`, rectifies magnitude differences (keeps only positive changes), emphasizing
    /// spectral increases over decreases.
    pub magnitude_rectify: bool,
    /// If `true`, phase deviations are rectified (`max(0, ·)`), otherwise their absolute value
    /// is used. The phase deviations are already absolute values, so this flag currently has
    /// no effect.
    pub phase_rectify: bool,
    /// Logarithmic compression factor applied to the combined onset function:
    /// `ln(1 + C·odf)` with C this parameter; 0.0 disables it. Higher values reduce the
    /// dynamic range, so weak onsets next to strong ones are easier to pick.
    ///
    /// The presets leave it at 0. The detection function is in the units of the
    /// spectrogram, so the compression depends on the signal level, and the compressed
    /// ripple between onsets rises above the peak picker's floor (0.1 of the strongest
    /// peak) and is reported as onsets.
    pub log_compression: f64,
}

impl ComplexOnsetConfig {
    /// Creates a complex onset configuration with every parameter given explicitly.
    ///
    /// [`Default`] gives balanced settings (magnitude weight 0.7, phase weight 0.3, both
    /// rectified, no log compression, hop 512); the presets suit particular material.
    ///
    /// # Returns
    ///
    /// A [`ComplexOnsetConfig`] with the given fields.
    ///
    /// # Example
    ///
    /// ```rust
    /// use audio_samples::nzu;
    /// use audio_samples::operations::onset::{ComplexOnsetConfig, onset_cqt_params};
    /// use audio_samples::operations::types::PeakPickingConfig;
    ///
    /// let config = ComplexOnsetConfig::new(
    ///     onset_cqt_params(),
    ///     nzu!(512),
    ///     None,
    ///     PeakPickingConfig::default(),
    ///     0.7,
    ///     0.3,
    ///     true,
    ///     true,
    ///     0.0,
    /// );
    /// assert_eq!(config, ComplexOnsetConfig::default());
    /// ```
    #[inline]
    #[must_use]
    pub const fn new(
        cqt_config: CqtParams,
        hop_size: NonZeroUsize,
        window_size: Option<NonZeroUsize>,
        peak_picking: PeakPickingConfig,
        magnitude_weight: f64,
        phase_weight: f64,
        magnitude_rectify: bool,
        phase_rectify: bool,
        log_compression: f64,
    ) -> Self {
        Self {
            cqt_config,
            hop_size,
            window_size,
            peak_picking,
            magnitude_weight,
            phase_weight,
            magnitude_rectify,
            phase_rectify,
            log_compression,
        }
    }

    /// Creates a configuration optimised for percussive onset detection.
    ///
    /// Emphasizes magnitude changes (0.8) over phase (0.2) for detecting sharp transients like
    /// drum hits, with a shorter hop (256) for temporal precision.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   peak picker's durations are converted to frames at `sample_rate / hop_size`
    ///   (see [`PeakPickingConfig::drums`]).
    ///
    /// # Returns
    ///
    /// A [`ComplexOnsetConfig`] instance optimised for percussive content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::sample_rate;
    /// use audio_samples::operations::onset::ComplexOnsetConfig;
    ///
    /// let config = ComplexOnsetConfig::percussive(sample_rate!(44100));
    /// ```
    #[inline]
    #[must_use]
    pub fn percussive(sample_rate: SampleRate) -> Self {
        let hop_size = crate::nzu!(256);
        Self {
            cqt_config: onset_cqt_params(),
            hop_size,
            window_size: None,
            peak_picking: PeakPickingConfig::drums(sample_rate, hop_size),
            magnitude_weight: 0.8,
            phase_weight: 0.2,
            magnitude_rectify: true,
            phase_rectify: true,
            log_compression: 0.0,
        }
    }

    /// Creates a configuration optimised for musical onset detection.
    ///
    /// Balances magnitude (0.6) and phase (0.4) contributions for detecting note onsets in tonal
    /// instruments. Phase information helps capture subtle attacks and pitch changes.
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   peak picker's durations are converted to frames at `sample_rate / hop_size`
    ///   (see [`PeakPickingConfig::music`]).
    ///
    /// # Returns
    ///
    /// A [`ComplexOnsetConfig`] instance optimised for musical content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::sample_rate;
    /// use audio_samples::operations::onset::ComplexOnsetConfig;
    ///
    /// let config = ComplexOnsetConfig::musical(sample_rate!(44100));
    /// ```
    #[inline]
    #[must_use]
    pub fn musical(sample_rate: SampleRate) -> Self {
        let hop_size = crate::nzu!(512);
        Self {
            cqt_config: onset_cqt_params(),
            hop_size,
            window_size: None,
            peak_picking: PeakPickingConfig::music(sample_rate, hop_size),
            magnitude_weight: 0.6,
            phase_weight: 0.4,
            magnitude_rectify: true,
            phase_rectify: true,
            log_compression: 0.0,
        }
    }

    /// Creates a configuration optimised for speech onset detection.
    ///
    /// Uses equal weights for magnitude and phase (0.5 each) to capture both energy changes and
    /// formant transitions. `phase_rectify` is `false` (which has no effect, see the field docs).
    ///
    /// # Arguments
    ///
    /// * `sample_rate` - Sample rate of the audio the configuration will be applied to. The
    ///   peak picker's durations are converted to frames at `sample_rate / hop_size`
    ///   (see [`PeakPickingConfig::speech`]).
    ///
    /// # Returns
    ///
    /// A [`ComplexOnsetConfig`] instance optimised for speech content.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::sample_rate;
    /// use audio_samples::operations::onset::ComplexOnsetConfig;
    ///
    /// let config = ComplexOnsetConfig::speech(sample_rate!(44100));
    /// ```
    #[inline]
    #[must_use]
    pub fn speech(sample_rate: SampleRate) -> Self {
        let hop_size = crate::nzu!(256);
        Self {
            cqt_config: onset_cqt_params(),
            hop_size,
            window_size: None,
            peak_picking: PeakPickingConfig::speech(sample_rate, hop_size),
            magnitude_weight: 0.5,
            phase_weight: 0.5,
            magnitude_rectify: true,
            phase_rectify: false,
            log_compression: 0.0,
        }
    }

    /// Sets the magnitude and phase weights, clamping to valid range [0.0, 1.0].
    ///
    /// Allows dynamic adjustment of the balance between magnitude-based and phase-based onset
    /// detection. Values are automatically clamped to ensure validity.
    ///
    /// # Arguments
    ///
    /// * `magnitude_weight` - Weight for magnitude component (will be clamped to [0.0, 1.0])
    /// * `phase_weight` - Weight for phase component (will be clamped to [0.0, 1.0])
    #[inline]
    pub const fn set_weights(&mut self, magnitude_weight: f64, phase_weight: f64) {
        self.magnitude_weight = magnitude_weight.clamp(0.0, 1.0);
        self.phase_weight = phase_weight.clamp(0.0, 1.0);
    }

    /// Validates the complex onset configuration for correctness.
    ///
    /// Checks that all parameters are within valid ranges. Should be called before using the
    /// configuration for onset detection if parameters were manually modified.
    ///
    /// # Returns
    ///
    /// `Ok(())` if all parameters are valid, otherwise returns an error describing the first
    /// validation failure encountered.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Parameter] if `magnitude_weight` is not in [0.0, 1.0]
    /// - [crate::AudioSampleError::Parameter] if `phase_weight` is not in [0.0, 1.0]
    /// - [crate::AudioSampleError::Parameter] if both weights are zero
    /// - [crate::AudioSampleError::Parameter] if `log_compression` is negative, NaN or infinite
    /// - [crate::AudioSampleError::Parameter] if `peak_picking` configuration is invalid
    #[inline]
    pub fn validate(&self) -> AudioSampleResult<()> {
        self.peak_picking.validate()?;

        if !(0.0..=1.0).contains(&self.magnitude_weight) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "magnitude_weight",
                self.magnitude_weight,
                0.0,
                1.0,
                "the weight is a fraction",
            )));
        }

        if !(0.0..=1.0).contains(&self.phase_weight) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "phase_weight",
                self.phase_weight,
                0.0,
                1.0,
                "the weight is a fraction",
            )));
        }

        // Both weights cannot be zero
        if self.magnitude_weight == 0.0 && self.phase_weight == 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "magnitude_weight/phase_weight",
                "both weights are 0; set at least one of them above 0",
            )));
        }

        if !(self.log_compression.is_finite() && self.log_compression >= 0.0) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "log_compression",
                format!(
                    "got {}; the log compression factor must be a finite number, 0 or more",
                    self.log_compression
                ),
            )));
        }

        Ok(())
    }
}

impl Default for ComplexOnsetConfig {
    #[inline]
    fn default() -> Self {
        Self {
            cqt_config: onset_cqt_params(),
            hop_size: crate::nzu!(512),
            window_size: None,
            peak_picking: PeakPickingConfig::default(),
            magnitude_weight: 0.7,
            phase_weight: 0.3,
            magnitude_rectify: true,
            phase_rectify: true,
            log_compression: 0.0,
        }
    }
}

impl<T> AudioOnsetDetection for AudioSamples<'_, T>
where
    T: StandardSample,
    Self: AudioTypeConversion<Sample = T>,
{
    /// Detects onset times using the CQT "energy" onset detection function.
    ///
    /// Computes [`onset_detection_function`](AudioOnsetDetection::onset_detection_function)
    /// (half-wave-rectified CQT magnitude flux, optionally median-thresholded), then applies
    /// [`pick_peaks`] with `config.peak_picking` and converts frame indices to seconds as
    /// `t·hop_size/f_s`. The default peak picking ignores peaks below 0.1 of
    /// the strongest one (see the [module docs](self#limitations)).
    ///
    /// # Arguments
    ///
    /// * `config` - Energy-based onset detection configuration
    ///
    /// # Returns
    ///
    /// Vector of onset times in seconds, sorted in ascending order.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Parameter] if configuration is invalid
    /// - [crate::AudioSampleError::Processing] if CQT computation fails
    /// - [crate::AudioSampleError::Processing] if peak picking fails
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioOnsetDetection;
    /// use audio_samples::operations::onset::OnsetDetectionConfig;
    /// use ndarray::Array1;
    ///
    /// // Clicks (decaying 3 kHz bursts) at 0.25, 0.75, 1.25 and 1.75 s.
    /// let sr = 44_100;
    /// let mut x = vec![0.0f64; 2 * sr];
    /// for k in 0..4 {
    ///     let start = sr / 4 + k * sr / 2;
    ///     for i in 0..512 {
    ///         x[start + i] = 0.9 * (-(i as f64) / 48.0).exp() * (0.43 * i as f64).sin();
    ///     }
    /// }
    /// let audio = AudioSamples::new_mono(Array1::from_vec(x), sample_rate!(44100))?;
    ///
    /// let config = OnsetDetectionConfig::musical(audio.sample_rate());
    /// let onset_times = audio.detect_onsets(&config)?;
    /// assert_eq!(onset_times.len(), 4);
    /// // Within one hop (11.6 ms) of each click.
    /// for (k, t) in onset_times.iter().enumerate() {
    ///     assert!((t - (0.25 + 0.5 * k as f64)).abs() < 512.0 / 44_100.0);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn detect_onsets(&self, config: &OnsetDetectionConfig) -> AudioSampleResult<Vec<f64>> {
        let sample_rate = self.sample_rate_hz();
        let (_times, odf) = self.onset_detection_function(config)?;

        let peaks = pick_peaks(&odf, &config.peak_picking)?;

        Ok(peaks
            .into_iter()
            .map(|idx| config.frame_to_seconds(idx, sample_rate))
            .collect())
    }

    /// Computes the "energy" onset detection function from the CQT magnitude.
    ///
    /// `odf[t] = Σ_b max(0, |X[b,t]| − |X[b,t−1]|)` (magnitudes are not squared), `odf[0] = 0`.
    /// If `config.adaptive_threshold` is set, values below
    /// `config.adaptive_threshold_multiplier × median[t]` (running median of
    /// `config.median_filter_length` frames) are set to zero. Higher values indicate stronger
    /// onsets.
    ///
    /// # Arguments
    ///
    /// * `config` - Energy-based onset detection configuration
    ///
    /// # Returns
    ///
    /// A tuple of `(time_frames, odf_values)` where:
    /// - `time_frames` - Time in seconds for each frame
    /// - `odf_values` - Onset detection function values for each frame
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Parameter] if configuration is invalid
    /// - [crate::AudioSampleError::Processing] if CQT computation fails
    #[inline]
    fn onset_detection_function(
        &self,
        config: &OnsetDetectionConfig,
    ) -> AudioSampleResult<(NonEmptyVec<f64>, NonEmptyVec<f64>)> {
        let sample_rate = self.sample_rate_hz();

        let window_size = config.effective_window_size(sample_rate);
        let cqt_params = &config.cqt_params;
        let stft_params = StftParams::builder()
            .n_fft(window_size)
            .hop_size(config.hop_size)
            .window(cqt_params.window.clone())
            .centre(true)
            .build()?;
        let spectrogram_params = SpectrogramParams::new(stft_params, sample_rate)?;
        let mag = self.cqt_magnitude_spectrogram(&spectrogram_params, cqt_params)?;

        if mag.dim().1 < 2 {
            return Ok((non_empty_vec![0.0], non_empty_vec![0.0]));
        }

        let mut odf = energy_odf(&mag);

        if config.adaptive_threshold {
            let median = median_filter(&odf, config.median_filter_length)?;
            apply_adaptive_threshold(&mut odf, &median, config.adaptive_threshold_multiplier);
        }

        // let time_frames = generate_time_axis(mag.dim().1, config.hop_size, sample_rate);
        let time_frames = mag.times().to_non_empty_vec();
        Ok((time_frames, odf))
    }

    /// Detects onset times using spectral flux analysis.
    ///
    /// Computes spectral flux (rate of spectral change) using the configured method, applies
    /// optional rectification and compression, then uses peak picking to identify onset times.
    ///
    /// # Arguments
    ///
    /// * `config` - Spectral flux configuration
    ///
    /// # Returns
    ///
    /// Vector of onset times in seconds, sorted in ascending order.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Parameter] if configuration is invalid
    /// - [crate::AudioSampleError::Processing] if CQT computation fails
    /// - [crate::AudioSampleError::Processing] if peak picking fails
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioOnsetDetection;
    /// use audio_samples::operations::onset::SpectralFluxConfig;
    /// use ndarray::Array1;
    ///
    /// // Clicks (decaying 3 kHz bursts) at 0.25, 0.75, 1.25 and 1.75 s.
    /// let sr = 44_100;
    /// let mut x = vec![0.0f64; 2 * sr];
    /// for k in 0..4 {
    ///     let start = sr / 4 + k * sr / 2;
    ///     for i in 0..512 {
    ///         x[start + i] = 0.9 * (-(i as f64) / 48.0).exp() * (0.43 * i as f64).sin();
    ///     }
    /// }
    /// let audio = AudioSamples::new_mono(Array1::from_vec(x), sample_rate!(44100))?;
    ///
    /// let config = SpectralFluxConfig::musical(audio.sample_rate());
    /// let onset_times = audio.detect_onsets_spectral_flux(&config)?;
    /// assert_eq!(onset_times.len(), 4);
    /// // Within one hop (11.6 ms) of each click.
    /// for (k, t) in onset_times.iter().enumerate() {
    ///     assert!((t - (0.25 + 0.5 * k as f64)).abs() < 512.0 / 44_100.0);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn detect_onsets_spectral_flux(
        &self,
        config: &SpectralFluxConfig,
    ) -> AudioSampleResult<Vec<f64>> {
        let sample_rate = self.sample_rate_hz();
        let window_size = config.window_size.unwrap_or_else(|| {
            let min_period = sample_rate / config.cqt_params.f_min;
            // safety: sample_rate is positive and f_min is positive, so min_period is positive
            unsafe { NonZeroUsize::new_unchecked((min_period * 4.0) as usize) }
        });
        let (times, mut flux) = self.spectral_flux(
            &config.cqt_params,
            window_size,
            config.hop_size,
            config.flux_method,
        )?;

        if config.rectify {
            rectify_inplace(&mut flux);
        }

        if config.log_compression > 0.0 {
            log_compress_inplace(&mut flux, config.log_compression);
        }

        let peaks = pick_peaks(&flux, &config.peak_picking)?;

        Ok(peaks.into_iter().map(|idx| times[idx]).collect())
    }

    /// Computes spectral flux using the specified method.
    ///
    /// Returns both time frames and flux values, which measure the rate of spectral change.
    /// Different methods (Energy, Magnitude, Complex, RectifiedComplex) offer different
    /// sensitivities and computational costs.
    ///
    /// # Arguments
    ///
    /// * `config` - CQT parameters
    /// * `window_size` - Window size in samples for CQT analysis
    /// * `hop_size` - Hop size in samples between frames
    /// * `method` - Spectral flux computation method
    ///
    /// # Returns
    ///
    /// A tuple of `(time_frames, flux_values)` where:
    /// - `time_frames` - Time in seconds for each frame
    /// - `flux_values` - Spectral flux values for each frame
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Processing] if CQT computation fails
    #[inline]
    fn spectral_flux(
        &self,
        config: &CqtParams,
        window_size: NonZeroUsize,
        hop_size: NonZeroUsize,
        method: SpectralFluxMethod,
    ) -> AudioSampleResult<(NonEmptyVec<f64>, NonEmptyVec<f64>)> {
        let sample_rate = self.sample_rate_hz();

        let stft_params = StftParams::builder()
            .n_fft(window_size)
            .hop_size(hop_size)
            .window(config.window.clone())
            .centre(true)
            .build()?;
        let spectrogram_params = SpectrogramParams::new(stft_params, sample_rate)?;

        let (times, flux) = match method {
            SpectralFluxMethod::Energy => {
                let mag = self.cqt_magnitude_spectrogram(&spectrogram_params, config)?;
                (mag.times().to_non_empty_vec(), energy_flux(&mag))
            }
            SpectralFluxMethod::Magnitude => {
                let mag = self.cqt_magnitude_spectrogram(&spectrogram_params, config)?;
                (mag.times().to_non_empty_vec(), magnitude_flux(&mag))
            }
            SpectralFluxMethod::Complex => {
                let (spec, times) = complex_cqt(self, config, Some(window_size), hop_size)?;
                (times, complex_flux(&spec))
            }
            SpectralFluxMethod::RectifiedComplex => {
                let (spec, times) = complex_cqt(self, config, Some(window_size), hop_size)?;
                (times, rectified_complex_flux(&spec))
            }
        };
        Ok((times, flux))
    }

    /// Detects onset times using complex domain analysis (magnitude + phase).
    ///
    /// Combines the CQT magnitude difference and the magnitude-weighted phase deviation into
    /// a weighted onset detection function
    /// (`w_m·Σ R(Δ|X|) + w_p·Σ |X|·|phase deviation|`, optionally log-compressed), then
    /// applies peak picking (lengths in frames) to identify onset times. Times are frame
    /// centres, `t·hop_size/sample_rate`.
    ///
    /// # Arguments
    ///
    /// * `onset_config` - Complex onset detection configuration
    ///
    /// # Returns
    ///
    /// Vector of onset times in seconds, sorted in ascending order.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Parameter] if configuration is invalid
    /// - [crate::AudioSampleError::Layout] if the audio has more than one channel
    /// - [crate::AudioSampleError::Parameter] if no CQT bin lies below the Nyquist frequency
    /// - [crate::AudioSampleError::Processing] if peak picking fails
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioOnsetDetection;
    /// use audio_samples::operations::onset::ComplexOnsetConfig;
    /// use ndarray::Array1;
    ///
    /// // Clicks (decaying 3 kHz bursts) at 0.25, 0.75, 1.25 and 1.75 s.
    /// let sr = 44_100;
    /// let mut x = vec![0.0f64; 2 * sr];
    /// for k in 0..4 {
    ///     let start = sr / 4 + k * sr / 2;
    ///     for i in 0..512 {
    ///         x[start + i] = 0.9 * (-(i as f64) / 48.0).exp() * (0.43 * i as f64).sin();
    ///     }
    /// }
    /// let audio = AudioSamples::new_mono(Array1::from_vec(x), sample_rate!(44100))?;
    ///
    /// let config = ComplexOnsetConfig::musical(audio.sample_rate());
    /// let onset_times = audio.complex_onset_detection(&config)?;
    /// assert_eq!(onset_times.len(), 4);
    /// // Within one hop (11.6 ms) of each click.
    /// for (k, t) in onset_times.iter().enumerate() {
    ///     assert!((t - (0.25 + 0.5 * k as f64)).abs() < 512.0 / 44_100.0);
    /// }
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn complex_onset_detection(
        &self,
        onset_config: &ComplexOnsetConfig,
    ) -> AudioSampleResult<Vec<f64>> {
        let odf = self.onset_detection_function_complex(onset_config)?;
        let peaks = pick_peaks(&odf, &onset_config.peak_picking)?;
        let hop = onset_config.hop_size.get() as f64;
        let sample_rate = self.sample_rate_hz();

        Ok(peaks
            .into_iter()
            .map(|idx| idx as f64 * hop / sample_rate)
            .collect())
    }

    /// Computes the complex domain onset detection function.
    ///
    /// Each value is `w_m·Σ_b R(|X[b,t]| − |X[b,t−1]|) + w_p·Σ_b wpd[b,t]`, where R is
    /// rectification or absolute value and `wpd` is the magnitude-weighted phase deviation
    /// (see [`complex::weighted_phase_deviation`]), optionally passed through
    /// `ln(1 + C·x)`. The CQT is [`complex::cqt_frames`] with the configuration's window and
    /// hop. Higher values indicate stronger onsets.
    ///
    /// # Arguments
    ///
    /// * `onset_config` - Complex onset detection configuration
    ///
    /// # Returns
    ///
    /// Onset detection function values for each frame.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Layout] if the audio has more than one channel
    /// - [crate::AudioSampleError::Parameter] if no CQT bin lies below the Nyquist frequency
    #[inline]
    fn onset_detection_function_complex(
        &self,
        onset_config: &ComplexOnsetConfig,
    ) -> AudioSampleResult<NonEmptyVec<f64>> {
        // One CQT serves both the magnitude-difference and the phase-deviation
        // terms (`magnitude_difference_matrix` and `phase_deviation_matrix`
        // each compute their own when called on their own).
        let (spec, _) = complex_cqt(
            self,
            &onset_config.cqt_config,
            onset_config.window_size,
            onset_config.hop_size,
        )?;
        let mag = spec.mapv(Complex::norm);
        let mag_diff = magnitude_difference(mag.view());
        let phase_dev = weighted_phase_deviation(spec.view());

        Ok(combine_complex_odf(&mag_diff, &phase_dev, onset_config))
    }

    /// Computes the magnitude difference matrix from CQT.
    ///
    /// Each entry `[b, t]` is the signed CQT magnitude difference `|X[b,t]| − |X[b,t−1]|`
    /// (column 0 is zero).
    ///
    /// # Arguments
    ///
    /// * `config` - Complex onset detection configuration
    ///
    /// # Returns
    ///
    /// 2D array of magnitude differences with shape `(frequency_bins, frames)`.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Layout] if the audio has more than one channel
    /// - [crate::AudioSampleError::Parameter] if no CQT bin lies below the Nyquist frequency
    #[inline]
    fn magnitude_difference_matrix(
        &self,
        config: &ComplexOnsetConfig,
    ) -> AudioSampleResult<Array2<f64>> {
        let (spec, _) = complex_cqt(
            self,
            &config.cqt_config,
            config.window_size,
            config.hop_size,
        )?;
        Ok(magnitude_difference(spec.mapv(Complex::norm).view()))
    }

    /// Computes the magnitude-weighted phase deviation matrix from CQT.
    ///
    /// Each entry `[b, t]` is `|X[b,t]|·|princarg(φ[b,t] − 2φ[b,t−1] + φ[b,t−2])|` (see
    /// [`complex::weighted_phase_deviation`]), the phase term of
    /// [`onset_detection_function_complex`](AudioOnsetDetection::onset_detection_function_complex).
    /// Columns 0 and 1 are zero.
    ///
    /// # Arguments
    ///
    /// * `config` - Complex onset detection configuration
    ///
    /// # Returns
    ///
    /// 2D array of phase deviations with shape `(frequency_bins, frames)`.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Layout] if the audio has more than one channel
    /// - [crate::AudioSampleError::Parameter] if no CQT bin lies below the Nyquist frequency
    #[inline]
    fn phase_deviation_matrix(
        &self,
        config: &ComplexOnsetConfig,
    ) -> AudioSampleResult<ndarray::Array2<f64>> {
        let (spec, _) = complex_cqt(
            self,
            &config.cqt_config,
            config.window_size,
            config.hop_size,
        )?;
        Ok(weighted_phase_deviation(spec.view()))
    }
}

#[cfg(test)]
mod cqt_dedup_tests {
    use super::*;
    use crate::AudioSamples;
    use crate::operations::traits::AudioOnsetDetection;
    use crate::sample_rate;
    use ndarray::Array1;

    /// Computing the CQT once (the combined path) must produce a bit-identical ODF to the
    /// composition that computes the CQT twice (once per matrix). The CQT is deterministic,
    /// so `combine_complex_odf` over the standalone matrices is the reference.
    #[test]
    fn test_complex_odf_single_cqt_bit_identical() {
        // A multi-tone signal long enough to yield several CQT frames.
        let sr = 44100usize;
        let n = 16384;
        let data: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                0.6 * (2.0 * std::f64::consts::PI * 220.0 * t).sin()
                    + 0.3 * (2.0 * std::f64::consts::PI * 880.0 * t).sin()
            })
            .collect();
        let audio = AudioSamples::new_mono(Array1::from_vec(data), sample_rate!(44100)).unwrap();

        let config = ComplexOnsetConfig::default();

        // Reference: standalone matrices (each computes its own CQT), combined.
        let mag_diff = audio.magnitude_difference_matrix(&config).unwrap();
        let phase_dev = audio.phase_deviation_matrix(&config).unwrap();
        let expected = combine_complex_odf(&mag_diff, &phase_dev, &config);

        // Optimized: combined path computes the CQT once internally.
        let actual = audio.onset_detection_function_complex(&config).unwrap();

        let exp = expected.as_slice();
        let act = actual.as_slice();
        assert_eq!(exp.len(), act.len(), "ODF length mismatch");
        for (i, (e, a)) in exp.iter().zip(act.iter()).enumerate() {
            assert_eq!(
                e.to_bits(),
                a.to_bits(),
                "ODF frame {i} differs: {e} vs {a}"
            );
        }
    }

    /// `complex_onset_detection` must work for every preset when the CQT produces
    /// more than one frame (any signal longer than ~0.37 s at 44.1 kHz), where the
    /// columns of the row-major `(bins, frames)` arrays are not contiguous.
    #[test]
    fn complex_onset_detection_does_not_panic_on_long_signals() {
        let sr = 22050usize;
        let n = 3 * sr / 2; // 1.5 s
        let onsets = [0.2, 0.6, 1.0];
        let data: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / sr as f64;
                onsets
                    .iter()
                    .filter(|&&t0| t >= t0)
                    .map(|&t0| {
                        let dt = t - t0;
                        (-dt / 0.1).exp() * (2.0 * std::f64::consts::PI * 330.0 * dt).sin()
                    })
                    .sum::<f64>()
                    * 0.3
            })
            .collect();
        let audio = AudioSamples::new_mono(Array1::from_vec(data), sample_rate!(22050)).unwrap();
        for config in [
            ComplexOnsetConfig::default(),
            ComplexOnsetConfig::percussive(crate::sample_rate!(22050)),
            ComplexOnsetConfig::musical(crate::sample_rate!(22050)),
            ComplexOnsetConfig::speech(crate::sample_rate!(22050)),
        ] {
            let odf = audio.onset_detection_function_complex(&config).unwrap();
            assert!(odf.len().get() > 1, "expected several frames");
            assert!(odf.iter().all(|v| v.is_finite()));
            let onsets = audio.complex_onset_detection(&config).unwrap();
            assert!(onsets.iter().all(|&t| (0.0..=1.5).contains(&t)));
        }
    }

    /// With `PeakPickingConfig::default()`, `detect_onsets` finds all 10 notes of
    /// this sequence, each within 50 ms, without spurious detections.
    #[test]
    fn detect_onsets_default_finds_every_note() {
        let sr: f64 = 22050.0;
        let onsets: [f64; 10] = [0.25, 0.75, 1.1, 1.6, 2.3, 2.8, 3.5, 4.0, 4.6, 5.2];
        let freqs = [
            262.0, 330.0, 392.0, 523.0, 440.0, 349.0, 294.0, 494.0, 587.0, 220.0,
        ];
        let n = (6.0 * sr) as usize;
        let mut data = vec![0.0f64; n];
        for (&t0, &f) in onsets.iter().zip(&freqs) {
            let start = (t0 * sr).round() as usize;
            for (j, v) in data[start..]
                .iter_mut()
                .take((1.5 * sr) as usize)
                .enumerate()
            {
                let t = j as f64 / sr;
                let env = (t / 0.005).min(1.0) * (-t / 0.12).exp();
                let w = 2.0 * std::f64::consts::PI * f * t;
                *v += 0.3 * env * (w.sin() + 0.5 * (2.0 * w).sin() + 0.25 * (3.0 * w).sin());
            }
        }
        let audio = AudioSamples::new_mono(Array1::from_vec(data), sample_rate!(22050)).unwrap();
        let detected = audio
            .detect_onsets(&OnsetDetectionConfig::default())
            .unwrap();
        assert_eq!(detected.len(), onsets.len(), "detected {detected:?}");
        for (d, t) in detected.iter().zip(&onsets) {
            assert!((d - t).abs() <= 0.05, "detected {detected:?}");
        }
    }

    /// Decaying noise bursts (256 samples, time constant 24 samples) at `times`.
    fn noise_clicks(sr: u32, seconds: f64, times: &[f64]) -> AudioSamples<'static, f64> {
        let mut x = vec![0.0f64; (seconds * f64::from(sr)) as usize];
        let mut seed = 0x2545_F491_4F6C_DD1Du64;
        for &t in times {
            let start = (t * f64::from(sr)) as usize;
            for (i, v) in x[start..start + 256].iter_mut().enumerate() {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                let r = (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
                *v = 0.9 * (-(i as f64) / 24.0).exp() * r;
            }
        }
        let sr = crate::repr::SampleRate::new(sr).unwrap();
        AudioSamples::new_mono(Array1::from_vec(x), sr).unwrap()
    }

    /// A single decaying harmonic note gives one ODF peak: the default CQT's magnitudes
    /// of a steady tone do not fluctuate from frame to frame.
    #[test]
    fn default_odf_has_one_peak_per_note() {
        let sr = 22_050.0;
        let start = (0.3 * sr) as usize;
        let data: Vec<f64> = (0..(2.0 * sr) as usize)
            .map(|i| {
                if i < start {
                    return 0.0;
                }
                let t = (i - start) as f64 / sr;
                let env = (t / 0.005).min(1.0) * (-t / 0.12).exp();
                let w = 2.0 * std::f64::consts::PI * 440.0 * t;
                0.3 * env * (w.sin() + 0.5 * (2.0 * w).sin() + 0.25 * (3.0 * w).sin())
            })
            .collect();
        let audio = AudioSamples::new_mono(Array1::from_vec(data), sample_rate!(22050)).unwrap();
        let config = OnsetDetectionConfig {
            adaptive_threshold: false,
            ..Default::default()
        };
        let (_, odf) = audio.onset_detection_function(&config).unwrap();
        let max = odf.iter().fold(0.0f64, |m, v| m.max(*v));
        let strong: Vec<usize> = (0..odf.len().get())
            .filter(|&i| odf[i] > 0.05 * max)
            .collect();
        let onset_frame = (0.3 * sr / 512.0).round() as usize;
        assert!(
            strong.iter().all(|&i| i.abs_diff(onset_frame) <= 1),
            "frames above 5% of the peak: {strong:?}"
        );
    }

    /// The percussive presets find every click of a click track, once each.
    #[test]
    fn percussive_presets_find_every_click() {
        let truth: Vec<f64> = (0..8).map(|k| 0.25 + 0.5 * f64::from(k)).collect();
        for sr in [22_050u32, 44_100, 48_000] {
            let audio = noise_clicks(sr, 4.25, &truth);
            let rate = crate::repr::SampleRate::new(sr).unwrap();
            let energy = audio
                .detect_onsets(&OnsetDetectionConfig::percussive(rate))
                .unwrap();
            let flux = audio
                .detect_onsets_spectral_flux(&SpectralFluxConfig::percussive(rate))
                .unwrap();
            for (name, found) in [("energy", energy), ("flux", flux)] {
                assert_eq!(found.len(), truth.len(), "{name} at {sr} Hz: {found:?}");
                for (t, want) in found.iter().zip(&truth) {
                    assert!((t - want).abs() < 0.012, "{name} at {sr} Hz: {found:?}");
                }
            }
        }
    }

    /// The moduli of `cqt_frames` are the CQT magnitude spectrogram with the same
    /// parameters, window and hop.
    #[test]
    fn cqt_frames_match_the_magnitude_spectrogram() {
        let audio = noise_clicks(22_050, 1.0, &[0.1, 0.45, 0.8]);
        let params = onset_cqt_params();
        let window = default_window_size(&params, 22_050.0);
        let hop = crate::nzu!(256);
        let (spec, times) = complex_cqt(&audio, &params, None, hop).unwrap();
        let stft = StftParams::builder()
            .n_fft(window)
            .hop_size(hop)
            .window(params.window.clone())
            .centre(true)
            .build()
            .unwrap();
        let sp = SpectrogramParams::new(stft, 22_050.0).unwrap();
        let mag = audio.cqt_magnitude_spectrogram(&sp, &params).unwrap();
        assert_eq!(mag.data().dim(), spec.dim());
        for ((idx, m), c) in mag.data().indexed_iter().zip(spec.iter()) {
            assert!((m - c.norm()).abs() < 1e-9, "{idx:?}: {m} vs {}", c.norm());
        }
        for (t, want) in times.iter().zip(mag.times().iter()) {
            assert!((t - want).abs() < 1e-12);
        }
    }

    /// Every complex-domain detector finds each click of a sparse click track once, at
    /// the right time. Silent bins used to dominate the phase term and hide the clicks.
    #[test]
    fn complex_detectors_find_every_click() {
        let truth: Vec<f64> = (0..8).map(|k| 0.25 + 0.45 * f64::from(k)).collect();
        for sr in [22_050u32, 44_100, 48_000] {
            let audio = noise_clicks(sr, 4.0, &truth);
            let rate = crate::repr::SampleRate::new(sr).unwrap();
            // One hop of 512 samples: the frame grid limits the precision.
            let tol = 512.0 / f64::from(sr);
            let mut found = vec![];
            for (name, config) in [
                ("default", ComplexOnsetConfig::default()),
                ("percussive", ComplexOnsetConfig::percussive(rate)),
                ("musical", ComplexOnsetConfig::musical(rate)),
                ("speech", ComplexOnsetConfig::speech(rate)),
            ] {
                found.push((name, audio.complex_onset_detection(&config).unwrap()));
            }
            let flux = SpectralFluxConfig::complex();
            found.push((
                "flux complex",
                audio.detect_onsets_spectral_flux(&flux).unwrap(),
            ));
            for (name, onsets) in found {
                assert_eq!(onsets.len(), truth.len(), "{name} at {sr} Hz: {onsets:?}");
                for (t, want) in onsets.iter().zip(&truth) {
                    assert!((t - want).abs() < tol, "{name} at {sr} Hz: {onsets:?}");
                }
            }
        }
    }

    /// The complex-domain detectors find the notes of a melody, once each.
    #[test]
    fn complex_detectors_find_every_note() {
        let sr: f64 = 22050.0;
        let onsets: [f64; 6] = [0.25, 0.75, 1.1, 1.6, 2.3, 2.8];
        let freqs = [262.0, 330.0, 392.0, 523.0, 440.0, 349.0];
        let mut data = vec![0.0f64; (3.5 * sr) as usize];
        for (&t0, &f) in onsets.iter().zip(&freqs) {
            let start = (t0 * sr).round() as usize;
            for (j, v) in data[start..]
                .iter_mut()
                .take((1.0 * sr) as usize)
                .enumerate()
            {
                let t = j as f64 / sr;
                let env = (t / 0.005).min(1.0) * (-t / 0.12).exp();
                let w = 2.0 * std::f64::consts::PI * f * t;
                *v += 0.3 * env * (w.sin() + 0.5 * (2.0 * w).sin() + 0.25 * (3.0 * w).sin());
            }
        }
        let audio = AudioSamples::new_mono(Array1::from_vec(data), sample_rate!(22050)).unwrap();
        let rate = sample_rate!(22050);
        let rectified = SpectralFluxConfig::complex();
        let found = [
            audio
                .complex_onset_detection(&ComplexOnsetConfig::default())
                .unwrap(),
            audio
                .complex_onset_detection(&ComplexOnsetConfig::musical(rate))
                .unwrap(),
            audio.detect_onsets_spectral_flux(&rectified).unwrap(),
        ];
        for detected in found {
            assert_eq!(detected.len(), onsets.len(), "detected {detected:?}");
            for (d, t) in detected.iter().zip(&onsets) {
                assert!((d - t).abs() <= 0.03, "detected {detected:?}");
            }
        }
    }

    /// The spectral-flux and energy presets report onsets within a hop of each click; the
    /// peak picker used to pre-emphasise the detection function, which moved every peak to
    /// the first rising frame, 20 to 30 ms early.
    #[test]
    fn presets_report_onsets_on_time() {
        let truth: Vec<f64> = (0..8).map(|k| 0.25 + 0.45 * f64::from(k)).collect();
        for sr in [22_050u32, 44_100, 48_000] {
            let audio = noise_clicks(sr, 4.0, &truth);
            let rate = crate::repr::SampleRate::new(sr).unwrap();
            // One hop of 512 samples: the frame grid limits the precision.
            let tol = 512.0 / f64::from(sr);
            let found = [
                (
                    "flux musical",
                    audio.detect_onsets_spectral_flux(&SpectralFluxConfig::musical(rate)),
                ),
                (
                    "energy musical",
                    audio.detect_onsets(&OnsetDetectionConfig::musical(rate)),
                ),
                (
                    "energy speech",
                    audio.detect_onsets(&OnsetDetectionConfig::speech(rate)),
                ),
                (
                    "energy default",
                    audio.detect_onsets(&OnsetDetectionConfig::default()),
                ),
            ];
            for (name, onsets) in found {
                let onsets = onsets.unwrap();
                assert_eq!(onsets.len(), truth.len(), "{name} at {sr} Hz: {onsets:?}");
                for (t, want) in onsets.iter().zip(&truth) {
                    assert!((t - want).abs() < tol, "{name} at {sr} Hz: {onsets:?}");
                }
            }
        }
    }

    /// The percussive energy preset finds sharp tonal notes as well as clicks: its running
    /// median spans 0.1 s at every rate, longer than an onset's peak in the detection
    /// function. At a fixed 5 frames it spanned 29 ms at 44.1 kHz and removed every peak.
    #[test]
    fn percussive_energy_finds_tonal_notes() {
        let onsets: Vec<f64> = (0..8).map(|k| 0.25 + 0.45 * f64::from(k)).collect();
        for sr in [22_050u32, 44_100, 48_000] {
            let fs = f64::from(sr);
            let mut data = vec![0.0f64; (4.0 * fs) as usize];
            for (k, &t0) in onsets.iter().enumerate() {
                let f = 220.0 * 2f64.powf((k % 5) as f64 / 12.0);
                let start = (t0 * fs) as usize;
                for (j, v) in data[start..]
                    .iter_mut()
                    .take((0.4 * fs) as usize)
                    .enumerate()
                {
                    let t = j as f64 / fs;
                    *v += 0.5
                        * (-t / 0.15).exp()
                        * (1.0 - (-t * fs / 40.0).exp())
                        * (std::f64::consts::TAU * f * t).sin();
                }
            }
            let rate = crate::repr::SampleRate::new(sr).unwrap();
            let audio = AudioSamples::new_mono(Array1::from_vec(data), rate).unwrap();
            let found = audio
                .detect_onsets(&OnsetDetectionConfig::percussive(rate))
                .unwrap();
            assert_eq!(found.len(), onsets.len(), "{sr} Hz: {found:?}");
            for (t, want) in found.iter().zip(&onsets) {
                assert!((t - want).abs() < 0.015, "{sr} Hz: {found:?}");
            }
        }
    }
}
