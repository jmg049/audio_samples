#![allow(unused_imports)]
//! Configuration structs and option enums for the operation traits, gathered in
//! one module: normalisation, fades and padding, channel conversion, resampling
//! quality, IIR and EQ design, dynamics, voice activity detection, peak picking
//! and more. Most are re-exported at the crate root.
//!
//! Structs with numeric bounds have a `validate` method that checks them, and many
//! have presets for common cases, such as
#![cfg_attr(feature = "dynamic-range", doc = r#" [`CompressorConfig::vocal`] and"#)]
#![cfg_attr(
    not(feature = "dynamic-range"),
    doc = r#" `CompressorConfig::vocal` and"#
)]
#![cfg_attr(feature = "vad", doc = r#" [`VadConfig::energy_only`]."#)]
#![cfg_attr(not(feature = "vad"), doc = r#" `VadConfig::energy_only`."#)]
//! [Configuration](crate#configuration) in the crate root describes the `Default`
//! and `librosa()` conventions.
//!
//! ```
//! # #[cfg(feature = "processing")]
//! # {
//! use audio_samples::operations::types::NormalizationConfig;
//!
//! // A preset: peak normalisation to 1.0.
//! let config = NormalizationConfig::<f64>::peak_normalized();
//! assert_eq!(config.target, Some(1.0));
//! # }
//! ```

#[cfg(feature = "processing")]
use crate::traits::StandardSample;

use crate::{AudioSampleError, AudioSampleResult, EnumParseError, ParameterError};
use core::fmt::Display;
use std::num::NonZeroUsize;
use std::str::FromStr;

/// Which end of a buffer to pad when extending audio length.
///
/// Used by padding operations that insert silence or a repeated value at one
/// end of the sample data. Defaults to [`Right`][PadSide::Right] (append).
#[cfg(feature = "editing")]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum PadSide {
    /// Prepend padding before the first sample.
    Left,
    /// Append padding after the last sample.
    #[default]
    Right,
}

#[cfg(feature = "editing")]
impl FromStr for PadSide {
    type Err = crate::AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.to_lowercase().as_str() {
            "left" => Ok(Self::Left),
            "right" => Ok(Self::Right),
            _ => Err(EnumParseError::new("PadSide", s, &["left", "right"]).into()),
        }
    }
}

/// Policy for reducing a multi-channel signal to a single channel for
/// analysis operations that produce one scalar result.
///
/// Analysis operations that reduce a signal to one value (e.g.
#[cfg_attr(
    all(feature = "statistics", feature = "transforms"),
    doc = r#" [`spectral_centroid`] and [`spectral_rolloff`]) take this policy, so the"#
)]
#[cfg_attr(
    not(all(feature = "statistics", feature = "transforms")),
    doc = r#" `spectral_centroid` and `spectral_rolloff`) take this policy, so the"#
)]
/// caller decides explicitly how a multi-channel signal is handled.
///
/// The default is [`Error`][ChannelReduction::Error], which refuses to
/// collapse channels silently.
///
#[cfg_attr(
    all(feature = "statistics", feature = "transforms"),
    doc = r#" [`spectral_centroid`]: crate::AudioStatistics::spectral_centroid"#
)]
#[cfg_attr(
    all(feature = "statistics", feature = "transforms"),
    doc = r#" [`spectral_rolloff`]: crate::AudioStatistics::spectral_rolloff"#
)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
#[non_exhaustive]
pub enum ChannelReduction {
    /// Return an error when the signal has more than one channel.
    #[default]
    Error,
    /// Use the first channel (index 0) and ignore the rest.
    First,
    /// Average the corresponding samples across all channels.
    Average,
    /// Use the channel at the given index (bounds-checked).
    Channel(usize),
}

/// Algorithm used to scale or centre audio sample values.
///
/// Different methods suit different goals. Choose the method that matches your
/// intended output range and tolerance for outliers.
#[cfg(any(feature = "processing", feature = "peak-picking"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum NormalizationMethod {
    /// Min-Max normalisation - scales all values into a caller-specified `[min, max]` range.
    ///
    /// Affine map `x' = min + (x − x_min)(max − min)/(x_max − x_min)`, so the
    /// smallest sample becomes `min` and the largest `max`.
    ///
    /// Good for general level adjustment and ensuring samples stay within a
    /// target amplitude bound. Requires a valid `min` and `max` in the accompanying
    #[cfg_attr(feature = "processing", doc = r#" [`NormalizationConfig`]."#)]
    #[cfg_attr(
        not(feature = "processing"),
        doc = r#" `NormalizationConfig` (requires the `processing` feature)."#
    )]
    #[default]
    MinMax,

    /// Peak normalisation - scales by the maximum absolute value to reach a target peak.
    ///
    /// `x' = target · x / max|x|`.
    ///
    /// Preserves the dynamic shape of the signal while bringing the loudest sample
    /// to a specified level. Requires a valid `target` in the accompanying
    #[cfg_attr(feature = "processing", doc = r#" [`NormalizationConfig`]."#)]
    #[cfg_attr(
        not(feature = "processing"),
        doc = r#" `NormalizationConfig` (requires the `processing` feature)."#
    )]
    Peak,

    /// Mean normalisation - subtracts the mean so the output is centred at zero.
    ///
    /// Removes DC offset without altering relative amplitudes. Equivalent to
    /// zero-mean centering; does not rescale the range.
    Mean,

    /// Median normalisation - subtracts the median so the output is centred at zero.
    ///
    /// The median is the middle value of the sorted samples (the mean of the
    /// two middle values for an even count). More robust than mean
    /// normalisation when the signal contains large outlier values, as the
    /// median is not skewed by extreme samples. Mono audio only.
    Median,

    /// Z-score normalisation - transforms to zero mean and unit variance.
    ///
    /// Useful for statistical comparisons and machine-learning preprocessing where
    /// equal contribution from all features is required.
    ZScore,
}

#[cfg(feature = "processing")]
impl FromStr for NormalizationMethod {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "min_max" | "min-max" | "minmax" => Ok(Self::MinMax),
            "peak" => Ok(Self::Peak),
            "mean" => Ok(Self::Mean),
            "median" => Ok(Self::Median),
            "zscore" | "z_score" | "z-score" => Ok(Self::ZScore),
            _ => Err(EnumParseError::new(
                "NormalizationMethod",
                s,
                &[
                    "min_max", "min-max", "minmax", "peak", "mean", "median", "zscore", "z_score",
                    "z-score",
                ],
            )
            .into()),
        }
    }
}

/// Parameters governing a single call to `normalize`.
///
/// ## Purpose
///
/// Bundles the [`NormalizationMethod`] with the numeric bounds it requires into
/// one type-safe value. This avoids ambiguous argument lists and makes it clear
/// which fields are active for a given method.
///
/// ## Intended Usage
///
/// Construct with one of the provided constructors (`peak`, `min_max`, `mean`,
/// `median`, `zscore`) or use the `f64`-specific presets (`peak_normalized`,
/// `range_normalized`). Pass the resulting value to
/// [`AudioProcessing::normalize`][crate::operations::AudioProcessing::normalize].
///
/// ## Invariants
///
/// - When `method` is [`NormalizationMethod::MinMax`]: `min` and `max` must
///   both be `Some`, and `min < max`.
/// - When `method` is [`NormalizationMethod::Peak`]: `target` must be `Some`
///   and positive.
/// - For `Mean`, `Median`, and `ZScore`: `min`, `max`, and `target` are unused;
///   their values are ignored during processing.
///
/// ## Assumptions
///
/// `T` implements [`StandardSample`], which bounds
/// it to the numeric types supported throughout the crate.
#[cfg(feature = "processing")]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct NormalizationConfig<T>
where
    T: StandardSample,
{
    /// The normalisation algorithm to apply.
    pub method: NormalizationMethod,

    /// Lower bound for [`NormalizationMethod::MinMax`].
    ///
    /// Must be `Some` and less than `max` when `method` is `MinMax`.
    /// Ignored for all other methods.
    pub min: Option<T>,

    /// Upper bound for [`NormalizationMethod::MinMax`].
    ///
    /// Must be `Some` and greater than `min` when `method` is `MinMax`.
    /// Ignored for all other methods.
    pub max: Option<T>,

    /// Target peak amplitude for [`NormalizationMethod::Peak`].
    ///
    /// Must be `Some` and positive when `method` is `Peak`.
    /// Ignored for all other methods.
    pub target: Option<T>,
}

#[cfg(feature = "processing")]
impl<T> NormalizationConfig<T>
where
    T: StandardSample,
{
    /// Creates a peak normalisation configuration targeting `target`.
    ///
    /// # Arguments
    ///
    /// - `target` - the amplitude level that the loudest sample will be scaled to.
    ///   Must be positive for meaningful output.
    ///
    /// # Returns
    ///
    /// A [`NormalizationConfig`] with `method = Peak` and `target = Some(target)`.
    #[inline]
    pub const fn peak(target: T) -> Self {
        Self {
            method: NormalizationMethod::Peak,
            min: None,
            max: None,
            target: Some(target),
        }
    }

    /// Creates a min-max normalisation configuration scaling to `[min, max]`.
    ///
    /// # Arguments
    ///
    /// - `min` - the lower bound of the target amplitude range. Must be less than `max`.\
    /// - `max` - the upper bound of the target amplitude range. Must be greater than `min`.
    ///
    /// # Returns
    ///
    /// A [`NormalizationConfig`] with `method = MinMax`, `min = Some(min)`, and
    /// `max = Some(max)`.
    #[inline]
    pub const fn min_max(min: T, max: T) -> Self {
        Self {
            method: NormalizationMethod::MinMax,
            min: Some(min),
            max: Some(max),
            target: None,
        }
    }

    /// Creates a mean normalisation configuration (zero-mean centering).
    ///
    /// # Returns
    ///
    /// A [`NormalizationConfig`] with `method = Mean`. The `min`, `max`, and `target`
    /// fields are unused and set to `None`.
    #[inline]
    #[must_use]
    pub const fn mean() -> Self {
        Self {
            method: NormalizationMethod::Mean,
            min: None,
            max: None,
            target: None,
        }
    }

    /// Creates a median normalisation configuration (median centering).
    ///
    /// # Returns
    ///
    /// A [`NormalizationConfig`] with `method = Median`. The `min`, `max`, and `target`
    /// fields are unused and set to `None`.
    #[inline]
    #[must_use]
    pub const fn median() -> Self {
        Self {
            method: NormalizationMethod::Median,
            min: None,
            max: None,
            target: None,
        }
    }

    /// Creates a z-score normalisation configuration (zero mean, unit variance).
    ///
    /// # Returns
    ///
    /// A [`NormalizationConfig`] with `method = ZScore`. The `min`, `max`, and `target`
    /// fields are unused and set to `None`.
    #[inline]
    #[must_use]
    pub const fn zscore() -> Self {
        Self {
            method: NormalizationMethod::ZScore,
            min: None,
            max: None,
            target: None,
        }
    }
}

#[cfg(feature = "processing")]
impl NormalizationConfig<f64> {
    /// Peak normalisation that scales to a maximum absolute amplitude of 1.0.
    ///
    /// # Returns
    ///
    /// Equivalent to `NormalizationConfig::<f64>::peak(1.0)`.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "processing")]
    /// # {
    /// use audio_samples::operations::types::NormalizationConfig;
    ///
    /// let config = NormalizationConfig::<f64>::peak_normalized();
    /// assert_eq!(config.target, Some(1.0));
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn peak_normalized() -> Self {
        Self::peak(1.0)
    }

    /// Min-Max normalisation into the `[-1.0, 1.0]` range.
    ///
    /// # Returns
    ///
    /// Equivalent to `NormalizationConfig::<f64>::min_max(-1.0, 1.0)`.
    ///
    /// # Examples
    ///
    /// ```
    /// # #[cfg(feature = "processing")]
    /// # {
    /// use audio_samples::operations::types::NormalizationConfig;
    ///
    /// let config = NormalizationConfig::<f64>::range_normalized();
    /// assert_eq!(config.min, Some(-1.0));
    /// assert_eq!(config.max, Some(1.0));
    /// # }
    /// ```
    #[inline]
    #[must_use]
    pub const fn range_normalized() -> Self {
        Self::min_max(-1.0, 1.0)
    }
}

/// Shape of the gain envelope applied during a fade-in or fade-out.
///
/// Each variant is a gain function `g(p)` of the fade position `p ∈ [0, 1]`,
/// where `p = 0` is the silent end of the fade and `p = 1` the full-level end:
/// a fade-in runs `p` from 0 up towards 1, a fade-out runs it from 1 down
/// towards 0. All curves have `g(0) = 0` and `g(1) = 1`; none of them is
/// linear in dB. The default is [`Linear`][FadeCurve::Linear].
#[cfg(feature = "editing")]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum FadeCurve {
    /// `g(p) = p`: gain changes at a constant rate from start to end.
    ///
    /// Simple and predictable, but can sound abrupt at the endpoints because
    /// there is no gradual onset or release.
    #[default]
    Linear,

    /// Quadratic gain `g(p) = p²` (despite the name, not an exponential).
    ///
    /// A fade-in starts slowly and finishes quickly; a fade-out drops
    /// quickly at first and then tails off slowly towards silence.
    Exponential,

    /// Logarithmic gain `g(p) = log₂(1 + p)`.
    ///
    /// A fade-in rises quickly at first and then levels off; a fade-out stays
    /// near full level for longer and then drops quickly at the end. Roughly
    /// the mirror image of [`Exponential`][FadeCurve::Exponential].
    Logarithmic,

    /// S-shaped gain curve with zero first derivative at both endpoints.
    ///
    /// `g(p) = 3p² − 2p³` (cubic Hermite "smoothstep"). Starts and ends
    /// smoothly, with no abrupt change of slope at either end of the fade.
    SmoothStep,
}

#[cfg(feature = "editing")]
const FADE_CURVE_NAMES: &[&str] = &[
    "linear",
    "exp",
    "exponential",
    "log",
    "logarithmic",
    "smooth",
    "smoothstep",
];

#[cfg(feature = "editing")]
impl FromStr for FadeCurve {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        if s.is_empty() {
            return Err(EnumParseError::new("FadeCurve", s, FADE_CURVE_NAMES).into());
        }

        let normalised = s.trim();
        match normalised.to_lowercase().as_str() {
            "linear" => Ok(Self::Linear),
            "exp" | "exponential" => Ok(Self::Exponential),
            "log" | "logarithmic" => Ok(Self::Logarithmic),
            "smooth" | "smoothstep" => Ok(Self::SmoothStep),
            _ => Err(EnumParseError::new("FadeCurve", s, FADE_CURVE_NAMES).into()),
        }
    }
}

/// Algorithm for collapsing a multi-channel signal to a single mono channel.
///
/// Select the variant that best matches the intended perceptual result.
/// [`Average`][MonoConversionMethod::Average] is the default and suits general
/// downmix scenarios. Use [`Weighted`][MonoConversionMethod::Weighted] when
/// channels carry unequal acoustic importance.
#[cfg(feature = "channels")]
#[derive(Default, Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum MonoConversionMethod {
    /// Mix all channels to mono with equal weight.
    ///
    /// Each output sample is the arithmetic mean across all input channels.
    #[default]
    Average,

    /// Use only the left channel (channel index 0).
    ///
    /// Appropriate for stereo input when only left content is needed.
    Left,

    /// Use only the right channel (channel index 1).
    ///
    /// Appropriate for stereo input when only right content is needed.
    Right,

    /// Mix channels using per-channel gain weights.
    ///
    /// The inner `Vec<f64>` must contain one weight per channel. Weights need
    /// not sum to 1.0; they are applied as linear gain multipliers and the
    /// resulting values are summed. Mismatched length behaviour is
    /// implementation-defined.
    Weighted(Vec<f64>),

    /// Use the center channel when present; fall back to averaging L/R otherwise.
    ///
    /// For 5.1 and similar multichannel formats where a discrete center channel
    /// (typically index 2) carries dialogue or lead content.
    Center,
}

/// Algorithm for expanding a mono signal into a two-channel stereo pair.
///
/// Defaults to [`Duplicate`][StereoConversionMethod::Duplicate], which produces
/// a centred mono-compatible stereo signal.
#[cfg(feature = "channels")]
#[derive(Default, Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum StereoConversionMethod {
    /// Copy the mono signal identically to both left and right channels.
    ///
    /// The result is a centred, mono-compatible stereo signal.
    #[default]
    Duplicate,

    /// Pan the mono signal to a specific stereo position.
    ///
    /// The inner `f64` encodes the pan position: `-1.0` = hard left,
    /// `0.0` = centre, `1.0` = hard right. Values outside `[-1.0, 1.0]`
    /// have implementation-defined behaviour.
    Pan(f64),

    /// Route the mono signal to the left channel; fill the right with silence.
    ///
    /// Multi-channel input: channel 0 is extracted as a mono signal.
    Left,

    /// Route the mono signal to the right channel; fill the left with silence.
    ///
    /// Multi-channel input: channel 1 is extracted as a mono signal.
    Right,
}

/// Algorithm used by the Voice Activity Detector to classify frames.
///
/// Each method makes different trade-offs between simplicity, computational cost,
/// and robustness to noise. [`Energy`][VadMethod::Energy] is the default and
/// suits clean or lightly noisy speech. [`Combined`][VadMethod::Combined]
/// additionally rejects loud frames whose zero-crossing rate is outside the
/// speech range (hum, pure low tones, broadband noise). The per-frame
/// features are defined in the [`vad`](crate::operations::vad) module docs.
#[cfg(feature = "vad")]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VadMethod {
    /// RMS energy threshold detection.
    ///
    /// A frame is classified as speech when its RMS level
    /// `20·log10(RMS)` (dBFS, RMS of samples in `[-1, 1]`) is at least
    /// [`VadConfig::energy_threshold_db`]. Fast and reliable for clean audio;
    /// sensitive to background noise.
    #[default]
    Energy,

    /// Zero-crossing rate (ZCR) detection.
    ///
    /// A frame is classified as speech when its ZCR (sign changes divided by
    /// `frame_size − 1`, i.e. crossings per sample; ≈ 2f/f_s for a sinusoid of
    /// frequency f) lies in [`VadConfig::zcr_min`]..=[`VadConfig::zcr_max`].
    /// Energy is ignored, so silence with low-level noise can be classified as
    /// speech.
    ZeroCrossing,

    /// Combined energy and zero-crossing rate detection.
    ///
    /// Both the energy threshold and the ZCR window must be satisfied for a
    /// frame to be classified as speech. Reduces false positives from either
    /// method alone, but rejects loud signals whose dominant frequency is
    /// below `zcr_min·f_s/2` Hz (e.g. a 220 Hz sine at 44.1 kHz with the
    /// default `zcr_min = 0.02`).
    Combined,

    /// Energy threshold and speech-band energy ratio detection.
    ///
    /// A frame is classified as speech when its RMS level is at least
    /// [`VadConfig::energy_threshold_db`] and at least the fraction
    /// [`VadConfig::spectral_ratio_threshold`] of its energy (Hann window, real
    /// FFT of length `frame_size`) lies between
    /// [`VadConfig::speech_band_low_hz`] and [`VadConfig::speech_band_high_hz`].
    /// Rejects loud broadband noise, hum and hiss that pass the energy test,
    /// and unvoiced fricatives, whose energy lies mostly above the band.
    Spectral,
}

#[cfg(feature = "vad")]
impl FromStr for VadMethod {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "energy" | "rms" => Ok(Self::Energy),
            "zero_crossing" | "zero-crossing" | "zcr" => Ok(Self::ZeroCrossing),
            "combined" | "energy_zcr" | "energy-zcr" => Ok(Self::Combined),
            "spectral" | "spectrum" => Ok(Self::Spectral),
            _ => Err(EnumParseError::new(
                "VadMethod",
                s,
                &[
                    "energy",
                    "rms",
                    "zero_crossing",
                    "zero-crossing",
                    "zcr",
                    "combined",
                    "energy_zcr",
                    "energy-zcr",
                    "spectral",
                    "spectrum",
                ],
            )
            .into()),
        }
    }
}

/// How to derive a single activity decision from a multi-channel signal.
///
/// Applies only when the input has more than one channel. For mono input this
/// setting has no effect. Defaults to
/// [`AverageToMono`][VadChannelPolicy::AverageToMono].
#[cfg(feature = "vad")]
#[derive(Default, Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum VadChannelPolicy {
    /// Average all channels to mono before running VAD.
    ///
    /// Cheapest option; produces one activity mask independent of channel
    /// count.
    #[default]
    AverageToMono,

    /// Run VAD on every channel independently; output `true` if any is active.
    ///
    /// Use when voice may appear on any single channel (e.g. a microphone
    /// array where only some elements pick up speech).
    AnyChannel,

    /// Run VAD on every channel independently; output `true` only if all are active.
    ///
    /// Use when corroborated activity across all channels is required before
    /// classifying a frame as speech.
    AllChannels,

    /// Run VAD on only the specified channel index.
    ///
    /// The inner `usize` is the zero-based channel index. Behaviour when the
    /// index exceeds the actual channel count is implementation-defined.
    Channel(usize),
}

/// Full configuration for Voice Activity Detection.
///
/// ## Purpose
///
/// Controls every aspect of the frame-based VAD pipeline: the detection algorithm,
/// framing parameters, per-method thresholds, temporal smoothing, and multi-channel
/// handling.
///
/// ## Intended Usage
///
/// Use [`VadConfig::energy_only`] for a quick, energy-threshold VAD; use the
/// [`Default`] impl for a balanced starting point; or build a fully custom
/// configuration with [`VadConfig::new`]. Call [`validate`][VadConfig::validate]
/// before passing to a VAD function to catch invalid parameter combinations.
///
/// ## Invariants
///
/// - `hop_size` must be ≤ `frame_size`.
/// - `0.0 ≤ zcr_min ≤ zcr_max ≤ 1.0`.
/// - `0.0 < speech_band_low_hz < speech_band_high_hz`.
/// - `0.0 ≤ spectral_ratio_threshold ≤ 1.0`.
///
/// ## Assumptions
///
/// Threshold fields that are not relevant to the chosen [`VadMethod`] are
/// silently ignored during processing (e.g. `zcr_*` fields have no effect when
/// `method` is [`VadMethod::Energy`]).
#[cfg(feature = "vad")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct VadConfig {
    /// VAD method to use.
    pub method: VadMethod,
    /// Frame size in samples.
    pub frame_size: NonZeroUsize,
    /// Hop size in samples (frame step).
    pub hop_size: NonZeroUsize,
    /// Whether to include a final partial frame (zero-padded).
    pub pad_end: bool,
    /// Policy for multi-channel audio.
    pub channel_policy: VadChannelPolicy,

    /// Energy threshold in dBFS, applied to the frame RMS level
    /// `20·log10(RMS)` with samples scaled to `[-1, 1]` (a full-scale sine is
    /// −3.01 dBFS). Typical values: `-60.0` (very sensitive) to `-30.0`.
    pub energy_threshold_db: f64,
    /// Minimum acceptable zero crossing rate (ZCR), expressed as crossings per sample in `[0, 1]`
    /// (sign changes / (`frame_size` − 1); a sinusoid of frequency f gives ≈ 2f/f_s).
    pub zcr_min: f64,
    /// Maximum acceptable zero crossing rate (ZCR), expressed as crossings per sample in `[0, 1]`.
    pub zcr_max: f64,

    /// Minimum number of consecutive speech frames to keep a speech region.
    pub min_speech_frames: usize,
    /// Minimum number of consecutive non-speech frames to keep a silence region.
    /// Shorter silence gaps are filled as speech.
    pub min_silence_frames: usize,
    /// Hangover in frames: after the last active frame, this many following
    /// frames are also marked active. Minimum 1, so hangover cannot be disabled.
    pub hangover_frames: NonZeroUsize,
    /// Majority-vote smoothing window in frames (1 = no smoothing).
    pub smooth_frames: NonZeroUsize,

    /// Lower edge of the speech band in Hz, used by [`VadMethod::Spectral`].
    /// FFT bins at or above it count towards the band.
    pub speech_band_low_hz: f64,
    /// Upper edge of the speech band in Hz, used by [`VadMethod::Spectral`].
    /// FFT bins at or below it count towards the band; it must not exceed the
    /// Nyquist frequency of the audio.
    pub speech_band_high_hz: f64,
    /// Minimum fraction, in `[0, 1]`, of a frame's energy inside the speech
    /// band for [`VadMethod::Spectral`] to classify it as speech.
    pub spectral_ratio_threshold: f64,
}

#[cfg(feature = "vad")]
impl VadConfig {
    /// Creates a VAD configuration with every parameter specified explicitly.
    ///
    /// Prefer the [`Default`] impl or [`energy_only`][VadConfig::energy_only] for
    /// typical use cases. Use this constructor only when full control over every
    /// parameter is required.
    ///
    /// # Arguments
    ///
    /// - `method` - detection algorithm.\
    /// - `frame_size` - analysis window length in samples.\
    /// - `hop_size` - step between consecutive frames; must be ≤ `frame_size`.\
    /// - `pad_end` - whether to include a final zero-padded partial frame.\
    /// - `channel_policy` - how to derive activity from multi-channel input.\
    /// - `energy_threshold_db` - RMS threshold in dBFS; typical range `[-60.0, -20.0]`.\
    /// - `zcr_min` - minimum zero-crossing rate for voiced activity; in `[0.0, 1.0]`.\
    /// - `zcr_max` - maximum zero-crossing rate for voiced activity; in `[zcr_min, 1.0]`.\
    /// - `min_speech_frames` - minimum consecutive speech frames to confirm a region.\
    /// - `min_silence_frames` - minimum consecutive silence frames to close a region.\
    /// - `hangover_frames` - frames to remain "active" after energy drops below threshold.\
    /// - `smooth_frames` - majority-vote window size; `1` disables smoothing.\
    /// - `speech_band_low_hz` - lower edge of the speech band in Hz (`Spectral` method).\
    /// - `speech_band_high_hz` - upper edge of the speech band in Hz; at most the Nyquist
    ///   frequency of the audio (`Spectral` method).\
    /// - `spectral_ratio_threshold` - minimum in-band energy fraction; in `[0.0, 1.0]`
    ///   (`Spectral` method).
    ///
    /// # Returns
    ///
    /// A [`VadConfig`] with all fields set as provided. Use
    /// [`validate`][VadConfig::validate] to check constraints before use.
    #[inline]
    #[must_use]
    pub const fn new(
        method: VadMethod,
        frame_size: NonZeroUsize,
        hop_size: NonZeroUsize,
        pad_end: bool,
        channel_policy: VadChannelPolicy,
        energy_threshold_db: f64,
        zcr_min: f64,
        zcr_max: f64,
        min_speech_frames: usize,
        min_silence_frames: usize,
        hangover_frames: NonZeroUsize,
        smooth_frames: NonZeroUsize,
        speech_band_low_hz: f64,
        speech_band_high_hz: f64,
        spectral_ratio_threshold: f64,
    ) -> Self {
        Self {
            method,
            frame_size,
            hop_size,
            pad_end,
            channel_policy,
            energy_threshold_db,
            zcr_min,
            zcr_max,
            min_speech_frames,
            min_silence_frames,
            hangover_frames,
            smooth_frames,
            speech_band_low_hz,
            speech_band_high_hz,
            spectral_ratio_threshold,
        }
    }

    /// Creates a VAD configuration using only energy-based (RMS) detection.
    ///
    /// All parameters are taken from the [`Default`] impl; only `method` is
    /// overridden to [`VadMethod::Energy`]. This is the simplest and fastest
    /// configuration and works well for clean or lightly noisy speech.
    ///
    /// # Returns
    ///
    /// A [`VadConfig`] identical to `Default::default()` except that `method` is
    /// `VadMethod::Energy`.
    #[inline]
    #[must_use]
    pub fn energy_only() -> Self {
        Self {
            method: VadMethod::Energy,
            ..Default::default()
        }
    }

    /// Validates all parameter constraints.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all constraints are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] describing the
    /// first violated constraint:
    ///
    /// - `hop_size` ≤ `frame_size`
    /// - `0.0 ≤ zcr_min ≤ zcr_max ≤ 1.0`
    /// - `0.0 < speech_band_low_hz < speech_band_high_hz`
    /// - `0.0 ≤ spectral_ratio_threshold ≤ 1.0`
    #[inline]
    pub fn validate(self) -> AudioSampleResult<Self> {
        if self.hop_size > self.frame_size {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "hop_size",
                format!(
                    "hop_size {} is larger than frame_size {}; use a hop no larger than the frame",
                    self.hop_size, self.frame_size
                ),
            )));
        }
        if !(0.0..=1.0).contains(&self.zcr_min)
            || !(0.0..=1.0).contains(&self.zcr_max)
            || self.zcr_min > self.zcr_max
        {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "zcr_min/zcr_max",
                format!(
                    "got zcr_min {} and zcr_max {}; they must satisfy 0 <= zcr_min <= zcr_max <= 1",
                    self.zcr_min, self.zcr_max
                ),
            )));
        }
        if !self.speech_band_low_hz.is_finite()
            || !self.speech_band_high_hz.is_finite()
            || self.speech_band_low_hz <= 0.0
            || self.speech_band_low_hz >= self.speech_band_high_hz
        {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "speech_band_low_hz/speech_band_high_hz",
                format!(
                    "got {} Hz to {} Hz; the band must satisfy 0 < low < high",
                    self.speech_band_low_hz, self.speech_band_high_hz
                ),
            )));
        }
        if !(0.0..=1.0).contains(&self.spectral_ratio_threshold) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "spectral_ratio_threshold",
                self.spectral_ratio_threshold,
                0.0,
                1.0,
                "the threshold is a fraction of the frame energy",
            )));
        }

        Ok(self)
    }

    /// Returns a copy of `self` with the specified `method`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_method(self, method: VadMethod) -> Self {
        Self { method, ..self }
    }

    /// Returns a copy of `self` with the specified `frame_size`.
    ///
    /// Other fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `frame_size` is less than the current `hop_size`.
    #[inline]
    pub fn with_frame_size(self, frame_size: NonZeroUsize) -> AudioSampleResult<Self> {
        let updated = Self { frame_size, ..self };
        if updated.hop_size > updated.frame_size {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "frame_size",
                format!(
                    "frame_size {} is smaller than hop_size {}; use a frame at least as long as the hop",
                    updated.frame_size, updated.hop_size
                ),
            )));
        }
        Ok(updated)
    }

    /// Returns a copy of `self` with the specified `hop_size`.
    ///
    /// Other fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `hop_size` is greater than the current `frame_size`.
    #[inline]
    pub fn with_hop_size(self, hop_size: NonZeroUsize) -> AudioSampleResult<Self> {
        let updated = Self { hop_size, ..self };
        if updated.hop_size > updated.frame_size {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "hop_size",
                format!(
                    "hop_size {} is larger than frame_size {}; use a hop no larger than the frame",
                    updated.hop_size, updated.frame_size
                ),
            )));
        }
        Ok(updated)
    }

    /// Returns a copy of `self` with the specified `pad_end`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_pad_end(self, pad_end: bool) -> Self {
        Self { pad_end, ..self }
    }

    /// Returns a copy of `self` with the specified `channel_policy`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_channel_policy(self, channel_policy: VadChannelPolicy) -> Self {
        Self {
            channel_policy,
            ..self
        }
    }

    /// Returns a copy of `self` with the specified `energy_threshold_db`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_energy_threshold_db(self, energy_threshold_db: f64) -> Self {
        Self {
            energy_threshold_db,
            ..self
        }
    }

    /// Returns a copy of `self` with the specified `zcr_min`.
    ///
    /// Other fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `zcr_min` is not in the range `[0.0, 1.0]` or is greater than the current `zcr_max`.
    #[inline]
    pub fn with_zcr_min(self, zcr_min: f64) -> AudioSampleResult<Self> {
        let updated = Self { zcr_min, ..self };
        if !(0.0..=1.0).contains(&updated.zcr_min) || updated.zcr_min > updated.zcr_max {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "zcr_min",
                format!(
                    "got zcr_min {} and zcr_max {}; they must satisfy 0 <= zcr_min <= zcr_max <= 1",
                    updated.zcr_min, updated.zcr_max
                ),
            )));
        }
        Ok(updated)
    }

    /// Returns a copy of `self` with the specified `zcr_max`.
    ///
    /// Other fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `zcr_max` is not in the range `[0.0, 1.0]` or is less than the current `zcr_min`.
    #[inline]
    pub fn with_zcr_max(self, zcr_max: f64) -> AudioSampleResult<Self> {
        let updated = Self { zcr_max, ..self };
        if !(0.0..=1.0).contains(&updated.zcr_max) || updated.zcr_min > updated.zcr_max {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "zcr_max",
                format!(
                    "got zcr_min {} and zcr_max {}; they must satisfy 0 <= zcr_min <= zcr_max <= 1",
                    updated.zcr_min, updated.zcr_max
                ),
            )));
        }
        Ok(updated)
    }

    /// Returns a copy of `self` with the specified `min_speech_frames`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_min_speech_frames(self, min_speech_frames: usize) -> Self {
        Self {
            min_speech_frames,
            ..self
        }
    }

    /// Returns a copy of `self` with the specified `min_silence_frames`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_min_silence_frames(self, min_silence_frames: usize) -> Self {
        Self {
            min_silence_frames,
            ..self
        }
    }

    /// Returns a copy of `self` with the specified `hangover_frames`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_hangover_frames(self, hangover_frames: NonZeroUsize) -> Self {
        Self {
            hangover_frames,
            ..self
        }
    }

    /// Returns a copy of `self` with the specified `smooth_frames`.
    ///
    /// Other fields are unchanged.
    #[inline]
    #[must_use]
    pub const fn with_smooth_frames(self, smooth_frames: NonZeroUsize) -> Self {
        Self {
            smooth_frames,
            ..self
        }
    }

    /// Returns a copy of `self` with the specified `speech_band_low_hz`.
    ///
    /// Other fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `speech_band_low_hz` is not positive or is not less than the current `speech_band_high_hz`.
    #[inline]
    pub fn with_speech_band_low_hz(self, speech_band_low_hz: f64) -> AudioSampleResult<Self> {
        let updated = Self {
            speech_band_low_hz,
            ..self
        };
        if !updated.speech_band_low_hz.is_finite()
            || updated.speech_band_low_hz <= 0.0
            || updated.speech_band_low_hz >= updated.speech_band_high_hz
        {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "speech_band_low_hz",
                format!(
                    "got {} Hz to {} Hz; the band must satisfy 0 < low < high",
                    updated.speech_band_low_hz, updated.speech_band_high_hz
                ),
            )));
        }
        Ok(updated)
    }

    /// Returns a copy of `self` with the specified `speech_band_high_hz`.
    ///
    /// Other fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `speech_band_high_hz` is not positive or is not greater than the current `speech_band_low_hz`.
    #[inline]
    pub fn with_speech_band_high_hz(self, speech_band_high_hz: f64) -> AudioSampleResult<Self> {
        let updated = Self {
            speech_band_high_hz,
            ..self
        };
        if !updated.speech_band_high_hz.is_finite()
            || updated.speech_band_high_hz <= 0.0
            || updated.speech_band_low_hz >= updated.speech_band_high_hz
        {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "speech_band_high_hz",
                format!(
                    "got {} Hz to {} Hz; the band must satisfy 0 < low < high",
                    updated.speech_band_low_hz, updated.speech_band_high_hz
                ),
            )));
        }
        Ok(updated)
    }

    /// Returns a copy of `self` with the specified `spectral_ratio_threshold`.
    ///
    /// Other fields are unchanged.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `spectral_ratio_threshold` is not in the range `[0.0, 1.0]`.
    #[inline]
    pub fn with_spectral_ratio_threshold(
        self,
        spectral_ratio_threshold: f64,
    ) -> AudioSampleResult<Self> {
        let updated = Self {
            spectral_ratio_threshold,
            ..self
        };
        if !(0.0..=1.0).contains(&updated.spectral_ratio_threshold) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "spectral_ratio_threshold",
                updated.spectral_ratio_threshold,
                0.0,
                1.0,
                "the threshold is a fraction of the frame energy",
            )));
        }
        Ok(updated)
    }
}

#[cfg(feature = "vad")]
impl Default for VadConfig {
    fn default() -> Self {
        Self::new(
            VadMethod::Energy,
            crate::nzu!(1024),
            crate::nzu!(512),
            true,
            VadChannelPolicy::AverageToMono,
            -40.0,          // energy threshold in dBFS
            0.02,           // zcr_min
            0.3,            // zcr_max
            3,              // min_speech_frames
            5,              // min_silence_frames
            crate::nzu!(2), // hangover_frames
            crate::nzu!(5), // smooth_frames
            300.0,          // speech_band_low_hz
            3400.0,         // speech_band_high_hz
            0.6,            // spectral_ratio_threshold
        )
    }
}

/// Discrete quality levels for resampling operations.
///
/// Higher quality levels trade increased computational cost for improved
/// anti-aliasing and flatter passband response. See the
/// [`crate::resampling`] module docs for the algorithms.
///
/// Note: the default is `Fast`, whose downsampling filter is short (pass band
/// to 0.80 · Nyquist, 70 dB) and whose upsampling is linear interpolation;
/// choose `Medium` or `High` for analysis or listening, `VeryHigh` for the
/// widest passband and deepest stopband.
#[cfg(feature = "resampling")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
#[non_exhaustive]
pub enum ResamplingQuality {
    /// Fast but lower quality resampling: linear interpolation when
    /// upsampling (images are not suppressed), a short anti-aliasing
    /// windowed-sinc filter (passband 0.80 · Nyquist, 70 dB stopband) when
    /// downsampling.
    #[default]
    Fast,
    /// Balanced speed and quality: windowed sinc, passband 0.90 · Nyquist,
    /// 100 dB stopband.
    Medium,
    /// High quality: windowed sinc, passband 0.913 · Nyquist, 125 dB
    /// stopband.
    High,
    /// Very high quality: windowed sinc, 185 dB stopband (a ripple below
    /// 1e-9), passband 0.95 · Nyquist for decimation by a power of two, 0.98
    /// for other ratios whose terms have no prime factor above 7 and 0.996
    /// for the rest (pitch shifts and other awkward ratios).
    /// With `f32` samples the result is limited by `f32` rounding (about
    /// -140 dB) rather than by the filter.
    VeryHigh,
}

#[cfg(feature = "resampling")]
impl Display for ResamplingQuality {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Fast => "fast",
            Self::Medium => "medium",
            Self::High => "high",
            Self::VeryHigh => "very_high",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "resampling")]
impl FromStr for ResamplingQuality {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "fast" | "low" => Ok(Self::Fast),
            "medium" | "med" | "balanced" => Ok(Self::Medium),
            "high" | "best" => Ok(Self::High),
            "very_high" | "veryhigh" | "very-high" | "vhq" => Ok(Self::VeryHigh),
            _ => Err(EnumParseError::new(
                "ResamplingQuality",
                s,
                &[
                    "fast",
                    "low",
                    "medium",
                    "med",
                    "balanced",
                    "high",
                    "best",
                    "very_high",
                    "vhq",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "resampling")]
impl TryFrom<&str> for ResamplingQuality {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Scaling methods for spectrogram magnitude and frequency representations.
///
/// Different scaling approaches expose different structure in spectral content
/// and are appropriate for different analysis and visualisation tasks.
#[cfg(feature = "transforms")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum SpectrogramScale {
    /// Linear power scale.
    ///
    /// Preserves absolute magnitude relationships and is most appropriate
    /// for quantitative analysis and energy measurements.
    #[default]
    Linear,

    /// Logarithmic (decibel) magnitude scale.
    ///
    /// Compresses dynamic range to improve visualisation of low-energy
    /// components alongside strong spectral peaks.
    ///
    /// Note: The exact reference level and floor behaviour are implementation
    /// details and should not be relied upon for semantic correctness.
    Log,

    /// Mel-frequency scale.
    ///
    /// Applies a perceptually motivated nonlinear mapping of frequency
    /// designed to better approximate human auditory resolution.
    Mel,
}

#[cfg(feature = "transforms")]
impl Display for SpectrogramScale {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Linear => "linear",
            Self::Log => "log",
            Self::Mel => "mel",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "transforms")]
impl FromStr for SpectrogramScale {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            // Linear
            "linear" | "lin" => Ok(Self::Linear),

            // Logarithmic / dB
            "log" | "logarithmic" | "db" | "decibel" => Ok(Self::Log),

            // Mel
            "mel" | "mel-scale" | "melscale" => Ok(Self::Mel),

            _ => Err(EnumParseError::new(
                "SpectrogramScale",
                s,
                &["linear", "lin", "log", "db", "decibel", "mel", "mel-scale"],
            )
            .into()),
        }
    }
}

#[cfg(feature = "transforms")]
impl TryFrom<&str> for SpectrogramScale {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Pitch detection algorithm selection.
///
/// Different algorithms trade off accuracy, robustness to noise and
/// inharmonicity, latency, and computational cost when estimating the
/// fundamental frequency of a signal.
#[cfg(feature = "pitch-analysis")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum PitchDetectionMethod {
    /// YIN pitch detection algorithm (de Cheveigné & Kawahara, 2002).
    ///
    /// Cumulative mean normalised difference, absolute threshold and
    /// parabolic interpolation (sub-sample period). Robust and accurate for
    /// both speech and musical signals, at moderate computational cost.
    #[default]
    Yin,

    /// Autocorrelation-based pitch detection.
    ///
    /// Argmax of the raw autocorrelation over integer lags (no interpolation).
    /// Simple and fast, but sensitive to noise and octave errors for
    /// complex or weakly periodic signals.
    Autocorrelation,

    /// Cepstral pitch detection. **Not implemented.**
    ///
    /// Reserved for a cepstrum-based detector (peak of the real cepstrum
    /// `IFFT(log|X|)` in the quefrency range of the expected period).
    /// [`track_pitch`](crate::operations::traits::AudioPitchAnalysis::track_pitch)
    /// currently returns [`AudioSampleError::Parameter`]
    /// for this variant.
    Cepstrum,

    /// Harmonic Product Spectrum (HPS).
    ///
    /// Multiplies the magnitude spectrum with its copies compressed by 2, 3,
    /// 4 and 5, so that the product peaks at the fundamental of a harmonic
    /// tone. Needs no minimum frame length beyond a few periods, but can pick
    /// an octave error when the fundamental is weak. See
    /// [`hps_pitch_detection`](crate::operations::pitch_analysis::hps_pitch_detection).
    HarmonicProduct,
}

#[cfg(feature = "pitch-analysis")]
impl Display for PitchDetectionMethod {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Yin => "yin",
            Self::Autocorrelation => "autocorrelation",
            Self::Cepstrum => "cepstrum",
            Self::HarmonicProduct => "harmonic_product",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "pitch-analysis")]
impl FromStr for PitchDetectionMethod {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            // YIN
            "yin" => Ok(Self::Yin),

            // Autocorrelation
            "autocorrelation" | "auto" | "acf" => Ok(Self::Autocorrelation),

            // Cepstrum
            "cepstrum" | "cep" => Ok(Self::Cepstrum),

            // Harmonic Product Spectrum
            "harmonic_product" | "harmonic-product" | "hps" | "harmonic" => {
                Ok(Self::HarmonicProduct)
            }

            _ => Err(EnumParseError::new(
                "PitchDetectionMethod",
                s,
                &[
                    "yin",
                    "autocorrelation",
                    "acf",
                    "cepstrum",
                    "cep",
                    "harmonic_product",
                    "hps",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "pitch-analysis")]
impl TryFrom<&str> for PitchDetectionMethod {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// IIR filter family selection for digital signal processing.
///
/// IIR (Infinite Impulse Response) filters provide efficient recursive
/// implementations with feedback, typically achieving sharper transition
/// bands than FIR filters for a given computational budget.
#[cfg(feature = "iir-filtering")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum IirFilterType {
    /// Butterworth filter.
    ///
    /// Exhibits a maximally flat passband with monotonic magnitude response
    /// and no ripple. Provides smooth behaviour and predictable phase
    /// characteristics at the cost of wider transition bands.
    #[default]
    Butterworth,

    /// Chebyshev Type I filter.
    ///
    /// Introduces controlled ripple in the passband to achieve a sharper
    /// transition region than Butterworth designs.
    ChebyshevI,

    /// Chebyshev Type II filter.
    ///
    /// Introduces ripple in the stopband while preserving a monotonic
    /// passband response, allowing sharper transitions than Butterworth.
    ChebyshevII,

    /// Elliptic (Cauer) filter.
    ///
    /// Introduces ripple in both passband and stopband, yielding the
    /// steepest transition region for a given filter order.
    Elliptic,

    /// Bessel (Bessel-Thomson) filter.
    ///
    /// Exhibits a maximally flat group delay (approximately linear phase) in
    /// the passband, preserving wave shape at the cost of a gentle, monotonic
    /// magnitude roll-off. The analog prototype is normalised so that the
    /// magnitude response is -3 dB at ω = 1 rad/s.
    Bessel,
}

#[cfg(feature = "iir-filtering")]
impl Display for IirFilterType {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Butterworth => "butterworth",
            Self::ChebyshevI => "chebyshev1",
            Self::ChebyshevII => "chebyshev2",
            Self::Elliptic => "elliptic",
            Self::Bessel => "bessel",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "iir-filtering")]
impl FromStr for IirFilterType {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            // Butterworth
            "butterworth" | "butter" | "bw" => Ok(Self::Butterworth),
            "chebyshev1" | "cheby1" | "chebyshev_i" | "chebyshev-i" => Ok(Self::ChebyshevI),
            "chebyshev2" | "cheby2" | "chebyshev_ii" | "chebyshev-ii" => Ok(Self::ChebyshevII),
            "elliptic" | "cauer" | "ellip" => Ok(Self::Elliptic),
            "bessel" | "bessel-thomson" | "thomson" => Ok(Self::Bessel),
            _ => Err(EnumParseError::new(
                "IirFilterType",
                s,
                &[
                    "butterworth",
                    "chebyshev1",
                    "chebyshev2",
                    "elliptic",
                    "cauer",
                    "bessel",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "iir-filtering")]
impl TryFrom<&str> for IirFilterType {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Filter response characteristics.
///
/// Defines the qualitative frequency response shape of a filter.
#[cfg(feature = "iir-filtering")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum FilterResponse {
    /// Low-pass filter.
    ///
    /// Attenuates frequencies above the cutoff frequency while preserving
    /// lower-frequency components.
    #[default]
    LowPass,

    /// High-pass filter.
    ///
    /// Attenuates frequencies below the cutoff frequency while preserving
    /// higher-frequency components.
    HighPass,

    /// Band-pass filter.
    ///
    /// Preserves frequencies within a specified band while attenuating
    /// frequencies outside that range.
    BandPass,

    /// Band-stop (notch) filter.
    ///
    /// Attenuates frequencies within a specified band while preserving
    /// frequencies outside that range.
    BandStop,
}

#[cfg(feature = "iir-filtering")]
impl Display for FilterResponse {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::LowPass => "lowpass",
            Self::HighPass => "highpass",
            Self::BandPass => "bandpass",
            Self::BandStop => "bandstop",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "iir-filtering")]
impl FromStr for FilterResponse {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "lowpass" | "low-pass" | "lp" => Ok(Self::LowPass),
            "highpass" | "high-pass" | "hp" => Ok(Self::HighPass),
            "bandpass" | "band-pass" | "bp" => Ok(Self::BandPass),
            "bandstop" | "band-stop" | "bs" | "notch" => Ok(Self::BandStop),

            _ => Err(EnumParseError::new(
                "FilterResponse",
                s,
                &[
                    "lowpass", "highpass", "bandpass", "bandstop", "lp", "hp", "bp", "bs",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "iir-filtering")]
impl TryFrom<&str> for FilterResponse {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Frequency normalisation of the Bessel (Bessel-Thomson) analog prototype.
#[cfg(feature = "iir-filtering")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum BesselNorm {
    /// The magnitude response is -3 dB at the cutoff frequency. This is the
    /// crate default.
    #[default]
    Magnitude,
    /// The phase response is half its asymptotic value at the cutoff
    /// frequency, so the high-frequency asymptote matches a Butterworth filter
    /// of the same order.
    Phase,
    /// The group delay in the passband is `1 / (2π·cutoff)` seconds.
    Delay,
}

#[cfg(feature = "iir-filtering")]
impl Display for BesselNorm {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.write_str(match self {
            Self::Magnitude => "mag",
            Self::Phase => "phase",
            Self::Delay => "delay",
        })
    }
}

#[cfg(feature = "iir-filtering")]
impl FromStr for BesselNorm {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mag" | "magnitude" => Ok(Self::Magnitude),
            "phase" => Ok(Self::Phase),
            "delay" => Ok(Self::Delay),
            _ => Err(EnumParseError::new("BesselNorm", s, &["mag", "phase", "delay"]).into()),
        }
    }
}

/// Design specification for an IIR digital filter.
///
/// ## Purpose
///
/// Encapsulates all parameters needed to specify a single IIR filter stage:
/// the filter family, response shape, order, cutoff frequencies, and ripple
/// or attenuation tolerances.
///
/// ## Intended Usage
///
/// Use one of the provided constructors (`butterworth_lowpass`, etc.) to obtain
/// a valid design for the most common cases. Pass the result to
/// [`AudioIirFiltering::apply_iir_filter`][crate::operations::AudioIirFiltering::apply_iir_filter].
///
/// ## Invariants
///
/// - For `LowPass` / `HighPass` responses: `cutoff_frequency` must be `Some`.
/// - For `BandPass` / `BandStop` responses: `low_frequency` and
///   `high_frequency` must both be `Some`, with `low_frequency < high_frequency`.
/// - For `ChebyshevI` and `Elliptic`: `passband_ripple` must be `Some` and
///   positive.
/// - For `ChebyshevII` and `Elliptic`: `stopband_attenuation` must be `Some`
///   and positive.
/// - All frequencies must be positive and below the Nyquist frequency of the
///   target sample rate.
///
/// ## Assumptions
///
/// Validation of frequency values against the sample rate occurs at filter
/// application time, not at construction.
#[cfg(feature = "iir-filtering")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct IirFilterDesign {
    /// The filter family (Butterworth, Chebyshev I/II, Elliptic).
    pub filter_type: IirFilterType,

    /// The frequency response shape (low-pass, high-pass, band-pass, band-stop).
    pub response: FilterResponse,

    /// Filter order - the number of poles.
    ///
    /// Higher order yields a steeper transition band at the cost of more
    /// computation and potentially less stable phase behaviour.
    pub order: NonZeroUsize,

    /// Cutoff frequency in Hz for `LowPass` and `HighPass` responses.
    ///
    /// Must be `Some` and in `(0, nyquist)` for those response types; otherwise
    /// `None`.
    pub cutoff_frequency: Option<f64>,

    /// Lower edge frequency in Hz for `BandPass` and `BandStop` responses.
    ///
    /// Must be `Some` and less than `high_frequency` for those response types;
    /// otherwise `None`.
    pub low_frequency: Option<f64>,

    /// Upper edge frequency in Hz for `BandPass` and `BandStop` responses.
    ///
    /// Must be `Some` and greater than `low_frequency` for those response types;
    /// otherwise `None`.
    pub high_frequency: Option<f64>,

    /// Passband ripple in dB for `ChebyshevI` and `Elliptic` filter types.
    ///
    /// Controls how much gain variation is permitted within the passband.
    /// Larger values yield a steeper transition but more audible ripple.
    /// Must be positive. `None` for filter types that do not use this parameter.
    pub passband_ripple: Option<f64>,

    /// Stopband attenuation in dB for `ChebyshevII` and `Elliptic` filter types.
    ///
    /// Minimum attenuation guaranteed in the stopband. Larger values yield
    /// stronger rejection but require a higher filter order to achieve.
    /// Must be positive. `None` for filter types that do not use this parameter.
    pub stopband_attenuation: Option<f64>,
    /// Normalisation of the Bessel prototype (ignored by other families).
    ///
    /// Defaults to [`BesselNorm::Magnitude`] (-3 dB at the cutoff). Use
    /// [`BesselNorm::Phase`] for a high-frequency asymptote matching a
    /// Butterworth filter of the same order.
    pub bessel_norm: BesselNorm,
}

#[cfg(feature = "iir-filtering")]
impl IirFilterDesign {
    /// Creates a Butterworth low-pass filter design.
    ///
    /// # Arguments
    ///
    /// - `order` - filter order; higher values yield a steeper roll-off.\
    /// - `cutoff_frequency` - -3 dB point in Hz; must be in `(0, nyquist)`.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Butterworth` and
    /// `response = LowPass`.
    #[inline]
    #[must_use]
    pub const fn butterworth_lowpass(order: NonZeroUsize, cutoff_frequency: f64) -> Self {
        Self {
            filter_type: IirFilterType::Butterworth,
            response: FilterResponse::LowPass,
            order,
            cutoff_frequency: Some(cutoff_frequency),
            low_frequency: None,
            high_frequency: None,
            passband_ripple: None,
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Butterworth high-pass filter design.
    ///
    /// # Arguments
    ///
    /// - `order` - filter order; higher values yield a steeper roll-off.\
    /// - `cutoff_frequency` - -3 dB point in Hz; must be in `(0, nyquist)`.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Butterworth` and
    /// `response = HighPass`.
    #[inline]
    #[must_use]
    pub const fn butterworth_highpass(order: NonZeroUsize, cutoff_frequency: f64) -> Self {
        Self {
            filter_type: IirFilterType::Butterworth,
            response: FilterResponse::HighPass,
            order,
            cutoff_frequency: Some(cutoff_frequency),
            low_frequency: None,
            high_frequency: None,
            passband_ripple: None,
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Butterworth band-pass filter design.
    ///
    /// # Arguments
    ///
    /// - `order` - filter order per edge; total order is `2 × order` for a band-pass.\
    /// - `low_frequency` - lower -3 dB edge in Hz; must be positive and less than `high_frequency`.\
    /// - `high_frequency` - upper -3 dB edge in Hz; must be less than the Nyquist frequency.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Butterworth` and `response = BandPass`.
    #[inline]
    #[must_use]
    pub const fn butterworth_bandpass(
        order: NonZeroUsize,
        low_frequency: f64,
        high_frequency: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::Butterworth,
            response: FilterResponse::BandPass,
            order,
            cutoff_frequency: None,
            low_frequency: Some(low_frequency),
            high_frequency: Some(high_frequency),
            passband_ripple: None,
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Chebyshev Type I filter design.
    ///
    /// Chebyshev Type I filters achieve a steeper transition than Butterworth
    /// designs of the same order by allowing controlled ripple in the passband.
    ///
    /// # Arguments
    ///
    /// - `response` - frequency response shape (`LowPass` or `HighPass`).\
    /// - `order` - filter order; higher values yield a steeper roll-off.\
    /// - `cutoff_frequency` - passband edge frequency in Hz.\
    /// - `passband_ripple` - peak-to-peak ripple in dB within the passband;
    ///   must be positive. Typical values are 0.5-3.0 dB.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = ChebyshevI`.
    #[inline]
    #[must_use]
    pub const fn chebyshev_i(
        response: FilterResponse,
        order: NonZeroUsize,
        cutoff_frequency: f64,
        passband_ripple: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::ChebyshevI,
            response,
            order,
            cutoff_frequency: Some(cutoff_frequency),
            low_frequency: None,
            high_frequency: None,
            passband_ripple: Some(passband_ripple),
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Chebyshev Type II (inverse Chebyshev) low-pass / high-pass
    /// filter design.
    ///
    /// Chebyshev Type II filters have a maximally flat passband and equiripple
    /// behaviour in the stopband. They are specified by the stopband
    /// attenuation rather than passband ripple.
    ///
    /// # Arguments
    ///
    /// - `response` - frequency response shape (`LowPass` or `HighPass`).\
    /// - `order` - filter order; higher values yield a steeper roll-off.\
    /// - `cutoff_frequency` - stopband edge frequency in Hz (the point at which
    ///   the requested attenuation is first reached).\
    /// - `stopband_attenuation` - minimum stopband attenuation in dB; must be
    ///   positive. Typical values are 20-80 dB.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = ChebyshevII`.
    #[inline]
    #[must_use]
    pub const fn chebyshev_ii(
        response: FilterResponse,
        order: NonZeroUsize,
        cutoff_frequency: f64,
        stopband_attenuation: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::ChebyshevII,
            response,
            order,
            cutoff_frequency: Some(cutoff_frequency),
            low_frequency: None,
            high_frequency: None,
            passband_ripple: None,
            stopband_attenuation: Some(stopband_attenuation),
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Chebyshev Type II (inverse Chebyshev) band-pass / band-stop
    /// filter design.
    ///
    /// # Arguments
    ///
    /// - `response` - frequency response shape (`BandPass` or `BandStop`).\
    /// - `order` - prototype filter order per edge.\
    /// - `low_frequency` - lower band edge in Hz; must be positive and less
    ///   than `high_frequency`.\
    /// - `high_frequency` - upper band edge in Hz; must be less than Nyquist.\
    /// - `stopband_attenuation` - minimum stopband attenuation in dB; positive.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = ChebyshevII`.
    #[inline]
    #[must_use]
    pub const fn chebyshev_ii_band(
        response: FilterResponse,
        order: NonZeroUsize,
        low_frequency: f64,
        high_frequency: f64,
        stopband_attenuation: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::ChebyshevII,
            response,
            order,
            cutoff_frequency: None,
            low_frequency: Some(low_frequency),
            high_frequency: Some(high_frequency),
            passband_ripple: None,
            stopband_attenuation: Some(stopband_attenuation),
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Bessel (Bessel-Thomson) low-pass / high-pass filter design.
    ///
    /// Bessel filters have a maximally flat group delay in the passband,
    /// preserving the wave shape of in-band signals. The prototype is
    /// normalised so the magnitude is -3 dB at the cutoff frequency.
    ///
    /// # Arguments
    ///
    /// - `response` - frequency response shape (`LowPass` or `HighPass`).\
    /// - `order` - filter order; higher values yield a steeper roll-off.\
    /// - `cutoff_frequency` - -3 dB cutoff frequency in Hz.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Bessel`.
    #[inline]
    #[must_use]
    pub const fn bessel(
        response: FilterResponse,
        order: NonZeroUsize,
        cutoff_frequency: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::Bessel,
            response,
            order,
            cutoff_frequency: Some(cutoff_frequency),
            low_frequency: None,
            high_frequency: None,
            passband_ripple: None,
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Bessel band-pass / band-stop filter design.
    ///
    /// # Arguments
    ///
    /// - `response` - frequency response shape (`BandPass` or `BandStop`).\
    /// - `order` - prototype filter order per edge.\
    /// - `low_frequency` - lower band edge in Hz; must be positive and less
    ///   than `high_frequency`.\
    /// - `high_frequency` - upper band edge in Hz; must be less than Nyquist.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Bessel`.
    #[inline]
    #[must_use]
    pub const fn bessel_band(
        response: FilterResponse,
        order: NonZeroUsize,
        low_frequency: f64,
        high_frequency: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::Bessel,
            response,
            order,
            cutoff_frequency: None,
            low_frequency: Some(low_frequency),
            high_frequency: Some(high_frequency),
            passband_ripple: None,
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates an elliptic (Cauer) low-pass / high-pass filter design.
    ///
    /// Elliptic filters are equiripple in both passband and stopband, giving
    /// the steepest transition for a given order. They are specified by both
    /// the passband ripple and the stopband attenuation.
    ///
    /// # Arguments
    ///
    /// - `response` - frequency response shape (`LowPass` or `HighPass`).\
    /// - `order` - filter order; higher values yield a steeper roll-off.\
    /// - `cutoff_frequency` - passband edge frequency in Hz (the point at which
    ///   the gain first drops below `-passband_ripple`).\
    /// - `passband_ripple` - peak passband ripple in dB; positive.\
    /// - `stopband_attenuation` - minimum stopband attenuation in dB; positive
    ///   and greater than `passband_ripple`.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Elliptic`.
    #[inline]
    #[must_use]
    pub const fn elliptic(
        response: FilterResponse,
        order: NonZeroUsize,
        cutoff_frequency: f64,
        passband_ripple: f64,
        stopband_attenuation: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::Elliptic,
            response,
            order,
            cutoff_frequency: Some(cutoff_frequency),
            low_frequency: None,
            high_frequency: None,
            passband_ripple: Some(passband_ripple),
            stopband_attenuation: Some(stopband_attenuation),
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates an elliptic (Cauer) band-pass / band-stop filter design.
    ///
    /// # Arguments
    ///
    /// - `response` - frequency response shape (`BandPass` or `BandStop`).\
    /// - `order` - prototype filter order per edge.\
    /// - `low_frequency` - lower band edge in Hz; positive, < `high_frequency`.\
    /// - `high_frequency` - upper band edge in Hz; must be less than Nyquist.\
    /// - `passband_ripple` - peak passband ripple in dB; positive.\
    /// - `stopband_attenuation` - minimum stopband attenuation in dB; positive
    ///   and greater than `passband_ripple`.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Elliptic`.
    #[inline]
    #[must_use]
    pub const fn elliptic_band(
        response: FilterResponse,
        order: NonZeroUsize,
        low_frequency: f64,
        high_frequency: f64,
        passband_ripple: f64,
        stopband_attenuation: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::Elliptic,
            response,
            order,
            cutoff_frequency: None,
            low_frequency: Some(low_frequency),
            high_frequency: Some(high_frequency),
            passband_ripple: Some(passband_ripple),
            stopband_attenuation: Some(stopband_attenuation),
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Butterworth band-stop filter design.
    ///
    /// # Arguments
    ///
    /// - `order` - order of the low-pass prototype; the resulting digital
    ///   filter has order `2 × order`.\
    /// - `low_frequency` - lower -3 dB edge in Hz.\
    /// - `high_frequency` - upper -3 dB edge in Hz; must exceed `low_frequency`.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = Butterworth` and
    /// `response = BandStop`.
    #[inline]
    #[must_use]
    pub const fn butterworth_bandstop(
        order: NonZeroUsize,
        low_frequency: f64,
        high_frequency: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::Butterworth,
            response: FilterResponse::BandStop,
            order,
            cutoff_frequency: None,
            low_frequency: Some(low_frequency),
            high_frequency: Some(high_frequency),
            passband_ripple: None,
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Creates a Chebyshev Type I band-pass / band-stop filter design.
    ///
    /// # Arguments
    ///
    /// - `response` - `BandPass` or `BandStop`.\
    /// - `order` - order of the low-pass prototype; the resulting digital
    ///   filter has order `2 × order`.\
    /// - `low_frequency` - lower passband (band-pass) or stopband (band-stop)
    ///   edge in Hz, where the response crosses the ripple bound.\
    /// - `high_frequency` - upper edge in Hz; must exceed `low_frequency`.\
    /// - `passband_ripple` - maximum passband ripple in dB; must be positive.
    ///
    /// # Returns
    ///
    /// An [`IirFilterDesign`] with `filter_type = ChebyshevI`.
    #[inline]
    #[must_use]
    pub const fn chebyshev_i_band(
        response: FilterResponse,
        order: NonZeroUsize,
        low_frequency: f64,
        high_frequency: f64,
        passband_ripple: f64,
    ) -> Self {
        Self {
            filter_type: IirFilterType::ChebyshevI,
            response,
            order,
            cutoff_frequency: None,
            low_frequency: Some(low_frequency),
            high_frequency: Some(high_frequency),
            passband_ripple: Some(passband_ripple),
            stopband_attenuation: None,
            bessel_norm: BesselNorm::Magnitude,
        }
    }

    /// Returns this design with the given Bessel normalisation.
    ///
    /// Only affects [`IirFilterType::Bessel`] designs.
    ///
    /// # Examples
    ///
    /// ```
    /// use audio_samples::operations::types::{BesselNorm, FilterResponse, IirFilterDesign};
    /// use std::num::NonZeroUsize;
    ///
    /// // Fourth-order Bessel low-pass at 1 kHz with phase normalisation.
    /// let design = IirFilterDesign::bessel(FilterResponse::LowPass, NonZeroUsize::new(4).unwrap(), 1000.0)
    ///     .with_bessel_norm(BesselNorm::Phase);
    /// assert_eq!(design.bessel_norm, BesselNorm::Phase);
    /// ```
    #[inline]
    #[must_use]
    pub const fn with_bessel_norm(mut self, norm: BesselNorm) -> Self {
        self.bessel_norm = norm;
        self
    }
}

/// Parametric equaliser band types.
///
/// Each band type defines how gain is applied across the frequency spectrum
/// relative to a centre or cutoff frequency.
#[cfg(feature = "parametric-eq")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum EqBandType {
    /// Peaking (bell) filter.
    ///
    /// Boosts or attenuates a narrow frequency region centred at the target
    /// frequency. Positive gain produces a peak (boost); negative gain
    /// produces a dip (cut) of `gain_db` at the centre. A true notch (a
    /// transmission zero) is [`EqBandType::BandStop`].
    #[default]
    Peak,

    /// Low-shelf filter.
    ///
    /// Applies a broadband boost or cut to frequencies below the corner
    /// frequency.
    LowShelf,

    /// High-shelf filter.
    ///
    /// Applies a broadband boost or cut to frequencies above the corner
    /// frequency.
    HighShelf,

    /// Low-pass filter.
    ///
    /// Attenuates frequencies above the cutoff frequency.
    LowPass,

    /// High-pass filter.
    ///
    /// Attenuates frequencies below the cutoff frequency.
    HighPass,

    /// Band-pass filter.
    ///
    /// Preserves frequencies within a specified band while attenuating
    /// frequencies outside that range.
    BandPass,

    /// Band-stop (notch) filter.
    ///
    /// Attenuates frequencies within a specified band while preserving
    /// frequencies outside that range.
    BandStop,
}

#[cfg(feature = "parametric-eq")]
impl Display for EqBandType {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Peak => "peak",
            Self::LowShelf => "low_shelf",
            Self::HighShelf => "high_shelf",
            Self::LowPass => "lowpass",
            Self::HighPass => "highpass",
            Self::BandPass => "bandpass",
            Self::BandStop => "bandstop",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "parametric-eq")]
impl FromStr for EqBandType {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "peak" | "bell" | "notch" => Ok(Self::Peak),
            "low_shelf" | "low-shelf" | "lowshelf" | "ls" => Ok(Self::LowShelf),
            "high_shelf" | "high-shelf" | "highshelf" | "hs" => Ok(Self::HighShelf),
            "lowpass" | "low-pass" | "lp" => Ok(Self::LowPass),
            "highpass" | "high-pass" | "hp" => Ok(Self::HighPass),
            "bandpass" | "band-pass" | "bp" => Ok(Self::BandPass),
            "bandstop" | "band-stop" | "bs" => Ok(Self::BandStop),
            _ => Err(EnumParseError::new(
                "EqBandType",
                s,
                &[
                    "peak",
                    "bell",
                    "low_shelf",
                    "high_shelf",
                    "lowpass",
                    "highpass",
                    "bandpass",
                    "bandstop",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "parametric-eq")]
impl TryFrom<&str> for EqBandType {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// A single band in a parametric equaliser.
///
/// ## Purpose
///
/// Describes one frequency-shaping stage: its type (peak, shelf, pass filter),
/// the target frequency, the amount of gain or attenuation, and the bandwidth.
///
/// ## Intended Usage
///
/// Construct with one of the type-specific helpers (`peak`, `low_shelf`, etc.)
/// and add to a [`ParametricEq`] instance. Individual bands can be toggled
/// without removing them via [`set_enabled`][EqBand::set_enabled]. Call
/// [`validate`][EqBand::validate] with the target sample rate to check that
/// frequency and gain values are within acceptable limits.
///
/// ## Invariants
///
/// - `frequency` must be in `(0, nyquist)` where `nyquist = sample_rate / 2`.
/// - `q_factor` must be positive.
/// - `gain_db` must be within `[-40.0, 40.0]` dB.
///
/// ## Assumptions
///
/// The `gain_db` field is ignored by `LowPass` and `HighPass` band types;
/// those bands always set `gain_db = 0.0` at construction.
#[cfg(feature = "parametric-eq")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct EqBand {
    /// Shape of the frequency response for this band.
    pub band_type: EqBandType,

    /// Centre frequency for peak/notch bands, or corner frequency for shelves
    /// and pass filters, in Hz.
    pub frequency: f64,

    /// Gain in dB applied within the active region.
    ///
    /// Positive values boost; negative values cut. Ignored by `LowPass` and
    /// `HighPass` band types (always 0.0 for those). Valid range: `[-40.0, 40.0]`.
    pub gain_db: f64,

    /// Quality factor controlling bandwidth.
    ///
    /// Higher Q → narrower affected frequency region; lower Q → wider region.
    /// For shelf filters this controls the shelf slope. Must be positive.
    pub q_factor: f64,

    /// Whether this band is currently active.
    ///
    /// When `false`, the band is bypassed and contributes no gain change.
    pub enabled: bool,
}

#[cfg(feature = "parametric-eq")]
impl EqBand {
    /// Creates a peak (bell) EQ band.
    ///
    /// Boosts or attenuates a frequency region centred at `frequency`. Positive
    /// `gain_db` creates a peak; negative `gain_db` creates a dip.
    ///
    /// # Arguments
    ///
    /// - `frequency` - centre frequency in Hz; must be in `(0, nyquist)`.\
    /// - `gain_db` - gain at the centre frequency; positive = boost, negative = cut.\
    /// - `q_factor` - bandwidth control; higher Q = narrower bell.
    ///
    /// # Returns
    ///
    /// An enabled [`EqBand`] with `band_type = EqBandType::Peak`.
    #[inline]
    #[must_use]
    pub const fn peak(frequency: f64, gain_db: f64, q_factor: f64) -> Self {
        Self {
            band_type: EqBandType::Peak,
            frequency,
            gain_db,
            q_factor,
            enabled: true,
        }
    }

    /// Creates a low-shelf EQ band.
    ///
    /// Applies a broadband boost or cut to all frequencies below `frequency`.
    /// This is the RBJ cookbook shelf: the full `gain_db` is reached well below
    /// `frequency`, and at `frequency` itself the gain is `gain_db / 2`.
    ///
    /// # Arguments
    ///
    /// - `frequency` - corner (half-gain) frequency in Hz.\
    /// - `gain_db` - gain applied below the corner; positive = boost, negative = cut.\
    /// - `q_factor` - shelf slope control; 0.707 (`1/√2`, shelf slope `S = 1`)
    ///   is the steepest shelf without overshoot.
    ///
    /// # Returns
    ///
    /// An enabled [`EqBand`] with `band_type = EqBandType::LowShelf`.
    #[inline]
    #[must_use]
    pub const fn low_shelf(frequency: f64, gain_db: f64, q_factor: f64) -> Self {
        Self {
            band_type: EqBandType::LowShelf,
            frequency,
            gain_db,
            q_factor,
            enabled: true,
        }
    }

    /// Creates a high-shelf EQ band.
    ///
    /// Applies a broadband boost or cut to all frequencies above `frequency`.
    /// This is the RBJ cookbook shelf: the full `gain_db` is reached well above
    /// `frequency`, and at `frequency` itself the gain is `gain_db / 2`.
    ///
    /// # Arguments
    ///
    /// - `frequency` - corner (half-gain) frequency in Hz.\
    /// - `gain_db` - gain applied above the corner; positive = boost, negative = cut.\
    /// - `q_factor` - shelf slope control; 0.707 (`1/√2`, shelf slope `S = 1`)
    ///   is the steepest shelf without overshoot.
    ///
    /// # Returns
    ///
    /// An enabled [`EqBand`] with `band_type = EqBandType::HighShelf`.
    #[inline]
    #[must_use]
    pub const fn high_shelf(frequency: f64, gain_db: f64, q_factor: f64) -> Self {
        Self {
            band_type: EqBandType::HighShelf,
            frequency,
            gain_db,
            q_factor,
            enabled: true,
        }
    }

    /// Creates a low-pass filter band.
    ///
    /// Attenuates frequencies above `frequency`. No gain is applied; the band
    /// acts as a filter rather than a boost/cut stage.
    ///
    /// # Arguments
    ///
    /// - `frequency` - cutoff frequency in Hz.\
    /// - `q_factor` - filter resonance; 0.707 gives a Butterworth (maximally flat) response.
    ///
    /// # Returns
    ///
    /// An enabled [`EqBand`] with `band_type = EqBandType::LowPass` and `gain_db = 0.0`.
    #[inline]
    #[must_use]
    pub const fn low_pass(frequency: f64, q_factor: f64) -> Self {
        Self {
            band_type: EqBandType::LowPass,
            frequency,
            gain_db: 0.0,
            q_factor,
            enabled: true,
        }
    }

    /// Creates a high-pass filter band.
    ///
    /// Attenuates frequencies below `frequency`. No gain is applied; the band
    /// acts as a filter rather than a boost/cut stage.
    ///
    /// # Arguments
    ///
    /// - `frequency` - cutoff frequency in Hz.\
    /// - `q_factor` - filter resonance; 0.707 gives a Butterworth (maximally flat) response.
    ///
    /// # Returns
    ///
    /// An enabled [`EqBand`] with `band_type = EqBandType::HighPass` and `gain_db = 0.0`.
    #[inline]
    #[must_use]
    pub const fn high_pass(frequency: f64, q_factor: f64) -> Self {
        Self {
            band_type: EqBandType::HighPass,
            frequency,
            gain_db: 0.0,
            q_factor,
            enabled: true,
        }
    }

    /// Creates a band-pass filter band (RBJ "constant 0 dB peak gain").
    ///
    /// Passes a band centred on `frequency` with unity gain at the centre; the
    /// bandwidth is set by `q_factor`. No gain is applied.
    ///
    /// # Arguments
    ///
    /// - `frequency` - centre frequency in Hz.\
    /// - `q_factor` - centre frequency divided by the -3 dB bandwidth of the
    ///   analog prototype. After the bilinear transform this holds closely only
    ///   for centre frequencies well below `fs/2` (at 48 kHz, `Q = 2` gives
    ///   `f₀/BW` = 2.01 at 1 kHz but 2.76 at 10 kHz).
    ///
    /// # Returns
    ///
    /// An enabled [`EqBand`] with `band_type = EqBandType::BandPass` and `gain_db = 0.0`.
    #[inline]
    #[must_use]
    pub const fn band_pass(frequency: f64, q_factor: f64) -> Self {
        Self {
            band_type: EqBandType::BandPass,
            frequency,
            gain_db: 0.0,
            q_factor,
            enabled: true,
        }
    }

    /// Creates a band-stop (notch) filter band.
    ///
    /// Removes a band centred on `frequency` (infinite attenuation at the
    /// centre); the width of the notch is set by `q_factor`.
    ///
    /// # Arguments
    ///
    /// - `frequency` - notch frequency in Hz.\
    /// - `q_factor` - centre frequency divided by the -3 dB bandwidth of the
    ///   analog prototype. After the bilinear transform this holds closely only
    ///   for centre frequencies well below `fs/2` (at 48 kHz, `Q = 2` gives
    ///   `f₀/BW` = 2.01 at 1 kHz but 2.76 at 10 kHz).
    ///
    /// # Returns
    ///
    /// An enabled [`EqBand`] with `band_type = EqBandType::BandStop` and `gain_db = 0.0`.
    #[inline]
    #[must_use]
    pub const fn band_stop(frequency: f64, q_factor: f64) -> Self {
        Self {
            band_type: EqBandType::BandStop,
            frequency,
            gain_db: 0.0,
            q_factor,
            enabled: true,
        }
    }

    /// Enables or disables this band.
    ///
    /// Disabled bands are bypassed by the EQ processor without being removed.
    ///
    /// # Arguments
    ///
    /// - `enabled` - `true` to activate this band; `false` to bypass it.
    #[inline]
    pub const fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
    }

    /// Returns `true` if this band is active.
    #[inline]
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.enabled
    }

    /// Validates that the band parameters are consistent with `sample_rate`.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - the target sample rate in Hz; used to derive the Nyquist limit.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all constraints are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if:
    ///
    /// - `frequency` is not in `(0, nyquist)`
    /// - `q_factor` is not positive
    /// - `gain_db` has absolute value greater than 40 dB
    #[inline]
    pub fn validate(self, sample_rate: f64) -> AudioSampleResult<Self> {
        let nyquist = sample_rate / 2.0;

        if !(self.frequency > 0.0 && self.frequency < nyquist) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "frequency",
                format!("{} Hz", self.frequency),
                "0",
                format!("{nyquist}"),
                "the frequency must be above 0 Hz and below the Nyquist frequency (half the sample rate)",
            )));
        }

        if !(self.q_factor > 0.0 && self.q_factor.is_finite()) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "q_factor",
                format!(
                    "got {}; the Q factor must be positive and finite (0.707 is a common default)",
                    self.q_factor
                ),
            )));
        }

        // Check reasonable gain limits
        if self.gain_db.is_nan() || self.gain_db.abs() > 40.0 {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "gain_db",
                format!("{} dB", self.gain_db),
                "-40",
                "40",
                "the gain must be between -40 dB and 40 dB",
            )));
        }

        Ok(self)
    }
}

/// A multi-band parametric equaliser configuration.
///
/// ## Purpose
///
/// Holds an ordered collection of [`EqBand`] stages along with a global output
/// gain and a bypass flag. Bands are processed in the order they appear in
/// `bands`.
///
/// ## Intended Usage
///
/// Build the EQ using [`new`][ParametricEq::new] and [`add_band`][ParametricEq::add_band],
/// or use the [`three_band`][ParametricEq::three_band] / [`five_band`][ParametricEq::five_band]
/// presets as a starting point. Pass the result to
/// [`AudioParametricEq::apply_parametric_eq`][crate::operations::AudioParametricEq::apply_parametric_eq].
/// Call [`validate`][ParametricEq::validate] with the target sample rate to check
/// all band parameters before processing.
///
/// ## Invariants
///
/// - Each band in `bands` must satisfy the [`EqBand`] invariants (validated by
///   [`validate`][ParametricEq::validate]).
/// - `output_gain_db` is an unclamped linear gain applied after all bands.
///
/// ## Assumptions
///
/// Bands are applied sequentially; the order in `bands` affects the result for
/// non-minimum-phase chains.
#[cfg(feature = "parametric-eq")]
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub struct ParametricEq {
    /// Ordered sequence of EQ bands to apply.
    pub bands: Vec<EqBand>,

    /// Output gain in dB applied after all bands.
    ///
    /// Positive values boost the overall output; negative values attenuate it.
    /// Set to `0.0` for unity gain.
    pub output_gain_db: f64,

    /// When `true`, all band processing is skipped and the input passes through unchanged.
    pub bypassed: bool,
}

#[cfg(feature = "parametric-eq")]
impl ParametricEq {
    /// Creates an empty parametric EQ with no bands and unity output gain.
    ///
    /// # Returns
    ///
    /// A [`ParametricEq`] with an empty `bands` vector, `output_gain_db = 0.0`,
    /// and `bypassed = false`.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            bands: Vec::new(),
            output_gain_db: 0.0,
            bypassed: false,
        }
    }

    /// Appends a band to the end of the processing chain.
    ///
    /// # Arguments
    ///
    /// - `band` - the [`EqBand`] to append.
    #[inline]
    pub fn add_band(&mut self, band: EqBand) {
        self.bands.push(band);
    }

    /// Removes the band at `index` and returns it, or `None` if out of range.
    ///
    /// # Arguments
    ///
    /// - `index` - zero-based position in `bands`.
    ///
    /// # Returns
    ///
    /// `Some(band)` if `index < band_count()`, otherwise `None`.
    #[inline]
    pub fn remove_band(&mut self, index: usize) -> Option<EqBand> {
        if index < self.bands.len() {
            Some(self.bands.remove(index))
        } else {
            None
        }
    }

    /// Returns a shared reference to the band at `index`, or `None` if out of range.
    ///
    /// # Arguments
    ///
    /// - `index` - zero-based position in `bands`.
    #[inline]
    #[must_use]
    pub fn get_band(&self, index: usize) -> Option<&EqBand> {
        self.bands.get(index)
    }

    /// Returns an exclusive reference to the band at `index`, or `None` if out of range.
    ///
    /// # Arguments
    ///
    /// - `index` - zero-based position in `bands`.
    #[inline]
    pub fn get_band_mut(&mut self, index: usize) -> Option<&mut EqBand> {
        self.bands.get_mut(index)
    }

    /// Returns the number of bands currently in the EQ.
    #[inline]
    #[must_use]
    pub const fn band_count(&self) -> usize {
        self.bands.len()
    }

    /// Sets the overall output gain applied after all bands.
    ///
    /// # Arguments
    ///
    /// - `gain_db` - gain in dB; `0.0` is unity, positive values boost, negative values attenuate.
    #[inline]
    pub const fn set_output_gain(&mut self, gain_db: f64) {
        self.output_gain_db = gain_db;
    }

    /// Sets whether the entire EQ is bypassed.
    ///
    /// When bypassed, the input signal passes through without modification.
    ///
    /// # Arguments
    ///
    /// - `bypassed` - `true` to bypass; `false` to enable processing.
    #[inline]
    pub const fn set_bypassed(&mut self, bypassed: bool) {
        self.bypassed = bypassed;
    }

    /// Returns `true` if the EQ is currently bypassed.
    #[inline]
    #[must_use]
    pub const fn is_bypassed(&self) -> bool {
        self.bypassed
    }

    /// Validates all bands against `sample_rate`.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - the target sample rate in Hz.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if every band passes [`EqBand::validate`].
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] identifying the
    /// index and error of the first failing band.
    #[inline]
    pub fn validate(self, sample_rate: f64) -> AudioSampleResult<Self> {
        for (i, band) in self.bands.iter().enumerate() {
            match band.validate(sample_rate) {
                Ok(_) => {}
                Err(er) => {
                    return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                        format!("bands[{i}]"),
                        format!("band {} of {} is invalid: {}", i, self.bands.len(), er),
                    )));
                }
            }
        }
        Ok(self)
    }

    /// Creates a three-band EQ preset: low shelf, mid peak, high shelf.
    ///
    /// # Arguments
    ///
    /// - `low_freq` - corner frequency of the low shelf in Hz.\
    /// - `low_gain` - gain of the low shelf in dB.\
    /// - `mid_freq` - centre frequency of the mid peak in Hz.\
    /// - `mid_gain` - gain of the mid peak in dB.\
    /// - `mid_q` - Q factor of the mid peak band.\
    /// - `high_freq` - corner frequency of the high shelf in Hz.\
    /// - `high_gain` - gain of the high shelf in dB.
    ///
    /// # Returns
    ///
    /// A [`ParametricEq`] with three bands: low shelf at Q 0.707, mid peak, high shelf at Q 0.707.
    #[inline]
    #[must_use]
    pub fn three_band(
        low_freq: f64,
        low_gain: f64,
        mid_freq: f64,
        mid_gain: f64,
        mid_q: f64,
        high_freq: f64,
        high_gain: f64,
    ) -> Self {
        let mut eq = Self::new();
        eq.add_band(EqBand::low_shelf(low_freq, low_gain, 0.707));
        eq.add_band(EqBand::peak(mid_freq, mid_gain, mid_q));
        eq.add_band(EqBand::high_shelf(high_freq, high_gain, 0.707));
        eq
    }

    /// Creates a five-band EQ preset with all gains at 0 dB.
    ///
    /// Bands: 100 Hz low shelf, 300 Hz peak, 1 kHz peak, 3 kHz peak, 8 kHz high shelf.
    /// All gains are initialised to 0.0 dB; adjust individual bands as required.
    ///
    /// # Returns
    ///
    /// A [`ParametricEq`] with five bands at unity gain.
    #[inline]
    #[must_use]
    pub fn five_band() -> Self {
        let mut eq = Self::new();
        eq.add_band(EqBand::low_shelf(100.0, 0.0, 0.707));
        eq.add_band(EqBand::peak(300.0, 0.0, 1.0));
        eq.add_band(EqBand::peak(1000.0, 0.0, 1.0));
        eq.add_band(EqBand::peak(3000.0, 0.0, 1.0));
        eq.add_band(EqBand::high_shelf(8000.0, 0.0, 0.707));
        eq
    }
}

#[cfg(feature = "parametric-eq")]
impl Default for ParametricEq {
    fn default() -> Self {
        Self::new()
    }
}

/// Configuration for a three-band EQ (low shelf, mid peak, high shelf).
///
/// ## Purpose
///
/// Bundles the seven parameters of the classic mixer/channel-strip EQ section
/// into a single config: a low shelf, a mid peak (with a Q control), and a high
/// shelf.
///
/// ## Intended Usage
///
/// Build with [`ThreeBandEqConfig::new`], then call
/// [`validate`][ThreeBandEqConfig::validate] to check parameter bounds before
/// passing to a three-band EQ function.
///
/// ## Invariants
///
/// - `low_freq`, `mid_freq`, `high_freq` must all be `> 0.0`.
/// - The corner frequencies must be strictly ordered: `low_freq < mid_freq < high_freq`.
/// - `mid_q` must be `> 0.0`.
///
/// Frequencies must additionally lie below the Nyquist limit, which depends on
/// the target sample rate and therefore cannot be checked here; it is validated
/// when the EQ is applied.
#[cfg(feature = "parametric-eq")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ThreeBandEqConfig {
    /// Low shelf corner frequency in Hz. Must be `> 0.0` and `< mid_freq`.
    pub low_freq: f64,

    /// Low shelf gain in dB.
    pub low_gain: f64,

    /// Mid peak centre frequency in Hz. Must be `> low_freq` and `< high_freq`.
    pub mid_freq: f64,

    /// Mid peak gain in dB.
    pub mid_gain: f64,

    /// Mid peak Q factor. Must be `> 0.0`.
    pub mid_q: f64,

    /// High shelf corner frequency in Hz. Must be `> mid_freq`.
    pub high_freq: f64,

    /// High shelf gain in dB.
    pub high_gain: f64,
}

#[cfg(feature = "parametric-eq")]
impl ThreeBandEqConfig {
    /// Creates a three-band EQ configuration with every parameter specified explicitly.
    ///
    /// # Arguments
    ///
    /// - `low_freq` - low shelf corner frequency in Hz.\
    /// - `low_gain` - low shelf gain in dB.\
    /// - `mid_freq` - mid peak centre frequency in Hz.\
    /// - `mid_gain` - mid peak gain in dB.\
    /// - `mid_q` - mid peak Q factor.\
    /// - `high_freq` - high shelf corner frequency in Hz.\
    /// - `high_gain` - high shelf gain in dB.
    ///
    /// # Returns
    ///
    /// A [`ThreeBandEqConfig`]. Use [`validate`][ThreeBandEqConfig::validate] to
    /// verify constraints.
    #[inline]
    #[must_use]
    pub const fn new(
        low_freq: f64,
        low_gain: f64,
        mid_freq: f64,
        mid_gain: f64,
        mid_q: f64,
        high_freq: f64,
        high_gain: f64,
    ) -> Self {
        Self {
            low_freq,
            low_gain,
            mid_freq,
            mid_gain,
            mid_q,
            high_freq,
            high_gain,
        }
    }

    /// A flat (unity-gain) three-band EQ preset.
    ///
    /// Low shelf at 200 Hz, mid peak at 1 kHz (Q = 1.0), high shelf at 4 kHz,
    /// all gains at 0 dB. A neutral starting point for further adjustment.
    ///
    /// # Returns
    ///
    /// A [`ThreeBandEqConfig`] with all gains at unity.
    #[inline]
    #[must_use]
    pub const fn flat() -> Self {
        Self {
            low_freq: 200.0,
            low_gain: 0.0,
            mid_freq: 1000.0,
            mid_gain: 0.0,
            mid_q: 1.0,
            high_freq: 4000.0,
            high_gain: 0.0,
        }
    }

    /// Validates the three-band EQ parameters.
    ///
    /// # Returns
    ///
    /// `Ok(())` if all parameter bounds are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] for the first
    /// violated constraint (non-positive frequency, mis-ordered frequencies, or
    /// non-positive mid Q). Frequencies are not checked against the Nyquist limit
    /// here; that is validated when the EQ is applied.
    #[inline]
    pub fn validate(&self) -> AudioSampleResult<()> {
        if [self.low_freq, self.mid_freq, self.high_freq]
            .iter()
            .any(|f| !f.is_finite() || *f <= 0.0)
        {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "frequency",
                format!(
                    "got low_freq {} Hz, mid_freq {} Hz, high_freq {} Hz; all must be above 0 Hz",
                    self.low_freq, self.mid_freq, self.high_freq
                ),
            )));
        }

        if !(self.low_freq < self.mid_freq && self.mid_freq < self.high_freq) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "frequency",
                format!(
                    "got low_freq {} Hz, mid_freq {} Hz, high_freq {} Hz; they must satisfy low_freq < mid_freq < high_freq",
                    self.low_freq, self.mid_freq, self.high_freq
                ),
            )));
        }

        if !self.mid_q.is_finite() || self.mid_q <= 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "mid_q",
                format!("got {}; the mid Q factor must be above 0", self.mid_q),
            )));
        }

        Ok(())
    }
}

#[cfg(feature = "parametric-eq")]
impl Default for ThreeBandEqConfig {
    fn default() -> Self {
        Self::flat()
    }
}

/// Knee characteristic for dynamic range processing.
///
/// Controls how smoothly gain reduction transitions as the signal crosses
/// the threshold.
#[cfg(any(feature = "parametric-eq", feature = "dynamic-range"))]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum KneeType {
    /// Hard knee.
    ///
    /// Applies an abrupt transition at the threshold, yielding precise
    /// dynamics control at the potential cost of audible artefacts.
    Hard,

    /// Soft knee.
    ///
    /// Applies a gradual transition around the threshold, producing smoother
    /// and more perceptually natural behaviour. In the dynamics processors this
    /// is the quadratic knee of Giannoulis, Massberg & Reiss (2012): it spans
    /// `[T − W/2, T + W/2]` for threshold `T` and knee width `W` (dB), is
    /// monotone and has a continuous slope (see the `dynamic_range` module
    /// documentation).
    #[default]
    Soft,
}

#[cfg(any(feature = "parametric-eq", feature = "dynamic-range"))]
impl Display for KneeType {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Hard => "hard",
            Self::Soft => "soft",
        };
        f.write_str(s)
    }
}

#[cfg(any(feature = "parametric-eq", feature = "dynamic-range"))]
impl FromStr for KneeType {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "hard" | "hard-knee" | "hardknee" => Ok(Self::Hard),
            "soft" | "soft-knee" | "softknee" => Ok(Self::Soft),
            _ => Err(EnumParseError::new(
                "KneeType",
                s,
                &[
                    "hard",
                    "hard-knee",
                    "hardknee",
                    "soft",
                    "soft-knee",
                    "softknee",
                ],
            )
            .into()),
        }
    }
}

#[cfg(any(feature = "parametric-eq", feature = "dynamic-range"))]
impl TryFrom<&str> for KneeType {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Detection method for dynamic range processing.
///
/// Determines how signal level is estimated for driving gain reduction.
#[cfg(feature = "dynamic-range")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum DynamicRangeMethod {
    /// RMS-based level detection.
    ///
    /// Estimates average signal power over time, producing smoother and more
    /// perceptually stable gain control. The detector value is
    /// `sqrt(mean(x²))` over the last 10 ms of samples. A sine of peak
    /// amplitude `A` reads `A/√2` (3.01 dB below `Peak`), so thresholds in dBFS
    /// act about 3 dB higher on sinusoids than with `Peak`.
    #[default]
    Rms,

    /// Peak-based level detection.
    ///
    /// Responds to instantaneous signal peaks, providing tight peak control
    /// with increased sensitivity to transients. The detector value is `|x[n]|`.
    Peak,

    /// Hybrid level detection.
    ///
    /// Combines RMS and peak estimation to balance smoothness and transient
    /// control. The detector value is `max(|x[n]|, RMS over 10 ms)`.
    Hybrid,
}

#[cfg(feature = "dynamic-range")]
impl Display for DynamicRangeMethod {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Rms => "rms",
            Self::Peak => "peak",
            Self::Hybrid => "hybrid",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "dynamic-range")]
impl FromStr for DynamicRangeMethod {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "rms" | "average" | "avg" => Ok(Self::Rms),
            "peak" | "pk" => Ok(Self::Peak),
            "hybrid" | "mixed" | "combo" => Ok(Self::Hybrid),
            _ => Err(EnumParseError::new(
                "DynamicRangeMethod",
                s,
                &[
                    "rms", "average", "avg", "peak", "pk", "hybrid", "mixed", "combo",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "dynamic-range")]
impl TryFrom<&str> for DynamicRangeMethod {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Side-chain configuration for dynamic range processors.
///
/// ## Purpose
///
/// Controls whether gain reduction is driven by the main signal (internal) or
/// by an external control signal, and describes optional frequency shaping of the
/// control path.
///
/// When `enabled`, the compressor and limiter of
/// [`AudioDynamicRange`](crate::AudioDynamicRange) build their detector input as
/// follows, and leave the signal path untouched:
///
/// 1. The `*_sidechain` methods mix the main signal `x` and the external
///    side-chain signal `s` as `(1 − external_mix)·x + external_mix·s`; the
///    other methods have no external signal and use `x`.
/// 2. A 2nd-order Butterworth high-pass at `high_pass_freq` (12 dB/octave),
///    designed like [`IirFilterDesign::butterworth_highpass`].
/// 3. A 2nd-order Butterworth low-pass at `low_pass_freq`.
/// 4. A first-order high shelf of `pre_emphasis_db` (see the field).
///
/// The filters are causal and start from rest; each step is skipped when its
/// field is unset (or `pre_emphasis_db` is 0). When `enabled` is false all of
/// this is skipped and the `*_sidechain` methods return an error.
///
/// ## Intended Usage
///
/// Attach to [`CompressorConfig::side_chain`] or [`LimiterConfig::side_chain`].
/// Use [`disabled`][SideChainConfig::disabled] (the default) for standard operation.
/// Use [`enabled`][SideChainConfig::enabled] or call [`enable`][SideChainConfig::enable]
/// when side-chain triggering is required. Apply a high-pass filter to the side-chain
/// via [`set_high_pass`][SideChainConfig::set_high_pass] to reduce low-frequency pumping.
///
/// ## Invariants
///
/// - `high_pass_freq`, if `Some`, must be in `(0, nyquist)`.
/// - `low_pass_freq`, if `Some`, must be in `(0, nyquist)`.
/// - If both are `Some`, `high_pass_freq < low_pass_freq`.
/// - `external_mix` must be in `[0.0, 1.0]`.
#[cfg(feature = "dynamic-range")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct SideChainConfig {
    /// Whether side-chain processing is active.
    ///
    /// The `*_sidechain` methods require `true`. In the other compressor and
    /// limiter methods it turns on the side-chain filters for the detector, which
    /// then sees the filtered main signal.
    pub enabled: bool,

    /// Optional high-pass filter on the side-chain signal, in Hz.
    ///
    /// Filtering out low frequencies prevents bass content from triggering
    /// excessive gain reduction ("pumping"). Must be in `(0, nyquist)` if `Some`.
    pub high_pass_freq: Option<f64>,

    /// Optional low-pass filter on the side-chain signal, in Hz.
    ///
    /// Limits the frequency range that can trigger gain reduction.
    /// Must be in `(0, nyquist)` and greater than `high_pass_freq` if both are `Some`.
    pub low_pass_freq: Option<f64>,

    /// High-frequency gain of the side-chain pre-emphasis shelf, in dB.
    ///
    /// A first-order high shelf with unity gain at DC, `pre_emphasis_db` at the
    /// Nyquist frequency and half of it (in dB) at 2 kHz, or at a quarter of
    /// the sample rate when that is lower. Positive values make high frequencies
    /// (sibilance, cymbals) trigger gain reduction more easily, as in a de-esser;
    /// negative values make them trigger it less. `0.0` disables pre-emphasis.
    /// Must be finite and within `[-40, 40]` dB.
    pub pre_emphasis_db: f64,

    /// Mix between the main signal (`0.0`) and the external side-chain signal
    /// (`1.0`) in the detector input of the `*_sidechain` methods.
    ///
    /// Must be in `[0.0, 1.0]`. Values between 0 and 1 blend both sources. The
    /// other methods have no external signal and do not read it.
    pub external_mix: f64,
}

#[cfg(feature = "dynamic-range")]
impl SideChainConfig {
    /// Creates a disabled side-chain configuration (the default).
    ///
    /// The processor detects the level of its own input signal.
    ///
    /// # Returns
    ///
    /// A [`SideChainConfig`] with `enabled = false`, no filters and
    /// `external_mix = 1.0`, so that [`enable`](Self::enable) gives a side chain
    /// driven by the external signal alone.
    #[inline]
    #[must_use]
    pub const fn disabled() -> Self {
        Self {
            enabled: false,
            high_pass_freq: None,
            low_pass_freq: None,
            pre_emphasis_db: 0.0,
            external_mix: 1.0,
        }
    }

    /// Creates an enabled side-chain configuration with a default 100 Hz high-pass filter.
    ///
    /// The 100 Hz high-pass filter reduces bass-driven pumping artefacts.
    ///
    /// # Returns
    ///
    /// A [`SideChainConfig`] with `enabled = true`, `high_pass_freq = Some(100.0)`,
    /// and `external_mix = 1.0`.
    #[inline]
    #[must_use]
    pub const fn enabled() -> Self {
        Self {
            enabled: true,
            high_pass_freq: Some(100.0),
            low_pass_freq: None,
            pre_emphasis_db: 0.0,
            external_mix: 1.0,
        }
    }

    /// Activates side-chain processing.
    #[inline]
    pub const fn enable(&mut self) {
        self.enabled = true;
    }

    /// Deactivates side-chain processing.
    #[inline]
    pub const fn disable(&mut self) {
        self.enabled = false;
    }

    /// Sets the high-pass filter frequency applied to the side-chain signal.
    ///
    /// # Arguments
    ///
    /// - `freq` - cut-off frequency in Hz; must be in `(0, nyquist)`.
    #[inline]
    pub const fn set_high_pass(&mut self, freq: f64) {
        self.high_pass_freq = Some(freq);
    }

    /// Sets the low-pass filter frequency applied to the side-chain signal.
    ///
    /// # Arguments
    ///
    /// - `freq` - cut-off frequency in Hz; must be in `(0, nyquist)` and greater than
    ///   `high_pass_freq` if that is also set.
    #[inline]
    pub const fn set_low_pass(&mut self, freq: f64) {
        self.low_pass_freq = Some(freq);
    }

    /// Validates all side-chain parameters against `sample_rate`.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - the target sample rate in Hz.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all constraints are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if any frequency
    /// is outside `(0, nyquist)` or NaN, if `high_pass_freq ≥ low_pass_freq`, if
    /// `external_mix` is outside `[0.0, 1.0]`, or if `pre_emphasis_db` is not a finite
    /// value in `[-40, 40]`.
    #[inline]
    pub fn validate(self, sample_rate: f64) -> AudioSampleResult<Self> {
        if let Some(hp_freq) = self.high_pass_freq
            && !(hp_freq > 0.0 && hp_freq < sample_rate / 2.0)
        {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "high_pass_freq",
                hp_freq,
                0.0,
                sample_rate / 2.0,
                "the high-pass frequency must be above 0 Hz and below the Nyquist frequency",
            )));
        }

        if let Some(lp_freq) = self.low_pass_freq
            && !(lp_freq > 0.0 && lp_freq < sample_rate / 2.0)
        {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "low_pass_freq",
                lp_freq,
                0.0,
                sample_rate / 2.0,
                "the low-pass frequency must be above 0 Hz and below the Nyquist frequency",
            )));
        }

        if let (Some(hp), Some(lp)) = (self.high_pass_freq, self.low_pass_freq)
            && (hp >= lp)
        {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "high_pass_freq",
                format!(
                    "high-pass frequency {hp} Hz is not below low-pass frequency {lp} Hz; lower the high-pass or raise the low-pass"
                ),
            )));
        }

        if !(0.0..=1.0).contains(&self.external_mix) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "external_mix",
                self.external_mix,
                0.0,
                1.0,
                "the mix is a fraction: 0 uses the input, 1 the external side-chain",
            )));
        }

        if !(-40.0..=40.0).contains(&self.pre_emphasis_db) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "pre_emphasis_db",
                self.pre_emphasis_db,
                -40.0,
                40.0,
                "the pre-emphasis gain must be finite",
            )));
        }

        Ok(self)
    }
}

#[cfg(feature = "dynamic-range")]
impl Default for SideChainConfig {
    fn default() -> Self {
        Self::disabled()
    }
}

/// Configuration for a dynamic range compressor.
///
/// ## Purpose
///
/// Specifies all parameters governing the compressor's gain-reduction behaviour:
/// threshold, ratio, envelope times, knee shape, level detection, side-chain,
/// and lookahead.
///
/// ## Intended Usage
///
/// Use [`CompressorConfig::new`] (which delegates to [`Default`]) or one of the
/// presets (`vocal`, `drum`, `bus`) as a starting point. Call
/// [`validate`][CompressorConfig::validate] to check parameter bounds before
/// passing to a compressor function.
///
/// ## Invariants
///
/// - `threshold_db` must be ≤ 0.
/// - `ratio` must be ≥ 1.0.
/// - `attack_ms` must be in `[0.01, 1000.0]` ms.
/// - `release_ms` must be in `[1.0, 10000.0]` ms.
/// - `|makeup_gain_db|` must be ≤ 40 dB.
/// - `knee_width_db` must be in `[0.0, 20.0]` dB.
/// - `lookahead_ms` must be in `[0.0, 20.0]` ms.
/// - `side_chain` must satisfy its own invariants.
#[cfg(feature = "dynamic-range")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct CompressorConfig {
    /// Level above which gain reduction begins, in dBFS.
    ///
    /// Must be ≤ 0. Typical range: `[-40.0, 0.0]`.
    pub threshold_db: f64,

    /// Ratio of input level change to output level change above the threshold.
    ///
    /// `1.0` = no compression; `∞` (very large) = limiting. Must be ≥ 1.0.
    /// Typical values: `2.0` (light) to `10.0` (heavy).
    pub ratio: f64,

    /// Attack time constant `τ_A` of the level detector, in milliseconds.
    ///
    /// The detector follows an upward step as `1 − e^{−t/τ_A}`: 63.2 % after
    /// `τ_A`, 10–90 % rise time `τ_A·ln 9 ≈ 2.2·τ_A`, 99 % after about `4.6·τ_A`.
    /// Smoothing coefficient `a_A = e^{−1/(τ_A·f_s)}`. Shorter attack catches
    /// transients; longer attack lets them through.
    /// Valid range: `[0.01, 1000.0]` ms.
    pub attack_ms: f64,

    /// Release time constant `τ_R` of the level detector, in milliseconds.
    ///
    /// After the level drops, the detector decays as `e^{−t/τ_R}` (36.8 % of
    /// the drop remains after `τ_R`). Smoothing coefficient
    /// `a_R = e^{−1/(τ_R·f_s)}`. Shorter release may produce pumping artefacts;
    /// longer release sounds more transparent. Valid range: `[1.0, 10000.0]` ms.
    pub release_ms: f64,

    /// Gain added after compression to compensate for level reduction, in dB.
    ///
    /// Positive values restore loudness lost during gain reduction.
    /// Valid range: `[-40.0, 40.0]` dB.
    pub makeup_gain_db: f64,

    /// Transition shape at the threshold.
    pub knee_type: KneeType,

    /// Total width `W` of the soft-knee region in dB, centred on the threshold.
    ///
    /// The knee spans `[threshold_db − W/2, threshold_db + W/2]` (quadratic knee).
    /// Only meaningful when `knee_type = KneeType::Soft`. `0.0` is equivalent
    /// to a hard knee. Valid range: `[0.0, 20.0]` dB.
    pub knee_width_db: f64,

    /// Algorithm used to estimate the signal level for gain-reduction decisions.
    pub detection_method: DynamicRangeMethod,

    /// Side-chain routing and filtering configuration.
    pub side_chain: SideChainConfig,

    /// Lookahead time in milliseconds.
    ///
    /// The detector sees each sample `N_L = round(lookahead_ms·10⁻³·f_s)` samples
    /// before it is output, and the largest gain reduction over that window is
    /// applied, so gain reduction starts before a peak is reached. A real-time
    /// compressor would add `N_L` samples of latency; the offline processing in
    /// this crate compensates it, so the output stays aligned with the input.
    /// Valid range: `[0.0, 20.0]` ms.
    pub lookahead_ms: f64,
}

#[cfg(feature = "dynamic-range")]
impl CompressorConfig {
    /// Creates a compressor configuration using default values.
    ///
    /// Equivalent to [`CompressorConfig::default()`]: threshold -12 dBFS,
    /// ratio 4:1, attack 5 ms, release 50 ms, soft knee, no makeup gain.
    ///
    /// # Returns
    ///
    /// A [`CompressorConfig`] suitable as a general-purpose starting point.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// A preset optimised for lead vocals.
    ///
    /// Moderate ratio and soft knee for transparent vocal control.
    /// Threshold -18 dBFS, ratio 3:1, attack 2 ms, release 100 ms.
    ///
    /// # Returns
    ///
    /// A [`CompressorConfig`] tuned for typical vocal dynamics.
    #[inline]
    #[must_use]
    pub const fn vocal() -> Self {
        Self {
            threshold_db: -18.0,
            ratio: 3.0,
            attack_ms: 2.0,
            release_ms: 100.0,
            makeup_gain_db: 3.0,
            knee_type: KneeType::Soft,
            knee_width_db: 4.0,
            detection_method: DynamicRangeMethod::Rms,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 0.0,
        }
    }

    /// A preset optimised for drums and percussive material.
    ///
    /// High ratio, fast attack and release, hard knee for punchy transient
    /// control. Threshold -8 dBFS, ratio 6:1, attack 0.1 ms, release 20 ms.
    ///
    /// # Returns
    ///
    /// A [`CompressorConfig`] tuned for percussive signals.
    #[inline]
    #[must_use]
    pub const fn drum() -> Self {
        Self {
            threshold_db: -8.0,
            ratio: 6.0,
            attack_ms: 0.1,
            release_ms: 20.0,
            makeup_gain_db: 2.0,
            knee_type: KneeType::Hard,
            knee_width_db: 0.5,
            detection_method: DynamicRangeMethod::Peak,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 0.0,
        }
    }

    /// A preset for mix-bus (glue) compression.
    ///
    /// Low ratio, slow attack and release, wide soft knee for transparent
    /// cohesion across a full mix. Threshold -20 dBFS, ratio 2:1, attack 10 ms,
    /// release 200 ms.
    ///
    /// # Returns
    ///
    /// A [`CompressorConfig`] tuned for bus compression.
    #[inline]
    #[must_use]
    pub const fn bus() -> Self {
        Self {
            threshold_db: -20.0,
            ratio: 2.0,
            attack_ms: 10.0,
            release_ms: 200.0,
            makeup_gain_db: 1.0,
            knee_type: KneeType::Soft,
            knee_width_db: 6.0,
            detection_method: DynamicRangeMethod::Rms,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 0.0,
        }
    }

    /// Validates all compressor parameters.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - target sample rate in Hz; forwarded to side-chain validation.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all parameter bounds are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] for the first
    /// violated constraint (threshold, ratio, attack, release, makeup gain, knee
    /// width, lookahead, or side-chain).
    #[inline]
    pub fn validate(self, sample_rate: f64) -> AudioSampleResult<Self> {
        if self.threshold_db.is_nan() || self.threshold_db > 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "threshold_db",
                format!(
                    "got {} dB; the threshold must be at or below 0 dB",
                    self.threshold_db
                ),
            )));
        }

        if self.ratio.is_nan() || self.ratio < 1.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "ratio",
                format!(
                    "got {}; the ratio must be 1.0 or greater (4.0 means 4:1)",
                    self.ratio
                ),
            )));
        }

        if !(0.01..=1000.0).contains(&self.attack_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "attack_ms",
                self.attack_ms,
                0.01,
                1000.0,
                "the attack time is in milliseconds",
            )));
        }

        if !(1.0..=10000.0).contains(&self.release_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "release_ms",
                self.release_ms,
                1.0,
                10000.0,
                "the release time is in milliseconds",
            )));
        }

        if !(-40.0..=40.0).contains(&self.makeup_gain_db) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "makeup_gain_db",
                self.makeup_gain_db,
                -40.0,
                40.0,
                "the makeup gain is in dB",
            )));
        }

        if !(0.0..=20.0).contains(&self.knee_width_db) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "knee_width_db",
                self.knee_width_db,
                0.0,
                20.0,
                "the knee width is in dB",
            )));
        }

        if !(0.0..=20.0).contains(&self.lookahead_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "lookahead_ms",
                self.lookahead_ms,
                0.0,
                20.0,
                "the lookahead time is in milliseconds",
            )));
        }

        self.side_chain.validate(sample_rate)?;
        Ok(self)
    }
}

#[cfg(feature = "dynamic-range")]
impl Default for CompressorConfig {
    fn default() -> Self {
        Self {
            threshold_db: -12.0,
            ratio: 4.0,
            attack_ms: 5.0,
            release_ms: 50.0,
            makeup_gain_db: 0.0,
            knee_type: KneeType::Soft,
            knee_width_db: 2.0,
            detection_method: DynamicRangeMethod::Rms,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 0.0,
        }
    }
}

/// Configuration for a peak limiter.
///
/// ## Purpose
///
/// Specifies all parameters controlling the limiter's ceiling enforcement:
/// the maximum output level, envelope times, knee shape, detection method,
/// side-chain routing, lookahead, and true-peak detection.
///
/// The limiter works on the smoothed detector envelope, so it is not a
/// brick-wall limiter: the ceiling holds once the envelope has settled, and
/// transients shorter than a few attack time constants can exceed it. With
/// [`isp_limiting`][LimiterConfig::isp_limiting] the detector reads true
/// (inter-sample) peaks; without it, sample peaks.
///
/// ## Intended Usage
///
/// Use one of the presets (`transparent`, `mastering`, `broadcast`) or build
/// from scratch with [`LimiterConfig::new`]. Call
/// [`validate`][LimiterConfig::validate] before passing to a limiter function.
///
/// ## Invariants
///
/// - `ceiling_db` must be ≤ 0.
/// - `attack_ms` must be in `[0.001, 100.0]` ms.
/// - `release_ms` must be in `[1.0, 10000.0]` ms.
/// - `knee_width_db` must be in `[0.0, 10.0]` dB.
/// - `lookahead_ms` must be in `[0.0, 20.0]` ms.
/// - `side_chain` must satisfy its own invariants.
#[cfg(feature = "dynamic-range")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct LimiterConfig {
    /// Maximum allowable output level in dBFS.
    ///
    /// The static curve never maps an envelope level above this value, and a
    /// steady signal settles at or below it. Short transients can overshoot it
    /// (see the type documentation). Must be ≤ 0. Typical range: `[-3.0, -0.1]`.
    pub ceiling_db: f64,

    /// Attack time constant `τ_A` of the level detector, in ms.
    ///
    /// The detector follows an upward step as `1 − e^{−t/τ_A}` (63.2 % after
    /// `τ_A`). A short attack, together with a lookahead of at least `5·τ_A`,
    /// keeps overshoot small. Valid range: `[0.001, 100.0]` ms.
    pub attack_ms: f64,

    /// Release time constant `τ_R` of the level detector, in ms.
    ///
    /// After the level drops, the detector decays as `e^{−t/τ_R}`.
    /// Valid range: `[1.0, 10000.0]` ms.
    pub release_ms: f64,

    /// Transition shape at the ceiling.
    pub knee_type: KneeType,

    /// Total width `W` of the soft-knee region in dB, spanning
    /// `[ceiling_db − W/2, ceiling_db + W/2]`.
    ///
    /// Gain reduction starts at `ceiling_db − W/2`; the static output reaches
    /// the ceiling at `ceiling_db + W/2` and never exceeds it.
    /// Only meaningful when `knee_type = KneeType::Soft`. Valid range: `[0.0, 10.0]` dB.
    pub knee_width_db: f64,

    /// Algorithm used to estimate peak or RMS level for gain-reduction decisions.
    pub detection_method: DynamicRangeMethod,

    /// Side-chain routing and filtering configuration.
    pub side_chain: SideChainConfig,

    /// Lookahead time in milliseconds.
    ///
    /// The detector sees each sample `N_L = round(lookahead_ms·10⁻³·f_s)` samples
    /// before it is output and the largest gain reduction over that window is
    /// applied, so reduction begins ahead of approaching peaks. A real-time
    /// limiter would add `N_L` samples of latency; the offline processing here
    /// compensates it. Valid range: `[0.0, 20.0]` ms.
    pub lookahead_ms: f64,

    /// Inter-sample peak (true-peak) detection.
    ///
    /// When `true`, the peak detector reads the true peak of the detector signal
    /// instead of its sample peaks: the signal is interpolated at the three
    /// points between each pair of samples (4× oversampling, 12-tap
    /// Kaiser-windowed sinc phases, as in ITU-R BS.1770), and sample `n` is
    /// detected at the largest magnitude within one sample of it. A full-scale
    /// sine at `f_s/4` sampled 45° off its peaks reads 0 dBTP instead of
    /// −3 dBFS. The estimate is within about 0.1 dB of an ideal 4× reading up to
    /// 0.45·`f_s`; 4× oversampling itself can read a peak up to 0.7 dB low near
    /// the Nyquist frequency. RMS detection is unaffected; `Hybrid` uses the true
    /// peak for its peak half. The interpolation reads six samples on either
    /// side of each point, which offline processing of the whole buffer has, so
    /// it adds no latency. Like the rest of the limiter, this is not a
    /// brick-wall guarantee (see the type documentation).
    pub isp_limiting: bool,
}

#[cfg(feature = "dynamic-range")]
impl LimiterConfig {
    /// Creates a limiter configuration with every parameter specified explicitly.
    ///
    /// # Arguments
    ///
    /// - `ceiling_db` - maximum output level in dBFS; must be ≤ 0.\
    /// - `attack_ms` - attack time in milliseconds; must be in `[0.001, 100.0]`.\
    /// - `release_ms` - release time in milliseconds; must be in `[1.0, 10000.0]`.\
    /// - `knee_type` - transition shape at the ceiling.\
    /// - `knee_width_db` - soft-knee width in dB; in `[0.0, 10.0]`.\
    /// - `detection_method` - level estimation algorithm.\
    /// - `lookahead_ms` - lookahead delay in milliseconds; in `[0.0, 20.0]`.\
    /// - `isp_filtering` - stored as `isp_limiting`: true-peak detection.
    ///
    /// # Returns
    ///
    /// A [`LimiterConfig`] with `side_chain` set to `SideChainConfig::disabled()`.
    /// Use [`validate`][LimiterConfig::validate] to verify constraints.
    #[inline]
    #[must_use]
    pub const fn new(
        ceiling_db: f64,
        attack_ms: f64,
        release_ms: f64,
        knee_type: KneeType,
        knee_width_db: f64,
        detection_method: DynamicRangeMethod,
        lookahead_ms: f64,
        isp_filtering: bool,
    ) -> Self {
        Self {
            ceiling_db,
            attack_ms,
            release_ms,
            knee_type,
            knee_width_db,
            detection_method,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms,
            isp_limiting: isp_filtering,
        }
    }

    /// A preset for low-audibility peak limiting.
    ///
    /// Very fast attack and soft knee for transparent operation at -0.1 dBFS.
    /// Suitable for final-stage limiting where audible artefacts are undesirable.
    ///
    /// # Returns
    ///
    /// A [`LimiterConfig`] with ceiling -0.1 dBFS, attack 0.1 ms, release 100 ms,
    /// 5 ms lookahead, soft knee 2 dB, peak detection, and `isp_limiting = true`
    /// (true-peak detection).
    #[inline]
    #[must_use]
    pub const fn transparent() -> Self {
        Self {
            ceiling_db: -0.1,
            attack_ms: 0.1,
            release_ms: 100.0,
            knee_type: KneeType::Soft,
            knee_width_db: 2.0,
            detection_method: DynamicRangeMethod::Peak,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 5.0,
            isp_limiting: true,
        }
    }

    /// A preset for mastering-grade limiting.
    ///
    /// Hybrid detection and a longer lookahead for optimal loudness management
    /// at -0.3 dBFS.
    ///
    /// # Returns
    ///
    /// A [`LimiterConfig`] with ceiling -0.3 dBFS, attack 1 ms, release 200 ms,
    /// 10 ms lookahead, soft knee 3 dB, hybrid detection, and
    /// `isp_limiting = true` (true-peak detection).
    #[inline]
    #[must_use]
    pub const fn mastering() -> Self {
        Self {
            ceiling_db: -0.3,
            attack_ms: 1.0,
            release_ms: 200.0,
            knee_type: KneeType::Soft,
            knee_width_db: 3.0,
            detection_method: DynamicRangeMethod::Hybrid,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 10.0,
            isp_limiting: true,
        }
    }

    /// A preset for broadcast-style peak limiting.
    ///
    /// Hard knee and fast attack targeting a -1.0 dB true-peak ceiling. With
    /// a 0.5 ms attack the envelope sags between the peaks of low-frequency
    /// waveforms (a 1 kHz full-scale sine at 48 kHz comes out about 0.3 dB over
    /// the ceiling), so this is not a compliance-grade true-peak limiter.
    ///
    /// # Returns
    ///
    /// A [`LimiterConfig`] with ceiling -1.0 dBFS, attack 0.5 ms, release 50 ms,
    /// 2 ms lookahead, peak detection, and `isp_limiting = true` (true-peak
    /// detection).
    #[inline]
    #[must_use]
    pub const fn broadcast() -> Self {
        Self {
            ceiling_db: -1.0,
            attack_ms: 0.5,
            release_ms: 50.0,
            knee_type: KneeType::Hard,
            knee_width_db: 0.5,
            detection_method: DynamicRangeMethod::Peak,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 2.0,
            isp_limiting: true,
        }
    }

    /// Validates all limiter parameters.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - target sample rate in Hz; forwarded to side-chain validation.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all constraints hold.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] for the first
    /// violated constraint (ceiling, attack, release, knee width, lookahead, or
    /// side-chain).
    #[inline]
    pub fn validate(self, sample_rate: f64) -> AudioSampleResult<Self> {
        if self.ceiling_db.is_nan() || self.ceiling_db > 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "ceiling_db",
                format!(
                    "got {} dB; the ceiling must be at or below 0 dB",
                    self.ceiling_db
                ),
            )));
        }

        if !(0.001..=100.0).contains(&self.attack_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "attack_ms",
                self.attack_ms,
                0.001,
                100.0,
                "the attack time is in milliseconds",
            )));
        }

        if !(1.0..=10000.0).contains(&self.release_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "release_ms",
                self.release_ms,
                1.0,
                10000.0,
                "the release time is in milliseconds",
            )));
        }

        if !(0.0..=10.0).contains(&self.knee_width_db) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "knee_width_db",
                self.knee_width_db,
                0.0,
                10.0,
                "the knee width is in dB",
            )));
        }

        if !(0.0..=20.0).contains(&self.lookahead_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "lookahead_ms",
                self.lookahead_ms,
                0.0,
                20.0,
                "the lookahead time is in milliseconds",
            )));
        }

        self.side_chain.validate(sample_rate)?;
        Ok(self)
    }
}

#[cfg(feature = "dynamic-range")]
impl Default for LimiterConfig {
    fn default() -> Self {
        Self {
            ceiling_db: -0.1,
            attack_ms: 0.5,
            release_ms: 50.0,
            knee_type: KneeType::Soft,
            knee_width_db: 1.0,
            detection_method: DynamicRangeMethod::Peak,
            side_chain: SideChainConfig::disabled(),
            lookahead_ms: 2.0,
            isp_limiting: true,
        }
    }
}

/// Configuration for a noise gate.
///
/// ## Purpose
///
/// Specifies the parameters controlling a noise gate: the threshold below which
/// the signal is attenuated, the attenuation ratio, and the attack and release
/// envelope times. Peak detection is always used for gating.
///
/// ## Intended Usage
///
/// Use [`GateConfig::new`] (which delegates to [`Default`]) or a preset such as
/// [`GateConfig::noise_gate`] as a starting point. Call
/// [`validate`][GateConfig::validate] to check parameter bounds before passing
/// to a gate function.
///
/// ## Invariants
///
/// - `ratio` must be `> 0.0`.
/// - `attack_ms` must be in `[0.01, 1000.0]` ms.
/// - `release_ms` must be in `[1.0, 10000.0]` ms.
#[cfg(feature = "dynamic-range")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct GateConfig {
    /// Gate threshold in dBFS. Signals below this level are attenuated.
    ///
    /// Typical range: `[-80.0, 0.0]`.
    pub threshold_db: f64,

    /// Downward-expansion ratio `R` applied below the threshold (1:R).
    ///
    /// For an envelope level `L < T` the gain is reduced by `(R − 1)·(T − L)` dB,
    /// so the output level is `T − R·(T − L)`: each dB below the threshold
    /// becomes `R` dB below it. `R = 10` turns a signal 20 dB under the
    /// threshold into one 200 dB under it (effectively closed). `R = 1` is
    /// unity gain; `0 < R < 1` boosts signals below the threshold. There is no
    /// range (maximum attenuation) parameter. Must be `> 0.0`.
    pub ratio: f64,

    /// Attack time constant of the level detector in milliseconds.
    ///
    /// Controls how quickly the gate opens when the signal rises above the
    /// threshold: the envelope follows an upward step as `1 − e^{−t/τ}`.
    /// Valid range: `[0.01, 1000.0]` ms.
    pub attack_ms: f64,

    /// Release time constant of the level detector in milliseconds.
    ///
    /// Controls how quickly the gate closes when the signal falls below the
    /// threshold: the envelope decays as `e^{−t/τ}`.
    /// Valid range: `[1.0, 10000.0]` ms.
    pub release_ms: f64,
}

#[cfg(feature = "dynamic-range")]
impl GateConfig {
    /// Creates a gate configuration using default values.
    ///
    /// Equivalent to [`GateConfig::default()`]: threshold -40 dBFS, ratio 10:1,
    /// attack 1 ms, release 100 ms.
    ///
    /// # Returns
    ///
    /// A [`GateConfig`] suitable as a general-purpose starting point.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a gate configuration with every parameter specified explicitly.
    ///
    /// # Arguments
    ///
    /// - `threshold_db` - gate threshold in dBFS.\
    /// - `ratio` - downward-expansion ratio `R` below the threshold (reduction
    ///   `(R − 1)·(T − L)` dB); must be `> 0.0`.\
    /// - `attack_ms` - attack time in milliseconds; in `[0.01, 1000.0]`.\
    /// - `release_ms` - release time in milliseconds; in `[1.0, 10000.0]`.
    ///
    /// # Returns
    ///
    /// A [`GateConfig`]. Use [`validate`][GateConfig::validate] to verify
    /// constraints.
    #[inline]
    #[must_use]
    pub const fn with_params(
        threshold_db: f64,
        ratio: f64,
        attack_ms: f64,
        release_ms: f64,
    ) -> Self {
        Self {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
        }
    }

    /// A preset for general-purpose noise gating.
    ///
    /// Moderate threshold and a high ratio for firmly attenuating background
    /// noise and room tone between phrases. Threshold -45 dBFS, ratio 20:1,
    /// attack 0.5 ms, release 150 ms.
    ///
    /// # Returns
    ///
    /// A [`GateConfig`] tuned for noise suppression.
    #[inline]
    #[must_use]
    pub const fn noise_gate() -> Self {
        Self {
            threshold_db: -45.0,
            ratio: 20.0,
            attack_ms: 0.5,
            release_ms: 150.0,
        }
    }

    /// Validates all gate parameters.
    ///
    /// # Returns
    ///
    /// `Ok(())` if all parameter bounds are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] for the first
    /// violated constraint (ratio, attack, or release).
    #[inline]
    pub fn validate(&self) -> AudioSampleResult<()> {
        // A ratio of zero (or negative) is meaningless for a 1:R expander
        // (it would turn the attenuation into a boost of at least the
        // undershoot), so reject it.
        if self.ratio.is_nan() || self.ratio <= 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "ratio",
                format!("got {}; the gate ratio must be above 0", self.ratio),
            )));
        }

        if !(0.01..=1000.0).contains(&self.attack_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "attack_ms",
                self.attack_ms,
                0.01,
                1000.0,
                "the attack time is in milliseconds",
            )));
        }

        if !(1.0..=10000.0).contains(&self.release_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "release_ms",
                self.release_ms,
                1.0,
                10000.0,
                "the release time is in milliseconds",
            )));
        }

        Ok(())
    }
}

#[cfg(feature = "dynamic-range")]
impl Default for GateConfig {
    fn default() -> Self {
        Self {
            threshold_db: -40.0,
            ratio: 10.0,
            attack_ms: 1.0,
            release_ms: 100.0,
        }
    }
}

/// Configuration for a downward expander.
///
/// ## Purpose
///
/// Specifies the parameters controlling an expander: the threshold below which
/// the signal is attenuated, the expansion ratio, and the attack and release
/// envelope times. RMS detection is always used for expansion.
///
/// ## Intended Usage
///
/// Use [`ExpanderConfig::new`] (which delegates to [`Default`]) or a preset such
/// as [`ExpanderConfig::gentle`] as a starting point. Call
/// [`validate`][ExpanderConfig::validate] to check parameter bounds before
/// passing to an expander function.
///
/// ## Invariants
///
/// - `ratio` must be `> 0.0`.
/// - `attack_ms` must be in `[0.01, 1000.0]` ms.
/// - `release_ms` must be in `[1.0, 10000.0]` ms.
#[cfg(feature = "dynamic-range")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct ExpanderConfig {
    /// Expansion threshold in dBFS. Signals below this level are attenuated.
    ///
    /// Typical range: `[-80.0, 0.0]`.
    pub threshold_db: f64,

    /// Downward-expansion ratio `R` applied below the threshold (1:R).
    ///
    /// For an RMS envelope level `L < T` the gain is reduced by
    /// `(R − 1)·(T − L)` dB, so the output level is `T − R·(T − L)`. Values
    /// greater than `1.0` produce increasing attenuation the further the
    /// signal falls below the threshold. Must be `> 0.0`.
    pub ratio: f64,

    /// Attack time constant of the level detector in milliseconds
    /// (63.2 % of an upward step after this time).
    ///
    /// Valid range: `[0.01, 1000.0]` ms.
    pub attack_ms: f64,

    /// Release time constant of the level detector in milliseconds
    /// (the envelope decays as `e^{−t/τ}` after a drop).
    ///
    /// Valid range: `[1.0, 10000.0]` ms.
    pub release_ms: f64,
}

#[cfg(feature = "dynamic-range")]
impl ExpanderConfig {
    /// Creates an expander configuration using default values.
    ///
    /// Equivalent to [`ExpanderConfig::default()`]: threshold -40 dBFS,
    /// ratio 2:1, attack 1 ms, release 100 ms.
    ///
    /// # Returns
    ///
    /// An [`ExpanderConfig`] suitable as a general-purpose starting point.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an expander configuration with every parameter specified explicitly.
    ///
    /// # Arguments
    ///
    /// - `threshold_db` - expansion threshold in dBFS.\
    /// - `ratio` - expansion ratio below the threshold; must be `> 0.0`.\
    /// - `attack_ms` - attack time in milliseconds; in `[0.01, 1000.0]`.\
    /// - `release_ms` - release time in milliseconds; in `[1.0, 10000.0]`.
    ///
    /// # Returns
    ///
    /// An [`ExpanderConfig`]. Use [`validate`][ExpanderConfig::validate] to
    /// verify constraints.
    #[inline]
    #[must_use]
    pub const fn with_params(
        threshold_db: f64,
        ratio: f64,
        attack_ms: f64,
        release_ms: f64,
    ) -> Self {
        Self {
            threshold_db,
            ratio,
            attack_ms,
            release_ms,
        }
    }

    /// A preset for gentle downward expansion.
    ///
    /// A low ratio and relaxed envelope times for subtle dynamic-range
    /// enhancement without obvious pumping. Threshold -50 dBFS, ratio 1.5:1,
    /// attack 5 ms, release 200 ms.
    ///
    /// # Returns
    ///
    /// An [`ExpanderConfig`] tuned for transparent expansion.
    #[inline]
    #[must_use]
    pub const fn gentle() -> Self {
        Self {
            threshold_db: -50.0,
            ratio: 1.5,
            attack_ms: 5.0,
            release_ms: 200.0,
        }
    }

    /// Validates all expander parameters.
    ///
    /// # Returns
    ///
    /// `Ok(())` if all parameter bounds are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] for the first
    /// violated constraint (ratio, attack, or release).
    #[inline]
    pub fn validate(&self) -> AudioSampleResult<()> {
        // Guard against a zero/negative ratio. The valid expansion domain is
        // `ratio > 0.0`; values <= 0.0 are nonsensical and mirror the gate's
        // division-by-zero hazard, so reject them rather than produce garbage.
        if self.ratio.is_nan() || self.ratio <= 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "ratio",
                format!("got {}; the expander ratio must be above 0", self.ratio),
            )));
        }

        if !(0.01..=1000.0).contains(&self.attack_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "attack_ms",
                self.attack_ms,
                0.01,
                1000.0,
                "the attack time is in milliseconds",
            )));
        }

        if !(1.0..=10000.0).contains(&self.release_ms) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "release_ms",
                self.release_ms,
                1.0,
                10000.0,
                "the release time is in milliseconds",
            )));
        }

        Ok(())
    }
}

#[cfg(feature = "dynamic-range")]
impl Default for ExpanderConfig {
    fn default() -> Self {
        Self {
            threshold_db: -40.0,
            ratio: 2.0,
            attack_ms: 1.0,
            release_ms: 100.0,
        }
    }
}

/// Adaptive thresholding strategy for peak picking.
///
/// Determines how dynamic detection thresholds are estimated from the
/// onset strength function over time.
#[cfg(feature = "peak-picking")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum AdaptiveThresholdMethod {
    /// Delta-based adaptive threshold.
    ///
    /// `thr[i] = max(window_i) − delta`, where `window_i` is the centred
    /// window of `window_size` values around i. Only peaks within `delta` of
    /// the largest value in their window pass, so a window much longer than
    /// the spacing between onsets keeps only the strongest onset in it.
    Delta,

    /// Percentile-based adaptive threshold.
    ///
    /// `thr[i]` = the `percentile` quantile of `window_i` (linear
    /// interpolation between order statistics).
    /// More robust to outliers, slower to adapt.
    #[default]
    Percentile,

    /// Combined adaptive threshold.
    ///
    /// The larger of the delta and percentile thresholds at each position.
    Combined,
}

#[cfg(feature = "peak-picking")]
impl Display for AdaptiveThresholdMethod {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::Delta => "delta",
            Self::Percentile => "percentile",
            Self::Combined => "combined",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "peak-picking")]
impl FromStr for AdaptiveThresholdMethod {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "delta" | "offset" => Ok(Self::Delta),
            "percentile" | "quantile" | "pct" => Ok(Self::Percentile),
            "combined" | "hybrid" | "mixed" => Ok(Self::Combined),
            _ => Err(EnumParseError::new(
                "AdaptiveThresholdMethod",
                s,
                &[
                    "delta",
                    "offset",
                    "percentile",
                    "quantile",
                    "pct",
                    "combined",
                    "hybrid",
                    "mixed",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "peak-picking")]
impl TryFrom<&str> for AdaptiveThresholdMethod {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Parameters for adaptive threshold estimation in peak picking.
///
/// ## Purpose
///
/// Controls how a dynamic detection threshold is derived from the local
/// statistics of the onset strength function. A well-tuned adaptive threshold
/// adapts to varying signal conditions and reduces both false positives and
/// missed detections compared to a fixed threshold.
///
/// ## Intended Usage
///
/// Use one of the type-specific constructors (`delta`, `percentile`, `combined`)
/// rather than `new` for most scenarios. Attach the result to
/// [`PeakPickingConfig::adaptive_threshold`]. Call
/// [`validate`][AdaptiveThresholdConfig::validate] to check parameter bounds.
///
/// ## Invariants
///
/// - `delta` must be ≥ 0.0.
/// - `percentile` must be in `[0.0, 1.0]`.
/// - `window_size` must be > 0.
/// - `min_threshold` must be ≥ 0.0.
/// - `max_threshold` must be > `min_threshold`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg(feature = "peak-picking")]
#[non_exhaustive]
pub struct AdaptiveThresholdConfig {
    /// Algorithm used to derive the adaptive threshold.
    pub method: AdaptiveThresholdMethod,

    /// Fixed offset subtracted from the local maximum for delta-based
    /// thresholding (`thr = max(window) − delta`), in the units of the
    /// (normalised) onset strength.
    ///
    /// Larger values lower the threshold and admit weaker peaks; smaller
    /// values keep only peaks close to the local maximum. Must be ≥ 0.0.
    /// Typical range: `[0.01, 0.1]`.
    pub delta: f64,

    /// Percentile of the local distribution used as the threshold.
    ///
    /// Higher percentiles (closer to 1.0) yield a more conservative threshold
    /// and fewer detections. Must be in `[0.0, 1.0]`.
    pub percentile: f64,

    /// Length of the local analysis window, in elements of the onset strength
    /// function. When used by onset detection these are **frames** (one frame
    /// = `hop_size` audio samples), not audio samples: 1024 frames at a hop of
    /// 512 samples and 44.1 kHz span about 11.9 s. The window is centred
    /// (`i − ⌊w/2⌋ ..= i + ⌊w/2⌋`) and truncated at the signal edges.
    ///
    /// Larger windows produce more stable thresholds but respond more slowly
    /// to changes in signal dynamics. Must be > 0.
    pub window_size: usize,

    /// Floor below which the threshold will never drop.
    ///
    /// Prevents over-sensitivity when the onset strength is very low.
    /// Must be ≥ 0.0 and less than `max_threshold`.
    pub min_threshold: f64,

    /// Ceiling above which the threshold will never rise.
    ///
    /// Prevents under-sensitivity when the onset strength is very high.
    /// Must be > `min_threshold`.
    pub max_threshold: f64,
}

#[cfg(feature = "peak-picking")]
impl AdaptiveThresholdConfig {
    /// Creates an adaptive threshold configuration with all fields specified.
    ///
    /// Prefer the type-specific constructors (`delta`, `percentile`, `combined`)
    /// for typical usage.
    ///
    /// # Arguments
    ///
    /// - `method` - threshold estimation algorithm.\
    /// - `delta` - offset for delta-based estimation; must be ≥ 0.0.\
    /// - `percentile` - percentile for distribution-based estimation; in `[0.0, 1.0]`.\
    /// - `window_size` - local analysis window in onset-function elements (frames); must be > 0.\
    /// - `min_threshold` - lower clamp on the computed threshold; must be ≥ 0.0.\
    /// - `max_threshold` - upper clamp on the computed threshold; must be > `min_threshold`.
    ///
    /// # Returns
    ///
    /// An [`AdaptiveThresholdConfig`] with the specified values. Use
    /// [`validate`][AdaptiveThresholdConfig::validate] to verify constraints.
    #[inline]
    #[must_use]
    pub const fn new(
        method: AdaptiveThresholdMethod,
        delta: f64,
        percentile: f64,
        window_size: usize,
        min_threshold: f64,
        max_threshold: f64,
    ) -> Self {
        Self {
            method,
            delta,
            percentile,
            window_size,
            min_threshold,
            max_threshold,
        }
    }

    /// Creates a delta-based adaptive threshold configuration.
    ///
    /// # Arguments
    ///
    /// - `delta` - fixed offset added to local maxima; must be ≥ 0.0.\
    /// - `window_size` - local analysis window in onset-function elements (frames); must be > 0.
    ///
    /// # Returns
    ///
    /// An [`AdaptiveThresholdConfig`] with `method = Delta`, `percentile = 0.9`,
    /// and threshold bounds `[0.01, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn delta(delta: f64, window_size: usize) -> Self {
        Self {
            method: AdaptiveThresholdMethod::Delta,
            delta,
            percentile: 0.9,
            window_size,
            min_threshold: 0.01,
            max_threshold: 1.0,
        }
    }

    /// Creates a percentile-based adaptive threshold configuration.
    ///
    /// # Arguments
    ///
    /// - `percentile` - distribution percentile used as the threshold; must be in `[0.0, 1.0]`.\
    /// - `window_size` - local analysis window in onset-function elements (frames); must be > 0.
    ///
    /// # Returns
    ///
    /// An [`AdaptiveThresholdConfig`] with `method = Percentile`, `delta = 0.05`,
    /// and threshold bounds `[0.01, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn percentile(percentile: f64, window_size: usize) -> Self {
        Self {
            method: AdaptiveThresholdMethod::Percentile,
            delta: 0.05,
            percentile,
            window_size,
            min_threshold: 0.01,
            max_threshold: 1.0,
        }
    }

    /// Creates a combined delta + percentile adaptive threshold configuration.
    ///
    /// # Arguments
    ///
    /// - `delta` - delta offset component; must be ≥ 0.0.\
    /// - `percentile` - percentile component; must be in `[0.0, 1.0]`.\
    /// - `window_size` - local analysis window in onset-function elements (frames); must be > 0.
    ///
    /// # Returns
    ///
    /// An [`AdaptiveThresholdConfig`] with `method = Combined` and threshold
    /// bounds `[0.01, 1.0]`.
    #[inline]
    #[must_use]
    pub const fn combined(delta: f64, percentile: f64, window_size: usize) -> Self {
        Self {
            method: AdaptiveThresholdMethod::Combined,
            delta,
            percentile,
            window_size,
            min_threshold: 0.01,
            max_threshold: 1.0,
        }
    }

    /// Sets the lower clamp on the computed threshold.
    ///
    /// # Arguments
    ///
    /// - `min_threshold` - new minimum; must be ≥ 0.0 and < `max_threshold`.
    #[inline]
    pub const fn set_min_threshold(&mut self, min_threshold: f64) {
        self.min_threshold = min_threshold;
    }

    /// Sets the upper clamp on the computed threshold.
    ///
    /// # Arguments
    ///
    /// - `max_threshold` - new maximum; must be > `min_threshold`.
    #[inline]
    pub const fn set_max_threshold(&mut self, max_threshold: f64) {
        self.max_threshold = max_threshold;
    }

    /// Validates all parameter constraints.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all constraints hold.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] for the first
    /// violated constraint: `delta < 0`, `percentile` outside `[0, 1]`,
    /// `window_size == 0`, `min_threshold < 0`, or `max_threshold ≤ min_threshold`.
    #[inline]
    pub fn validate(self) -> AudioSampleResult<Self> {
        if self.delta.is_nan() || self.delta < 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "delta",
                format!("got {}; delta must be 0 or more", self.delta),
            )));
        }

        if !(0.0..=1.0).contains(&self.percentile) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "percentile",
                self.percentile,
                0.0,
                1.0,
                "the percentile is a fraction (0.9 means the 90th percentile)",
            )));
        }

        if self.window_size == 0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "window_size",
                "got 0; the window must hold at least one frame",
            )));
        }

        if self.min_threshold.is_nan() || self.min_threshold < 0.0 {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "min_threshold",
                format!(
                    "got {}; min_threshold must be 0 or more",
                    self.min_threshold
                ),
            )));
        }

        if self.max_threshold.is_nan() || self.max_threshold <= self.min_threshold {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "max_threshold",
                format!(
                    "max_threshold {} is not above min_threshold {}; raise max_threshold",
                    self.max_threshold, self.min_threshold
                ),
            )));
        }

        Ok(self)
    }
}

#[cfg(feature = "peak-picking")]
impl Default for AdaptiveThresholdConfig {
    fn default() -> Self {
        Self {
            method: AdaptiveThresholdMethod::Delta,
            delta: 0.05,
            percentile: 0.9,
            window_size: 1024,
            min_threshold: 0.01,
            max_threshold: 1.0,
        }
    }
}

/// Full configuration for onset peak picking.
///
/// ## Purpose
///
/// Governs every stage of the peak-picking pipeline: optional pre-emphasis
/// filtering, optional median smoothing, optional onset-strength normalisation,
/// adaptive threshold estimation, and minimum-separation enforcement.
///
/// All lengths (`adaptive_threshold.window_size`, `min_peak_separation`,
/// `median_filter_length`) count elements of the onset strength function,
/// i.e. **frames** in onset detection, not audio samples. The default is
/// sized in frames (a 9-frame delta threshold with delta 0.07 and a floor of
/// 0.1, a 3-frame separation, no median filter: about 104 ms and 35 ms at hop
/// 512 / 44.1 kHz). The `music`, `speech` and `drums` presets are specified in
/// seconds and take the sample rate and hop size, so their frame counts span the
/// same time at any rate and hop.
///
/// ## Intended Usage
///
/// Use one of the content-specific presets (`music`, `speech`, `drums`) or
/// build from scratch with [`PeakPickingConfig::new`]. Attach to the relevant
/// peak-picking call. Call [`validate`][PeakPickingConfig::validate] to check
/// constraints before processing.
///
/// ## Invariants
///
/// - `pre_emphasis_coeff` must be in `[0.0, 1.0]`.
/// - `median_filter_length` must be an odd positive integer.
/// - `adaptive_threshold` must satisfy its own invariants.
///
/// ## Assumptions
///
/// Disabling `pre_emphasis`, `median_filter`, and `normalize_onset_strength`
/// is safe and reduces processing cost at the expense of robustness. These
/// flags are always respected regardless of the chosen preset.
#[cfg(feature = "peak-picking")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PeakPickingConfig {
    /// Parameters for adaptive threshold estimation.
    pub adaptive_threshold: AdaptiveThresholdConfig,

    /// Minimum distance between two consecutive detected peaks, in samples of
    /// the onset strength function (i.e. analysis frames, not audio samples).
    ///
    /// Prevents multiple detections from a single onset event. With a hop of
    /// 512 audio samples at 44.1 kHz one frame is about 11.6 ms, so 3 frames
    /// is about 35 ms.
    pub min_peak_separation: NonZeroUsize,

    /// Whether to apply pre-emphasis (high-pass) filtering before detection.
    ///
    /// `y[i] = o[i] − α·o[i−1]` attenuates slowly varying components, but on an
    /// onset strength function, which is already a difference of spectra, it
    /// moves every peak to the frame where the strength rises fastest, which comes
    /// before the onset. After log compression that is the first frame above the
    /// floor, up to half an analysis window early, and a peak that rises over several
    /// frames can end up below the threshold. The default and the presets leave
    /// it off.
    pub pre_emphasis: bool,

    /// First-order high-pass coefficient for pre-emphasis, in `[0.0, 1.0]`.
    ///
    /// Higher values produce stronger emphasis on rapid changes. Only used
    /// when `pre_emphasis = true`.
    pub pre_emphasis_coeff: f64,

    /// Whether to replace the onset strength by its running median before
    /// thresholding.
    ///
    /// Removes impulsive noise, but also removes genuine peaks narrower than
    /// `(median_filter_length + 1) / 2` frames: an isolated one-frame onset
    /// peak (typical for clicks and drum hits at large hop sizes) is deleted
    /// by a length-3 median. Disable it for impulsive onset functions.
    pub median_filter: bool,

    /// Kernel length of the median filter; must be an odd positive integer.
    ///
    /// Larger kernels smooth more aggressively but may merge nearby peaks.
    /// Only used when `median_filter = true`.
    pub median_filter_length: NonZeroUsize,

    /// Whether to normalise the onset strength before thresholding.
    ///
    /// Normalisation makes detection thresholds consistent across signals with
    /// different overall levels.
    pub normalize_onset_strength: bool,

    /// Normalisation method applied to onset strength when
    /// `normalize_onset_strength = true`.
    pub normalization_method: NormalizationMethod,
}

#[cfg(feature = "peak-picking")]
impl PeakPickingConfig {
    /// Creates a peak-picking configuration with all fields specified.
    ///
    /// Prefer the content-specific presets (`music`, `speech`, `drums`) for
    /// common scenarios.
    ///
    /// # Arguments
    ///
    /// - `adaptive_threshold` - adaptive threshold parameters.\
    /// - `min_peak_separation` - minimum distance between kept peaks, in onset-function frames.\
    /// - `pre_emphasis` - whether to apply pre-emphasis filtering.\
    /// - `pre_emphasis_coeff` - first-order high-pass coefficient; in `[0.0, 1.0]`.\
    /// - `median_filter` - whether to smooth with a median filter.\
    /// - `median_filter_length` - kernel size; must be an odd positive integer.\
    /// - `normalize_onset_strength` - whether to normalise onset strength.\
    /// - `normalization_method` - normalisation algorithm when `normalize_onset_strength = true`.
    ///
    /// # Returns
    ///
    /// A [`PeakPickingConfig`] with the given values. Use
    /// [`validate`][PeakPickingConfig::validate] to verify constraints.
    #[inline]
    #[must_use]
    pub const fn new(
        adaptive_threshold: AdaptiveThresholdConfig,
        min_peak_separation: NonZeroUsize,
        pre_emphasis: bool,
        pre_emphasis_coeff: f64,
        median_filter: bool,
        median_filter_length: NonZeroUsize,
        normalize_onset_strength: bool,
        normalization_method: NormalizationMethod,
    ) -> Self {
        Self {
            adaptive_threshold,
            min_peak_separation,
            pre_emphasis,
            pre_emphasis_coeff,
            median_filter,
            median_filter_length,
            normalize_onset_strength,
            normalization_method,
        }
    }

    /// A preset for note onsets in music.
    ///
    /// Combined adaptive thresholding over a 0.2 s window (delta 0.03,
    /// percentile 0.85, floor 0.1 of the normalised strength), a minimum
    /// separation of 0.1 s, no pre-emphasis (coefficient 0.95 when enabled), no
    /// median filter and peak normalisation.
    ///
    /// The durations are converted to frames of the onset strength function at
    /// `sample_rate / hop_size` frames per second: the separation to the nearest
    /// frame and the threshold window to the nearest odd number of frames, at
    /// least one. Pass the sample rate and hop size of the onset function the
    /// configuration will be applied to.
    ///
    /// Like the default, every preset floors the threshold at 0.1 of the
    /// normalised strength, which rejects the low-level ripple between onsets,
    /// and none uses the median filter: its output has flat tops, which the
    /// strict local-maximum test rejects, and it deletes peaks narrower than
    /// half its length. None uses pre-emphasis either (see
    /// [`pre_emphasis`](Self::pre_emphasis)).
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - sample rate of the audio, in Hz.\
    /// - `hop_size` - hop between onset-function frames, in audio samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use audio_samples::{nzu, sample_rate};
    /// use audio_samples::operations::types::PeakPickingConfig;
    ///
    /// // 44.1 kHz, hop 512: 86.1 frames per second.
    /// let config = PeakPickingConfig::music(sample_rate!(44100), nzu!(512));
    /// assert_eq!(config.min_peak_separation.get(), 9); // 0.1 s
    /// assert_eq!(config.adaptive_threshold.window_size, 17); // 0.2 s
    /// ```
    #[inline]
    #[must_use]
    pub fn music(sample_rate: crate::repr::SampleRate, hop_size: NonZeroUsize) -> Self {
        let frames = FrameRate::new(sample_rate, hop_size);
        let mut adaptive_threshold =
            AdaptiveThresholdConfig::combined(0.03, 0.85, frames.odd(0.2).get());
        adaptive_threshold.min_threshold = 0.1;
        Self {
            adaptive_threshold,
            min_peak_separation: frames.nearest(0.1),
            pre_emphasis: false,
            pre_emphasis_coeff: 0.95,
            median_filter: false,
            median_filter_length: crate::nzu!(3),
            normalize_onset_strength: true,
            normalization_method: NormalizationMethod::Peak,
        }
    }

    /// A preset for syllable and word onsets in speech.
    ///
    /// Delta thresholding over a 0.2 s window (delta 0.07, floor 0.1), a minimum separation
    /// of 80 ms, no pre-emphasis (coefficient 0.98 when enabled), no median filter and peak
    /// normalisation.
    /// Durations are converted to frames as in [`music`](Self::music).
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - sample rate of the audio, in Hz.\
    /// - `hop_size` - hop between onset-function frames, in audio samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use audio_samples::{nzu, sample_rate};
    /// use audio_samples::operations::types::PeakPickingConfig;
    ///
    /// // 16 kHz, hop 160 (10 ms frames).
    /// let config = PeakPickingConfig::speech(sample_rate!(16000), nzu!(160));
    /// assert_eq!(config.min_peak_separation.get(), 8); // 80 ms
    /// assert_eq!(config.adaptive_threshold.window_size, 21); // 0.2 s
    /// ```
    #[inline]
    #[must_use]
    pub fn speech(sample_rate: crate::repr::SampleRate, hop_size: NonZeroUsize) -> Self {
        let frames = FrameRate::new(sample_rate, hop_size);
        let mut adaptive_threshold = AdaptiveThresholdConfig::delta(0.07, frames.odd(0.2).get());
        adaptive_threshold.min_threshold = 0.1;
        Self {
            adaptive_threshold,
            min_peak_separation: frames.nearest(0.08),
            pre_emphasis: false,
            pre_emphasis_coeff: 0.98,
            median_filter: false,
            median_filter_length: crate::nzu!(3),
            normalize_onset_strength: true,
            normalization_method: NormalizationMethod::Peak,
        }
    }

    /// A preset for drum and other percussive onsets.
    ///
    /// Percentile thresholding over a 0.1 s window (percentile 0.95, floor 0.1), a minimum
    /// separation of 30 ms, no pre-emphasis (coefficient 0.93 when enabled), no median
    /// filter and peak normalisation. Durations are converted to frames as in
    /// [`music`](Self::music).
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - sample rate of the audio, in Hz.\
    /// - `hop_size` - hop between onset-function frames, in audio samples.
    ///
    /// # Examples
    ///
    /// ```
    /// use audio_samples::{nzu, sample_rate};
    /// use audio_samples::operations::types::PeakPickingConfig;
    ///
    /// // 48 kHz, hop 256: 187.5 frames per second.
    /// let config = PeakPickingConfig::drums(sample_rate!(48000), nzu!(256));
    /// assert_eq!(config.min_peak_separation.get(), 6); // 30 ms
    /// assert_eq!(config.adaptive_threshold.window_size, 19); // 0.1 s
    /// assert!(!config.median_filter);
    /// ```
    #[inline]
    #[must_use]
    pub fn drums(sample_rate: crate::repr::SampleRate, hop_size: NonZeroUsize) -> Self {
        let frames = FrameRate::new(sample_rate, hop_size);
        let mut adaptive_threshold =
            AdaptiveThresholdConfig::percentile(0.95, frames.odd(0.1).get());
        adaptive_threshold.min_threshold = 0.1;
        Self {
            adaptive_threshold,
            min_peak_separation: frames.nearest(0.03),
            pre_emphasis: false,
            pre_emphasis_coeff: 0.93,
            median_filter: false,
            median_filter_length: crate::nzu!(3),
            normalize_onset_strength: true,
            normalization_method: NormalizationMethod::Peak,
        }
    }

    /// Sets the minimum distance between consecutive detected peaks.
    ///
    /// # Arguments
    ///
    /// - `samples` - minimum separation in onset-strength frames.
    #[inline]
    pub const fn set_min_peak_separation(&mut self, samples: NonZeroUsize) {
        self.min_peak_separation = samples;
    }

    /// Sets the minimum distance between consecutive peaks, given in milliseconds.
    ///
    /// # Arguments
    ///
    /// - `ms` - minimum separation in milliseconds.\
    /// - `sample_rate` - rate of the onset strength function in Hz, i.e. the
    ///   frame rate `audio_sample_rate / hop_size` (the separation is counted in
    ///   onset-strength frames).
    ///
    /// The separation is `floor(ms * sample_rate / 1000)` frames, at least 1: a
    /// separation shorter than one frame (including zero, negative or NaN
    /// input) means consecutive frames may both be peaks.
    #[inline]
    pub fn set_min_peak_separation_ms(&mut self, ms: f64, sample_rate: f64) {
        // `as usize` saturates (NaN -> 0); clamp to the smallest valid value.
        let frames = (ms * sample_rate / 1000.0) as usize;
        self.min_peak_separation = NonZeroUsize::new(frames).unwrap_or(NonZeroUsize::MIN);
    }

    /// Configures pre-emphasis filtering.
    ///
    /// # Arguments
    ///
    /// - `enabled` - whether to apply pre-emphasis before peak picking.\
    /// - `coeff` - first-order high-pass coefficient; must be in `[0.0, 1.0]`.
    #[inline]
    pub const fn set_pre_emphasis(&mut self, enabled: bool, coeff: f64) {
        self.pre_emphasis = enabled;
        self.pre_emphasis_coeff = coeff;
    }

    /// Configures median smoothing.
    ///
    /// # Arguments
    ///
    /// - `enabled` - whether to apply median filtering to the onset strength.\
    /// - `length` - kernel size; must be an odd positive integer.
    #[inline]
    pub const fn set_median_filter(&mut self, enabled: bool, length: NonZeroUsize) {
        self.median_filter = enabled;
        self.median_filter_length = length;
    }

    /// Validates all parameter constraints.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all constraints hold.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] if
    /// `pre_emphasis_coeff` is outside `[0.0, 1.0]`, `median_filter_length`
    /// is even, or `adaptive_threshold` fails its own validation.
    #[inline]
    pub fn validate(self) -> AudioSampleResult<Self> {
        self.adaptive_threshold.validate()?;

        if !(0.0..=1.0).contains(&self.pre_emphasis_coeff) {
            return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                "pre_emphasis_coeff",
                self.pre_emphasis_coeff,
                0.0,
                1.0,
                "0 turns pre-emphasis off; 0.97 is a common value",
            )));
        }

        if self.median_filter_length.get().is_multiple_of(2) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "median_filter_length",
                format!(
                    "got {}; the median filter length must be odd, such as {}",
                    self.median_filter_length,
                    self.median_filter_length.get() + 1
                ),
            )));
        }

        Ok(self)
    }
}

/// General-purpose onset peak picking, tuned for onset strength functions at
/// typical hops (256 to 512 samples):
///
/// - delta thresholding over a 9-frame window (`delta` 0.07): a peak must be
///   within 0.07 of the largest value within +-4 frames;
/// - an absolute floor of 0.1 on the peak-normalised strength (`min_threshold`),
///   which rejects the low-level ripple between onsets;
/// - minimum separation of 3 frames;
/// - no pre-emphasis (coefficient 0.97 when enabled), no median filter, peak
///   normalisation.
///
/// There is no median filter because it erases single-frame peaks, and the
/// threshold window and separation stay a few frames long: at hop 512, a few
/// hundred frames already span several seconds and would suppress almost every
/// onset.
/// Converts durations to frame counts of an onset strength function computed
/// every `hop_size` samples at `sample_rate`.
#[cfg(feature = "peak-picking")]
#[derive(Debug, Clone, Copy)]
pub(crate) struct FrameRate(f64);

#[cfg(feature = "peak-picking")]
impl FrameRate {
    pub(crate) fn new(sample_rate: crate::repr::SampleRate, hop_size: NonZeroUsize) -> Self {
        Self(f64::from(sample_rate.get()) / hop_size.get() as f64)
    }

    /// `seconds` in frames, rounded to the nearest frame, at least one.
    fn nearest(self, seconds: f64) -> NonZeroUsize {
        // `as usize` saturates; the rate and durations here are finite and positive.
        NonZeroUsize::new((seconds * self.0).round() as usize).unwrap_or(NonZeroUsize::MIN)
    }

    /// `seconds` in frames, rounded to the nearest odd count (at least one), for
    /// centred windows.
    pub(crate) fn odd(self, seconds: f64) -> NonZeroUsize {
        // The nearest odd count, `2·round((x − 1)/2) + 1`, at least one.
        let half = ((seconds * self.0 - 1.0) / 2.0).round().max(0.0) as usize;
        NonZeroUsize::new(2 * half + 1).unwrap_or(NonZeroUsize::MIN)
    }
}

#[cfg(feature = "peak-picking")]
impl Default for PeakPickingConfig {
    fn default() -> Self {
        let mut adaptive_threshold = AdaptiveThresholdConfig::delta(0.07, 9);
        adaptive_threshold.min_threshold = 0.1;
        Self {
            adaptive_threshold,
            min_peak_separation: NonZeroUsize::new(3).expect("Must be non-zero"),
            pre_emphasis: false,
            pre_emphasis_coeff: 0.97,
            median_filter: false,
            median_filter_length: NonZeroUsize::new(3).expect("Must be non-zero"),
            normalize_onset_strength: true,
            normalization_method: NormalizationMethod::Peak,
        }
    }
}

/// Noise colour classification for audio perturbation and synthesis.
///
/// Different noise colours exhibit distinct spectral energy distributions,
/// influencing perceived brightness, smoothness, and temporal structure.
#[cfg(feature = "editing")]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum NoiseColor {
    /// White noise.
    ///
    /// Exhibits approximately uniform spectral energy density across the
    /// frequency spectrum, resulting in a bright and broadband character.
    #[default]
    White,

    /// Pink noise.
    ///
    /// Exhibits decreasing spectral energy with increasing frequency,
    /// producing a perceptually balanced spectrum across octaves.
    Pink,

    /// Brown (red) noise.
    ///
    /// Exhibits strongly attenuated high-frequency content, yielding a
    /// smoother and more correlated temporal structure.
    Brown,
}

#[cfg(feature = "editing")]
impl Display for NoiseColor {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        let s = match self {
            Self::White => "white",
            Self::Pink => "pink",
            Self::Brown => "brown",
        };
        f.write_str(s)
    }
}

#[cfg(feature = "editing")]
impl FromStr for NoiseColor {
    type Err = AudioSampleError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let normalised = s.trim().to_ascii_lowercase();

        match normalised.as_str() {
            "white" | "white_noise" | "whitenoise" => Ok(Self::White),
            "pink" | "pink_noise" | "pinknoise" => Ok(Self::Pink),
            "brown" | "brown_noise" | "brownian" | "red" | "red_noise" => Ok(Self::Brown),

            _ => Err(EnumParseError::new(
                "NoiseColor",
                s,
                &[
                    "white",
                    "white_noise",
                    "whitenoise",
                    "pink",
                    "pink_noise",
                    "pinknoise",
                    "brown",
                    "brownian",
                    "red",
                    "red_noise",
                ],
            )
            .into()),
        }
    }
}

#[cfg(feature = "editing")]
impl TryFrom<&str> for NoiseColor {
    type Error = AudioSampleError;

    fn try_from(value: &str) -> Result<Self, Self::Error> {
        value.parse()
    }
}

/// Type of perturbation applied to audio during data augmentation.
///
/// Each variant encodes all parameters needed for one perturbation operation.
/// Use the associated constructor functions (`gaussian_noise`, `random_gain`,
/// etc.) rather than constructing variants directly, as they set sensible
/// defaults for optional fields.
#[cfg(feature = "editing")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub enum PerturbationMethod {
    /// Adds coloured Gaussian noise to reach a target signal-to-noise ratio.
    ///
    /// Zero-mean Gaussian noise of the requested colour (white; pink ≈
    /// −3 dB/octave; brown ≈ −6 dB/octave above about 5 Hz) is generated
    /// independently per channel and scaled so that
    /// `10·log10(P_signal / P_noise) = target_snr_db` exactly, where `P` is the
    /// mean square over all samples on the normalised `[-1, 1]` scale. The
    /// noise is drawn from the config's seeded RNG when a seed is set. Valid
    /// range: `[-60, 60]` dB.
    GaussianNoise {
        /// Target signal-to-noise ratio in dB. Valid range: `[-60.0, 60.0]`.
        target_snr_db: f64,
        /// Spectral colour of the added noise.
        noise_color: NoiseColor,
    },

    /// Applies a uniformly distributed random gain within a dB range.
    ///
    /// A gain value is drawn from the uniform distribution over
    /// `[min_gain_db, max_gain_db]` and applied equally to all channels.
    RandomGain {
        /// Lower bound of the gain range in dB. Must be < `max_gain_db` and ≥ -40.0.
        min_gain_db: f64,
        /// Upper bound of the gain range in dB. Must be > `min_gain_db` and ≤ 20.0.
        max_gain_db: f64,
    },

    /// Applies a high-pass filter to attenuate low-frequency content.
    ///
    /// Simulates microphone rumble filtering or band-limited recording conditions.
    HighPassFilter {
        /// Cutoff frequency in Hz. Must be in `(0, nyquist)`.
        cutoff_hz: f64,
        /// Filter slope in dB per octave. `None` uses the default 6 dB/octave.
        /// When `Some`, must be in `[0.0, 48.0]` dB/octave.
        slope_db_per_octave: Option<f64>,
    },

    /// Applies a low-pass filter to attenuate high-frequency content.
    ///
    /// Simulates telephone bandwidth or other band-limited environments.
    LowPassFilter {
        /// Cutoff frequency in Hz. Must be in `(0, nyquist)`.
        cutoff_hz: f64,
        /// Filter slope in dB per octave. `None` uses the default 6 dB/octave.
        /// When `Some`, must be in `[0.0, 48.0]` dB/octave.
        slope_db_per_octave: Option<f64>,
    },

    /// Shifts the fundamental frequency by a fixed number of semitones.
    ///
    /// Uses a phase vocoder algorithm to preserve audio duration while shifting
    /// pitch. Valid range: `[-12.0, 12.0]` semitones.
    PitchShift {
        /// Pitch shift in semitones. Positive = higher; negative = lower.
        /// Valid range: `[-12.0, 12.0]`.
        semitones: f64,
        /// Whether to preserve spectral envelope (formants) during pitch shifting.
        ///
        /// When `true`, extracts and reapplies the spectral envelope to maintain
        /// natural vocal timbre. Useful for vocal pitch shifts to avoid "chipmunk"
        /// or "monster" effects. For non-vocal sources, this can typically be `false`.
        preserve_formants: bool,
    },
}

#[cfg(feature = "editing")]
impl PerturbationMethod {
    /// Creates a Gaussian noise perturbation targeting `target_snr_db`.
    ///
    /// # Arguments
    ///
    /// - `target_snr_db` - desired SNR in dB; valid range `[-60.0, 60.0]`.\
    /// - `noise_color` - spectral colour of the added noise.
    ///
    /// # Returns
    ///
    /// A [`PerturbationMethod::GaussianNoise`] variant.
    #[inline]
    #[must_use]
    pub const fn gaussian_noise(target_snr_db: f64, noise_color: NoiseColor) -> Self {
        Self::GaussianNoise {
            target_snr_db,
            noise_color,
        }
    }

    /// Creates a random gain perturbation within `[min_gain_db, max_gain_db]`.
    ///
    /// # Arguments
    ///
    /// - `min_gain_db` - lower bound in dB; must be ≥ -40.0 and < `max_gain_db`.\
    /// - `max_gain_db` - upper bound in dB; must be ≤ 20.0 and > `min_gain_db`.
    ///
    /// # Returns
    ///
    /// A [`PerturbationMethod::RandomGain`] variant.
    #[inline]
    #[must_use]
    pub const fn random_gain(min_gain_db: f64, max_gain_db: f64) -> Self {
        Self::RandomGain {
            min_gain_db,
            max_gain_db,
        }
    }

    /// Creates a high-pass filter perturbation with the default 6 dB/octave slope.
    ///
    /// # Arguments
    ///
    /// - `cutoff_hz` - cutoff frequency in Hz; must be in `(0, nyquist)`.
    ///
    /// # Returns
    ///
    /// A [`PerturbationMethod::HighPassFilter`] variant with `slope_db_per_octave = None`.
    #[inline]
    #[must_use]
    pub const fn high_pass_filter(cutoff_hz: f64) -> Self {
        Self::HighPassFilter {
            cutoff_hz,
            slope_db_per_octave: None,
        }
    }

    /// Creates a high-pass filter perturbation with an explicit filter slope.
    ///
    /// # Arguments
    ///
    /// - `cutoff_hz` - cutoff frequency in Hz; must be in `(0, nyquist)`.\
    /// - `slope_db_per_octave` - roll-off rate; must be in `[0.0, 48.0]` dB/octave.
    ///
    /// # Returns
    ///
    /// A [`PerturbationMethod::HighPassFilter`] variant with the given slope.
    #[inline]
    #[must_use]
    pub const fn high_pass_filter_with_slope(cutoff_hz: f64, slope_db_per_octave: f64) -> Self {
        Self::HighPassFilter {
            cutoff_hz,
            slope_db_per_octave: Some(slope_db_per_octave),
        }
    }

    /// Creates a low-pass filter perturbation.
    ///
    /// # Arguments
    ///
    /// - `cutoff_hz` - cutoff frequency in Hz; must be in `(0, nyquist)`.\
    /// - `slope_db_per_octave` - roll-off rate. `None` uses the default 6 dB/octave;
    ///   when `Some`, must be in `[0.0, 48.0]` dB/octave.
    ///
    /// # Returns
    ///
    /// A [`PerturbationMethod::LowPassFilter`] variant.
    #[inline]
    #[must_use]
    pub const fn low_pass_filter(cutoff_hz: f64, slope_db_per_octave: Option<f64>) -> Self {
        Self::LowPassFilter {
            cutoff_hz,
            slope_db_per_octave,
        }
    }

    /// Creates a pitch-shift perturbation using phase vocoder algorithm.
    ///
    /// Preserves audio duration while shifting pitch. Uses STFT-based phase vocoder
    /// for high-quality results. When formant preservation is enabled, maintains
    /// vocal timbre by preserving spectral envelope.
    ///
    /// # Arguments
    ///
    /// - `semitones` - shift amount; positive = higher, negative = lower. Valid range `[-12.0, 12.0]`.\
    /// - `preserve_formants` - whether to preserve spectral envelope (formants); recommended for vocal content.
    ///
    /// # Returns
    ///
    /// A [`PerturbationMethod::PitchShift`] variant.
    #[inline]
    #[must_use]
    pub const fn pitch_shift(semitones: f64, preserve_formants: bool) -> Self {
        Self::PitchShift {
            semitones,
            preserve_formants,
        }
    }

    /// Validates all perturbation parameters against `sample_rate`.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - sample rate in Hz; used to compute the Nyquist limit for
    ///   frequency bounds validation.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if all constraints are satisfied.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter][crate::AudioSampleError] describing the
    /// first violated constraint.
    #[inline]
    pub fn validate(self, sample_rate: f64) -> AudioSampleResult<Self> {
        match self {
            Self::GaussianNoise { target_snr_db, .. } => {
                if !(-60.0..=60.0).contains(&target_snr_db) {
                    return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                        "target_snr_db",
                        target_snr_db,
                        -60.0,
                        60.0,
                        "the target SNR is in dB",
                    )));
                }
            }
            Self::RandomGain {
                min_gain_db,
                max_gain_db,
            } => {
                if min_gain_db >= max_gain_db {
                    return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                        "min_gain_db",
                        format!(
                            "min_gain_db {min_gain_db} is not below max_gain_db {max_gain_db}; lower the minimum or raise the maximum"
                        ),
                    )));
                }
                if !(-40.0..=20.0).contains(&min_gain_db) || !(-40.0..=20.0).contains(&max_gain_db)
                {
                    return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                        "min_gain_db/max_gain_db",
                        format!(
                            "got {min_gain_db} dB to {max_gain_db} dB; both must lie between -40 dB and 20 dB"
                        ),
                    )));
                }
            }
            Self::HighPassFilter {
                cutoff_hz,
                slope_db_per_octave,
            }
            | Self::LowPassFilter {
                cutoff_hz,
                slope_db_per_octave,
            } => {
                let nyquist = sample_rate / 2.0;
                if cutoff_hz.is_nan() || cutoff_hz <= 0.0 || cutoff_hz >= nyquist {
                    return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                        "cutoff_hz",
                        cutoff_hz,
                        0.0,
                        nyquist,
                        "the cutoff must be above 0 Hz and below the Nyquist frequency (half the sample rate)",
                    )));
                }
                if let Some(slope) = slope_db_per_octave
                    && !(0.0..=48.0).contains(&slope)
                {
                    return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                        "slope_db_per_octave",
                        slope,
                        0.0,
                        48.0,
                        "the slope is in dB per octave",
                    )));
                }
            }
            Self::PitchShift { semitones, .. } => {
                if !(-12.0..=12.0).contains(&semitones) {
                    return Err(AudioSampleError::Parameter(ParameterError::out_of_range(
                        "semitones",
                        semitones,
                        -12.0,
                        12.0,
                        "the pitch shift is limited to one octave either way",
                    )));
                }
            }
        }
        Ok(self)
    }
}

/// Configuration for a single audio perturbation operation.
///
/// ## Purpose
///
/// Pairs a [`PerturbationMethod`] with an optional random seed to allow both
/// stochastic and fully reproducible perturbation pipelines.
///
/// ## Intended Usage
///
/// Use [`PerturbationConfig::new`] for randomised perturbation or
/// [`PerturbationConfig::with_seed`] when reproducibility is required.
/// Call [`validate`][PerturbationConfig::validate] with the target sample rate
/// before passing to a perturbation function.
///
/// ## Invariants
///
/// The `method` field must satisfy its own parameter constraints (checked by
/// [`validate`][PerturbationConfig::validate]).
///
/// ## Assumptions
///
/// When `seed` is `None`, the implementation uses the thread-local random
/// number generator; results will vary between runs.
#[cfg(feature = "editing")]
#[derive(Debug, Clone, Copy, PartialEq)]
#[non_exhaustive]
pub struct PerturbationConfig {
    /// The perturbation algorithm and its parameters.
    pub method: PerturbationMethod,

    /// Optional seed for the random number generator.
    ///
    /// When `Some`, the perturbation is fully reproducible. When `None`,
    /// the thread-local RNG is used and results will differ between runs.
    pub seed: Option<u64>,
}

#[cfg(feature = "editing")]
impl PerturbationConfig {
    /// Creates a perturbation configuration using the thread-local RNG.
    ///
    /// # Arguments
    ///
    /// - `method` - the perturbation algorithm and its parameters.
    ///
    /// # Returns
    ///
    /// A [`PerturbationConfig`] with `seed = None`.
    #[inline]
    #[must_use]
    pub const fn new(method: PerturbationMethod) -> Self {
        Self { method, seed: None }
    }

    /// Creates a perturbation configuration with a fixed random seed.
    ///
    /// Using the same `method` and `seed` on identical input guarantees
    /// identical output.
    ///
    /// # Arguments
    ///
    /// - `method` - the perturbation algorithm and its parameters.\
    /// - `seed` - value used to seed the random number generator.
    ///
    /// # Returns
    ///
    /// A [`PerturbationConfig`] with `seed = Some(seed)`.
    #[inline]
    #[must_use]
    pub const fn with_seed(method: PerturbationMethod, seed: u64) -> Self {
        Self {
            method,
            seed: Some(seed),
        }
    }

    /// Validates that the perturbation method parameters are consistent with `sample_rate`.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - sample rate in Hz; used for frequency bounds checking.
    ///
    /// # Returns
    ///
    /// `Ok(self)` if validation passes; otherwise an
    ///
    /// # Errors
    ///
    /// Returns an [crate::AudioSampleError::Parameter][crate::AudioSampleError] describing the first
    /// [crate::AudioSampleError::Parameter][crate::AudioSampleError].
    #[inline]
    pub fn validate(self, sample_rate: f64) -> AudioSampleResult<Self> {
        self.method.validate(sample_rate)?;
        Ok(self)
    }
}

#[cfg(feature = "editing")]
impl Default for PerturbationConfig {
    fn default() -> Self {
        Self::new(PerturbationMethod::GaussianNoise {
            target_snr_db: 20.0,
            noise_color: NoiseColor::White,
        })
    }
}
