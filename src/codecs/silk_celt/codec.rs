//! [`SilkCeltCodec`], [`SilkCeltEncodedAudio`] and their [`AudioCodec`] implementation:
//! mono audio cut into frames of `frame_size_ms` (20 ms by default), each coded
//! with SILK, CELT or hybrid mode and decoded in order with the SILK filter state
//! carried from frame to frame. The [module page](super) has an example.

use std::num::{NonZeroU32, NonZeroUsize};

use non_empty_slice::NonEmptyVec;
use spectrograms::WindowType;

use crate::codecs::perceptual::codec::AudioCodec;
use crate::codecs::perceptual::{BandLayout, PsychoacousticConfig};
use crate::traits::AudioTypeConversion;
use crate::{AudioSampleError, AudioSampleResult, AudioSamples, StandardSample};

use super::celt::{CeltEncodedFrame, celt_decode_frame, celt_encode_frame};
use super::hybrid::{HybridEncodedFrame, hybrid_decode_frame, hybrid_encode_frame};
use super::mode::{SilkCeltConfig, SilkCeltMode, detect_mode};
use super::silk::{
    SilkEncodedFrame, SilkState, silk_decode_frame_stateful, silk_encode_frame_stateful,
};

// ── SilkCeltFrameData ─────────────────────────────────────────────────────────────

/// Codec-specific payload for one encoded frame.
///
/// The active variant matches the [`SilkCeltEncodedFrame::mode`] field.
#[derive(Debug, Clone)]
pub enum SilkCeltFrameData {
    /// SILK-encoded payload: LPC coefficients and quantised residual.
    Silk(SilkEncodedFrame),
    /// CELT-encoded payload: quantised MDCT coefficients and bit allocation.
    Celt(CeltEncodedFrame),
    /// Hybrid-encoded payload: SILK low band + CELT high band.
    Hybrid(HybridEncodedFrame),
}

// ── SilkCeltEncodedFrame ──────────────────────────────────────────────────────────

/// One encoded audio frame.
///
/// Stores the operating mode, the encoded payload, and the number of PCM
/// samples in the original frame (needed for accurate truncation on decode).
#[derive(Debug, Clone)]
pub struct SilkCeltEncodedFrame {
    /// Mode used to encode this frame.
    pub mode: SilkCeltMode,
    /// Codec-specific encoded payload.
    pub data: SilkCeltFrameData,
    /// Number of PCM samples in the original frame.
    pub n_samples: usize,
}

// ── SilkCeltEncodedAudio ──────────────────────────────────────────────────────────

/// In-memory encoded audio produced by [`SilkCeltCodec`].
///
/// Contains one [`SilkCeltEncodedFrame`] per audio frame in temporal order.
/// Everything needed to reconstruct the original signal is embedded: LPC
/// coefficients, MDCT parameters, per-band quantisation step sizes, and the
/// total original signal length.
#[derive(Debug, Clone)]
pub struct SilkCeltEncodedAudio {
    /// Encoded frames in temporal order.
    pub frames: NonEmptyVec<SilkCeltEncodedFrame>,
    /// Total original signal length in samples.
    pub original_length: usize,
    /// Sample rate of the original signal.
    pub sample_rate: NonZeroU32,
}

// ── SilkCeltCodec ─────────────────────────────────────────────────────────────────

/// An Perceptual codec supporting SILK (speech) and CELT (music) modes.
///
/// ## What
///
/// `SilkCeltCodec` segments audio into fixed-length frames (default 20 ms) and
/// encodes each frame using either:
///
/// - **SILK** - order-16 LPC + 16-bit residual quantisation (speech).
/// - **CELT** - MDCT + CELT-band psychoacoustic masking (music/generic).
///
/// The mode is either fixed via [`SilkCeltConfig::mode`] or detected per-frame with
/// a spectral-flatness heuristic ([`detect_mode`]).
///
/// ## Architecture
///
/// ```text
/// AudioSamples<T>
///     └── frame 0  ──► detect_mode ──► SILK encode ──► SilkCeltEncodedFrame(Silk)
///     └── frame 1  ──► detect_mode ──► CELT encode ──► SilkCeltEncodedFrame(Celt)
///     └── …
///     └── SilkCeltEncodedAudio { frames, original_length, sample_rate }
/// ```
///
/// ## Core design decisions
///
/// - The CELT band layout is auto-derived from the frame size and signal sample
///   rate unless [`SilkCeltCodec::with_perceptual_config`] provides an explicit one.
/// - Hybrid mode splits at 8 kHz: SILK encodes the low band, CELT the high band.
/// - SILK frames carry cross-frame LPC state and long-term prediction (LTP).
///
/// ## What belongs in the IO crate
///
/// Encoded audio is an in-memory structure: there is no bitstream packing, range
/// coding or container format.
///
/// ## Example
///
/// ```rust
/// # use audio_samples::{sample_rate, sine_wave};
/// # let audio = sine_wave::<f32>(440.0, std::time::Duration::from_millis(100), sample_rate!(48000), 0.5)?;
/// use audio_samples::codecs::{encode, decode};
/// use audio_samples::codecs::silk_celt::{SilkCeltCodec, SilkCeltConfig, SilkCeltMode};
/// use spectrograms::WindowType;
///
/// let config = SilkCeltConfig::with_mode(SilkCeltMode::Celt, 128_000);
/// let codec  = SilkCeltCodec::new(config, WindowType::Hanning);
///
/// let encoded   = encode(&audio, codec)?;
/// let recovered = decode::<SilkCeltCodec, f32>(encoded)?;
/// assert_eq!(recovered.samples_per_channel(), audio.samples_per_channel());
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[derive(Debug, Clone)]
pub struct SilkCeltCodec {
    /// Codec configuration: mode, bandwidth, bit budget, frame size.
    pub config: SilkCeltConfig,
    /// Explicit CELT band layout. When `None`, a CELT-style layout is
    /// auto-constructed from the signal's sample rate and frame size.
    pub band_layout: Option<BandLayout>,
    /// Psychoacoustic masking config for CELT frames. When `None`, MPEG-1
    /// parameters with uniform weights are used.
    pub psych_config: Option<PsychoacousticConfig>,
    /// MDCT window function for CELT frames.
    pub window: WindowType,
}

impl SilkCeltCodec {
    /// Creates an `SilkCeltCodec` with automatic CELT band layout and MPEG-1
    /// psychoacoustic parameters.
    ///
    /// The CELT band layout is derived from the signal's sample rate and frame
    /// size at encode time, so it adapts to any input sample rate.
    ///
    /// # Arguments
    /// - `config` - Codec configuration (mode, bandwidth, bit budget, frame size).
    /// - `window` - MDCT window function for CELT frames.
    #[inline]
    #[must_use]
    pub fn new(config: SilkCeltConfig, window: WindowType) -> Self {
        Self {
            config,
            band_layout: None,
            psych_config: None,
            window,
        }
    }

    /// Creates an `SilkCeltCodec` with explicit CELT perceptual configuration.
    ///
    /// Use this variant when you need full control over the CELT band layout and
    /// psychoacoustic parameters (e.g., for a fixed target sample rate).
    ///
    /// # Arguments
    /// - `config` - Codec configuration.
    /// - `window` - MDCT window function.
    /// - `band_layout` - Explicit perceptual band layout for CELT frames.
    /// - `psych_config` - Psychoacoustic masking parameters. Must be compatible
    ///   with `band_layout`.
    #[inline]
    #[must_use]
    pub fn with_perceptual_config(
        config: SilkCeltConfig,
        window: WindowType,
        band_layout: BandLayout,
        psych_config: PsychoacousticConfig,
    ) -> Self {
        Self {
            config,
            band_layout: Some(band_layout),
            psych_config: Some(psych_config),
            window,
        }
    }
}

// ── Internal helpers ──────────────────────────────────────────────────────────

/// Computes the frame size in samples for `sample_rate` and `frame_size_ms`.
///
/// The result is rounded up to the nearest even integer (MDCT requirement) with
/// a minimum of 4.
fn compute_frame_size(sample_rate: u32, frame_size_ms: f32) -> usize {
    let raw = (sample_rate as f32 * frame_size_ms / 1000.0).round() as usize;
    let even = if raw.is_multiple_of(2) { raw } else { raw + 1 };
    even.max(4)
}

/// Returns the CELT band layout to use, falling back to auto-construction.
fn resolve_band_layout(
    band_layout: &Option<BandLayout>,
    sample_rate: u32,
    n_bins: NonZeroUsize,
) -> BandLayout {
    band_layout
        .clone()
        .unwrap_or_else(|| BandLayout::celt(sample_rate as f32, n_bins))
}

/// Returns the psychoacoustic config to use, falling back to MPEG-1 with
/// uniform weights for `n_bands` bands.
fn resolve_psych_config(
    psych_config: &Option<PsychoacousticConfig>,
    n_bands: NonZeroUsize,
) -> PsychoacousticConfig {
    psych_config.clone().unwrap_or_else(|| {
        let weights = PsychoacousticConfig::uniform_weights(n_bands);
        PsychoacousticConfig::mpeg1(weights.as_non_empty_slice())
    })
}

// ── AudioCodec impl ───────────────────────────────────────────────────────────

impl AudioCodec for SilkCeltCodec {
    type Encoded = SilkCeltEncodedAudio;

    fn encode<T: StandardSample>(
        self,
        audio: &AudioSamples<T>,
    ) -> AudioSampleResult<Self::Encoded> {
        if audio.num_channels().get() != 1 {
            return Err(crate::LayoutError::channel_count_unsupported(
                "SilkCeltCodec::encode",
                crate::ChannelRequirement::Mono,
                audio.num_channels().get(),
            )
            .into());
        }

        let sample_rate = audio.sample_rate();
        let original_length = audio.samples_per_channel().get();

        // Frame size and CELT band layout - computed once for all frames.
        let frame_size = compute_frame_size(sample_rate.get(), self.config.frame_size_ms);
        // `compute_frame_size` always returns an even number >= 4 (see its doc),
        // so `frame_size / 2 >= 2` and `NonZeroUsize::new` always succeeds here.
        let n_bins = NonZeroUsize::new(frame_size / 2)
            .expect("frame_size is always even and >= 4, so frame_size/2 >= 2");
        let band_layout = resolve_band_layout(&self.band_layout, sample_rate.get(), n_bins);
        let n_bands = band_layout.len();
        let psych_config = resolve_psych_config(&self.psych_config, n_bands);

        // Convert to f32 once.
        let audio_f32 = audio.to_format::<f32>();
        let channel = audio_f32
            .channels()
            .next()
            .expect("mono channel validated above");
        // `to_format` always returns freshly allocated contiguous storage,
        // so `as_slice()` is guaranteed to succeed here.
        let all_samples: &[f32] = channel.as_slice().expect("to_format always contiguous");

        let n_frames_estimate = original_length.div_ceil(frame_size);
        let mut frames: Vec<SilkCeltEncodedFrame> = Vec::with_capacity(n_frames_estimate);
        let mut silk_state = SilkState::default();
        let mut offset = 0;

        while offset < original_length {
            let end = (offset + frame_size).min(original_length);
            let frame_samples = &all_samples[offset..end];
            let n_samples = frame_samples.len();

            // Determine mode for this frame.
            let raw_mode = self.config.mode.unwrap_or_else(|| {
                detect_mode(frame_samples, sample_rate.get(), self.config.bandwidth)
            });

            // Frames shorter than 4 samples are forced to SILK to avoid MDCT issues.
            let effective_mode = if n_samples < 4 {
                SilkCeltMode::Silk
            } else {
                raw_mode
            };

            let encoded_frame = match effective_mode {
                SilkCeltMode::Silk => {
                    let silk_frame = silk_encode_frame_stateful(
                        frame_samples,
                        sample_rate.get(),
                        &mut silk_state,
                    )?;
                    SilkCeltEncodedFrame {
                        mode: SilkCeltMode::Silk,
                        data: SilkCeltFrameData::Silk(silk_frame),
                        n_samples,
                    }
                }
                SilkCeltMode::Celt => {
                    let ne = NonEmptyVec::new(frame_samples.to_vec()).map_err(|_| {
                        AudioSampleError::EmptyData {
                            operation: "silk_celt encode".to_string(),
                        }
                    })?;
                    let frame_audio: AudioSamples<'static, f32> =
                        AudioSamples::from_mono_vec(ne, sample_rate);

                    // n_samples >= 4 guaranteed by the guard above.
                    let window_size = NonZeroUsize::new((n_samples / 2) * 2)
                        .expect("n_samples >= 4 ensures (n_samples/2)*2 >= 4");

                    let celt_frame = celt_encode_frame(
                        &frame_audio,
                        &band_layout,
                        &psych_config,
                        self.window.clone(),
                        Some(window_size),
                        self.config.bit_budget,
                        self.config.min_bits_per_band,
                    )?;
                    SilkCeltEncodedFrame {
                        mode: SilkCeltMode::Celt,
                        data: SilkCeltFrameData::Celt(celt_frame),
                        n_samples,
                    }
                }
                SilkCeltMode::Hybrid => {
                    let hybrid_frame = hybrid_encode_frame(
                        frame_samples,
                        sample_rate.get(),
                        &band_layout,
                        &psych_config,
                        self.window.clone(),
                        self.config.bit_budget,
                        self.config.min_bits_per_band,
                        &mut silk_state,
                    )?;
                    SilkCeltEncodedFrame {
                        mode: SilkCeltMode::Hybrid,
                        data: SilkCeltFrameData::Hybrid(hybrid_frame),
                        n_samples,
                    }
                }
            };

            frames.push(encoded_frame);
            offset = end;
        }

        let frames_ne = NonEmptyVec::new(frames).map_err(|_| AudioSampleError::EmptyData {
            operation: "silk_celt encode".to_string(),
        })?;

        Ok(SilkCeltEncodedAudio {
            frames: frames_ne,
            original_length,
            sample_rate,
        })
    }

    fn decode<U: StandardSample>(
        encoded: Self::Encoded,
    ) -> AudioSampleResult<AudioSamples<'static, U>>
    where
        f32: crate::ConvertFrom<U>,
    {
        let sample_rate = encoded.sample_rate;
        let target_length = encoded.original_length;

        let mut all_samples: Vec<f32> = Vec::with_capacity(target_length);
        let mut silk_state = SilkState::default();

        for frame in encoded.frames.into_vec() {
            let frame_samples = match frame.data {
                SilkCeltFrameData::Silk(silk_frame) => {
                    silk_decode_frame_stateful(&silk_frame, &mut silk_state)
                }
                SilkCeltFrameData::Celt(celt_frame) => celt_decode_frame(celt_frame, sample_rate)?,
                SilkCeltFrameData::Hybrid(hybrid_frame) => {
                    hybrid_decode_frame(hybrid_frame, sample_rate, &mut silk_state)?
                }
            };
            all_samples.extend(frame_samples);
        }

        all_samples.truncate(target_length);

        let samples_ne =
            NonEmptyVec::new(all_samples).map_err(|_| AudioSampleError::EmptyData {
                operation: "silk_celt encode".to_string(),
            })?;
        let f32_audio: AudioSamples<'static, f32> =
            AudioSamples::from_mono_vec(samples_ne, sample_rate);
        Ok(f32_audio.to_format::<U>())
    }
}
