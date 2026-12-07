//! The [`AudioCodec`] contract and the mono [`PerceptualCodec`]: MDCT,
//! psychoacoustic analysis, bit allocation and uniform quantisation per band, and
//! the inverse on decode.

use std::num::{NonZeroU32, NonZeroUsize};

use non_empty_slice::{NonEmptySlice, NonEmptyVec, non_empty_vec};
use spectrograms::{MdctParams, WindowType};

use crate::traits::AudioTypeConversion;
use crate::{AudioSampleError, AudioSampleResult, AudioSamples, ParameterError, StandardSample};

use super::{
    BandLayout, PsychoacousticConfig, analyse_signal_with_window_size,
    bands::scale_band_layout,
    masking::detect_transient_windows,
    quantization::{BitAllocationResult, allocate_bits, dequantize, quantize, refine_step_sizes},
    reconstruct_signal,
};

/// Abstraction over an audio codec's encode/decode round-trip.
///
/// A codec type serves as both the parameter container and the encode/decode
/// driver. Both `encode` and `decode` are generic over the sample type, so the
/// caller decides the input and output representations independently:
///
/// ```rust
/// # use audio_samples::nzu;
/// # use audio_samples::{BandLayout, PerceptualCodec, PsychoacousticConfig, sample_rate, sine_wave};
/// # use spectrograms::WindowType;
/// # use std::num::NonZeroUsize;
/// # let audio = sine_wave::<f32>(440.0, std::time::Duration::from_millis(100), sample_rate!(44100), 0.5)?;
/// # let n_bands = nzu!(24);
/// # let layout = BandLayout::bark(n_bands, 44100.0, nzu!(1024));
/// # let weights = PsychoacousticConfig::uniform_weights(n_bands);
/// # let config = PsychoacousticConfig::mpeg1(weights.as_non_empty_slice());
/// # let window = WindowType::Hanning;
/// use audio_samples::codecs::{decode, encode};
///
/// // Encode from f32 audio.
/// let codec = PerceptualCodec::new(layout, config, WindowType::Hanning, 128_000, 1);
/// let encoded = encode(&audio, codec)?;
///
/// // Decode to i16 (audio-aware scaling applied automatically).
/// let recovered = decode::<PerceptualCodec, i16>(encoded)?;
/// assert_eq!(recovered.samples_per_channel(), audio.samples_per_channel());
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
pub trait AudioCodec: Sized {
    /// The in-memory encoded representation produced by [`encode`](AudioCodec::encode).
    type Encoded;

    /// Encodes `audio` into this codec's representation.
    ///
    /// The codec is consumed so that its parameters can be embedded in the
    /// returned [`Encoded`](AudioCodec::Encoded) value without cloning.
    ///
    /// # Errors
    /// Returns an error if `audio` is incompatible with the codec's parameters
    /// (e.g. multi-channel input for a mono codec, or a signal that is too short).
    fn encode<T: StandardSample>(self, audio: &AudioSamples<T>)
    -> AudioSampleResult<Self::Encoded>;

    /// Decodes an encoded representation into audio samples of type `U`.
    ///
    /// This is a static method - all information needed for decoding must be
    /// embedded in the [`Encoded`](AudioCodec::Encoded) value itself.
    ///
    /// The bound `f32: ConvertFrom<U>` is required because the audio-aware
    /// conversion layer must operate between `f32` (the codec's working format)
    /// and `U` in both directions. It is satisfied by all standard sample types.
    ///
    /// # Errors
    /// Returns an error if the encoded data is malformed or reconstruction fails.
    fn decode<U: StandardSample>(
        encoded: Self::Encoded,
    ) -> AudioSampleResult<AudioSamples<'static, U>>
    where
        f32: crate::ConvertFrom<U>;
}

/// One encoded segment: a run of consecutive MDCT frames that all share the
/// same window size and band layout.
///
/// A [`PerceptualEncodedAudio`] normally contains a single segment (when window
/// switching is disabled). With window switching, transient regions produce
/// additional short-window segments interleaved with the long-window segments.
#[derive(Debug, Clone)]
pub struct EncodedSegment {
    /// Quantized MDCT coefficient indices for every frame in this segment,
    /// stored row-major: index `k * n_frames + f` for bin `k`, frame `f`.
    pub quantized: NonEmptyVec<i32>,
    /// Number of MDCT bins per frame in this segment (`window_size / 2`).
    pub n_coefficients: NonZeroUsize,
    /// Number of MDCT frames in this segment.
    pub n_frames: NonZeroUsize,
    /// MDCT parameters used for this segment (window shape, size, hop).
    pub mdct_params: MdctParams,
    /// Per-band bit allocation used to quantize and dequantize this segment.
    pub allocation: BitAllocationResult,
    /// Number of input samples covered by this segment; used to trim IMDCT
    /// output to the exact segment boundary during reconstruction.
    pub original_length: usize,
}

/// In-memory encoded representation produced by [`PerceptualCodec`].
///
/// Contains one or more [`EncodedSegment`] values in temporal order. A single
/// segment is produced when window switching is disabled; multiple segments
/// appear when transient frames are re-encoded with a shorter window.
///
/// Everything needed to reconstruct the original signal is embedded here:
/// MDCT parameters, quantisation step sizes, and the original signal length.
#[derive(Debug, Clone)]
pub struct PerceptualEncodedAudio {
    /// Encoded segments in temporal order.
    pub segments: NonEmptyVec<EncodedSegment>,
    /// Total original signal length in samples.
    pub original_length: usize,
    /// Sample rate of the original signal.
    pub sample_rate: NonZeroU32,
}

/// A perceptual audio codec driven by MDCT + psychoacoustic masking.
///
/// ## What
///
/// `PerceptualCodec` implements the full perceptual codec pipeline:
/// analysis (MDCT → band energies → masking thresholds), bit allocation
/// (distribute `bit_budget` bits proportional to band importance), and
/// quantisation (uniform scalar quantisation per band). Decoding runs the
/// inverse: dequantisation followed by IMDCT with overlap-add.
///
/// When `short_window_size` is set, the codec performs **window switching**:
/// transient frames are re-encoded with the shorter window for better time
/// resolution, preventing pre-echo artifacts. Non-transient frames continue
/// to use the long window for maximum frequency resolution.
///
/// ## Intended Usage
///
/// ```rust
/// # use audio_samples::nzu;
/// # use audio_samples::{sample_rate, sine_wave};
/// # let audio = sine_wave::<f32>(440.0, std::time::Duration::from_millis(100), sample_rate!(44100), 0.5)?;
/// use audio_samples::codecs::{decode, encode};
/// use audio_samples::{BandLayout, PerceptualCodec, PsychoacousticConfig};
/// use spectrograms::WindowType;
/// use std::num::NonZeroUsize;
///
/// let n_bands = nzu!(24);
/// let n_bins  = nzu!(1024);
/// let layout  = BandLayout::bark(n_bands, 44100.0, n_bins);
/// let weights = PsychoacousticConfig::uniform_weights(n_bands);
/// let config  = PsychoacousticConfig::mpeg1(weights.as_non_empty_slice());
///
/// // Basic codec (no window switching).
/// let codec = PerceptualCodec::new(layout.clone(), config.clone(), WindowType::Hanning, 128_000, 1);
/// let encoded = encode(&audio, codec)?;
/// let recovered = decode::<PerceptualCodec, f32>(encoded)?;
///
/// // With window switching: short window for transients.
/// let short_win = nzu!(256);
/// let codec = PerceptualCodec::with_window_switching(
///     layout, config, WindowType::Hanning, 128_000, 1,
///     nzu!(2048), short_win, 8.0,
/// );
/// assert_eq!(recovered.samples_per_channel(), audio.samples_per_channel());
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
///
/// ## Invariants
///
/// `config.band_count()` must equal `band_layout.len()`; validated at encode time.
#[derive(Debug, Clone)]
pub struct PerceptualCodec {
    /// Frequency band partitioning for analysis and bit allocation.
    pub band_layout: BandLayout,
    /// Psychoacoustic masking model configuration.
    pub config: PsychoacousticConfig,
    /// Requested MDCT window. Ignored: the MDCT always uses the sine
    /// (Princen-Bradley) window so that reconstruction is exact.
    pub window: WindowType,
    /// Total bit budget to distribute across all bands per encode call.
    pub bit_budget: u32,
    /// Minimum bits guaranteed to every band regardless of importance.
    pub min_bits_per_band: u8,
    /// Explicit MDCT window size in samples (must be even, ≥ 4). When `None`,
    /// the codec auto-selects `min(2048, signal_length)` rounded to even.
    pub window_size: Option<NonZeroUsize>,
    /// Short window size for transient frames. When `Some`, window switching is
    /// enabled: frames whose energy exceeds the previous frame's by more than
    /// [`transient_threshold`](Self::transient_threshold) are re-encoded with
    /// this shorter window. Must be smaller than `window_size`.
    pub short_window_size: Option<NonZeroUsize>,
    /// Energy ratio threshold for transient detection. A frame is transient
    /// when `energy > prev_energy × threshold`. Typical range: 6.0-10.0.
    /// Only used when `short_window_size` is `Some`.
    pub transient_threshold: f32,
}

impl PerceptualCodec {
    /// Creates a `PerceptualCodec` without window switching.
    ///
    /// The MDCT window size is auto-selected as the largest even value
    /// ≤ `min(2048, signal_length)`.
    /// Use [`PerceptualCodec::with_window_size`] or
    /// [`PerceptualCodec::with_window_switching`] when explicit control is needed.
    ///
    /// # Arguments
    /// - `band_layout` - Perceptual band partitioning (Bark, Mel, or ERB).
    /// - `config` - Psychoacoustic masking model parameters.
    /// - `window` - Stored but currently ignored by the analysis: the MDCT always uses
    ///   the sine (Princen-Bradley) window.
    /// - `bit_budget` - Total bits to allocate per encode call.
    /// - `min_bits_per_band` - Minimum bits guaranteed to every band (typically 1).
    #[inline]
    #[must_use]
    pub fn new(
        band_layout: BandLayout,
        config: PsychoacousticConfig,
        window: WindowType,
        bit_budget: u32,
        min_bits_per_band: u8,
    ) -> Self {
        Self {
            band_layout,
            config,
            window,
            bit_budget,
            min_bits_per_band,
            window_size: None,
            short_window_size: None,
            transient_threshold: 8.0,
        }
    }

    /// Creates a `PerceptualCodec` with an explicit MDCT window size but no
    /// window switching.
    ///
    /// The `window_size` must be even and ≥ 4; validated at encode time.
    #[inline]
    #[must_use]
    pub fn with_window_size(
        band_layout: BandLayout,
        config: PsychoacousticConfig,
        window: WindowType,
        bit_budget: u32,
        min_bits_per_band: u8,
        window_size: NonZeroUsize,
    ) -> Self {
        Self {
            band_layout,
            config,
            window,
            bit_budget,
            min_bits_per_band,
            window_size: Some(window_size),
            short_window_size: None,
            transient_threshold: 8.0,
        }
    }

    /// Creates a `PerceptualCodec` with window switching enabled.
    ///
    /// Transient frames (energy onset ratio above `transient_threshold`) are
    /// re-encoded with `short_window_size` for better time resolution. All
    /// other frames use `window_size`.
    ///
    /// # Arguments
    /// - `band_layout`, `config`, `window`, `bit_budget`, `min_bits_per_band` -
    ///   Same as [`PerceptualCodec::new`].
    /// - `window_size` - Long window size (even, ≥ 4). Used for steady-state frames.
    /// - `short_window_size` - Short window size for transient frames. Should
    ///   be a power-of-two fraction of `window_size` (e.g. `window_size / 8`).
    /// - `transient_threshold` - Energy ratio that triggers a transient. Typical: 8.0.
    #[inline]
    #[must_use]
    pub fn with_window_switching(
        band_layout: BandLayout,
        config: PsychoacousticConfig,
        window: WindowType,
        bit_budget: u32,
        min_bits_per_band: u8,
        window_size: NonZeroUsize,
        short_window_size: NonZeroUsize,
        transient_threshold: f32,
    ) -> Self {
        Self {
            band_layout,
            config,
            window,
            bit_budget,
            min_bits_per_band,
            window_size: Some(window_size),
            short_window_size: Some(short_window_size),
            transient_threshold,
        }
    }
}

/// Groups a transient mask into runs of consecutive same-valued entries.
///
/// Returns a `NonEmptyVec` of `(frame_start, frame_end, is_transient)` triples
/// where `frame_start..frame_end` is the half-open range of frame indices in
/// the group.
fn group_by_type(mask: &NonEmptySlice<bool>) -> NonEmptyVec<(usize, usize, bool)> {
    let mut groups: Vec<(usize, usize, bool)> = Vec::new();
    let mut start = 0;
    let mut current = mask[0];

    for (i, &v) in mask.iter().enumerate().skip(1) {
        if v != current {
            groups.push((start, i, current));
            start = i;
            current = v;
        }
    }
    groups.push((start, mask.len().get(), current));

    // SAFETY: mask is non-empty, so at least one group is always produced.
    unsafe { NonEmptyVec::new_unchecked(groups) }
}

/// Encodes a sub-signal as a single [`EncodedSegment`].
fn encode_segment<T: StandardSample>(
    sub_audio: &AudioSamples<T>,
    window: WindowType,
    window_size: Option<NonZeroUsize>,
    band_layout: &BandLayout,
    config: &PsychoacousticConfig,
    bit_budget: u32,
    min_bits_per_band: u8,
) -> AudioSampleResult<EncodedSegment> {
    let original_length = sub_audio.samples_per_channel().get();

    let result =
        analyse_signal_with_window_size(sub_audio, window, window_size, band_layout, config)?;

    let mut allocation = allocate_bits(&result.band_metrics, bit_budget, min_bits_per_band);
    // Turn the per-band bit allocation into actual quantiser resolution so the
    // bit budget controls reconstruction quality (otherwise the step size is
    // purely perceptual and the budget has no effect).
    refine_step_sizes(
        &mut allocation,
        result.coefficients.as_non_empty_slice(),
        result.n_coefficients,
        result.n_frames,
    );
    let quantized = quantize(
        result.coefficients.as_non_empty_slice(),
        result.n_coefficients,
        result.n_frames,
        &allocation,
    );

    Ok(EncodedSegment {
        quantized,
        n_coefficients: result.n_coefficients,
        n_frames: result.n_frames,
        mdct_params: result.mdct_params,
        allocation,
        original_length,
    })
}

impl AudioCodec for PerceptualCodec {
    type Encoded = PerceptualEncodedAudio;

    fn encode<T: StandardSample>(
        self,
        audio: &AudioSamples<T>,
    ) -> AudioSampleResult<Self::Encoded> {
        if !self.config.is_compatible_with(&self.band_layout) {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "config",
                format!(
                    "PsychoacousticConfig has {} weights but BandLayout has {} bands",
                    self.config.band_count(),
                    self.band_layout.len(),
                ),
            )));
        }

        if audio.num_channels().get() != 1 {
            return Err(crate::LayoutError::channel_count_unsupported(
                "PerceptualCodec::encode",
                crate::ChannelRequirement::Mono,
                audio.num_channels().get(),
            )
            .into());
        }

        let sample_rate = audio.sample_rate();
        let original_length = audio.samples_per_channel().get();

        match self.short_window_size {
            None => {
                let segment = encode_segment(
                    audio,
                    self.window,
                    self.window_size,
                    &self.band_layout,
                    &self.config,
                    self.bit_budget,
                    self.min_bits_per_band,
                )?;
                let segments = non_empty_vec![segment];
                Ok(PerceptualEncodedAudio {
                    segments,
                    original_length,
                    sample_rate,
                })
            }

            Some(short_ws) => {
                let long_ws_val = self.window_size.map(|w| w.get()).unwrap_or_else(|| {
                    let raw = 2048_usize.min(original_length);
                    if raw.is_multiple_of(2) { raw } else { raw - 1 }
                });

                if long_ws_val < 4 {
                    return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                        "signal",
                        format!("signal too short for analysis: {original_length} samples"),
                    )));
                }

                // `long_ws_val >= 4` (checked above), so these are non-zero.
                let window_err =
                    || ParameterError::invalid_value("window_size", "must be at least 4 samples");
                let long_ws = NonZeroUsize::new(long_ws_val).ok_or_else(window_err)?;
                let long_hop = NonZeroUsize::new(long_ws_val / 2).ok_or_else(window_err)?;

                // Get f32 samples for transient detection.
                let audio_f32 = audio.to_format::<f32>();
                // The audio is mono (checked above), so its samples are the one channel.
                let samples: &[f32] = audio_f32.contiguous_slice("PerceptualCodec::encode")?;

                // SAFETY: original_length >= 1 (AudioSamples invariant).
                let samples_ne = unsafe { NonEmptySlice::new_unchecked(samples) };
                let transient_mask = detect_transient_windows(
                    samples_ne,
                    long_ws,
                    long_hop,
                    self.transient_threshold,
                );

                let groups = group_by_type(transient_mask.as_non_empty_slice());
                let n_groups = groups.len().get();

                // Short-window band layout (scaled from long-window layout).
                let long_n_bins = long_hop;
                let short_n_bins =
                    NonZeroUsize::new(short_ws.get() / 2).unwrap_or(NonZeroUsize::MIN);
                let short_layout = scale_band_layout(&self.band_layout, long_n_bins, short_n_bins);

                let long_hop_val = long_hop.get();

                // Collect segment inputs sequentially (sample slicing preserves order).
                type SegInput = (AudioSamples<'static, f32>, Option<NonZeroUsize>, BandLayout);
                let mut seg_inputs: Vec<SegInput> = Vec::with_capacity(n_groups);

                for (g_idx, &(frame_start, frame_end, is_transient)) in groups.iter().enumerate() {
                    let sample_start = frame_start * long_hop_val;
                    let sample_end = if g_idx + 1 == n_groups {
                        original_length
                    } else {
                        (frame_end * long_hop_val).min(original_length)
                    };

                    if sample_start >= original_length {
                        break;
                    }

                    let seg_vec = samples[sample_start..sample_end].to_vec();
                    let seg_ne = NonEmptyVec::new(seg_vec)
                        .map_err(|_| AudioSampleError::empty_data("PerceptualCodec::encode"))?;
                    let seg_audio: AudioSamples<'static, f32> =
                        AudioSamples::from_mono_vec(seg_ne, sample_rate);

                    let (win_size, layout) = if is_transient {
                        (Some(short_ws), short_layout.clone())
                    } else {
                        (self.window_size, self.band_layout.clone())
                    };
                    seg_inputs.push((seg_audio, win_size, layout));
                }

                // Encode segments - parallel when `parallel` feature is enabled.
                let window = self.window;
                let config = self.config;
                let bit_budget = self.bit_budget;
                let min_bits = self.min_bits_per_band;

                let process = |(seg_audio, win_size, layout): SegInput| {
                    encode_segment(
                        &seg_audio,
                        window.clone(),
                        win_size,
                        &layout,
                        &config,
                        bit_budget,
                        min_bits,
                    )
                };

                #[cfg(feature = "parallel")]
                let encoded_segments: AudioSampleResult<Vec<EncodedSegment>> = {
                    use rayon::prelude::*;
                    seg_inputs.into_par_iter().map(process).collect()
                };
                #[cfg(not(feature = "parallel"))]
                let encoded_segments: AudioSampleResult<Vec<EncodedSegment>> =
                    seg_inputs.into_iter().map(process).collect();

                let segments = NonEmptyVec::new(encoded_segments?)
                    .map_err(|_| AudioSampleError::empty_data("PerceptualCodec::encode"))?;
                Ok(PerceptualEncodedAudio {
                    segments,
                    original_length,
                    sample_rate,
                })
            }
        }
    }

    fn decode<U: StandardSample>(
        encoded: Self::Encoded,
    ) -> AudioSampleResult<AudioSamples<'static, U>>
    where
        f32: crate::ConvertFrom<U>,
    {
        let sample_rate = encoded.sample_rate;
        let target_length = encoded.original_length;

        // Reconstruct each segment independently - order is preserved by rayon.
        let decode_seg = |seg: EncodedSegment| -> AudioSampleResult<Vec<f32>> {
            let coefficients = dequantize(
                seg.quantized.as_non_empty_slice(),
                seg.n_coefficients,
                seg.n_frames,
                &seg.allocation,
            );
            let seg_audio = reconstruct_signal(
                &coefficients,
                seg.n_coefficients,
                seg.n_frames,
                &seg.mdct_params,
                Some(seg.original_length),
                sample_rate,
            )?;
            // Each segment decodes to mono audio, so its samples are the one channel.
            Ok(seg_audio
                .contiguous_slice("PerceptualCodec::decode")?
                .to_vec())
        };

        #[cfg(feature = "parallel")]
        let segment_samples: AudioSampleResult<Vec<Vec<f32>>> = {
            use rayon::prelude::*;
            encoded
                .segments
                .into_vec()
                .into_par_iter()
                .map(decode_seg)
                .collect()
        };
        #[cfg(not(feature = "parallel"))]
        let segment_samples: AudioSampleResult<Vec<Vec<f32>>> = encoded
            .segments
            .into_vec()
            .into_iter()
            .map(decode_seg)
            .collect();

        let mut all_samples: Vec<f32> = Vec::with_capacity(target_length);
        for chunk in segment_samples? {
            all_samples.extend(chunk);
        }
        all_samples.truncate(target_length);

        let samples_ne = NonEmptyVec::new(all_samples)
            .map_err(|_| AudioSampleError::empty_data("PerceptualCodec::decode"))?;
        let f32_audio: AudioSamples<'static, f32> =
            AudioSamples::from_mono_vec(samples_ne, sample_rate);
        Ok(f32_audio.to_format::<U>())
    }
}

/// Encodes an audio signal using the given codec.
///
/// The codec is consumed so that its parameters can be embedded in the
/// encoded output without cloning.
///
/// # Errors
/// Propagates errors from [`AudioCodec::encode`].
///
/// # Examples
///
/// ```rust
/// # use audio_samples::nzu;
/// # use audio_samples::{BandLayout, PerceptualCodec, PsychoacousticConfig, sample_rate, sine_wave};
/// # use spectrograms::WindowType;
/// # use std::num::NonZeroUsize;
/// # let audio = sine_wave::<f32>(440.0, std::time::Duration::from_millis(100), sample_rate!(44100), 0.5)?;
/// # let n_bands = nzu!(24);
/// # let layout = BandLayout::bark(n_bands, 44100.0, nzu!(1024));
/// # let weights = PsychoacousticConfig::uniform_weights(n_bands);
/// # let config = PsychoacousticConfig::mpeg1(weights.as_non_empty_slice());
/// # let window = WindowType::Hanning;
/// use audio_samples::codecs::encode;
///
/// let encoded = encode(&audio, PerceptualCodec::new(layout, config, window, 128_000, 1))?;
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn encode<C: AudioCodec, T: StandardSample>(
    audio: &AudioSamples<T>,
    codec: C,
) -> AudioSampleResult<C::Encoded> {
    codec.encode(audio)
}

/// Decodes an encoded audio representation into audio samples of type `U`.
///
/// The output sample type is chosen at the call site.
///
/// # Errors
/// Propagates errors from [`AudioCodec::decode`].
///
/// # Examples
///
/// ```rust
/// # use audio_samples::nzu;
/// # use audio_samples::{BandLayout, PerceptualCodec, PsychoacousticConfig, sample_rate, sine_wave};
/// # use spectrograms::WindowType;
/// # use std::num::NonZeroUsize;
/// # let audio = sine_wave::<f32>(440.0, std::time::Duration::from_millis(100), sample_rate!(44100), 0.5)?;
/// # let n_bands = nzu!(24);
/// # let layout = BandLayout::bark(n_bands, 44100.0, nzu!(1024));
/// # let weights = PsychoacousticConfig::uniform_weights(n_bands);
/// # let config = PsychoacousticConfig::mpeg1(weights.as_non_empty_slice());
/// # let window = WindowType::Hanning;
/// # use audio_samples::codecs::encode;
/// # let encoded_a = encode(&audio, PerceptualCodec::new(layout.clone(), config.clone(), window.clone(), 128_000, 1))?;
/// # let encoded_b = encode(&audio, PerceptualCodec::new(layout, config, window, 128_000, 1))?;
/// use audio_samples::codecs::decode;
///
/// let recovered_f32 = decode::<PerceptualCodec, f32>(encoded_a)?;
/// let recovered_i16 = decode::<PerceptualCodec, i16>(encoded_b)?;
/// assert_eq!(recovered_f32.samples_per_channel(), recovered_i16.samples_per_channel());
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn decode<C: AudioCodec, U: StandardSample>(
    encoded: C::Encoded,
) -> AudioSampleResult<AudioSamples<'static, U>>
where
    f32: crate::ConvertFrom<U>,
{
    C::decode::<U>(encoded)
}
