//! Perceptual audio coding for study: psychoacoustic analysis, bit allocation,
//! quantisation and two complete codecs built from them. The codecs show how
//! masking drives compression; they are not production codecs, and their output is
//! an in-memory structure, not a file format.
//!
//! [`AudioCodec`] is the encode and decode contract, and [`encode`] and [`decode`]
//! call it. [`PerceptualCodec`](crate::PerceptualCodec) and
//! [`StereoPerceptualCodec`] are MDCT codecs that allocate bits from the
//! signal-to-mask ratio of each band ([`perceptual`]).
#![cfg_attr(
    feature = "silk-celt-codec",
    doc = r#" [`silk_celt`] adds a codec with the SILK, CELT and hybrid structure of Opus."#
)]
#![cfg_attr(
    not(feature = "silk-celt-codec"),
    doc = r#" `silk_celt` adds a codec with the SILK, CELT and hybrid structure of Opus."#
)]
//!
//! ```rust
//! # use audio_samples::nzu;
//! use audio_samples::codecs::{decode, encode};
//! use audio_samples::{BandLayout, PerceptualCodec, PsychoacousticConfig, sample_rate, sine_wave};
//! use spectrograms::WindowType;
//! use std::num::NonZeroUsize;
//! use std::time::Duration;
//!
//! let audio = sine_wave::<f32>(440.0, Duration::from_millis(200), sample_rate!(44100), 0.5)?;
//!
//! // 24 Bark bands over 1024 MDCT bins, with the MPEG-1 masking model.
//! let n_bands = nzu!(24);
//! let layout = BandLayout::bark(n_bands, 44100.0, nzu!(1024));
//! let weights = PsychoacousticConfig::uniform_weights(n_bands);
//! let config = PsychoacousticConfig::mpeg1(weights.as_non_empty_slice());
//!
//! let codec = PerceptualCodec::new(layout, config, WindowType::Hanning, 128_000, 1);
//! let encoded = encode(&audio, codec)?;
//! let decoded = decode::<PerceptualCodec, f32>(encoded)?;
//! assert_eq!(decoded.samples_per_channel(), audio.samples_per_channel());
//! # Ok::<(), audio_samples::AudioSampleError>(())
//! ```

pub mod perceptual;

#[cfg(feature = "silk-celt-codec")]
pub mod silk_celt;

pub use perceptual::codec::{AudioCodec, decode, encode};
pub use perceptual::stereo::{StereoPerceptualCodec, StereoPerceptualEncodedAudio};
