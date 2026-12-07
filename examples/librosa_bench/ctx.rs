//! Inputs of one benchmark configuration.

use std::cell::OnceCell;
use std::hint::black_box;
use std::marker::PhantomData;

use audio_samples::operations::spectrum::StftConfig;
use std::num::NonZeroU32 as SampleRate;

use audio_samples::{AudioFloat, AudioSamples, AudioSpectrum};
use ndarray::{Array1, Array2, Array3};
use num_complex::Complex;

/// One timed call. Builders compute everything that is not part of the call
/// (configs, prepared inputs) before creating it and move it in.
pub type Thunk<'a> = Box<dyn FnMut() + 'a>;

/// Wraps a closure whose result is passed through `black_box` and dropped
/// inside the timed region (librosa's result is freed inside it too).
pub fn thunk<'a, R>(mut f: impl FnMut() -> R + 'a) -> Option<Thunk<'a>> {
    Some(Box::new(move || {
        black_box(f());
    }))
}

/// Setup that can fail inside a builder: prints the error with the place it
/// happened and gives `None`, so the case is skipped instead of timed.
pub trait OrReport<T> {
    fn or_report(self) -> Option<T>;
}

impl<T, E: std::fmt::Display> OrReport<T> for Result<T, E> {
    #[track_caller]
    fn or_report(self) -> Option<T> {
        let at = std::panic::Location::caller();
        self.map_err(|e| eprintln!("setup failed at {at}: {e}"))
            .ok()
    }
}

impl<T> OrReport<T> for Option<T> {
    #[track_caller]
    fn or_report(self) -> Option<T> {
        if self.is_none() {
            eprintln!(
                "setup failed at {}: no value",
                std::panic::Location::caller()
            );
        }
        self
    }
}

/// An audio configuration: `{sr}_{seconds}s_{mono|stereo}_{f32|f64}`.
pub struct AudioCtx<F: AudioFloat> {
    pub sr: u32,
    rate: SampleRate,
    pub seconds: u32,
    pub channels: usize,
    /// The signal (same samples as the Python half).
    pub audio: AudioSamples<'static, F>,
    /// The signal as `(channels, n)`.
    pub y: Array2<F>,
    d: OnceCell<Array3<Complex<F>>>,
}

impl<F: AudioFloat> AudioCtx<F> {
    pub fn load(config: &str, signals: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let parts: Vec<&str> = config.split('_').collect();
        let [rate_part, seconds_part, layout, ..] = parts[..] else {
            return Err(
                format!("configuration {config}: expected rate_seconds_layout_type").into(),
            );
        };
        let sr: u32 = rate_part.parse()?;
        let seconds: u32 = seconds_part.trim_end_matches('s').parse()?;
        let channels = if layout == "mono" { 1 } else { 2 };
        let path = format!("{signals}/sig_{sr}_{seconds}s_{channels}ch.f64");
        let bytes = std::fs::read(&path).map_err(|e| format!("{path}: {e}"))?;
        let v: Vec<F> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|b| F::of(f64::from_le_bytes(*b)))
            .collect();
        let n = v.len() / channels;
        let y = Array2::from_shape_vec((channels, n), v)?;
        let rate = SampleRate::new(sr).ok_or("the sample rate must be greater than 0")?;
        let audio = if channels == 1 {
            AudioSamples::new_mono(y.row(0).to_owned(), rate)?
        } else {
            AudioSamples::new_multi_channel(y.clone(), rate)?
        };
        Ok(Self {
            sr,
            rate,
            seconds,
            channels,
            audio,
            y,
            d: OnceCell::new(),
        })
    }

    pub fn rate(&self) -> SampleRate {
        self.rate
    }

    /// Samples per channel.
    pub fn n(&self) -> usize {
        self.y.ncols()
    }

    /// The first channel as a 1-D array.
    pub fn mono(&self) -> Array1<F> {
        self.y.row(0).to_owned()
    }

    /// `librosa.stft(y)` with librosa's defaults, `(channels, 1025, frames)`.
    pub fn stft(&self) -> Option<&Array3<Complex<F>>> {
        if self.d.get().is_none() {
            let d = self.audio.stft_matrix(&StftConfig::librosa()).or_report()?;
            let _ = self.d.set(d);
        }
        self.d.get()
    }

    /// `|stft|`.
    pub fn s_mag(&self) -> Option<Array3<F>> {
        Some(self.stft()?.mapv(|c| c.norm()))
    }

    /// `|stft|^2`.
    pub fn s_pow(&self) -> Option<Array3<F>> {
        Some(self.stft()?.mapv(|c| c.norm_sqr()))
    }
}

/// No input (filterbanks, windows, frequency tables). `F` is the requested
/// output type where the function has one.
pub struct ConstCtx<F: AudioFloat>(PhantomData<F>);

impl<F: AudioFloat> Default for ConstCtx<F> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<F: AudioFloat> ConstCtx<F> {
    pub fn new() -> Self {
        Self::default()
    }
}

/// Length of the 1-D arrays of the `vec` configurations.
pub const VEC_N: usize = 100_000;

/// A `vec` configuration: unit conversions on 1-D arrays.
pub struct VecCtx<F: AudioFloat>(PhantomData<F>);

impl<F: AudioFloat> Default for VecCtx<F> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<F: AudioFloat> VecCtx<F> {
    pub fn new() -> Self {
        Self::default()
    }

    /// `VEC_N` values over `[lo, hi]`, log-spaced when `lo > 0`
    /// (numpy `geomspace` / `linspace`, as the Python half).
    pub fn values(&self, lo: f64, hi: f64) -> Array1<F> {
        let n = VEC_N;
        Array1::from_shape_fn(n, |i| {
            let t = i as f64 / (n - 1) as f64;
            let v = if lo > 0.0 {
                (lo.ln() + t * (hi.ln() - lo.ln())).exp()
            } else {
                lo + t * (hi - lo)
            };
            F::of(v)
        })
    }
}

/// A `seq` configuration: fixed-size matrices for sequence alignment and
/// decoding.
pub struct SeqCtx<F: AudioFloat>(PhantomData<F>);

impl<F: AudioFloat> Default for SeqCtx<F> {
    fn default() -> Self {
        Self(PhantomData)
    }
}

impl<F: AudioFloat> SeqCtx<F> {
    pub fn new() -> Self {
        Self::default()
    }

    /// Deterministic uniform `[0, 1)` matrix (64-bit LCG). The Python half
    /// uses numpy's generator: same shape and distribution, different values.
    pub fn matrix(&self, rows: usize, cols: usize, seed: u64) -> Array2<F> {
        let mut s = seed;
        Array2::from_shape_fn((rows, cols), |_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            F::of((s >> 11) as f64 / (1u64 << 53) as f64)
        })
    }
}
