//! Test-signal generators: periodic waveforms (sine, cosine, square, sawtooth,
//! triangle, with band-limited variants), linear and exponential chirps, AM and FM
//! signals, compound tones, impulses, silence and noise (white, pink, brown).
//!
//! The deterministic generators are re-exported at the crate root. Stereo and
//! multi-channel wrappers (`stereo_sine_wave`, `multichannel_compound_tone`, …), the
//! noise generators and `MonoSampleBuilder`, which joins segments by method
//! chaining, carry their feature on their own pages. For realistic audio rather than
//! a test signal, [`example_clip`] renders named clips of music and speech with known
//! contents ([`example_clips`](crate::utils::example_clips)).
//!
//! ```rust
//! use audio_samples::{sample_rate, sine_wave};
//! use std::time::Duration;
//!
//! let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 1.0)?;
//! assert_eq!(tone.samples_per_channel().get(), 44100);
//! # Ok::<(), audio_samples::AudioSampleError>(())
//! ```

use std::num::{NonZeroU32, NonZeroUsize};
use std::time::Duration;

pub use crate::utils::example_clips::{
    EXAMPLE_NOISY_SNR_DB, EXAMPLE_TEMPO_BPM, ExampleClip, example_clip, example_speech_f0,
};

#[cfg(feature = "editing")]
use crate::AudioSampleResult;

use crate::utils::{bandlimited, fast_math};
use crate::{AudioSamples, ConvertTo, StandardSample};
#[cfg(feature = "editing")]
use non_empty_slice::NonEmptyVec;

#[cfg(feature = "editing")]
use crate::{AudioEditing, repr::SampleRate};

use ndarray::Array1;
use non_empty_slice::NonEmptySlice;
use num_traits::FloatConst;

/// Builder for creating mono audio samples through method chaining.
///
/// `MonoSampleBuilder` accumulates a sequence of mono audio segments and concatenates them
/// into a single [`AudioSamples`] buffer on [`build`](MonoSampleBuilder::build). All segments
/// use the same sample rate provided at construction.
///
/// A generator method whose parameters are invalid adds nothing; [`build`](MonoSampleBuilder::build)
/// then returns the first such error.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::MonoSampleBuilder;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let audio = MonoSampleBuilder::<f32>::new(sample_rate!(44100))
///     .sine_wave(440.0, Duration::from_millis(100), 1.0)
///     .silence(Duration::from_millis(50))
///     .sine_wave(880.0, Duration::from_millis(100), 0.5)
///     .build()?;
///
/// assert_eq!(audio.num_channels().get(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[cfg(feature = "editing")]
#[derive(Debug, Clone)]
pub struct MonoSampleBuilder<'a, T>
where
    T: StandardSample,
{
    samples: Vec<AudioSamples<'a, T>>,
    sample_rate: SampleRate,
    error: Option<crate::AudioSampleError>,
}

#[cfg(feature = "editing")]
impl<T> MonoSampleBuilder<'_, T>
where
    T: StandardSample,
{
    /// Creates a new empty builder.
    ///
    /// # Arguments
    ///
    /// - `sample_rate` - The sample rate used for all segments added to this builder.
    #[inline]
    #[must_use]
    pub const fn new(sample_rate: SampleRate) -> Self {
        Self {
            samples: Vec::new(),
            sample_rate,
            error: None,
        }
    }

    /// Appends a generated segment, or keeps the first error.
    fn push(mut self, segment: AudioSampleResult<AudioSamples<'static, T>>) -> Self {
        if self.error.is_none() {
            match segment {
                Ok(s) => return self.add_sample(s),
                Err(e) => self.error = Some(e),
            }
        }
        self
    }

    /// Appends an existing [`AudioSamples`] segment to the builder.
    ///
    /// The segment is converted to an owned buffer before being stored.
    #[inline]
    #[must_use]
    pub fn add_sample(mut self, sample: AudioSamples<'_, T>) -> Self {
        self.samples.push(sample.into_owned());
        self
    }

    /// Appends a sine wave segment to the builder.
    ///
    /// # Arguments
    ///
    /// - `frequency` - Frequency in Hz.
    /// - `duration` - Duration of the segment.
    /// - `amplitude` - Peak amplitude.
    #[inline]
    #[must_use]
    pub fn sine_wave(self, frequency: f64, duration: Duration, amplitude: f64) -> Self {
        let sr = self.sample_rate;
        self.push(sine_wave::<T>(frequency, duration, sr, amplitude))
    }

    /// Adds a cosine wave to the audio builder.
    #[inline]
    #[must_use]
    pub fn cosine_wave(self, frequency: f64, duration: Duration, amplitude: f64) -> Self {
        let sr = self.sample_rate;
        self.push(cosine_wave::<T>(frequency, duration, sr, amplitude))
    }

    /// Adds white noise to the audio builder.
    #[cfg(feature = "random-generation")]
    #[inline]
    #[must_use]
    pub fn white_noise(self, duration: Duration, amplitude: f64, seed: Option<u64>) -> Self {
        let sr = self.sample_rate;
        self.push(white_noise::<T>(duration, sr, amplitude, seed))
    }

    /// Adds pink noise to the audio builder.
    #[cfg(feature = "random-generation")]
    #[inline]
    #[must_use]
    pub fn pink_noise(self, duration: Duration, amplitude: f64, seed: Option<u64>) -> Self {
        let sr = self.sample_rate;
        self.push(pink_noise::<T>(duration, sr, amplitude, seed))
    }

    /// Adds a sawtooth wave to the audio builder.
    #[inline]
    #[must_use]
    pub fn sawtooth_wave(self, frequency: f64, duration: Duration, amplitude: f64) -> Self {
        let sr = self.sample_rate;
        self.push(sawtooth_wave::<T>(frequency, duration, sr, amplitude))
    }

    /// Adds a square wave to the audio builder.
    #[inline]
    #[must_use]
    pub fn square_wave(self, frequency: f64, duration: Duration, amplitude: f64) -> Self {
        let sr = self.sample_rate;
        self.push(square_wave::<T>(frequency, duration, sr, amplitude))
    }

    /// Adds a triangle wave to the audio builder.
    #[inline]
    #[must_use]
    pub fn triangle_wave(self, frequency: f64, duration: Duration, amplitude: f64) -> Self {
        let sr = self.sample_rate;
        self.push(triangle_wave::<T>(frequency, duration, sr, amplitude))
    }

    /// Adds silence to the audio builder.
    #[inline]
    #[must_use]
    pub fn silence(self, duration: Duration) -> Self {
        let sr = self.sample_rate;
        self.push(silence::<T>(duration, sr))
    }

    /// Finalises the builder and returns a single concatenated audio sample.
    ///
    /// # Errors
    /// Returns the error of the first generator method whose parameters were invalid,
    /// or an error if no samples were added to the builder.
    #[inline]
    pub fn build(self) -> AudioSampleResult<AudioSamples<'static, T>> {
        if let Some(e) = self.error {
            return Err(e);
        }
        let samples = NonEmptyVec::new(self.samples)
            .map_err(|_| crate::AudioSampleError::empty_data("MonoSampleBuilder::build"))?;
        AudioSamples::concatenate_owned(samples)
    }
}

/// Number of frames a generator produces for `duration` at `sample_rate`:
/// `floor(duration * sample_rate)`, and at least one, so the generated
/// [`AudioSamples`] is never empty.
///
/// The product is computed exactly in integer nanoseconds, so a duration that is a
/// whole number of samples (1.001 s at 8 kHz is 8008) is not rounded down by
/// floating-point error.
///
/// # Errors
///
/// [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) for `duration` when
/// `channels` channels of that many `T` samples take more than `isize::MAX` bytes, the
/// most one allocation can hold.
#[inline]
pub(crate) fn frame_count<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
    channels: usize,
) -> crate::AudioSampleResult<NonZeroUsize> {
    let n = duration.as_nanos() * u128::from(sample_rate.get()) / 1_000_000_000;
    let bytes_per_frame = (std::mem::size_of::<T>() * channels.max(1)) as u128;
    let max_frames = isize::MAX as u128 / bytes_per_frame;
    if n > max_frames {
        let max_secs = max_frames / u128::from(sample_rate.get());
        return Err(crate::AudioSampleError::Parameter(
            crate::ParameterError::out_of_range(
                "duration",
                format!("{} s", duration.as_secs_f64()),
                "0 s",
                format!("{max_secs} s"),
                format!(
                    "{n} frames of {channels} channel(s) at {} Hz take more memory than one \
                     allocation can hold; pass a shorter duration",
                    sample_rate.get()
                ),
            ),
        ));
    }
    // `n <= isize::MAX`, so it fits in `usize`.
    Ok(NonZeroUsize::new(n as usize).unwrap_or(NonZeroUsize::MIN))
}

/// An empty `Vec` with room for `n` samples, reserved without aborting.
///
/// # Errors
///
/// [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
/// when the allocator cannot reserve the memory.
#[inline]
pub(crate) fn reserve_samples<T>(n: usize, duration: Duration) -> crate::AudioSampleResult<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n).map_err(|_| {
        crate::AudioSampleError::Parameter(crate::ParameterError::invalid_value(
            "duration",
            format!(
                "got {} s; the {n} samples ({} bytes) could not be allocated; pass a shorter \
                 duration",
                duration.as_secs_f64(),
                n.saturating_mul(std::mem::size_of::<T>())
            ),
        ))
    })?;
    Ok(v)
}

/// The frame count for a mono generator and an empty buffer with room for it.
#[inline]
fn mono_buffer<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
) -> crate::AudioSampleResult<(usize, Vec<T>)> {
    let n = frame_count::<T>(duration, sample_rate, 1)?.get();
    Ok((n, reserve_samples(n, duration)?))
}

/// Mono audio from generated samples.
#[inline]
fn mono<T: StandardSample>(samples: Vec<T>, sample_rate: NonZeroU32) -> AudioSamples<'static, T> {
    debug_assert!(!samples.is_empty());
    // SAFETY: every generator produces at least one sample (`frame_count` is nonzero).
    unsafe { AudioSamples::new_mono_unchecked(Array1::from_vec(samples), sample_rate) }
}

#[cfg(feature = "random-generation")]
use crate::utils::checks::finite_positive;
use crate::utils::checks::{finite, finite_non_negative};

/// Generates a sine wave with the specified parameters.
///
/// Produces `floor(duration * sample_rate)` samples of `amplitude * sin(2π · frequency · t)`,
/// where `t` is the sample time in seconds. The output is a mono [`AudioSamples`] buffer.
///
/// # Arguments
///
/// - `frequency` - Frequency of the sine wave in Hz.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude. A value of `1.0` reaches the full-scale positive peak.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the sine wave at the given sample rate.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency`
///   or `amplitude` is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or
///   [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::sine_wave;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44100), 1.0)?;
/// assert_eq!(tone.sample_rate().get(), 44100);
/// assert_eq!(tone.samples_per_channel().get(), 44100);
/// assert_eq!(tone.num_channels().get(), 1);
///
/// assert!(sine_wave::<f32>(f64::NAN, Duration::from_secs(1), sample_rate!(44100), 1.0).is_err());
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn sine_wave<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let (num_samples, out) = mono_buffer::<T>(duration, sample_rate)?;
    let sample_rate_f = f64::from(sample_rate.get());
    let two = 2.0;
    let pi = f64::PI();
    let two_pi_frrq = two * pi * frequency;

    let samples: Vec<T> = sine_samples(out, num_samples, amplitude, |start, phases| {
        for (j, p) in phases.iter_mut().enumerate() {
            let t = (start + j) as f64 / sample_rate_f;
            *p = two_pi_frrq * t;
        }
    });

    Ok(mono(samples, sample_rate))
}

/// Appends `amplitude * sin(phase)` for `n` samples, converted to `T`, to `out`.
/// `fill(start, phases)` writes the phases of samples `start..start + phases.len()`.
///
/// Blocks of phases within the range of the branch-free
/// [`fast_math::sin_kernel`] (within 1 ulp of `f64::sin`) use it, so the loop
/// vectorises; other blocks (huge or non-finite phases) use `f64::sin`. On
/// x86-64 CPUs with AVX2 and FMA a version compiled for them is used (the
/// same arithmetic; `mul_add` in `fill` is fused in both).
fn sine_samples<T: StandardSample>(
    out: Vec<T>,
    n: usize,
    amplitude: f64,
    fill: impl Fn(usize, &mut [f64]),
) -> Vec<T> {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: the CPU supports AVX2 and FMA.
        return unsafe { sine_samples_avx2(out, n, amplitude, fill) };
    }
    sine_samples_portable(out, n, amplitude, fill)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
fn sine_samples_avx2<T: StandardSample>(
    out: Vec<T>,
    n: usize,
    amplitude: f64,
    fill: impl Fn(usize, &mut [f64]),
) -> Vec<T> {
    sine_samples_portable(out, n, amplitude, fill)
}

#[inline(always)]
fn sine_samples_portable<T: StandardSample>(
    mut out: Vec<T>,
    n: usize,
    amplitude: f64,
    fill: impl Fn(usize, &mut [f64]),
) -> Vec<T> {
    const BLOCK: usize = 256;
    let mut buf = [0.0_f64; BLOCK];
    for start in (0..n).step_by(BLOCK) {
        let phases = &mut buf[..BLOCK.min(n - start)];
        fill(start, phases);
        // NaN compares false, so non-finite phases take the libm path.
        let in_range = phases
            .iter()
            .fold(true, |ok, p| ok & (p.abs() <= fast_math::SIN_MAX_ARG));
        if in_range {
            for p in phases.iter_mut() {
                *p = amplitude * fast_math::sin_kernel(*p);
            }
        } else {
            for p in phases.iter_mut() {
                *p = amplitude * p.sin();
            }
        }
        out.extend(phases.iter().map(|&v| -> T { v.convert_to() }));
    }
    out
}

/// Generates a cosine wave with the specified parameters.
///
/// Produces `floor(duration * sample_rate)` samples of `amplitude * cos(2π · frequency · t)`.
/// The output is a mono [`AudioSamples`] buffer.
///
/// # Arguments
///
/// - `frequency` - Frequency of the cosine wave in Hz.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the cosine wave at the given sample rate.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::cosine_wave;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let tone = cosine_wave::<f32>(440.0, Duration::from_millis(10), sample_rate!(44100), 0.5)?;
/// assert_eq!(tone.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn cosine_wave<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let sample_rate_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;
    let pi = f64::PI();
    let two_pi_freq = 2.0 * pi * frequency;
    for i in 0..num_samples {
        let t = i as f64 / sample_rate_f;
        let sample = amplitude * (two_pi_freq * t).cos();
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates brown noise (Brownian / red noise) with the specified parameters.
///
/// Brown noise has a power spectral density that rolls off at -6 dB per octave, producing
/// a deeper, lower-frequency character than white or pink noise. It is synthesised via a
/// random walk where each sample is the previous value plus a uniform random step, clamped
/// to `[-1, 1]`.
///
/// # Arguments
///
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `step` - Step size of the Brownian walk. Larger values produce rougher, more volatile
///   noise; smaller values produce smoother, more slowly drifting noise. A value around
///   `0.02` is a common starting point.
/// - `amplitude` - Overall amplitude scale applied to each output sample.
/// - `seed` - Optional RNG seed for reproducibility. Pass `None` for non-deterministic output.
///
/// # Returns
///
/// `Ok(audio)` containing the generated brown noise as a mono [`AudioSamples`] buffer.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `step` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::brown_noise;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let noise = brown_noise::<f64>(Duration::from_secs(1), sample_rate!(44100), 0.02, 0.5, None)?;
/// assert_eq!(noise.samples_per_channel().get(), 44100);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[cfg(feature = "random-generation")]
#[inline]
pub fn brown_noise<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
    step: f64,
    amplitude: f64,
    seed: Option<u64>,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("step", step)?;
    finite("amplitude", amplitude)?;
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;
    let mut brown_state = 0.0f64;

    if let Some(seed) = seed {
        use rand::rngs::StdRng;
        use rand::{RngExt, SeedableRng};
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..num_samples {
            let white: f64 = (rng.random::<f64>() - 0.5) * 2.0;
            brown_state += white * step;
            brown_state = brown_state.clamp(-1.0, 1.0);

            let b_state: f64 = brown_state;
            let sample = amplitude * b_state;
            samples.push(sample.convert_to());
        }
    } else {
        for _ in 0..num_samples {
            let white: f64 = (rand::random::<f64>() - 0.5) * 2.0;
            brown_state += white * step;
            brown_state = brown_state.clamp(-1.0, 1.0);

            let b_state: f64 = brown_state;
            let sample = amplitude * b_state;
            samples.push(sample.convert_to());
        }
    }

    Ok(mono(samples, sample_rate))
}

/// Generates white noise with the specified parameters.
///
/// White noise has equal expected energy across all frequencies within the Nyquist range.
/// Each sample is drawn independently from a uniform distribution scaled to the requested
/// amplitude.
///
/// # Arguments
///
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude of the noise envelope (0.0 to 1.0). The
///   samples are uniform in `[−amplitude, amplitude)`, so the RMS level is
///   `amplitude/√3` and the noise is not Gaussian.
/// - `seed` - Optional RNG seed for reproducibility. Pass `None` for non-deterministic output.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the generated white noise.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::white_noise;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let noise = white_noise::<f32>(Duration::from_millis(100), sample_rate!(44100), 0.5, None)?;
/// assert_eq!(noise.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[cfg(feature = "random-generation")]
#[inline]
pub fn white_noise<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
    seed: Option<u64>,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("amplitude", amplitude)?;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two = 2.0;
    let half = 0.5;

    if let Some(seed) = seed {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..num_samples {
            let random_value = (rng.random::<f64>() - half) * two;
            let random_value: f64 = random_value;
            let sample = amplitude * random_value;
            samples.push(sample.convert_to());
        }
    } else {
        for _ in 0..num_samples {
            let random_value = (rand::random::<f64>() - half) * two;
            let random_value: f64 = random_value;
            let sample = amplitude * random_value;
            samples.push(sample.convert_to());
        }
    }

    Ok(mono(samples, sample_rate))
}

/// Paul Kellett's refined pink-noise filter: a bank of six first-order
/// low-pass sections plus a one-sample term, applied to white noise to give a
/// spectrum close to −3 dB/octave. The pole positions are fixed, so the
/// −3 dB/octave band is tuned for 44.1 kHz and shifts with other sample rates.
#[cfg(feature = "random-generation")]
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct KellettPinkFilter {
    b: [f64; 7],
}

#[cfg(feature = "random-generation")]
impl KellettPinkFilter {
    /// Filters one white-noise sample and returns the next pink-noise sample.
    #[inline]
    pub(crate) fn process(&mut self, white: f64) -> f64 {
        let b = &mut self.b;
        b[0] = 0.998_86 * b[0] + white * 0.055_517_9;
        b[1] = 0.993_32 * b[1] + white * 0.075_075_9;
        b[2] = 0.969_00 * b[2] + white * 0.153_852_0;
        b[3] = 0.866_50 * b[3] + white * 0.310_485_6;
        b[4] = 0.550_00 * b[4] + white * 0.532_952_2;
        b[5] = -0.761_6 * b[5] + white * -0.016_898_0;

        let pink = b[0] + b[1] + b[2] + b[3] + b[4] + b[5] + b[6] + white * 0.5362;
        b[6] = white * 0.115_926;
        pink * 0.11
    }
}

/// Generates pink noise (1/f noise) with the specified parameters.
///
/// Pink noise has equal energy per octave, meaning its power spectral density decreases at
/// -3 dB per octave. It is generated using Paul Kellett's IIR approximation method, which
/// shapes white noise through a bank of first-order filters.
///
/// # Arguments
///
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Overall amplitude scale applied to each output sample.
/// - `seed` - Optional RNG seed for reproducibility. Pass `None` for non-deterministic output.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the generated pink noise.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::pink_noise;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let noise = pink_noise::<f32>(Duration::from_millis(100), sample_rate!(44100), 0.5, None)?;
/// assert_eq!(noise.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[cfg(feature = "random-generation")]
#[inline]
pub fn pink_noise<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
    seed: Option<u64>,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("amplitude", amplitude)?;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    // Pink noise generation using Paul Kellett's method
    let mut filter = KellettPinkFilter::default();
    let two = 2.0;
    let half = 0.5;

    if let Some(seed) = seed {
        let mut rng = StdRng::seed_from_u64(seed);
        for _ in 0..num_samples {
            let white = (rng.random::<f64>() - half) * two;
            let sample = amplitude * filter.process(white);
            samples.push(sample.convert_to());
        }
    } else {
        for _ in 0..num_samples {
            let white = (rand::random::<f64>() - half) * two;
            let sample = amplitude * filter.process(white);
            samples.push(sample.convert_to());
        }
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a square wave with the specified parameters.
///
/// Each sample is `+amplitude` when `sin(2π · frequency · t) ≥ 0` and `-amplitude`
/// otherwise, producing an ideal (non-band-limited) square wave. The duty cycle is fixed
/// at 50%.
///
/// # Arguments
///
/// - `frequency` - Frequency of the square wave in Hz.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the generated square wave.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::square_wave;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let wave = square_wave::<f32>(440.0, Duration::from_millis(10), sample_rate!(44100), 1.0)?;
/// assert_eq!(wave.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn square_wave<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * std::f64::consts::PI;
    let freq = frequency;
    let sample_rate_f = f64::from(sample_rate.get());

    for i in 0..num_samples {
        let t = i as f64 / sample_rate_f;
        let arg = two_pi * freq * t;
        let sin_val = arg.sin();
        let sample = if sin_val >= 0.0 {
            amplitude
        } else {
            -amplitude
        };

        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a sawtooth wave with the specified parameters.
///
/// Produces a rising sawtooth waveform that ramps linearly from `-amplitude` to
/// `+amplitude` over each period and then resets. The wave is non-band-limited (no
/// anti-aliasing is applied).
///
/// # Arguments
///
/// - `frequency` - Frequency of the sawtooth wave in Hz.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the generated sawtooth wave.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::sawtooth_wave;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let wave = sawtooth_wave::<f32>(440.0, Duration::from_millis(10), sample_rate!(44100), 1.0)?;
/// assert_eq!(wave.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn sawtooth_wave<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let sr_f = f64::from(sample_rate.get());

    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * std::f64::consts::PI;
    let freq = frequency;

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        let arg = two_pi * freq * t;
        // Rising ramp: 2 * frac(f t) - 1, from -1 at the start of each period to +1.
        let phase = arg / two_pi;
        let frac = (phase - 1.0) % 1.0;
        // Handle negative modulo
        let frac = if frac < 0.0 { frac + 1.0 } else { frac };
        let sample = amplitude * (frac * 2.0 - 1.0);
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a triangle wave with the specified parameters.
///
/// Produces a piecewise-linear waveform that rises from `-amplitude` to `+amplitude` over
/// the first half-period and falls back to `-amplitude` over the second half-period. The
/// wave is non-band-limited.
///
/// # Arguments
///
/// - `frequency` - Frequency of the triangle wave in Hz.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the generated triangle wave.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::triangle_wave;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let wave = triangle_wave::<f32>(440.0, Duration::from_millis(10), sample_rate!(44100), 1.0)?;
/// assert_eq!(wave.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn triangle_wave<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let sr_f = f64::from(sample_rate.get());
    let freq_f = frequency;

    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let mut phase = 0.0;
    let phase_inc = freq_f / sr_f;

    for _ in 0..num_samples {
        // triangle: ramp up then down
        let sample = if phase < 0.5 {
            // rising edge: -1 -> +1
            amplitude * 4.0f64.mul_add(phase, -1.0)
        } else {
            // falling edge: +1 -> -1
            amplitude * 4.0f64.mul_add(-phase, 3.0)
        };

        samples.push(sample.convert_to());

        phase += phase_inc;
        if phase >= 1.0 {
            phase -= 1.0;
        }
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a linear chirp (frequency sweep) signal.
///
/// Produces a sinusoidal signal whose instantaneous frequency increases linearly from
/// `start_freq` to `end_freq` over the given duration. The analytic phase is
/// `2π (f₀ t + 0.5 k t²)` where `k = (f₁ - f₀) / duration`.
///
/// # Arguments
///
/// - `start_freq` - Starting frequency in Hz.
/// - `end_freq` - Ending frequency in Hz.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the generated chirp signal.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `start_freq`, `end_freq` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::chirp;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let sweep = chirp::<f32>(100.0, 8000.0, Duration::from_millis(100), sample_rate!(44100), 1.0)?;
/// assert_eq!(sweep.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn chirp<T>(
    start_freq: f64,
    end_freq: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("start_freq", start_freq)?;
    finite("end_freq", end_freq)?;
    finite("amplitude", amplitude)?;
    let (num_samples, out) = mono_buffer::<T>(duration, sample_rate)?;

    let sr_f = f64::from(sample_rate.get());
    let f0 = start_freq;
    let f1 = end_freq;
    let duration_f = duration.as_secs_f64();
    // Linear frequency slope. A zero duration gives one sample, at t = 0, where the
    // slope does not matter.
    let k = if duration_f > 0.0 {
        (f1 - f0) / duration_f
    } else {
        0.0
    };

    let two_pi = 2.0 * f64::PI();

    let samples: Vec<T> = sine_samples(out, num_samples, amplitude, |start, phases| {
        for (j, p) in phases.iter_mut().enumerate() {
            let t = (start + j) as f64 / sr_f;
            // Analytic phase: φ(t) = 2π (f0 t + 0.5 k t^2)
            *p = two_pi * f0.mul_add(t, 0.5 * k * t * t);
        }
    });

    Ok(mono(samples, sample_rate))
}

/// Generates an exponential (logarithmic) chirp - a frequency sweep whose instantaneous
/// frequency grows geometrically rather than linearly.
///
/// Unlike [`chirp`], which sweeps frequency linearly, this generator sweeps frequency
/// exponentially so that equal time intervals correspond to equal frequency *ratios*
/// (octaves). With `k = (end_freq / start_freq)^(1/T)` the instantaneous frequency is
/// `f(t) = start_freq · kᵗ` and the analytic phase is
/// `φ(t) = 2π · start_freq · ((kᵗ - 1) / ln k)`. When `start_freq == end_freq` (so `k == 1`)
/// the signal degenerates to a pure tone at that frequency.
///
/// # Arguments
///
/// - `start_freq` - Starting frequency in Hz. Must be `> 0`.
/// - `end_freq` - Ending frequency in Hz. Must be `> 0`.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the generated exponential chirp.
///
/// # Errors
///
/// Returns [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if
/// `start_freq` or `end_freq` is not above 0 Hz or is not finite. An exponential sweep
/// multiplies the frequency by a fixed ratio, which only exists between two positive
/// frequencies.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::exponential_chirp;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let sweep = exponential_chirp::<f32>(100.0, 8000.0, Duration::from_millis(100), sample_rate!(44100), 1.0)?;
/// assert_eq!(sweep.num_channels().get(), 1);
///
/// assert!(exponential_chirp::<f32>(0.0, 8000.0, Duration::from_millis(100), sample_rate!(44100), 1.0).is_err());
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn exponential_chirp<T>(
    start_freq: f64,
    end_freq: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    for (name, freq) in [("start_freq", start_freq), ("end_freq", end_freq)] {
        if !freq.is_finite() || freq <= 0.0 {
            return Err(crate::AudioSampleError::Parameter(
                crate::ParameterError::invalid_value(
                    name,
                    format!(
                        "got {freq} Hz; an exponential chirp needs a finite frequency above 0 Hz"
                    ),
                ),
            ));
        }
    }

    finite("amplitude", amplitude)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, out) = mono_buffer::<T>(duration, sample_rate)?;

    let duration_f = duration.as_secs_f64();
    let two_pi = 2.0 * f64::PI();
    // ln k, where k is the per-second geometric frequency growth factor. k itself
    // overflows for short wide sweeps, so k^t is computed as exp(t ln k). A zero
    // duration gives one sample, at t = 0, which the pure-tone branch handles.
    let ln_k = if duration_f > 0.0 {
        (end_freq / start_freq).ln() / duration_f
    } else {
        0.0
    };

    let samples: Vec<T> = sine_samples(out, num_samples, amplitude, |start, phases| {
        if ln_k == 0.0 {
            // For k == 1 (start == end) the limit of (k^t - 1)/ln k as
            // ln_k -> 0 is t, i.e. a pure tone at start_freq.
            for (j, p) in phases.iter_mut().enumerate() {
                let t = (start + j) as f64 / sr_f;
                *p = two_pi * start_freq * t;
            }
            return;
        }
        // Analytic phase 2π f0 (k^t - 1) / ln k. Within a block,
        // k^t = k^t0 · k^(t - t0) with one `powf` for k^t0 and
        // k^(t - t0) - 1 = expm1((t - t0) ln k) from its series, which
        // vectorises; the series is used while |(t - t0) ln k| <= 1/16.
        let t0 = start as f64 / sr_f;
        let a = (t0 * ln_k).exp();
        for (j, p) in phases.iter_mut().enumerate() {
            *p = (j as f64 / sr_f) * ln_k;
        }
        let small = phases.iter().fold(true, |ok, e| ok & (e.abs() <= 0.0625));
        for (j, p) in phases.iter_mut().enumerate() {
            let kt = if small {
                a + a * expm1_series(*p)
            } else {
                ((start + j) as f64 / sr_f * ln_k).exp()
            };
            *p = two_pi * start_freq * ((kt - 1.0) / ln_k);
        }
    });

    Ok(mono(samples, sample_rate))
}

/// `exp(x) - 1` for `|x| <= 1/16` from its Taylor series to `x^13` (the
/// truncation error is below 2^-78 relative to the result).
#[inline(always)]
fn expm1_series(x: f64) -> f64 {
    const C: [f64; 13] = [
        1.0,
        1.0 / 2.0,
        1.0 / 6.0,
        1.0 / 24.0,
        1.0 / 120.0,
        1.0 / 720.0,
        1.0 / 5040.0,
        1.0 / 40_320.0,
        1.0 / 362_880.0,
        1.0 / 3_628_800.0,
        1.0 / 39_916_800.0,
        1.0 / 479_001_600.0,
        1.0 / 6_227_020_800.0,
    ];
    let mut acc = C[12];
    for &c in C[..12].iter().rev() {
        acc = c + x * acc;
    }
    x * acc
}

/// Whether a band-limited wave at `frequency` has harmonics to sum. At 0 Hz every
/// harmonic is 0 Hz and every term is zero, so the wave is silence.
#[inline]
fn has_harmonics(frequency: f64) -> bool {
    frequency != 0.0 && frequency.is_finite()
}

/// Whether to use [`bandlimited::harmonic_sum`] instead of the term-by-term sum, which
/// costs one `sin` per harmonic per sample.
#[inline]
fn use_fast_sum(highest_harmonic: Option<f64>) -> bool {
    highest_harmonic.is_some_and(|h| h > bandlimited::DIRECT_MAX_HARMONIC)
}

/// Sums `terms` with [`bandlimited::harmonic_sum`] and appends `scale` times each sum.
fn push_fast_sum<T: StandardSample>(
    samples: &mut Vec<T>,
    num_samples: usize,
    frequency: f64,
    sample_rate: f64,
    scale: f64,
    terms: &[(usize, f64)],
) {
    let q = frequency / sample_rate;
    bandlimited::harmonic_sum(num_samples, q, terms, |v| {
        samples.push((scale * v).convert_to());
    });
}

/// Generates a band-limited (alias-free) square wave via additive synthesis.
///
/// Whereas [`square_wave`] hard-clips a sine and therefore contains harmonics above the
/// Nyquist frequency that fold back as aliasing, this generator sums only the odd harmonics
/// that lie strictly below Nyquist, producing an exactly band-limited signal:
/// `(4/π) · Σ sin(2π(2k-1)f t)/(2k-1)` for every odd harmonic `(2k-1)·frequency < Nyquist`.
///
/// Up to harmonic number 2048 the harmonics are summed one by one. Above that the sum is
/// computed with FFTs, so the cost grows with the number of samples times the logarithm of
/// the harmonic count; the result matches the term-by-term sum to within `1e-9` times
/// `amplitude`. Harmonics stop at number 262144, so for a fundamental below
/// `sample_rate / 524288` (about 0.09 Hz at 48 kHz) the highest harmonic is below Nyquist.
///
/// # Arguments
///
/// - `frequency` - Fundamental frequency of the square wave in Hz. A negative frequency
///   gives the wave for the positive frequency, inverted; 0 Hz gives silence.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude of the underlying ideal square wave.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the band-limited square wave.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::square_wave_bandlimited;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let wave = square_wave_bandlimited::<f32>(440.0, Duration::from_millis(10), sample_rate!(44100), 1.0)?;
/// assert_eq!(wave.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn square_wave_bandlimited<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * f64::PI();
    let nyquist = sr_f / 2.0;
    let scale = amplitude * 4.0 / f64::PI();

    // Collect odd harmonic numbers (1, 3, 5, ...) whose frequency is below Nyquist.
    let mut harmonics: Vec<f64> = Vec::new();
    let mut h = 1.0;
    while has_harmonics(frequency)
        && h * frequency.abs() < nyquist
        && h <= bandlimited::MAX_HARMONIC
    {
        harmonics.push(h);
        h += 2.0;
    }

    if use_fast_sum(harmonics.last().copied()) {
        let terms: Vec<(usize, f64)> = harmonics.iter().map(|&n| (n as usize, 1.0 / n)).collect();
        push_fast_sum(&mut samples, num_samples, frequency, sr_f, scale, &terms);
        return Ok(mono(samples, sample_rate));
    }

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        let mut sum = 0.0;
        for &n in &harmonics {
            sum += (two_pi * n * frequency * t).sin() / n;
        }
        let sample = scale * sum;
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a band-limited (alias-free) sawtooth wave via additive synthesis.
///
/// Whereas [`sawtooth_wave`] ramps linearly and therefore aliases, this generator sums only
/// the harmonics below Nyquist, producing an exactly band-limited signal:
/// `(2/π) · Σ (-1)^(k+1) sin(2π k f t)/k` for every harmonic `k·frequency < Nyquist`.
///
/// Phase convention: this waveform is `0` at `t = 0` and rises (it is the
/// series of `A·2(ft − round(ft))`), whereas [`sawtooth_wave`] starts at
/// `−A` at `t = 0`; the two are half a period apart. Because the harmonics
/// stop below Nyquist the peaks overshoot the ideal `±A` slightly (Gibbs
/// phenomenon).
///
/// Up to harmonic number 2048 the harmonics are summed one by one. Above that the sum is
/// computed with FFTs, so the cost grows with the number of samples times the logarithm of
/// the harmonic count; the result matches the term-by-term sum to within `1e-9` times
/// `amplitude`. Harmonics stop at number 262144, so for a fundamental below
/// `sample_rate / 524288` (about 0.09 Hz at 48 kHz) the highest harmonic is below Nyquist.
///
/// # Arguments
///
/// - `frequency` - Fundamental frequency of the sawtooth wave in Hz. A negative frequency
///   gives the wave for the positive frequency, inverted; 0 Hz gives silence.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude of the underlying ideal sawtooth wave.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the band-limited sawtooth wave.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::sawtooth_wave_bandlimited;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let wave = sawtooth_wave_bandlimited::<f32>(440.0, Duration::from_millis(10), sample_rate!(44100), 1.0)?;
/// assert_eq!(wave.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn sawtooth_wave_bandlimited<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * f64::PI();
    let nyquist = sr_f / 2.0;
    let scale = amplitude * 2.0 / f64::PI();

    // Collect all harmonic numbers (1, 2, 3, ...) whose frequency is below Nyquist,
    // paired with their alternating sign (-1)^(k+1).
    let mut harmonics: Vec<(f64, f64)> = Vec::new();
    let mut k = 1.0;
    while has_harmonics(frequency)
        && k * frequency.abs() < nyquist
        && k <= bandlimited::MAX_HARMONIC
    {
        let sign = if (k as i64) % 2 == 1 { 1.0 } else { -1.0 };
        harmonics.push((k, sign));
        k += 1.0;
    }

    if use_fast_sum(harmonics.last().map(|&(n, _)| n)) {
        let terms: Vec<(usize, f64)> = harmonics
            .iter()
            .map(|&(n, sign)| (n as usize, sign / n))
            .collect();
        push_fast_sum(&mut samples, num_samples, frequency, sr_f, scale, &terms);
        return Ok(mono(samples, sample_rate));
    }

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        let mut sum = 0.0;
        for &(n, sign) in &harmonics {
            sum += sign * (two_pi * n * frequency * t).sin() / n;
        }
        let sample = scale * sum;
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a band-limited (alias-free) triangle wave via additive synthesis.
///
/// Whereas [`triangle_wave`] is piecewise-linear and therefore aliases, this generator sums
/// only the odd harmonics below Nyquist, producing an exactly band-limited signal:
/// `(8/π²) · Σ (-1)^k sin(2π(2k+1)f t)/(2k+1)²` for `k = 0, 1, 2, …` while
/// `(2k+1)·frequency < Nyquist`.
///
/// Phase convention: this waveform is `0` at `t = 0`, rising to `+A` at a
/// quarter period, whereas [`triangle_wave`] starts at its minimum `−A` at
/// `t = 0`; the band-limited wave leads it by a quarter period (equivalently,
/// lags it by three quarters).
///
/// Up to harmonic number 2048 the harmonics are summed one by one. Above that the sum is
/// computed with FFTs, so the cost grows with the number of samples times the logarithm of
/// the harmonic count; the result matches the term-by-term sum to within `1e-9` times
/// `amplitude`. Harmonics stop at number 262144, so for a fundamental below
/// `sample_rate / 524288` (about 0.09 Hz at 48 kHz) the highest harmonic is below Nyquist.
///
/// # Arguments
///
/// - `frequency` - Fundamental frequency of the triangle wave in Hz. A negative frequency
///   gives the wave for the positive frequency, inverted; 0 Hz gives silence.
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude of the underlying ideal triangle wave.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the band-limited triangle wave.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `frequency` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::triangle_wave_bandlimited;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let wave = triangle_wave_bandlimited::<f32>(440.0, Duration::from_millis(10), sample_rate!(44100), 1.0)?;
/// assert_eq!(wave.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn triangle_wave_bandlimited<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("frequency", frequency)?;
    finite("amplitude", amplitude)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * f64::PI();
    let nyquist = sr_f / 2.0;
    let scale = amplitude * 8.0 / (f64::PI() * f64::PI());

    // For k = 0, 1, 2, ... the harmonic number is (2k+1); include while below Nyquist.
    // The sign alternates as (-1)^k.
    let mut harmonics: Vec<(f64, f64)> = Vec::new();
    let mut k: i64 = 0;
    loop {
        let n = (2 * k + 1) as f64;
        if !has_harmonics(frequency)
            || n * frequency.abs() >= nyquist
            || n > bandlimited::MAX_HARMONIC
        {
            break;
        }
        let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
        harmonics.push((n, sign));
        k += 1;
    }

    if use_fast_sum(harmonics.last().map(|&(n, _)| n)) {
        let terms: Vec<(usize, f64)> = harmonics
            .iter()
            .map(|&(n, sign)| (n as usize, sign / (n * n)))
            .collect();
        push_fast_sum(&mut samples, num_samples, frequency, sr_f, scale, &terms);
        return Ok(mono(samples, sample_rate));
    }

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        let mut sum = 0.0;
        for &(n, sign) in &harmonics {
            sum += sign * (two_pi * n * frequency * t).sin() / (n * n);
        }
        let sample = scale * sum;
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a frequency-modulated (FM) signal.
///
/// A sinusoidal carrier whose instantaneous phase is modulated by a sinusoidal modulator:
/// `amplitude · sin(2π·carrier·t + modulation_index·sin(2π·modulator·t))`. With
/// `modulation_index == 0` this reduces exactly to a pure sine at `carrier_freq`.
///
/// # Arguments
///
/// - `carrier_freq` - Carrier frequency in Hz.
/// - `modulator_freq` - Modulator frequency in Hz.
/// - `modulation_index` - Modulation index (peak phase deviation in radians).
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Peak amplitude.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the FM signal.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `carrier_freq`, `modulator_freq`, `modulation_index` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::fm_signal;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// // 440 Hz carrier modulated at 110 Hz with index 2.0.
/// let audio = fm_signal::<f64>(440.0, 110.0, 2.0, Duration::from_millis(100), sample_rate!(44100), 0.8)?;
/// assert_eq!(audio.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn fm_signal<T>(
    carrier_freq: f64,
    modulator_freq: f64,
    modulation_index: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("carrier_freq", carrier_freq)?;
    finite("modulator_freq", modulator_freq)?;
    finite("modulation_index", modulation_index)?;
    finite("amplitude", amplitude)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * f64::PI();
    let two_pi_carrier = two_pi * carrier_freq;
    let two_pi_modulator = two_pi * modulator_freq;

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        let modulation = modulation_index * (two_pi_modulator * t).sin();
        let phase = two_pi_carrier.mul_add(t, modulation);
        let sample = amplitude * phase.sin();
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a unit impulse (Dirac delta approximation) signal.
///
/// Produces a buffer of zeros with a single non-zero sample at `floor(position * sample_rate)`.
/// If the computed sample index is out of bounds, the entire output is silence.
///
/// # Arguments
///
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
/// - `amplitude` - Value of the impulse sample.
/// - `position` - Time offset of the impulse in seconds.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing the impulse at the specified position.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) if `position` is negative, NaN or
///   infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::impulse;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// // 1-second buffer, impulse at t = 0.5 s (sample 22050 at 44100 Hz).
/// let imp = impulse::<f64>(Duration::from_secs(1), sample_rate!(44100), 1.0, 0.5)?;
/// let mono = imp.as_mono().ok_or("expected mono audio")?;
/// assert!((mono[22050] - 1.0).abs() < 1e-12);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[inline]
pub fn impulse<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
    position: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("amplitude", amplitude)?;
    finite_non_negative("position", position)?;
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;
    samples.resize(num_samples, T::zero());

    // `position` is finite and not negative, so the cast floors it (and saturates).
    let impulse_sample = (position * f64::from(sample_rate.get())) as usize;
    if impulse_sample < num_samples {
        samples[impulse_sample] = amplitude.convert_to();
    }

    Ok(mono(samples, sample_rate))
}
/// A component of a compound tone, specifying frequency and relative amplitude.
///
#[cfg_attr(
    feature = "channels",
    doc = r#" Used as input to [`compound_tone`] and [`multichannel_compound_tone`] to define a"#
)]
#[cfg_attr(
    not(feature = "channels"),
    doc = r#" Used as input to [`compound_tone`] and `multichannel_compound_tone` (requires the `channels` feature) to define a"#
)]
/// harmonic series or an arbitrary set of simultaneous sinusoids.
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct ToneComponent {
    /// Frequency in Hz.
    pub frequency: f64,
    /// Relative amplitude (typically 0.0 to 1.0).
    pub amplitude: f64,
}

impl ToneComponent {
    /// Creates a new tone component.
    ///
    /// # Arguments
    ///
    /// - `frequency` - Frequency of this component in Hz.
    /// - `amplitude` - Relative amplitude of this component.
    #[inline]
    #[must_use]
    pub const fn new(frequency: f64, amplitude: f64) -> Self {
        Self {
            frequency,
            amplitude,
        }
    }
}

/// Each component's frequency and amplitude is finite.
fn check_components(components: &NonEmptySlice<ToneComponent>) -> crate::AudioSampleResult<()> {
    for (i, c) in components.iter().enumerate() {
        finite(&format!("components[{i}].frequency"), c.frequency)?;
        finite(&format!("components[{i}].amplitude"), c.amplitude)?;
    }
    Ok(())
}

/// Generates a compound tone from multiple frequency components.
///
/// This is useful for creating signals with harmonics or multiple simultaneous tones.
///
/// # Arguments
/// * `components` - Slice of frequency/amplitude pairs
/// * `duration` - Duration of the signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// * `sample_rate` - Sample rate in Hz
///
/// # Returns
/// An [`AudioSamples`] instance containing the summed tones.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if a component's
///   `frequency` or `amplitude` is NaN or infinite; the parameter is named
///   `components[i].frequency` or `components[i].amplitude`.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::{compound_tone, ToneComponent};
/// use audio_samples::sample_rate;
/// use non_empty_slice::NonEmptySlice;
/// use std::time::Duration;
///
/// // 440 Hz fundamental with two harmonics.
/// let raw = [
///     ToneComponent::new(440.0, 1.0),   // fundamental
///     ToneComponent::new(880.0, 0.5),   // 2nd harmonic
///     ToneComponent::new(1320.0, 0.25), // 3rd harmonic
/// ];
/// let components = NonEmptySlice::from_slice(&raw).ok_or("no components")?;
/// let audio = compound_tone::<f64>(components, Duration::from_millis(100), sample_rate!(44100))?;
/// assert_eq!(audio.num_channels().get(), 1);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[inline]
pub fn compound_tone<T>(
    components: &NonEmptySlice<ToneComponent>,
    duration: Duration,
    sample_rate: NonZeroU32,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    check_components(components)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;
    let two_pi = 2.0 * f64::PI();

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        let mut sum = 0.0;
        for comp in components {
            sum += comp.amplitude * (two_pi * comp.frequency * t).sin();
        }
        samples.push(sum.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates an amplitude-modulated (AM) signal.
///
/// Standard (double-sideband, full-carrier) AM with modulation index `m`:
///
/// `x(t) = A · (1 + m·sin(2π f_m t)) · sin(2π f_c t) / (1 + m)`
///
/// The envelope `A(1 + m·sin(2π f_m t))/(1 + m)` swings between
/// `A(1 − m)/(1 + m)` and `A`, so the peak is always `A`. `m = 0` is an
/// unmodulated carrier, `m = 1` is 100 % modulation (the envelope just
/// reaches zero), and `m > 1` over-modulates (the envelope changes sign). In
/// the spectrum the carrier has amplitude `A/(1 + m)` and each sideband, at
/// `f_c ± f_m`, has amplitude `A·m/(2(1 + m))`.
///
/// # Arguments
/// * `carrier_freq` - Frequency `f_c` of the carrier signal in Hz
/// * `modulator_freq` - Frequency `f_m` of the modulating envelope in Hz
/// * `modulation_depth` - Modulation index `m` (0.0 = no modulation,
///   1.0 = 100 % modulation)
/// * `duration` - Duration of the signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// * `sample_rate` - Sample rate in Hz
/// * `amplitude` - Peak amplitude `A` of the output
///
/// # Returns
/// An [`AudioSamples`] instance containing the AM signal.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `carrier_freq`, `modulator_freq` or `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) if `modulation_depth` is negative, NaN or
///   infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::am_signal;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// // 440 Hz carrier modulated at 2 Hz with modulation index 0.5 (50 %).
/// let audio = am_signal::<f64>(440.0, 2.0, 0.5, Duration::from_millis(100), sample_rate!(44100), 0.8)?;
/// assert_eq!(audio.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn am_signal<T>(
    carrier_freq: f64,
    modulator_freq: f64,
    modulation_depth: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("carrier_freq", carrier_freq)?;
    finite("modulator_freq", modulator_freq)?;
    finite("amplitude", amplitude)?;
    finite_non_negative("modulation_depth", modulation_depth)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * f64::PI();
    let one = 1.0;

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        // Standard AM envelope (1 + m·sin(2π f_m t)), normalised by (1 + m)
        // so that its maximum is 1.0 and the output peak equals `amplitude`.
        let envelope = modulation_depth.mul_add((two_pi * modulator_freq * t).sin(), one)
            / (one + modulation_depth);
        let carrier = (two_pi * carrier_freq * t).sin();
        let sample = amplitude * envelope * carrier;
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a signal with periodic exponential decay bursts.
///
/// This creates percussive-like transients useful for testing onset detection.
/// Each burst period `1/burst_rate` starts with an active segment lasting the
/// first 10 % of the period, followed by silence. During the active segment
/// the signal is `A · e^(−decay_rate·φ) · (0.7·u + 0.3·sin(2π·200 Hz·t))`,
/// where `φ ∈ [0, 0.1)` is the fraction of the burst period elapsed and `u` is
/// uniform noise in `[−1, 1)`. The noise comes from the thread-local RNG, so
/// the output is not reproducible between calls.
///
/// # Arguments
/// * `burst_rate` - Number of bursts per second
/// * `decay_rate` - Decay per burst period: the envelope is
///   `e^(−decay_rate·φ)` with `φ` the elapsed fraction of the period, so the
///   decay time constant is `1/(decay_rate·burst_rate)` seconds (higher =
///   faster decay)
/// * `duration` - Duration of the signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// * `sample_rate` - Sample rate in Hz
/// * `amplitude` - Peak amplitude of bursts
///
/// # Returns
/// An [`AudioSamples`] instance containing the burst signal.
///
/// # Errors
///
/// - [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) if `amplitude`
///   is NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) if `burst_rate` is not above 0, or is
///   NaN or infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) if `decay_rate` is negative, NaN or
///   infinite.
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::exponential_bursts;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// // 2 bursts per second with fast decay.
/// let audio = exponential_bursts::<f64>(2.0, 30.0, Duration::from_secs(3), sample_rate!(44100), 0.8)?;
/// assert_eq!(audio.num_channels().get(), 1);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[cfg(feature = "random-generation")]
#[inline]
pub fn exponential_bursts<T>(
    burst_rate: f64,
    decay_rate: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    finite("amplitude", amplitude)?;
    finite_positive("burst_rate", burst_rate)?;
    finite_non_negative("decay_rate", decay_rate)?;
    let sr_f = f64::from(sample_rate.get());
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;

    let two_pi = 2.0 * f64::PI();
    let burst_period_threshold = 0.1; // 10% of period is active
    let noise_mix = 0.7;
    let tone_mix = 0.3;
    let tone_freq = 200.0;

    for i in 0..num_samples {
        let t = i as f64 / sr_f;
        let burst_phase = (burst_rate * t) % 1.0;

        let envelope = if burst_phase < burst_period_threshold {
            (-burst_phase * decay_rate).exp()
        } else {
            0.0
        };

        // Mix of noise and tone for percussive character
        let noise = (rand::random::<f64>() - 0.5) * 2.0;
        let tone = (two_pi * tone_freq * t).sin();
        let sample = amplitude * envelope * (noise_mix * noise + tone_mix * tone);
        samples.push(sample.convert_to());
    }

    Ok(mono(samples, sample_rate))
}

/// Generates a silence buffer (all-zero samples) with the specified duration.
///
/// # Arguments
///
/// - `duration` - Duration of the generated signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// - `sample_rate` - Sampling rate in Hz.
///
/// # Returns
///
/// A mono [`AudioSamples`] buffer containing zero-valued samples for the entire duration.
///
/// # Errors
///
/// - [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for `duration`
///   if the samples do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::silence;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let silent = silence::<f32>(Duration::from_millis(100), sample_rate!(44100))?;
/// assert_eq!(silent.num_channels().get(), 1);
/// assert_eq!(silent.samples_per_channel().get(), 4410);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn silence<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    let (num_samples, mut samples) = mono_buffer::<T>(duration, sample_rate)?;
    samples.resize(num_samples, T::zero());

    Ok(mono(samples, sample_rate))
}

// ============================================================================
// Multi-channel generation helpers
// ============================================================================

#[cfg(feature = "channels")]
/// Generates a stereo sine wave by duplicating mono to both channels.
///
/// This is a convenience function that generates a mono sine wave and
/// duplicates it to stereo (left and right channels identical).
///
/// # Arguments
/// * `frequency` - Frequency of the sine wave in Hz
/// * `duration` - Duration of the signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// * `sample_rate` - Sample rate in Hz
/// * `amplitude` - Amplitude of the sine wave (0.0 to 1.0)
///
/// # Returns
/// A stereo [`AudioSamples`] with the sine wave on both channels.
///
/// # Errors
///
/// The errors of [`sine_wave`], and
/// [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for
/// `duration` if all channels together do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::stereo_sine_wave;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let stereo = stereo_sine_wave::<f64>(440.0, Duration::from_secs(1), sample_rate!(44100), 0.8)?;
/// assert_eq!(stereo.num_channels().get(), 2);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn stereo_sine_wave<T>(
    frequency: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    use crate::operations::AudioChannelOps;
    frame_count::<T>(duration, sample_rate, 2)?;
    sine_wave::<T>(frequency, duration, sample_rate, amplitude)?.duplicate_to_channels(2)
}

#[cfg(feature = "channels")]
/// Generates a stereo chirp signal by duplicating mono to both channels.
///
/// # Arguments
/// * `start_freq` - Starting frequency in Hz
/// * `end_freq` - Ending frequency in Hz
/// * `duration` - Duration of the signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// * `sample_rate` - Sample rate in Hz
/// * `amplitude` - Amplitude of the chirp (0.0 to 1.0)
///
/// # Returns
/// A stereo [`AudioSamples`] with the chirp on both channels.
///
/// # Errors
///
/// The errors of [`chirp`], and
/// [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for
/// `duration` if all channels together do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::stereo_chirp;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let stereo = stereo_chirp::<f64>(100.0, 1000.0, Duration::from_secs(1), sample_rate!(44100), 0.8)?;
/// assert_eq!(stereo.num_channels().get(), 2);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn stereo_chirp<T>(
    start_freq: f64,
    end_freq: f64,
    duration: Duration,
    sample_rate: NonZeroU32,
    amplitude: f64,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    use crate::operations::AudioChannelOps;
    frame_count::<T>(duration, sample_rate, 2)?;
    chirp::<T>(start_freq, end_freq, duration, sample_rate, amplitude)?.duplicate_to_channels(2)
}

#[cfg(feature = "channels")]
/// Generates stereo silence.
///
/// # Arguments
/// * `duration` - Duration of the signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// * `sample_rate` - Sample rate in Hz
///
/// # Returns
/// A stereo [`AudioSamples`] containing silence on both channels.
///
/// # Errors
///
/// The errors of [`silence`], and
/// [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for
/// `duration` if all channels together do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::stereo_silence;
/// use audio_samples::sample_rate;
/// use std::time::Duration;
///
/// let silent_stereo = stereo_silence::<f64>(Duration::from_secs(2), sample_rate!(44100))?;
/// assert_eq!(silent_stereo.num_channels().get(), 2);
/// # Ok::<(), audio_samples::AudioSampleError>(())
/// ```
#[inline]
pub fn stereo_silence<T>(
    duration: Duration,
    sample_rate: NonZeroU32,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    use crate::operations::AudioChannelOps;
    frame_count::<T>(duration, sample_rate, 2)?;
    silence::<T>(duration, sample_rate)?.duplicate_to_channels(2)
}

#[cfg(feature = "channels")]
/// Generates a multi-channel compound tone.
///
/// Creates a compound tone from multiple frequency components and duplicates
/// it to the specified number of channels.
///
/// # Arguments
/// * `components` - Slice of frequency/amplitude pairs
/// * `duration` - Duration of the signal. A duration shorter than one sample gives one sample; `AudioSamples` is never empty.
/// * `sample_rate` - Sample rate in Hz
/// * `n_channels` - Number of output channels, at least one
///
/// # Returns
/// A multi-channel [`AudioSamples`] with identical content on all channels.
///
/// # Errors
///
/// The errors of [`compound_tone`], and
/// [`ParameterError::OutOfRange`](crate::ParameterError::OutOfRange) or [`ParameterError::InvalidValue`](crate::ParameterError::InvalidValue) for
/// `duration` if all channels together do not fit in memory.
///
/// # Examples
///
/// ```rust
/// use audio_samples::utils::generation::{multichannel_compound_tone, ToneComponent};
/// use audio_samples::{nzu, sample_rate};
/// use non_empty_slice::NonEmptySlice;
/// use std::time::Duration;
///
/// let raw = [ToneComponent::new(440.0, 1.0), ToneComponent::new(880.0, 0.5)];
/// let components = NonEmptySlice::from_slice(&raw).ok_or("no components")?;
/// // 5.1 surround sound test tone.
/// let surround = multichannel_compound_tone::<f64>(components, Duration::from_secs(1), sample_rate!(44100), nzu!(6))?;
/// assert_eq!(surround.num_channels().get(), 6);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[inline]
pub fn multichannel_compound_tone<T>(
    components: &NonEmptySlice<ToneComponent>,
    duration: Duration,
    sample_rate: NonZeroU32,
    n_channels: NonZeroUsize,
) -> crate::AudioSampleResult<AudioSamples<'static, T>>
where
    T: StandardSample,
{
    use crate::operations::AudioChannelOps;
    frame_count::<T>(duration, sample_rate, n_channels.get())?;
    compound_tone::<T>(components, duration, sample_rate)?.duplicate_to_channels(n_channels.get())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(feature = "statistics")]
    use crate::operations::traits::AudioStatistics;
    use crate::sample_rate;
    use approx_eq::assert_approx_eq;

    type Generator = (&'static str, fn(Duration) -> AudioSamples<'static, f64>);

    /// Every generator, at 8 kHz, as a function of the duration.
    fn generators() -> Vec<Generator> {
        let sr = sample_rate!(8000);
        let table: Vec<Generator> = vec![
            ("sine_wave", |d| {
                sine_wave(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("cosine_wave", |d| {
                cosine_wave(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("square_wave", |d| {
                square_wave(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("sawtooth_wave", |d| {
                sawtooth_wave(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("triangle_wave", |d| {
                triangle_wave(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("chirp", |d| {
                chirp(100.0, 2000.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("chirp (constant)", |d| {
                chirp(300.0, 300.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("exponential_chirp", |d| {
                exponential_chirp(100.0, 3000.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("exponential_chirp (constant)", |d| {
                exponential_chirp(300.0, 300.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("square_wave_bandlimited", |d| {
                square_wave_bandlimited(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("sawtooth_wave_bandlimited", |d| {
                sawtooth_wave_bandlimited(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("triangle_wave_bandlimited", |d| {
                triangle_wave_bandlimited(440.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("fm_signal", |d| {
                fm_signal(440.0, 5.0, 2.0, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("am_signal", |d| {
                am_signal(440.0, 5.0, 0.5, d, sample_rate!(8000), 0.5).unwrap()
            }),
            ("impulse", |d| {
                impulse(d, sample_rate!(8000), 1.0, 0.0).unwrap()
            }),
            ("compound_tone", |d| {
                let components = [
                    ToneComponent::new(440.0, 1.0),
                    ToneComponent::new(880.0, 0.5),
                ];
                compound_tone(
                    NonEmptySlice::new(&components).unwrap(),
                    d,
                    sample_rate!(8000),
                )
                .unwrap()
            }),
            ("silence", |d| silence(d, sample_rate!(8000)).unwrap()),
        ];
        #[cfg(feature = "random-generation")]
        let table = {
            let mut table = table;
            table.extend::<[Generator; 4]>([
                ("white_noise", |d| {
                    white_noise(d, sample_rate!(8000), 0.5, Some(1)).unwrap()
                }),
                ("pink_noise", |d| {
                    pink_noise(d, sample_rate!(8000), 0.5, Some(1)).unwrap()
                }),
                ("brown_noise", |d| {
                    brown_noise(d, sample_rate!(8000), 0.1, 0.5, Some(1)).unwrap()
                }),
                ("exponential_bursts", |d| {
                    exponential_bursts(2.0, 30.0, d, sample_rate!(8000), 0.5).unwrap()
                }),
            ]);
            table
        };
        #[cfg(feature = "channels")]
        let table = {
            let mut table = table;
            table.extend::<[Generator; 4]>([
                ("stereo_sine_wave", |d| {
                    stereo_sine_wave(440.0, d, sample_rate!(8000), 0.5).unwrap()
                }),
                ("stereo_chirp", |d| {
                    stereo_chirp(100.0, 2000.0, d, sample_rate!(8000), 0.5).unwrap()
                }),
                ("stereo_silence", |d| {
                    stereo_silence(d, sample_rate!(8000)).unwrap()
                }),
                ("multichannel_compound_tone", |d| {
                    let components = [ToneComponent::new(440.0, 1.0)];
                    multichannel_compound_tone(
                        NonEmptySlice::new(&components).unwrap(),
                        d,
                        sample_rate!(8000),
                        crate::nzu!(3),
                    )
                    .unwrap()
                }),
            ]);
            table
        };
        assert_eq!(sr.get(), 8000);
        table
    }

    fn assert_frames(name: &str, audio: &AudioSamples<'static, f64>, frames: usize) {
        assert_eq!(audio.samples_per_channel().get(), frames, "{name}");
        assert_eq!(
            audio.len().get(),
            frames * audio.num_channels().get() as usize,
            "{name}"
        );
        assert!(
            audio.to_interleaved_vec().iter().all(|x| x.is_finite()),
            "{name} has non-finite samples"
        );
    }

    #[test]
    fn a_duration_shorter_than_one_sample_gives_one_sample() {
        // One sample at 8 kHz lasts 125 us.
        for duration in [
            Duration::ZERO,
            Duration::from_nanos(1),
            Duration::from_micros(124),
        ] {
            for (name, generate) in generators() {
                assert_frames(name, &generate(duration), 1);
            }
        }
    }

    #[test]
    fn longer_durations_give_floor_of_duration_times_rate() {
        for (duration, frames) in [
            (Duration::from_micros(125), 1),
            (Duration::from_micros(374), 2),
            (Duration::from_millis(100), 800),
            (Duration::from_millis(1001), 8008),
        ] {
            for (name, generate) in generators() {
                assert_frames(name, &generate(duration), frames);
            }
        }
    }

    #[test]
    fn exponential_chirp_of_a_short_sweep_is_finite() {
        // A wide sweep over a few milliseconds: the per-second growth factor
        // (f1 / f0)^(1 / duration) overflows f64.
        for ms in [1, 5, 20] {
            let sweep = exponential_chirp::<f64>(
                20.0,
                20_000.0,
                Duration::from_millis(ms),
                sample_rate!(48000),
                1.0,
            )
            .unwrap();
            let mono = sweep.as_mono().unwrap();
            assert!(
                mono.iter().all(|x| x.is_finite() && x.abs() <= 1.0),
                "{ms} ms"
            );
            assert_eq!(mono[0], 0.0);
        }
    }

    #[test]
    fn test_sine_wave_generation() {
        let audio = sine_wave::<f32>(
            440.0,
            Duration::from_secs_f32(1.0),
            sample_rate!(44100),
            1.0,
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.num_channels().get(), 1);
        assert_eq!(audio.samples_per_channel().get(), 44100);

        #[cfg(feature = "statistics")]
        {
            // Check that the peak is approximately 1.0
            let peak = audio.peak();
            assert!(peak > 0.9 && peak <= 1.0);
        }
    }

    #[test]
    #[cfg(feature = "random-generation")]
    fn test_white_noise_generation() {
        let audio =
            white_noise::<f64>(Duration::from_secs_f32(1.0), sample_rate!(44100), 1.0, None)
                .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.num_channels().get(), 1);
        assert_eq!(audio.samples_per_channel().get(), 44100);

        // Check that we have some variation in the signal
        let mono = audio.as_mono().unwrap();
        let min_val = mono
            .iter()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();
        let max_val = mono
            .iter()
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap();

        assert!(max_val > min_val); // Should have variation
    }

    #[test]
    fn test_square_wave_generation() {
        let audio =
            square_wave::<f64>(1.0, Duration::from_secs_f32(1.0), sample_rate!(10), 1.0).unwrap(); // 1 Hz, 10 samples/sec

        assert_eq!(audio.sample_rate(), sample_rate!(10));
        assert_eq!(audio.samples_per_channel().get(), 10);

        // Check that values are either 1.0 or -1.0 (approximately)
        let mono = audio.as_mono().unwrap();
        for &sample in mono.iter() {
            assert!(sample.abs() > 0.9); // Should be close to ±1.0
        }
    }

    #[test]
    fn test_impulse_generation() {
        let audio =
            impulse::<f64>(Duration::from_secs_f32(1.0), sample_rate!(10), 1.0, 0.5).unwrap(); // Impulse at 0.5 seconds

        assert_eq!(audio.sample_rate(), sample_rate!(10));
        assert_eq!(audio.samples_per_channel().get(), 10);

        let mono = audio.as_mono().unwrap();

        // Check that only one sample is non-zero
        let non_zero_count = mono.iter().filter(|&&x| x != 0.0).count();
        assert_eq!(non_zero_count, 1);

        // Check that the impulse is at the right position (sample 5)
        assert_approx_eq!(mono[5], 1.0, 1e-6);
        assert!((mono[5] as f64 - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_silence_generation() {
        let audio = silence::<f64>(Duration::from_secs_f32(1.0), sample_rate!(44100)).unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.samples_per_channel().get(), 44100);

        let mono = audio.as_mono().unwrap();

        // Check that all samples are zero
        for &sample in mono.iter() {
            assert_eq!(sample, 0.0);
        }
    }

    #[test]
    fn test_chirp_generation() {
        let audio = chirp::<f64>(
            100.0,
            1000.0,
            Duration::from_secs_f32(1.0),
            sample_rate!(44100),
            1.0,
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.samples_per_channel().get(), 44100);

        #[cfg(feature = "statistics")]
        {
            // Check that the peak is approximately 1.0
            let peak = audio.peak();
            assert!(peak > 0.9 && peak <= 1.0);
        }
    }
    #[test]
    fn test_compound_tone_generation() {
        let components = [
            ToneComponent::new(440.0, 1.0),
            ToneComponent::new(880.0, 0.5),
            ToneComponent::new(1320.0, 0.25),
        ];
        let components = NonEmptySlice::from_slice(&components).unwrap();
        let audio = compound_tone::<f64>(
            components,
            Duration::from_secs_f32(1.0),
            sample_rate!(44100),
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.samples_per_channel().get(), 44100);
        assert_eq!(audio.num_channels().get(), 1);

        // The signal should have variation (not silent)
        let mono = audio.as_mono().unwrap();
        let min_val = mono.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_val = mono.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(max_val > min_val);
    }

    // compound_tone must produce a tone at `comp.frequency`: a single 1000 Hz
    // component over 1 s crosses zero about 2 * f times.
    #[test]
    fn test_compound_tone_frequency_zero_crossings() {
        let freq = 1000.0;
        let sr = 44100u32;
        let components = [ToneComponent::new(freq, 1.0)];
        let components = NonEmptySlice::from_slice(&components).unwrap();
        let audio = compound_tone::<f64>(
            components,
            Duration::from_secs_f64(1.0),
            sample_rate!(44100),
        )
        .unwrap();

        let mono = audio.as_mono().unwrap();
        let samples: Vec<f64> = mono.iter().cloned().collect();

        let mut crossings = 0usize;
        for w in samples.windows(2) {
            if (w[0] <= 0.0 && w[1] > 0.0) || (w[0] >= 0.0 && w[1] < 0.0) {
                crossings += 1;
            }
        }

        // Expected ~2*f zero crossings per second.
        let expected = 2.0 * freq;
        let _ = sr;
        assert!(
            (crossings as f64 - expected).abs() < expected * 0.05,
            "expected ~{expected} zero crossings for a {freq} Hz tone, got {crossings}"
        );
    }

    // The seeded branch of brown_noise must return one sample per sample period
    // of the duration, be deterministic for a fixed seed, and differ across seeds.
    #[test]
    #[cfg(feature = "random-generation")]
    fn test_brown_noise_seeded_length_and_determinism() {
        let dur = Duration::from_secs_f64(0.1);
        let sr = sample_rate!(44100);
        let num_samples = (0.1 * 44100.0) as usize;

        let a = brown_noise::<f64>(dur, sr, 0.02, 0.5, Some(42)).unwrap();
        let b = brown_noise::<f64>(dur, sr, 0.02, 0.5, Some(42)).unwrap();
        let c = brown_noise::<f64>(dur, sr, 0.02, 0.5, Some(7)).unwrap();

        // Full length.
        assert_eq!(a.samples_per_channel().get(), num_samples);

        let av: Vec<f64> = a.as_mono().unwrap().iter().cloned().collect();
        let bv: Vec<f64> = b.as_mono().unwrap().iter().cloned().collect();
        let cv: Vec<f64> = c.as_mono().unwrap().iter().cloned().collect();

        // Deterministic: same seed -> identical output.
        assert_eq!(av, bv);
        // Different seed -> different output.
        assert_ne!(av, cv);
    }

    #[test]
    fn test_am_signal_generation() {
        let audio = am_signal::<f64>(
            440.0,
            2.0,
            0.5,
            Duration::from_secs_f32(1.0),
            sample_rate!(44100),
            0.8,
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.samples_per_channel().get(), 44100);
        assert_eq!(audio.num_channels().get(), 1);

        // Peak should be around 0.8 (the amplitude)
        #[cfg(feature = "statistics")]
        {
            let peak = audio.peak();
            assert!(peak > 0.7 && peak <= 0.85, "Peak was {}", peak);
        }
    }

    #[test]
    #[cfg(feature = "random-generation")]
    fn test_exponential_bursts_generation() {
        let audio = exponential_bursts::<f64>(
            2.0,
            30.0,
            Duration::from_secs_f32(1.0),
            sample_rate!(44100),
            0.8,
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.samples_per_channel().get(), 44100);
        assert_eq!(audio.num_channels().get(), 1);

        // Should have some variation (bursts)
        let mono = audio.as_mono().unwrap();
        let min_val = mono.iter().cloned().fold(f64::INFINITY, f64::min);
        let max_val = mono.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        assert!(max_val > min_val);
    }

    // Counts signed zero crossings over a window and converts to an estimated
    // instantaneous frequency (crossings per second / 2).
    fn estimate_freq_over_window(samples: &[f64], sr: f64) -> f64 {
        let mut crossings = 0usize;
        for w in samples.windows(2) {
            if (w[0] <= 0.0 && w[1] > 0.0) || (w[0] >= 0.0 && w[1] < 0.0) {
                crossings += 1;
            }
        }
        let window_secs = samples.len() as f64 / sr;
        (crossings as f64 / window_secs) / 2.0
    }

    #[test]
    fn test_exponential_chirp_endpoints() {
        let start = 200.0;
        let end = 4000.0;
        let sr = 44100u32;
        let audio = exponential_chirp::<f64>(
            start,
            end,
            Duration::from_secs_f64(1.0),
            sample_rate!(44100),
            1.0,
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.samples_per_channel().get(), 44100);
        assert_eq!(audio.num_channels().get(), 1);

        let mono = audio.as_mono().unwrap();
        let s: Vec<f64> = mono.iter().cloned().collect();

        // Local zero-crossing rate over a short window at each end. Use a window
        // large enough to contain several cycles at the relevant frequency.
        let win = 4410; // 0.1 s
        let near_start = estimate_freq_over_window(&s[..win], sr as f64);
        let near_end = estimate_freq_over_window(&s[s.len() - win..], sr as f64);

        // Frequency near t=0 should be close to start_freq, and near t=T close to
        // end_freq. The window averages over a slice so we allow generous tolerance.
        assert!(
            (near_start - start).abs() < start * 0.30,
            "start: expected ~{start}, measured {near_start}"
        );
        assert!(
            (near_end - end).abs() < end * 0.30,
            "end: expected ~{end}, measured {near_end}"
        );
        // Exponential sweep must be monotonically rising: end >> start.
        assert!(near_end > near_start * 4.0);
    }

    #[test]
    fn test_exponential_chirp_equal_freqs_is_tone() {
        // start == end => k == 1 => pure tone at that frequency.
        let f = 1000.0;
        let sr = 48000u32;
        let audio =
            exponential_chirp::<f64>(f, f, Duration::from_secs_f64(1.0), sample_rate!(48000), 1.0)
                .unwrap();
        let mono = audio.as_mono().unwrap();
        let s: Vec<f64> = mono.iter().cloned().collect();
        let est = estimate_freq_over_window(&s, sr as f64);
        assert!(
            (est - f).abs() < f * 0.02,
            "degenerate exponential_chirp should be a {f} Hz tone, got {est}"
        );
    }

    #[test]
    fn exponential_chirp_rejects_frequencies_not_above_zero() {
        let d = Duration::from_millis(10);
        for bad in [0.0, -100.0, f64::NAN, f64::INFINITY] {
            for (f0, f1) in [(bad, 1000.0), (100.0, bad)] {
                let r = exponential_chirp::<f32>(f0, f1, d, sample_rate!(8000), 1.0);
                assert!(
                    matches!(r, Err(crate::AudioSampleError::Parameter(_))),
                    "{f0} Hz to {f1} Hz"
                );
            }
        }
    }

    /// 0 Hz gives silence, a non-finite frequency is an error, and a negative frequency
    /// gives the positive-frequency wave inverted.
    #[test]
    fn bandlimited_waves_handle_zero_negative_and_non_finite_frequencies() {
        type Gen = fn(
            f64,
            Duration,
            NonZeroU32,
            f64,
        ) -> crate::AudioSampleResult<AudioSamples<'static, f64>>;
        let gens: [Gen; 3] = [
            square_wave_bandlimited,
            sawtooth_wave_bandlimited,
            triangle_wave_bandlimited,
        ];
        let d = Duration::from_millis(5);
        let sr = sample_rate!(8000);
        for g in gens {
            let a = g(0.0, d, sr, 1.0).unwrap();
            assert!(a.as_mono().unwrap().iter().all(|&x| x == 0.0));
            for f in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                assert!(g(f, d, sr, 1.0).is_err(), "{f} Hz");
            }
            let pos = g(440.0, d, sr, 1.0).unwrap();
            let neg = g(-440.0, d, sr, 1.0).unwrap();
            for (p, n) in pos.as_mono().unwrap().iter().zip(neg.as_mono().unwrap()) {
                assert_eq!(*p, -*n);
            }
        }
    }

    /// Above harmonic 2048 the band-limited waves use the FFT sum; it matches the
    /// term-by-term series.
    #[test]
    fn bandlimited_fast_sum_matches_the_series() {
        let sr = sample_rate!(8000);
        let d = Duration::from_millis(500);
        let two_pi = 2.0 * std::f64::consts::PI;
        for f in [1.5, -1.5] {
            let nyq = 4000.0;
            let series = |odd: bool, weight: &dyn Fn(f64, usize) -> f64, scale: f64| -> Vec<f64> {
                let hs: Vec<f64> = (1..)
                    .map(|k| k as f64)
                    .filter(|h| !odd || (*h as usize) % 2 == 1)
                    .take_while(|h| h * f64::abs(f) < nyq)
                    .collect();
                (0..4000)
                    .map(|i| {
                        let t = i as f64 / 8000.0;
                        scale
                            * hs.iter()
                                .enumerate()
                                .map(|(j, &h)| weight(h, j) * (two_pi * h * f * t).sin())
                                .sum::<f64>()
                    })
                    .collect()
            };
            let pi = std::f64::consts::PI;
            let cases: [(Vec<f64>, Vec<f64>); 3] = [
                (
                    square_wave_bandlimited::<f64>(f, d, sr, 0.8)
                        .unwrap()
                        .to_interleaved_vec()
                        .to_vec(),
                    series(true, &|h, _| 1.0 / h, 0.8 * 4.0 / pi),
                ),
                (
                    sawtooth_wave_bandlimited::<f64>(f, d, sr, 0.8)
                        .unwrap()
                        .to_interleaved_vec()
                        .to_vec(),
                    series(
                        false,
                        &|h, j| if j % 2 == 0 { 1.0 / h } else { -1.0 / h },
                        0.8 * 2.0 / pi,
                    ),
                ),
                (
                    triangle_wave_bandlimited::<f64>(f, d, sr, 0.8)
                        .unwrap()
                        .to_interleaved_vec()
                        .to_vec(),
                    series(
                        true,
                        &|h, j| {
                            if j % 2 == 0 {
                                1.0 / (h * h)
                            } else {
                                -1.0 / (h * h)
                            }
                        },
                        0.8 * 8.0 / (pi * pi),
                    ),
                ),
            ];
            for (k, (fast, slow)) in cases.iter().enumerate() {
                assert_eq!(fast.len(), slow.len());
                let err = fast
                    .iter()
                    .zip(slow)
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0, f64::max);
                assert!(err < 1e-9, "case {k}, {f} Hz: max error {err}");
            }
        }
    }

    /// A 0.1 Hz band-limited wave at 48 kHz has 240000 harmonics below Nyquist. The
    /// work is bounded by the FFT plan, not by samples times harmonics.
    #[test]
    fn very_low_bandlimited_frequencies_have_bounded_work() {
        let sr = sample_rate!(48000);
        let n = 48_000;
        let (block, l) = bandlimited::plan(n, 240_000);
        let blocks = n.div_ceil(block);
        // Butterflies of two FFTs per block plus the kernel FFT.
        let butterflies = (2 * blocks + 1) * (l / 2) * l.trailing_zeros() as usize;
        assert!(butterflies < 40_000_000, "{butterflies}");
        assert!(
            butterflies * 200 < n * 240_000,
            "not far below the direct sum"
        );

        let saw = sawtooth_wave_bandlimited::<f32>(0.1, Duration::from_secs(1), sr, 1.0).unwrap();
        assert_eq!(saw.samples_per_channel().get(), n);
        assert!(
            saw.to_interleaved_vec()
                .iter()
                .all(|x| x.is_finite() && x.abs() < 1.2)
        );
        // The wave starts at 0 and rises along the ramp 2·f·t (amplitude 1).
        let v = saw.to_interleaved_vec();
        let expected = 2.0 * 0.1 * 0.5;
        assert!(
            (f64::from(v[24_000]) - expected).abs() < 1e-3,
            "{}",
            v[24_000]
        );

        // Below the cap the harmonic count stops at 262144, so the work stays bounded.
        let sq =
            square_wave_bandlimited::<f32>(0.001, Duration::from_millis(100), sr, 1.0).unwrap();
        assert!(sq.to_interleaved_vec().iter().all(|x| x.is_finite()));
    }

    #[test]
    fn test_square_wave_bandlimited() {
        let f = 1000.0;
        let sr = 44100u32;
        let audio = square_wave_bandlimited::<f64>(
            f,
            Duration::from_secs_f64(1.0),
            sample_rate!(44100),
            1.0,
        )
        .unwrap();
        assert_eq!(audio.samples_per_channel().get(), 44100);
        let mono = audio.as_mono().unwrap();
        let s: Vec<f64> = mono.iter().cloned().collect();

        // Fundamental frequency via zero-crossing rate ~ 2f crossings per second.
        let est = estimate_freq_over_window(&s, sr as f64);
        assert!(
            (est - f).abs() < f * 0.02,
            "expected fundamental ~{f} Hz, got {est}"
        );

        // Highest odd harmonic used must be strictly below Nyquist.
        let nyquist = sr as f64 / 2.0;
        let mut max_h = 1.0;
        let mut h = 1.0;
        while h * f < nyquist {
            max_h = h;
            h += 2.0;
        }
        assert!(max_h * f < nyquist, "max harmonic must be < Nyquist");
        // For 1000 Hz at 44100, highest odd harmonic < 22050 is 21*1000=21000.
        assert_eq!(max_h, 21.0);

        // Spot-check a sample against the closed-form harmonic sum.
        let idx = 137usize;
        let t = idx as f64 / sr as f64;
        let mut expected = 0.0;
        let mut n = 1.0;
        while n * f < nyquist {
            expected += (2.0 * std::f64::consts::PI * n * f * t).sin() / n;
            n += 2.0;
        }
        expected *= 4.0 / std::f64::consts::PI;
        assert_approx_eq!(s[idx], expected, 1e-9);
    }

    #[test]
    fn test_sawtooth_wave_bandlimited() {
        let f = 1000.0;
        let sr = 44100u32;
        let audio = sawtooth_wave_bandlimited::<f64>(
            f,
            Duration::from_secs_f64(1.0),
            sample_rate!(44100),
            1.0,
        )
        .unwrap();
        let mono = audio.as_mono().unwrap();
        let s: Vec<f64> = mono.iter().cloned().collect();

        let est = estimate_freq_over_window(&s, sr as f64);
        assert!(
            (est - f).abs() < f * 0.05,
            "expected fundamental ~{f} Hz, got {est}"
        );

        let nyquist = sr as f64 / 2.0;
        // Highest harmonic (all integers) used < Nyquist.
        let mut max_h = 1.0;
        let mut h = 1.0;
        while h * f < nyquist {
            max_h = h;
            h += 1.0;
        }
        assert!(max_h * f < nyquist);
        // 22*1000 = 22000 < 22050 for the saw (all harmonics).
        assert_eq!(max_h, 22.0);

        // Closed-form spot check.
        let idx = 251usize;
        let t = idx as f64 / sr as f64;
        let mut expected = 0.0;
        let mut k = 1.0;
        while k * f < nyquist {
            let sign = if (k as i64) % 2 == 1 { 1.0 } else { -1.0 };
            expected += sign * (2.0 * std::f64::consts::PI * k * f * t).sin() / k;
            k += 1.0;
        }
        expected *= 2.0 / std::f64::consts::PI;
        assert_approx_eq!(s[idx], expected, 1e-9);
    }

    #[test]
    fn test_triangle_wave_bandlimited() {
        let f = 1000.0;
        let sr = 44100u32;
        let audio = triangle_wave_bandlimited::<f64>(
            f,
            Duration::from_secs_f64(1.0),
            sample_rate!(44100),
            1.0,
        )
        .unwrap();
        let mono = audio.as_mono().unwrap();
        let s: Vec<f64> = mono.iter().cloned().collect();

        let est = estimate_freq_over_window(&s, sr as f64);
        assert!(
            (est - f).abs() < f * 0.02,
            "expected fundamental ~{f} Hz, got {est}"
        );

        let nyquist = sr as f64 / 2.0;
        // Triangle uses odd harmonics (2k+1); highest must be < Nyquist.
        let mut max_n = 1.0;
        let mut k: i64 = 0;
        loop {
            let n = (2 * k + 1) as f64;
            if n * f >= nyquist {
                break;
            }
            max_n = n;
            k += 1;
        }
        assert!(max_n * f < nyquist);
        assert_eq!(max_n, 21.0);

        // Closed-form spot check.
        let idx = 89usize;
        let t = idx as f64 / sr as f64;
        let mut expected = 0.0;
        let mut kk: i64 = 0;
        loop {
            let n = (2 * kk + 1) as f64;
            if n * f >= nyquist {
                break;
            }
            let sign = if kk % 2 == 0 { 1.0 } else { -1.0 };
            expected += sign * (2.0 * std::f64::consts::PI * n * f * t).sin() / (n * n);
            kk += 1;
        }
        expected *= 8.0 / (std::f64::consts::PI * std::f64::consts::PI);
        assert_approx_eq!(s[idx], expected, 1e-9);
    }

    #[cfg(feature = "transforms")]
    #[test]
    fn test_bandlimited_no_energy_above_nyquist() {
        use crate::operations::traits::AudioTransforms;
        use std::num::NonZeroUsize;
        // A band-limited oscillator must, by construction, contain no harmonic at
        // or above Nyquist. We verify the spectrum has negligible energy in the
        // top bins (which only fill if aliasing occurred).
        let f = 1000.0;
        let sr = 44100u32;
        // Choose signal length == n_fft (no zero-padding => no windowing leakage)
        // and a fundamental whose harmonics land exactly on FFT bins: with
        // n_fft = 4410 the bin spacing is 10 Hz, and 1000 Hz (+ all odd
        // multiples) lands exactly on a bin. Any energy in high bins would then
        // only come from aliasing, which a band-limited oscillator must not have.
        let n_fft = 4410usize;
        let audio = square_wave_bandlimited::<f64>(
            f,
            Duration::from_secs_f64(0.1),
            sample_rate!(44100),
            1.0,
        )
        .unwrap();
        assert_eq!(audio.samples_per_channel().get(), n_fft);
        let spectrum = audio.fft(NonZeroUsize::new(n_fft).unwrap()).unwrap();
        // One row per channel; mono => row 0.
        let mags: Vec<f64> = spectrum.row(0).iter().map(|c| c.norm()).collect();
        // Bins map linearly to [0, sr). Highest harmonic used is 21 kHz; bins
        // above ~21.5 kHz must be essentially empty.
        let bin_hz = sr as f64 / n_fft as f64;
        let nyquist_bin = n_fft / 2;
        let total: f64 = mags[..nyquist_bin].iter().sum();
        let high_cutoff_bin = (21500.0 / bin_hz) as usize;
        let high_energy: f64 = mags[high_cutoff_bin..nyquist_bin].iter().sum();
        assert!(
            high_energy < total * 1e-6,
            "band-limited square wave has unexpected high-frequency energy: {high_energy} of {total}"
        );
    }

    #[test]
    fn test_fm_signal_zero_index_is_sine() {
        let carrier = 440.0;
        let audio = fm_signal::<f64>(
            carrier,
            110.0,
            0.0, // no modulation
            Duration::from_secs_f64(0.05),
            sample_rate!(44100),
            0.8,
        )
        .unwrap();
        let reference = sine_wave::<f64>(
            carrier,
            Duration::from_secs_f64(0.05),
            sample_rate!(44100),
            0.8,
        )
        .unwrap();
        let a: Vec<f64> = audio.as_mono().unwrap().iter().cloned().collect();
        let b: Vec<f64> = reference.as_mono().unwrap().iter().cloned().collect();
        assert_eq!(a.len(), b.len());
        for (x, y) in a.iter().zip(b.iter()) {
            assert_approx_eq!(*x, *y, 1e-12);
        }
    }

    #[test]
    fn test_fm_signal_peak_bounded() {
        let amplitude = 0.8;
        let audio = fm_signal::<f64>(
            440.0,
            110.0,
            5.0, // heavy modulation
            Duration::from_secs_f64(0.2),
            sample_rate!(44100),
            amplitude,
        )
        .unwrap();
        let mono = audio.as_mono().unwrap();
        let peak = mono.iter().cloned().fold(0.0f64, |m, v| m.max(v.abs()));
        assert!(
            peak <= amplitude + 1e-9,
            "FM peak {peak} should not exceed amplitude {amplitude}"
        );
        assert_eq!(audio.num_channels().get(), 1);
    }

    #[cfg(all(feature = "editing", feature = "channels"))]
    #[test]
    fn test_stereo_sine_wave_generation() {
        let audio = stereo_sine_wave::<f64>(
            440.0,
            Duration::from_secs_f32(1.0),
            sample_rate!(44100),
            0.8,
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.samples_per_channel().get(), 44100);
        assert_eq!(audio.num_channels().get(), 2);

        // Both channels should be identical - check via underlying array
        let multi = audio.as_multi_channel().unwrap();
        for s_idx in 0..audio.samples_per_channel().get() {
            assert_eq!(multi[(0, s_idx)], multi[(1, s_idx)]);
        }
    }

    #[cfg(all(feature = "editing", feature = "channels"))]
    #[test]
    fn test_multichannel_compound_tone_generation() {
        let components = [
            ToneComponent::new(440.0, 1.0),
            ToneComponent::new(880.0, 0.5),
        ];
        let components = NonEmptySlice::from_slice(&components).unwrap();
        let audio = multichannel_compound_tone::<f64>(
            components,
            Duration::from_secs_f32(0.1),
            sample_rate!(44100),
            crate::nzu!(6), // 5.1 surround
        )
        .unwrap();

        assert_eq!(audio.sample_rate(), sample_rate!(44100));
        assert_eq!(audio.num_channels().get(), 6);

        // All 6 channels should be identical - check via underlying array
        let multi = audio.as_multi_channel().unwrap();
        for s_idx in 0..audio.samples_per_channel().get() {
            let first_val = multi[(0, s_idx)];
            for ch_idx in 1..6 {
                assert_eq!(multi[(ch_idx, s_idx)], first_val);
            }
        }
    }
}
