//! IIR filters: Butterworth, Chebyshev type I and II, elliptic and Bessel designs
//! in low-pass, high-pass, band-pass and band-stop form, applied causally or with
//! zero phase (`filtfilt`), as the methods of [`AudioIirFiltering`]. For
//! block-by-block processing with state carried between blocks, design once into
//! a [`SosFilter`]; [`IirFilter`] runs arbitrary `(b, a)` coefficients. To
//! filter [`AudioSamples`] chunk by chunk, with state carried for every channel,
//! use a [`MultiChannelSosFilter`].
//!
//! ```
//! use audio_samples::{AudioIirFiltering, nzu, sample_rate, sine_wave};
//! use std::time::Duration;
//!
//! // A 4th-order low-pass at 1 kHz keeps 200 Hz and removes 8 kHz.
//! let low = sine_wave::<f32>(200.0, Duration::from_millis(200), sample_rate!(44100), 0.5)?;
//! let high = sine_wave::<f32>(8000.0, Duration::from_millis(200), sample_rate!(44100), 0.5)?;
//! let peak = |a: &[f32]| a[4410..].iter().fold(0.0f32, |m, x| m.max(x.abs()));
//!
//! let kept = low.butterworth_lowpass(nzu!(4), 1000.0)?;
//! let removed = high.butterworth_lowpass(nzu!(4), 1000.0)?;
//! assert!(peak(kept.as_slice().ok_or("audio is not contiguous")?) > 0.49);
//! assert!(peak(removed.as_slice().ok_or("audio is not contiguous")?) < 0.001);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! The same design as a streaming filter, processing a buffer in blocks:
//!
//! ```
//! use audio_samples::SosFilter;
//! use audio_samples::nzu;
//! use audio_samples::operations::types::IirFilterDesign;
//!
//! let design = IirFilterDesign::butterworth_lowpass(nzu!(4), 1000.0);
//! let mut filter = SosFilter::from_design(&design, 44100.0).unwrap();
//! let mut block = vec![1.0f64; 256];
//! filter.process_block(&mut block); // state carries over to the next block
//! assert!(block[255] > 0.99); // the step response settles at unity DC gain
//! ```
//!
//! ## How it works
//!
//! Designs follow the analog-prototype method: a normalised analog prototype, an
//! analog frequency transformation, the bilinear transform with frequency
//! pre-warping (so the cutoff lands exactly where requested), and pairing into
//! second-order sections, each pole pair with its nearest zeros. Second-order
//! sections keep high-order filters numerically stable. The section coefficients
//! agree with standard reference designs to 1e-10 of the largest coefficient.
//!
//! A design is described by an [`IirFilterDesign`]:
//!
//! | Constructor | Filter |
//! |---|---|
//! | `butterworth_lowpass(N, fc)` | Order-`N` Butterworth low-pass, -3 dB at `fc` |
//! | `chebyshev_i(resp, N, fc, rp)` | Order-`N` Chebyshev type I, `rp` dB passband ripple, `-rp` dB at `fc` |
//! | `chebyshev_ii(resp, N, fc, rs)` | Order-`N` Chebyshev type II, `rs` dB stopband attenuation from `fc` |
//! | `elliptic(resp, N, fc, rp, rs)` | Order-`N` elliptic, `rp` dB ripple and `rs` dB attenuation |
//! | `bessel(resp, N, fc)` | Order-`N` Bessel, magnitude-normalised: -3 dB at `fc` |
//!
//! ## Conventions
//!
//! Samples are filtered in `f64`; integer sample types are converted to full scale
//! and back, and results beyond full scale are clamped. Causal filtering starts
//! from zero state. `filtfilt` extends the signal at both ends by odd reflection
//! and starts each pass from the filter's steady state for the first sample, so
//! it has no start-up transient.
//!
//! [`IirFilterDesign`]: crate::operations::types::IirFilterDesign

use std::num::{NonZeroU32, NonZeroUsize};

use crate::operations::iir_design::{self, Sos};
use crate::operations::traits::AudioIirFiltering;
use crate::operations::types::{FilterResponse, IirFilterDesign};

use crate::repr::AudioData;
use crate::traits::StandardSample;
use crate::{
    AudioSampleError, AudioSampleResult, AudioSamples, ConvertTo, LayoutError, ParameterError,
};

use ndarray::Axis;
use num_complex::Complex;
use num_traits::FloatConst;

/// A direct-form IIR filter with internal state.
///
/// Implements the standard difference equation using feed-forward
/// (`b_coeffs`) and feed-back (`a_coeffs`) coefficients. Internal
/// delay lines maintain state between calls to [`Self::process_sample`],
/// allowing the filter to be driven sample-by-sample or in bulk.
///
/// ## Invariants
/// - `a_coeffs` must not be empty; `a_coeffs[0]` is the normalisation
///   divisor (conventionally 1.0).
/// - `x_delays.len() == b_coeffs.len() - 1`
/// - `y_delays.len() == a_coeffs.len() - 1`
///
/// # Examples
/// ```
/// use audio_samples::operations::iir_filtering::IirFilter;
///
/// let filter = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
/// assert_eq!(filter.b_coeffs.len(), 2);
/// assert_eq!(filter.x_delays.len(), 1); // one past sample stored
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct IirFilter {
    /// Feed-forward (numerator) coefficients, ordered as `b[0]`, `b[1]`, …, `b[M]`.
    pub b_coeffs: Vec<f64>,
    /// Feed-back (denominator) coefficients, ordered as `a[0]`, `a[1]`, …, `a[N]`.
    /// `a[0]` is used as the normalisation divisor; set it to 1.0 for
    /// standard filter designs.
    pub a_coeffs: Vec<f64>,
    /// Input delay line storing past inputs: x[n-1], x[n-2], …
    pub x_delays: Vec<f64>,
    /// Output delay line storing past outputs: y[n-1], y[n-2], …
    pub y_delays: Vec<f64>,
}

impl IirFilter {
    /// Create a new IIR filter with the given coefficients.
    ///
    /// Delay lines are zero-initialised, so the filter starts in a
    /// clean state.  `a_coeffs` must not be empty; `a_coeffs[0]` is
    /// used as the normalisation divisor (conventionally 1.0).
    ///
    /// # Arguments
    /// - `b_coeffs` - Feed-forward (numerator) coefficients \[b₀, b₁, …, bₘ\].
    /// - `a_coeffs` - Feed-back (denominator) coefficients \[a₀, a₁, …, aₙ\].
    ///
    /// # Returns
    /// A new [`IirFilter`] with zeroed delay lines.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::IirFilter;
    ///
    /// // Identity filter: passes input unchanged.
    /// let filter = IirFilter::new(vec![1.0], vec![1.0]);
    /// assert_eq!(filter.b_coeffs, vec![1.0]);
    /// assert!(filter.x_delays.is_empty());
    /// assert!(filter.y_delays.is_empty());
    /// ```
    #[inline]
    #[must_use]
    pub fn new(b_coeffs: Vec<f64>, a_coeffs: Vec<f64>) -> Self {
        let x_delays = vec![0.0; b_coeffs.len().saturating_sub(1)];
        let y_delays = vec![0.0; a_coeffs.len().saturating_sub(1)];

        Self {
            b_coeffs,
            a_coeffs,
            x_delays,
            y_delays,
        }
    }

    /// Process a single sample through the filter.
    ///
    /// Applies the difference equation and updates the internal delay
    /// lines.  Successive calls advance the filter state, so call
    /// order matters.
    ///
    /// # Arguments
    /// - `input` - The current input sample.
    ///
    /// # Returns
    /// The corresponding output sample.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::IirFilter;
    ///
    /// // Moving-average: y[n] = 0.5*x[n] + 0.5*x[n-1]
    /// let mut filter = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
    /// assert_eq!(filter.process_sample(1.0), 0.5);  // 0.5*1 + 0.5*0
    /// assert_eq!(filter.process_sample(1.0), 1.0);  // 0.5*1 + 0.5*1
    /// ```
    #[inline]
    pub fn process_sample(&mut self, input: f64) -> f64 {
        // Compute feed-forward part
        let mut output = self.b_coeffs[0] * input;
        for i in 0..self.x_delays.len() {
            output += self.b_coeffs[i + 1] * self.x_delays[i];
        }

        // Compute feed-back part
        for i in 0..self.y_delays.len() {
            output -= self.a_coeffs[i + 1] * self.y_delays[i];
        }

        // Normalize by a[0] (should be 1.0 for normalized filters)
        output /= self.a_coeffs[0];

        // Update delay lines
        for i in (1..self.x_delays.len()).rev() {
            self.x_delays[i] = self.x_delays[i - 1];
        }
        if !self.x_delays.is_empty() {
            self.x_delays[0] = input;
        }

        for i in (1..self.y_delays.len()).rev() {
            self.y_delays[i] = self.y_delays[i - 1];
        }
        if !self.y_delays.is_empty() {
            self.y_delays[0] = output;
        }

        output
    }

    /// Process a slice of samples through the filter, returning a new vector.
    ///
    /// Each sample is fed through [`Self::process_sample`] in order, so
    /// filter state carries across the slice.
    ///
    /// # Arguments
    /// - `input` - Contiguous slice of input samples.
    ///
    /// # Returns
    /// A `Vec<f64>` of the same length containing the filtered output.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::IirFilter;
    ///
    /// let mut filter = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
    /// let out = filter.process_samples(&[1.0, 1.0, 1.0]);
    /// assert_eq!(out, vec![0.5, 1.0, 1.0]);
    /// ```
    #[inline]
    pub fn process_samples(&mut self, input: &[f64]) -> Vec<f64> {
        input.iter().map(|&x| self.process_sample(x)).collect()
    }

    /// Process a mutable slice of samples through the filter in place.
    ///
    /// Overwrites each element with the corresponding filtered output.
    /// Equivalent to [`Self::process_samples`] but avoids allocating a
    /// new vector.
    ///
    /// # Arguments
    /// - `input` - Mutable slice; each element is replaced with its
    ///   filtered value in order.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::IirFilter;
    ///
    /// let mut filter = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
    /// let mut buf = [1.0, 1.0, 1.0];
    /// filter.process_samples_in_place(&mut buf);
    /// assert_eq!(buf, [0.5, 1.0, 1.0]);
    /// ```
    #[inline]
    pub fn process_samples_in_place(&mut self, input: &mut [f64]) {
        for x in input.iter_mut() {
            *x = self.process_sample(*x);
        }
    }

    /// Reset the filter's internal delay lines to zero.
    ///
    /// After a reset the filter behaves identically to a freshly
    /// constructed filter with the same coefficients.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::IirFilter;
    ///
    /// let mut filter = IirFilter::new(vec![1.0, 0.5], vec![1.0, 0.2]);
    /// filter.process_sample(1.0);
    /// assert_ne!(filter.x_delays[0], 0.0);
    /// filter.reset();
    /// assert_eq!(filter.x_delays[0], 0.0);
    /// assert_eq!(filter.y_delays[0], 0.0);
    /// ```
    #[inline]
    pub fn reset(&mut self) {
        self.x_delays.fill(0.0);
        self.y_delays.fill(0.0);
    }

    /// Compute the frequency response at the given frequencies.
    ///
    /// Evaluates the transfer function H(z) = B(z)/A(z) on the unit
    /// circle at each requested frequency, returning magnitude and
    /// phase vectors of the same length.
    ///
    /// # Arguments
    /// - `frequencies` - Frequencies in Hz at which to evaluate the response.
    /// - `sample_rate` - Sample rate of the signal in Hz.
    ///
    /// # Returns
    /// A `(magnitudes, phases)` tuple; both vectors have the same
    /// length as `frequencies`.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::IirFilter;
    ///
    /// // Identity filter: magnitude 1.0, phase 0.0 everywhere.
    /// let filter = IirFilter::new(vec![1.0], vec![1.0]);
    /// let freqs = vec![0.0, 100.0, 1000.0, 10000.0];
    /// let (mag, phase) = filter.frequency_response(&freqs, 44100.0);
    /// assert_eq!(mag.len(), 4);
    /// for &m in &mag {
    ///     assert!((m - 1.0).abs() < 1e-10);
    /// }
    /// ```
    #[inline]
    #[must_use]
    pub fn frequency_response(
        &self,
        frequencies: &[f64],
        sample_rate: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut magnitudes = Vec::new();
        let mut phases = Vec::new();

        for &freq in frequencies {
            let omega = 2.0 * f64::PI() * freq / sample_rate;
            let z = Complex::new(0.0, omega).exp();
            // z^-1 = reciprocal of z on the unit circle. Successive
            // multiplication by `z_inv` replaces the per-coefficient
            // `z.powf(-i)` call, giving the same z^-i terms iteratively.
            let z_inv = z.inv();

            // Compute numerator (B(z))
            let mut numerator = Complex::new(0.0, 0.0);
            let mut z_pow = Complex::new(1.0, 0.0); // z^0
            for &b in &self.b_coeffs {
                numerator += z_pow * b;
                z_pow *= z_inv;
            }

            // Compute denominator (A(z))
            let mut denominator = num_complex::Complex::new(0.0, 0.0);
            let mut z_pow = Complex::new(1.0, 0.0); // z^0
            for &a in &self.a_coeffs {
                denominator += z_pow * a;
                z_pow *= z_inv;
            }

            // H(z) = B(z) / A(z)
            let h = numerator / denominator;
            magnitudes.push(h.norm());
            phases.push(h.arg());
        }

        (magnitudes, phases)
    }
}

// ============================================================================
// Transposed direct form II biquad
// ============================================================================

/// Second-order section in transposed direct form II with `a0 == 1`.
///
/// The recurrence (with the first state update re-associated for speed):
/// ```text
///   y    = b0·x + s0
///   s0'  = (b1·x + s1) - a1·y
///   s1'  = b2·x - a2·y
/// ```
#[derive(Debug, Clone, Copy)]
struct Biquad {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    s0: f64,
    s1: f64,
}

impl Biquad {
    fn from_sos(s: &Sos) -> Self {
        let a0 = s[3];
        Self {
            b0: s[0] / a0,
            b1: s[1] / a0,
            b2: s[2] / a0,
            a1: s[4] / a0,
            a2: s[5] / a0,
            s0: 0.0,
            s1: 0.0,
        }
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.s0;
        // `(b1·x + s1) - a1·y` rather than `b1·x - a1·y + s1`: the terms not
        // depending on `y` are summed first, which takes one addition off the
        // recursive y → y dependency chain. The two orders differ by at most an
        // ulp per operation.
        self.s0 = (self.b1 * x + self.s1) - self.a1 * y;
        self.s1 = self.b2 * x - self.a2 * y;
        y
    }
}

/// Run one sample through a fixed-size cascade (unrolled by the compiler).
#[inline(always)]
fn cascade_fixed<const N: usize>(q: &mut [Biquad; N], x: f64) -> f64 {
    let mut v = x;
    for b in q.iter_mut() {
        v = b.process(v);
    }
    v
}

/// Filter a stream of samples through `bqs` in place, sample-major (each
/// sample flows through every section before the next sample is read), so the
/// sections' recurrences overlap in the pipeline. The final state is left in
/// `bqs`. Samples are converted to `f64` and back on the fly.
#[inline]
fn filter_samples<'a, T, I>(bqs: &mut [Biquad], samples: I)
where
    T: StandardSample + 'a,
    I: Iterator<Item = &'a mut T>,
{
    macro_rules! fixed {
        ($n:literal) => {{
            let mut q: [Biquad; $n] = bqs.try_into().expect("section count");
            for s in samples {
                let x: f64 = (*s).convert_to();
                *s = cascade_fixed(&mut q, x).convert_to();
            }
            bqs.copy_from_slice(&q);
        }};
    }
    match bqs.len() {
        0 => {}
        1 => {
            let mut bq = bqs[0];
            for s in samples {
                let x: f64 = (*s).convert_to();
                *s = bq.process(x).convert_to();
            }
            bqs[0] = bq;
        }
        2 => fixed!(2),
        3 => fixed!(3),
        4 => fixed!(4),
        5 => fixed!(5),
        6 => fixed!(6),
        7 => fixed!(7),
        8 => fixed!(8),
        _ => {
            for s in samples {
                let mut v: f64 = (*s).convert_to();
                for b in bqs.iter_mut() {
                    v = b.process(v);
                }
                *s = v.convert_to();
            }
        }
    }
}

/// Run `signal` through a TDF-II cascade in place, starting from (and
/// leaving the final state in) `bqs`.
#[inline]
fn sosfilt_slice(bqs: &mut [Biquad], signal: &mut [f64]) {
    filter_samples(bqs, signal.iter_mut());
}

/// Filter `L` equally long channels at once with the same cascade, each from
/// zero state. The per-lane arithmetic is identical to [`filter_samples`]
/// (bit-for-bit), but interleaving independent channels hides the latency of
/// the recursive dependency chain and lets the lane loop vectorise.
// Index loops over the lane arrays are deliberate: they keep the per-lane
// arithmetic in a form the compiler vectorises.
#[allow(clippy::needless_range_loop)]
fn filter_lanes<T: StandardSample, const L: usize>(template: &[Biquad], rows: &mut [&mut [T]; L]) {
    let n = rows[0].len();
    debug_assert!(rows.iter().all(|r| r.len() == n));
    let mut s0 = vec![[0.0f64; L]; template.len()];
    let mut s1 = vec![[0.0f64; L]; template.len()];
    for i in 0..n {
        let mut x = [0.0f64; L];
        for l in 0..L {
            x[l] = rows[l][i].convert_to();
        }
        for (k, c) in template.iter().enumerate() {
            let (st0, st1) = (&mut s0[k], &mut s1[k]);
            for l in 0..L {
                let y = c.b0 * x[l] + st0[l];
                st0[l] = (c.b1 * x[l] + st1[l]) - c.a1 * y;
                st1[l] = c.b2 * x[l] - c.a2 * y;
                x[l] = y;
            }
        }
        for l in 0..L {
            rows[l][i] = x[l].convert_to();
        }
    }
}

fn biquads(sos: &[Sos]) -> Vec<Biquad> {
    sos.iter().map(Biquad::from_sos).collect()
}

/// Causal filtering of `signal` in place by the cascade `sos`, from zero state.
#[cfg(feature = "dynamic-range")]
pub(crate) fn sosfilt_in_place(sos: &[Sos], signal: &mut [f64]) {
    sosfilt_slice(&mut biquads(sos), signal);
}

/// Zero-phase forward-backward filtering of `signal` in place.
///
/// - The signal is extended at both ends by odd reflection of
///   `padlen = 3 · (2·n_sections + 1 - min(#b2==0, #a2==0))` samples.
/// - Each pass starts from the steady-state initial conditions
///   ([`iir_design::sosfilt_zi`]) scaled by the first sample of the data it
///   filters, which suppresses the start-up transient.
///
/// For signals with `len ≤ padlen` the padding is reduced to `len - 1`, so
/// short signals are still filtered.
pub(crate) fn sosfiltfilt_slice(sos: &[Sos], signal: &mut [f64]) {
    let len = signal.len();
    if len == 0 || sos.is_empty() {
        return;
    }
    let n_sections = sos.len();
    let zb2 = sos.iter().filter(|s| s[2] == 0.0).count();
    let za2 = sos.iter().filter(|s| s[5] == 0.0).count();
    let ntaps = 2 * n_sections + 1 - zb2.min(za2);
    let edge = (3 * ntaps).min(len - 1);

    let mut ext = Vec::with_capacity(len + 2 * edge);
    let x0 = signal[0];
    let xn = signal[len - 1];
    ext.extend((1..=edge).rev().map(|k| 2.0 * x0 - signal[k]));
    ext.extend_from_slice(signal);
    ext.extend((1..=edge).map(|k| 2.0 * xn - signal[len - 1 - k]));

    let zi = iir_design::sosfilt_zi(sos);
    let mut bqs = biquads(sos);

    let set_state = |bqs: &mut [Biquad], scale: f64| {
        for (b, z) in bqs.iter_mut().zip(zi.iter()) {
            b.s0 = z[0] * scale;
            b.s1 = z[1] * scale;
        }
    };

    set_state(&mut bqs, ext[0]);
    sosfilt_slice(&mut bqs, &mut ext);
    ext.reverse();
    set_state(&mut bqs, ext[0]);
    sosfilt_slice(&mut bqs, &mut ext);
    ext.reverse();

    signal.copy_from_slice(&ext[edge..edge + len]);
}

// ============================================================================
// SosFilter (public streaming cascade)
// ============================================================================

/// Direct-form-I biquad state for the [`SosFilter`] fast path (coefficients
/// normalised by `a0`).
#[derive(Debug, Clone, Copy)]
struct Df1 {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl Df1 {
    fn load(s: &IirFilter) -> Self {
        let a0 = s.a_coeffs[0];
        Self {
            b0: s.b_coeffs[0] / a0,
            b1: s.b_coeffs[1] / a0,
            b2: s.b_coeffs[2] / a0,
            a1: s.a_coeffs[1] / a0,
            a2: s.a_coeffs[2] / a0,
            x1: s.x_delays[0],
            x2: s.x_delays[1],
            y1: s.y_delays[0],
            y2: s.y_delays[1],
        }
    }

    fn store(&self, s: &mut IirFilter) {
        s.x_delays[0] = self.x1;
        s.x_delays[1] = self.x2;
        s.y_delays[0] = self.y1;
        s.y_delays[1] = self.y2;
    }

    #[inline(always)]
    fn process(&mut self, x: f64) -> f64 {
        // Everything except the a1·y1 term is independent of the previous
        // output, which keeps the recursive dependency chain short.
        let partial = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a2 * self.y2;
        let y = partial - self.a1 * self.y1;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Largest number of sections run together in one pass of [`filter_df1`].
const DF1_GROUP: usize = 6;

/// Direct-form-I cascade of biquad-shaped `sections` over `signal`, in place,
/// starting from and leaving the state in the sections' delay lines.
///
/// Sections run in groups of up to [`DF1_GROUP`], each group held in a stack
/// array and run sample-major over the whole signal before the next group, so
/// no heap memory is used. A section's output depends only on its own input
/// sequence and state, so the result is the same, bit for bit, as running
/// every sample through all sections in turn.
fn filter_df1(sections: &mut [IirFilter], signal: &mut [f64]) {
    macro_rules! fixed {
        ($group:expr, $n:literal) => {{
            let mut q: [Df1; $n] = std::array::from_fn(|i| Df1::load(&$group[i]));
            for x in signal.iter_mut() {
                let mut v = *x;
                for b in q.iter_mut() {
                    v = b.process(v);
                }
                *x = v;
            }
            for (section, b) in $group.iter_mut().zip(&q) {
                b.store(section);
            }
        }};
    }
    for group in sections.chunks_mut(DF1_GROUP) {
        match group.len() {
            1 => fixed!(group, 1),
            2 => fixed!(group, 2),
            3 => fixed!(group, 3),
            4 => fixed!(group, 4),
            5 => fixed!(group, 5),
            _ => fixed!(group, 6),
        }
    }
}

/// Check rows of `[b0, b1, b2, a0, a1, a2]`: at least one row, every
/// coefficient finite, every `a0` non-zero.
fn check_sos_rows(sos: &[[f64; 6]]) -> AudioSampleResult<()> {
    if sos.is_empty() {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "sos",
            "at least one second-order section is required",
        )));
    }
    if sos
        .iter()
        .any(|row| row.iter().any(|v| !v.is_finite()) || row[3] == 0.0)
    {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "sos",
            "coefficients must be finite and a0 must be non-zero",
        )));
    }
    Ok(())
}

/// A second-order sections (SOS) cascade filter.
///
/// Represents an IIR filter as a cascade of second-order (biquad) sections.
/// This architecture is numerically stable for high-order filters, where
/// direct-form implementations suffer from coefficient quantisation and
/// floating-point errors. It is the representation used by most professional
/// DSP tools.
///
/// Each section is an [`IirFilter`] that processes the output of the previous
/// section, and keeps its own delay-line state between calls, so an
/// `SosFilter` can be fed a stream block by block.
///
/// Use [`SosFilter::from_design`] to design a filter, or
/// [`SosFilter::from_sos_coefficients`] to load coefficients produced
/// elsewhere.
///
/// # Invariants
/// - `sections` must not be empty.
/// - Each section is a valid second-order [`IirFilter`] (order ≤ 2).
///
/// # Examples
/// ```
/// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
///
/// // Two cascaded first-order sections
/// let section1 = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
/// let section2 = IirFilter::new(vec![0.3, 0.7], vec![1.0]);
/// let mut sos = SosFilter::new(vec![section1, section2]);
///
/// let output = sos.process_sample(1.0);
/// assert!(output > 0.0);
/// ```
#[derive(Debug, Clone)]
#[non_exhaustive]
pub struct SosFilter {
    /// The cascade of biquad sections, processed in order.
    pub sections: Vec<IirFilter>,
}

impl SosFilter {
    /// Create a new SOS filter from a vector of biquad sections.
    ///
    /// The sections are applied in order: input → `section[0]` → `section[1]` → ... → output.
    ///
    /// # Arguments
    /// - `sections` - Vector of second-order [`IirFilter`] sections.
    ///
    /// # Returns
    /// A new [`SosFilter`] with the given sections.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
    ///
    /// let section1 = IirFilter::new(vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]);
    /// let section2 = IirFilter::new(vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]);
    /// let sos = SosFilter::new(vec![section1, section2]);
    /// assert_eq!(sos.sections.len(), 2);
    /// ```
    #[inline]
    #[must_use]
    pub const fn new(sections: Vec<IirFilter>) -> Self {
        Self { sections }
    }

    /// Build a filter from second-order-section coefficients.
    ///
    /// Each row is `[b0, b1, b2, a0, a1, a2]`, the usual `sos` matrix layout.
    /// Rows are normalised so that `a0 == 1`.
    ///
    /// # Arguments
    /// - `sos` - One row per section; must not be empty.
    ///
    /// # Returns
    /// A freshly-reset [`SosFilter`].
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `sos` is empty, any
    ///   coefficient is non-finite, or any `a0` is zero.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::SosFilter;
    ///
    /// // Second-order Butterworth low-pass at 1 kHz, fs 48 kHz.
    /// let sos = SosFilter::from_sos_coefficients(&[[
    ///     0.00391612666054737, 0.00783225332109474, 0.00391612666054737,
    ///     1.0, -1.815341082704568, 0.8310055893467575,
    /// ]]).unwrap();
    /// assert_eq!(sos.sections.len(), 1);
    /// ```
    pub fn from_sos_coefficients(sos: &[[f64; 6]]) -> AudioSampleResult<Self> {
        check_sos_rows(sos)?;
        let mut sections = Vec::with_capacity(sos.len());
        for row in sos {
            let a0 = row[3];
            sections.push(IirFilter::new(
                vec![row[0] / a0, row[1] / a0, row[2] / a0],
                vec![1.0, row[4] / a0, row[5] / a0],
            ));
        }
        Ok(Self { sections })
    }

    /// Return the coefficients as rows of `[b0, b1, b2, a0, a1, a2]`.
    ///
    /// This is the usual `sos` matrix layout, the one
    /// [`SosFilter::from_sos_coefficients`] reads. Sections with fewer than three
    /// coefficients are zero-padded.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if a section has more than
    ///   three numerator or denominator coefficients (it is not a biquad), or
    ///   no denominator coefficients.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::SosFilter;
    /// use audio_samples::operations::types::IirFilterDesign;
    /// use std::num::NonZeroUsize;
    ///
    /// let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1000.0);
    /// let sos = SosFilter::from_design(&design, 48000.0).unwrap();
    /// let rows = sos.sos_coefficients().unwrap();
    /// assert_eq!(rows.len(), 2);
    /// assert_eq!(rows[0][3], 1.0);
    /// ```
    pub fn sos_coefficients(&self) -> AudioSampleResult<Vec<[f64; 6]>> {
        self.sections
            .iter()
            .map(|s| {
                if s.b_coeffs.len() > 3 || s.a_coeffs.len() > 3 || s.a_coeffs.is_empty() {
                    return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                        "sections",
                        "every section must be a biquad (at most three b and three a coefficients)",
                    )));
                }
                let g = |v: &[f64], i: usize| v.get(i).copied().unwrap_or(0.0);
                Ok([
                    g(&s.b_coeffs, 0),
                    g(&s.b_coeffs, 1),
                    g(&s.b_coeffs, 2),
                    g(&s.a_coeffs, 0),
                    g(&s.a_coeffs, 1),
                    g(&s.a_coeffs, 2),
                ])
            })
            .collect()
    }

    /// Process a single sample through the cascade.
    ///
    /// Feeds the input through each section in order, passing the
    /// output of `section[i]` as the input to `section[i+1]`.
    ///
    /// # Arguments
    /// - `input` - The current input sample.
    ///
    /// # Returns
    /// The final output sample after cascading through all sections.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
    ///
    /// let section = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
    /// let mut sos = SosFilter::new(vec![section]);
    /// assert_eq!(sos.process_sample(1.0), 0.5);
    /// assert_eq!(sos.process_sample(1.0), 1.0);
    /// ```
    #[inline]
    pub fn process_sample(&mut self, input: f64) -> f64 {
        let mut signal = input;
        for section in &mut self.sections {
            signal = section.process_sample(signal);
        }
        signal
    }

    /// Process a slice of samples through the cascade, returning a new vector.
    ///
    /// Equivalent to calling [`Self::process_sample`] for each input sample
    /// in order. Filter state carries across the slice and all sections.
    ///
    /// # Arguments
    /// - `input` - Contiguous slice of input samples.
    ///
    /// # Returns
    /// A `Vec<f64>` of the same length containing the filtered output.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
    ///
    /// let section = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
    /// let mut sos = SosFilter::new(vec![section]);
    /// let out = sos.process_samples(&[1.0, 1.0, 1.0]);
    /// assert_eq!(out, vec![0.5, 1.0, 1.0]);
    /// ```
    #[inline]
    pub fn process_samples(&mut self, input: &[f64]) -> Vec<f64> {
        let mut out = input.to_vec();
        self.process_samples_in_place(&mut out);
        out
    }

    /// Process a mutable slice of samples through the cascade in place.
    ///
    /// Overwrites each element with the corresponding filtered output.
    /// Equivalent to [`Self::process_samples`] but allocates nothing, so it
    /// suits block-by-block streaming.
    ///
    /// Second-order sections run through a register-resident fast path whose
    /// result equals calling [`Self::process_sample`] per sample up to
    /// floating-point rounding.
    ///
    /// # Arguments
    /// - `input` - Mutable slice; each element is replaced with its
    ///   filtered value in order.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
    ///
    /// let section = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
    /// let mut sos = SosFilter::new(vec![section]);
    /// let mut buf = [1.0, 1.0, 1.0];
    /// sos.process_samples_in_place(&mut buf);
    /// assert_eq!(buf, [0.5, 1.0, 1.0]);
    /// ```
    #[inline]
    pub fn process_samples_in_place(&mut self, input: &mut [f64]) {
        let biquad_shaped = self
            .sections
            .iter()
            .all(|s| s.b_coeffs.len() == 3 && s.a_coeffs.len() == 3 && s.a_coeffs[0] != 0.0);
        if !biquad_shaped {
            for x in input.iter_mut() {
                *x = self.process_sample(*x);
            }
            return;
        }
        filter_df1(&mut self.sections, input);
    }

    /// Reset all sections' delay lines to zero.
    ///
    /// After a reset the cascade behaves identically to a freshly
    /// constructed filter with the same section coefficients.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
    ///
    /// let section = IirFilter::new(vec![1.0, 0.5], vec![1.0, 0.2]);
    /// let mut sos = SosFilter::new(vec![section]);
    /// sos.process_sample(1.0);
    /// assert_ne!(sos.sections[0].x_delays[0], 0.0);
    /// sos.reset();
    /// assert_eq!(sos.sections[0].x_delays[0], 0.0);
    /// ```
    #[inline]
    pub fn reset(&mut self) {
        for section in &mut self.sections {
            section.reset();
        }
    }

    /// Build an [`SosFilter`] from a filter design, for design-once streaming.
    ///
    /// Designs the filter once (via the same pipeline used by
    /// [`AudioIirFiltering::apply_iir_filter_in_place`]) and returns a stateful
    /// cascade whose [`Self::process_sample`] / [`Self::process_block`] retain
    /// state across calls. This lets real-time / block processing avoid
    /// redesigning the filter for every block.
    ///
    /// The coefficients are those of [`IirFilterDesign::sos_coefficients`] (see
    /// the [module documentation](self)).
    ///
    /// # Arguments
    /// - `design` - Filter specification (type, order, frequencies, ripple).
    /// - `sample_rate` - Sample rate of the signal in Hz.
    ///
    /// # Returns
    /// A freshly-reset [`SosFilter`] implementing the requested design.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the design is invalid
    ///   (frequency outside `(0, Nyquist)`, missing or non-positive ripple /
    ///   attenuation, order above the supported maximum, …).
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::SosFilter;
    /// use audio_samples::operations::types::IirFilterDesign;
    /// use std::num::NonZeroUsize;
    ///
    /// let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1000.0);
    /// let mut sos = SosFilter::from_design(&design, 44100.0).unwrap();
    /// let y = sos.process_sample(1.0);
    /// assert!(y.is_finite());
    /// ```
    #[inline]
    pub fn from_design(design: &IirFilterDesign, sample_rate: f64) -> AudioSampleResult<SosFilter> {
        let sos = iir_design::design_sos(design, sample_rate)?;
        Self::from_sos_coefficients(&sos)
    }

    /// Process a block of samples in place, retaining filter state across calls.
    ///
    /// Each element of `block` is replaced with its filtered value, in order,
    /// flowing through every section. Because the internal delay lines persist,
    /// calling `process_block` on consecutive halves of a signal yields exactly
    /// the same result as calling it once on the whole signal - the key
    /// property for streaming / real-time block processing.
    ///
    /// This is an alias of [`Self::process_samples_in_place`] with a name that
    /// signals the design-once / stream-many usage.
    ///
    /// # Arguments
    /// - `block` - Mutable slice; each element is replaced with its filtered value.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
    ///
    /// let section = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
    /// let mut sos = SosFilter::new(vec![section]);
    /// let mut buf = [1.0, 1.0, 1.0];
    /// sos.process_block(&mut buf);
    /// assert_eq!(buf, [0.5, 1.0, 1.0]);
    /// ```
    #[inline]
    pub fn process_block(&mut self, block: &mut [f64]) {
        self.process_samples_in_place(block);
    }

    /// Zero-phase forward-backward filtering of a whole signal, in place.
    ///
    /// The signal is padded by odd reflection at both ends and each pass starts
    /// from steady-state initial conditions. The magnitude response is squared and
    /// the phase response cancels. The filter's own streaming state is neither
    /// used nor modified.
    ///
    /// Signals no longer than the pad length
    /// `3 · (2·n_sections + 1 - min(#b2==0, #a2==0))` are padded with `len - 1`
    /// samples instead of raising an error.
    ///
    /// # Arguments
    /// - `signal` - The whole signal; replaced by the filtered result.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::SosFilter;
    /// use audio_samples::operations::types::IirFilterDesign;
    /// use std::num::NonZeroUsize;
    ///
    /// let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1000.0);
    /// let sos = SosFilter::from_design(&design, 48000.0).unwrap();
    /// let mut x = vec![1.0; 256];
    /// sos.filtfilt_in_place(&mut x).unwrap();
    /// // A constant passes a unity-DC-gain low-pass untouched.
    /// assert!(x.iter().all(|v| (v - 1.0).abs() < 1e-9));
    /// ```
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if a section is not a biquad
    ///   (see [`Self::sos_coefficients`]); `signal` is left unchanged.
    pub fn filtfilt_in_place(&self, signal: &mut [f64]) -> AudioSampleResult<()> {
        let sos = self.sos_coefficients()?;
        sosfiltfilt_slice(&sos, signal);
        Ok(())
    }

    /// Compute the frequency response at the given frequencies.
    ///
    /// Evaluates the combined transfer function of all cascaded sections.
    /// The magnitude response is the product of all section magnitudes;
    /// the phase response is the sum of all section phases (so it is not
    /// wrapped to `(-π, π]`).
    ///
    /// # Arguments
    /// - `frequencies` - Frequencies in Hz at which to evaluate the response.
    /// - `sample_rate` - Sample rate of the signal in Hz.
    ///
    /// # Returns
    /// A `(magnitudes, phases)` tuple; both vectors have the same
    /// length as `frequencies`.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::iir_filtering::{IirFilter, SosFilter};
    ///
    /// // Identity sections: total magnitude 1.0, phase 0.0
    /// let section1 = IirFilter::new(vec![1.0], vec![1.0]);
    /// let section2 = IirFilter::new(vec![1.0], vec![1.0]);
    /// let sos = SosFilter::new(vec![section1, section2]);
    /// let (mag, phase) = sos.frequency_response(&[100.0, 1000.0], 44100.0);
    /// assert_eq!(mag.len(), 2);
    /// for &m in &mag {
    ///     assert!((m - 1.0).abs() < 1e-10);
    /// }
    /// ```
    #[inline]
    #[must_use]
    pub fn frequency_response(
        &self,
        frequencies: &[f64],
        sample_rate: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut combined_magnitudes = vec![1.0; frequencies.len()];
        let mut combined_phases = vec![0.0; frequencies.len()];

        for section in &self.sections {
            let (mag, phase) = section.frequency_response(frequencies, sample_rate);
            for i in 0..frequencies.len() {
                combined_magnitudes[i] *= mag[i];
                combined_phases[i] += phase[i];
            }
        }

        (combined_magnitudes, combined_phases)
    }
}

impl IirFilterDesign {
    /// Design this filter as a stateful second-order-sections cascade.
    ///
    /// Convenience wrapper around [`SosFilter::from_design`]; designs the
    /// filter once for the given `sample_rate` so the returned [`SosFilter`]
    /// can stream consecutive blocks without redesigning.
    ///
    /// # Arguments
    /// - `sample_rate` - Sample rate of the signal in Hz.
    ///
    /// # Returns
    /// A freshly-reset [`SosFilter`] implementing this design.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the design is invalid.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::types::IirFilterDesign;
    /// use std::num::NonZeroUsize;
    ///
    /// let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1000.0);
    /// let sos = design.to_sos(44100.0).unwrap();
    /// assert!(!sos.sections.is_empty());
    /// ```
    #[inline]
    pub fn to_sos(&self, sample_rate: f64) -> AudioSampleResult<SosFilter> {
        SosFilter::from_design(self, sample_rate)
    }

    /// Design this filter and return its SOS coefficients.
    ///
    /// Each row is `[b0, b1, b2, a0, a1, a2]` with `a0 == 1`, one row per
    /// second-order section in the order they are applied.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the design is invalid.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::types::IirFilterDesign;
    /// use std::num::NonZeroUsize;
    ///
    /// // Third-order Butterworth low-pass at 1 kHz, fs 48 kHz: one second-order
    /// // and one first-order section.
    /// let rows = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(3).unwrap(), 1000.0)
    ///     .sos_coefficients(48000.0)
    ///     .unwrap();
    /// assert_eq!(rows.len(), 2);
    /// ```
    pub fn sos_coefficients(&self, sample_rate: f64) -> AudioSampleResult<Vec<[f64; 6]>> {
        iir_design::design_sos(self, sample_rate)
    }

    /// Evaluate the frequency response of this design.
    ///
    /// # Arguments
    /// - `frequencies` - Frequencies in Hz.
    /// - `sample_rate` - Sample rate in Hz.
    ///
    /// # Returns
    /// `(magnitudes, phases)`: linear magnitude and phase in radians wrapped
    /// to `(-π, π]`, one entry per frequency.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the design is invalid.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::operations::types::IirFilterDesign;
    /// use std::num::NonZeroUsize;
    ///
    /// let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1000.0);
    /// let (mag, _phase) = design.frequency_response(&[0.0, 1000.0], 48000.0).unwrap();
    /// assert!((mag[0] - 1.0).abs() < 1e-12);
    /// // Butterworth: -3.01 dB at the cutoff.
    /// assert!((mag[1] - std::f64::consts::FRAC_1_SQRT_2).abs() < 1e-12);
    /// ```
    pub fn frequency_response(
        &self,
        frequencies: &[f64],
        sample_rate: f64,
    ) -> AudioSampleResult<(Vec<f64>, Vec<f64>)> {
        let sos = iir_design::design_sos(self, sample_rate)?;
        let h = iir_design::sosfreqz(&sos, frequencies, sample_rate);
        Ok((
            h.iter().map(|c| c.norm()).collect(),
            h.iter().map(|c| c.arg()).collect(),
        ))
    }
}

// ============================================================================
// AudioSamples integration
// ============================================================================

/// Apply `f` to every channel of `audio` as a contiguous `f64` buffer, writing
/// the result back (converted, and clamped for integer types).
fn for_each_channel_f64<T, F>(audio: &mut AudioSamples<'_, T>, mut f: F)
where
    T: StandardSample,
    F: FnMut(&mut [f64]),
{
    let mut buf: Vec<f64> = Vec::new();
    match audio.data_mut() {
        AudioData::Mono(samples) => {
            buf.clear();
            buf.extend(samples.iter().map(|&s| -> f64 { s.convert_to() }));
            f(&mut buf);
            for (dst, &v) in samples.iter_mut().zip(buf.iter()) {
                *dst = v.convert_to();
            }
        }
        AudioData::Multi(data) => {
            for ch_idx in 0..data.dim().0.get() {
                let mut channel = data.index_axis_mut(Axis(0), ch_idx);
                buf.clear();
                buf.extend(channel.iter().map(|&s| -> f64 { s.convert_to() }));
                f(&mut buf);
                for (dst, &v) in channel.iter_mut().zip(buf.iter()) {
                    *dst = v.convert_to();
                }
            }
        }
    }
}

/// Filter every channel of `audio` with `sos` (zero initial state per channel).
///
/// Each channel is filtered independently along time. Samples
/// are converted to `f64`, filtered, and converted back (clamped to full scale
/// for integer types) in a single pass without intermediate buffers.
pub(crate) fn apply_sos_to_audio<T: StandardSample>(audio: &mut AudioSamples<'_, T>, sos: &[Sos]) {
    let template = biquads(sos);
    match audio.data_mut() {
        AudioData::Mono(samples) => {
            let mut bqs = template;
            filter_samples(&mut bqs, samples.iter_mut());
        }
        AudioData::Multi(data) => {
            let n_channels = data.dim().0.get();
            let n = data.dim().1.get();
            if let Some(flat) = data.as_slice_mut() {
                // Row-major (channels × samples): process four, then two,
                // then one channel at a time.
                let mut rows: Vec<&mut [T]> = flat.chunks_exact_mut(n).collect();
                let (quads, rest) = rows.as_chunks_mut::<4>();
                for [a, b, c, d] in quads {
                    filter_lanes(&template, &mut [&mut **a, &mut **b, &mut **c, &mut **d]);
                }
                let (pairs, rest) = rest.as_chunks_mut::<2>();
                for [a, b] in pairs {
                    filter_lanes(&template, &mut [&mut **a, &mut **b]);
                }
                for row in rest {
                    let mut bqs = template.clone();
                    filter_samples(&mut bqs, row.iter_mut());
                }
            } else {
                for ch_idx in 0..n_channels {
                    let mut channel = data.index_axis_mut(Axis(0), ch_idx);
                    let mut bqs = template.clone();
                    filter_samples(&mut bqs, channel.iter_mut());
                }
            }
        }
    }
}

/// An IIR filter for audio that arrives in chunks, with its own state for each
/// channel.
///
/// Filtering each chunk with [`AudioIirFiltering::apply_iir_filter_in_place`]
/// starts from silence every time, which clicks at every chunk boundary. A
/// `MultiChannelSosFilter` remembers where each channel left off, so filtering
/// a signal chunk by chunk gives the same samples, bit for bit, as filtering
/// the whole signal at once with
/// [`apply_iir_filter`](AudioIirFiltering::apply_iir_filter).
///
/// Chunks may have any length, but every chunk must have the channel count the
/// filter was made for. Each chunk is filtered in place in its own sample type,
/// with no heap allocation. As elsewhere in this module, samples are filtered
/// in `f64`; integer samples are converted to full scale and back, and clamped.
///
/// The filter does not know the sample rate of the audio. Design it for the
/// rate of the chunks you pass in.
///
/// # Examples
/// ```
/// use audio_samples::{AudioIirFiltering, MultiChannelSosFilter, channels, nzu, sample_rate};
/// use audio_samples::AudioSamples;
/// use audio_samples::operations::types::IirFilterDesign;
/// use ndarray::Array2;
///
/// let design = IirFilterDesign::butterworth_lowpass(nzu!(4), 1000.0);
/// let mut filter = MultiChannelSosFilter::from_design(&design, 44100.0, channels!(2)).unwrap();
///
/// // A stereo step, one second long, filtered in chunks of 512 frames.
/// let whole = AudioSamples::new_multi_channel(Array2::<f32>::ones((2, 44100)), sample_rate!(44100))
///     .unwrap();
/// let mut chunks = Vec::new();
/// for start in (0..44100).step_by(512) {
///     let end = (start + 512).min(44100);
///     let mut chunk = whole.slice_samples(start..end).unwrap().into_owned();
///     filter.process_in_place(&mut chunk).unwrap();
///     chunks.push(chunk);
/// }
///
/// // The chunks match filtering the whole signal at once.
/// let reference = whole.apply_iir_filter(&design).unwrap();
/// let tail = reference.slice_samples(44032..44100).unwrap();
/// assert_eq!(chunks.last().unwrap().to_interleaved_vec(), tail.to_interleaved_vec());
///
/// // A chunk with another channel count is an error.
/// let mut mono = AudioSamples::new_mono(ndarray::Array1::<f32>::ones(64), sample_rate!(44100))
///     .unwrap();
/// assert!(filter.process_in_place(&mut mono).is_err());
///
/// // Start again from silence, for example at the start of a new stream.
/// filter.reset();
/// ```
#[derive(Debug, Clone)]
pub struct MultiChannelSosFilter {
    /// The sections with zero state, copied into `state` on reset.
    sections: Vec<Biquad>,
    /// One copy of `sections` per channel, holding that channel's state:
    /// channel `c` is `state[c * sections.len()..(c + 1) * sections.len()]`.
    state: Vec<Biquad>,
    channels: NonZeroU32,
}

impl MultiChannelSosFilter {
    /// Build a filter for `channels` channels from second-order-section
    /// coefficients, each row `[b0, b1, b2, a0, a1, a2]` as in
    /// [`SosFilter::from_sos_coefficients`]. Every channel starts from silence.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `sos` is empty, any
    ///   coefficient is not finite, or any `a0` is zero.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{MultiChannelSosFilter, channels};
    ///
    /// // Second-order Butterworth low-pass at 1 kHz, fs 48 kHz.
    /// let sos = [[
    ///     0.00391612666054737, 0.00783225332109474, 0.00391612666054737,
    ///     1.0, -1.815341082704568, 0.8310055893467575,
    /// ]];
    /// let filter = MultiChannelSosFilter::new(&sos, channels!(2)).unwrap();
    /// assert_eq!(filter.channels().get(), 2);
    /// ```
    pub fn new(sos: &[[f64; 6]], channels: NonZeroU32) -> AudioSampleResult<Self> {
        check_sos_rows(sos)?;
        let sections = biquads(sos);
        let mut state = Vec::with_capacity(sections.len() * channels.get() as usize);
        for _ in 0..channels.get() {
            state.extend_from_slice(&sections);
        }
        Ok(Self {
            sections,
            state,
            channels,
        })
    }

    /// Design a filter for audio at `sample_rate` Hz with `channels` channels.
    /// The coefficients are those of [`IirFilterDesign::sos_coefficients`].
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the design is not valid at
    ///   this sample rate, for example a cutoff at or above half of it.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{MultiChannelSosFilter, channels, nzu};
    /// use audio_samples::operations::types::IirFilterDesign;
    ///
    /// let design = IirFilterDesign::butterworth_lowpass(nzu!(4), 1000.0);
    /// let filter = MultiChannelSosFilter::from_design(&design, 48000.0, channels!(6)).unwrap();
    /// assert_eq!(filter.channels().get(), 6);
    /// ```
    pub fn from_design(
        design: &IirFilterDesign,
        sample_rate: f64,
        channels: NonZeroU32,
    ) -> AudioSampleResult<Self> {
        Self::new(&iir_design::design_sos(design, sample_rate)?, channels)
    }

    /// Build a filter for `channels` channels with the coefficients of
    /// `filter`. Every channel starts from silence; the state of `filter` is
    /// not used.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if a section of `filter` is
    ///   not a biquad (see [`SosFilter::sos_coefficients`]) or its
    ///   coefficients are not valid (see [`Self::new`]).
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{MultiChannelSosFilter, SosFilter, channels, nzu};
    /// use audio_samples::operations::types::IirFilterDesign;
    ///
    /// let design = IirFilterDesign::butterworth_highpass(nzu!(2), 80.0);
    /// let sos = SosFilter::from_design(&design, 48000.0).unwrap();
    /// let filter = MultiChannelSosFilter::from_sos_filter(&sos, channels!(2)).unwrap();
    /// assert_eq!(filter.channels().get(), 2);
    /// ```
    pub fn from_sos_filter(filter: &SosFilter, channels: NonZeroU32) -> AudioSampleResult<Self> {
        Self::new(&filter.sos_coefficients()?, channels)
    }

    /// The number of channels every chunk must have.
    #[inline]
    #[must_use]
    pub const fn channels(&self) -> NonZeroU32 {
        self.channels
    }

    /// Forget the audio seen so far, as if the next chunk were the start of
    /// the signal.
    #[inline]
    pub fn reset(&mut self) {
        for channel in self.state.chunks_exact_mut(self.sections.len()) {
            channel.copy_from_slice(&self.sections);
        }
    }

    /// Filter `chunk` in place, carrying on from the previous chunk.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Layout] - if `chunk` does not have
    ///   [`Self::channels`] channels. The chunk and the filter state are left
    ///   unchanged.
    pub fn process_in_place<T: StandardSample>(
        &mut self,
        chunk: &mut AudioSamples<'_, T>,
    ) -> AudioSampleResult<()> {
        if chunk.num_channels() != self.channels {
            return Err(AudioSampleError::Layout(LayoutError::dimension_mismatch(
                format!("{} channels", self.channels),
                format!("{} channels", chunk.num_channels()),
                "MultiChannelSosFilter::process_in_place",
            )));
        }
        let k = self.sections.len();
        match chunk.data_mut() {
            AudioData::Mono(samples) => filter_samples(&mut self.state[..k], samples.iter_mut()),
            AudioData::Multi(data) => {
                let n = data.dim().1.get();
                if let Some(flat) = data.as_slice_mut() {
                    for (row, st) in flat.chunks_exact_mut(n).zip(self.state.chunks_exact_mut(k)) {
                        filter_samples(st, row.iter_mut());
                    }
                } else {
                    for (ch, st) in self.state.chunks_exact_mut(k).enumerate() {
                        let mut channel = data.index_axis_mut(Axis(0), ch);
                        filter_samples(st, channel.iter_mut());
                    }
                }
            }
        }
        Ok(())
    }

    /// Filter `chunk`, carrying on from the previous chunk, and return the
    /// result as new audio. `chunk` is not changed.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Layout] - if `chunk` does not have
    ///   [`Self::channels`] channels. The filter state is left unchanged.
    pub fn process<T: StandardSample>(
        &mut self,
        chunk: &AudioSamples<'_, T>,
    ) -> AudioSampleResult<AudioSamples<'static, T>> {
        let mut out = chunk.clone().into_owned();
        self.process_in_place(&mut out)?;
        Ok(out)
    }
}

impl<T> AudioIirFiltering for AudioSamples<'_, T>
where
    T: StandardSample,
{
    /// Apply an IIR filter using the specified design parameters.
    ///
    /// Designs a filter from `design` (using the audio's own sample
    /// rate), then applies it to every channel independently, each starting
    /// from zero state, with the coefficients of
    /// [`IirFilterDesign::sos_coefficients`].
    ///
    /// # Arguments
    /// - `design` - Filter specification (type, order, frequencies, ripple).
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if any frequency in `design`
    ///   is out of the valid range (0, Nyquist), a required ripple /
    ///   attenuation is missing, or the order exceeds the supported maximum.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioIirFiltering;
    /// use audio_samples::operations::types::IirFilterDesign;
    /// use non_empty_slice::NonEmptyVec;
    /// use std::num::NonZeroUsize;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.5, -0.5, -1.0, 0.0, 1.0, 0.5, -0.5]).unwrap();
    /// let mut audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(2).unwrap(), 1000.0);
    /// assert!(audio.apply_iir_filter_in_place(&design).is_ok());
    /// ```
    #[inline]
    fn apply_iir_filter_in_place(&mut self, design: &IirFilterDesign) -> AudioSampleResult<()> {
        let sos = iir_design::design_sos(design, self.sample_rate_hz())?;
        apply_sos_to_audio(self, &sos);
        Ok(())
    }

    /// Apply zero-phase (forward-backward) IIR filtering in place.
    ///
    /// See [`AudioIirFiltering::filtfilt_in_place`] for the full description.
    #[inline]
    fn filtfilt_in_place(&mut self, design: &IirFilterDesign) -> AudioSampleResult<()> {
        let sos = iir_design::design_sos(design, self.sample_rate_hz())?;
        for_each_channel_f64(self, |buf| sosfiltfilt_slice(&sos, buf));
        Ok(())
    }

    /// Apply a Butterworth low-pass filter.
    ///
    /// Convenience wrapper that constructs an [`IirFilterDesign`] and
    /// delegates to [`Self::apply_iir_filter_in_place`]: an `order`-pole
    /// Butterworth low-pass, -3 dB at `cutoff_frequency`, from zero state.
    ///
    /// # Arguments
    /// - `order` - Filter order (number of poles).
    /// - `cutoff_frequency` - -3 dB frequency in Hz; must be in (0, Nyquist).
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `cutoff_frequency` is
    ///   outside the valid range, or if `order` exceeds the supported maximum.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioIirFiltering;
    /// use non_empty_slice::NonEmptyVec;
    /// use std::num::NonZeroUsize;
    ///
    /// // Order-2 Butterworth lowpass
    /// let samples = NonEmptyVec::new(vec![1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).unwrap();
    /// let mut audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// assert!(audio.butterworth_lowpass_in_place(NonZeroUsize::new(2).unwrap(), 1000.0).is_ok());
    ///
    /// // High-order (8th-order) Butterworth lowpass
    /// let samples2 = NonEmptyVec::new(vec![1.0f32; 200]).unwrap();
    /// let mut audio2: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
    /// assert!(audio2.butterworth_lowpass_in_place(NonZeroUsize::new(8).unwrap(), 2000.0).is_ok());
    /// ```
    #[inline]
    fn butterworth_lowpass_in_place(
        &mut self,
        order: NonZeroUsize,
        cutoff_frequency: f64,
    ) -> AudioSampleResult<()> {
        let design = IirFilterDesign::butterworth_lowpass(order, cutoff_frequency);
        self.apply_iir_filter_in_place(&design)
    }

    /// Apply a Butterworth high-pass filter.
    ///
    /// Convenience wrapper that constructs an [`IirFilterDesign`] and
    /// delegates to [`Self::apply_iir_filter_in_place`]: an `order`-pole
    /// Butterworth high-pass, -3 dB at `cutoff_frequency`, from zero state.
    ///
    /// # Arguments
    /// - `order` - Filter order (number of poles).
    /// - `cutoff_frequency` - -3 dB frequency in Hz; must be in (0, Nyquist).
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `cutoff_frequency` is
    ///   outside the valid range, or if `order` exceeds the supported maximum.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioIirFiltering;
    /// use non_empty_slice::NonEmptyVec;
    /// use std::num::NonZeroUsize;
    ///
    /// // Order-2 Butterworth highpass
    /// let samples = NonEmptyVec::new(vec![1.0f32, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]).unwrap();
    /// let mut audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// assert!(audio.butterworth_highpass_in_place(NonZeroUsize::new(2).unwrap(), 500.0).is_ok());
    ///
    /// // High-order (6th-order) Butterworth highpass
    /// let samples2 = NonEmptyVec::new(vec![1.0f32; 200]).unwrap();
    /// let mut audio2: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
    /// assert!(audio2.butterworth_highpass_in_place(NonZeroUsize::new(6).unwrap(), 1500.0).is_ok());
    /// ```
    #[inline]
    fn butterworth_highpass_in_place(
        &mut self,
        order: NonZeroUsize,
        cutoff_frequency: f64,
    ) -> AudioSampleResult<()> {
        let design = IirFilterDesign::butterworth_highpass(order, cutoff_frequency);
        self.apply_iir_filter_in_place(&design)
    }

    /// Apply a Butterworth band-pass filter.
    ///
    /// Convenience wrapper that constructs an [`IirFilterDesign`] and
    /// delegates to [`Self::apply_iir_filter_in_place`]. The band-pass is
    /// derived from an `order`-pole low-pass prototype by the analog
    /// low-pass→band-pass transform, so the digital filter has `2 × order`
    /// poles.
    ///
    /// # Arguments
    /// - `order` - Order of the low-pass prototype.
    /// - `low_frequency` - Lower -3 dB edge in Hz; must be > 0.
    /// - `high_frequency` - Upper -3 dB edge in Hz; must be < Nyquist
    ///   and > `low_frequency`.
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if the frequency range is
    ///   invalid, or if `order` exceeds the supported maximum.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioIirFiltering;
    /// use non_empty_slice::NonEmptyVec;
    /// use std::num::NonZeroUsize;
    ///
    /// let samples = NonEmptyVec::new(vec![1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).unwrap();
    /// let mut audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// assert!(audio.butterworth_bandpass_in_place(NonZeroUsize::new(2).unwrap(), 100.0, 5000.0).is_ok());
    ///
    /// let samples2 = NonEmptyVec::new(vec![1.0f32; 200]).unwrap();
    /// let mut audio2: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
    /// assert!(audio2.butterworth_bandpass_in_place(NonZeroUsize::new(4).unwrap(), 800.0, 1200.0).is_ok());
    /// ```
    #[inline]
    fn butterworth_bandpass_in_place(
        &mut self,
        order: NonZeroUsize,
        low_frequency: f64,
        high_frequency: f64,
    ) -> AudioSampleResult<()> {
        let design = IirFilterDesign::butterworth_bandpass(order, low_frequency, high_frequency);
        self.apply_iir_filter_in_place(&design)
    }

    /// Apply a Chebyshev Type I low-pass or high-pass filter.
    ///
    /// Chebyshev Type I filters offer sharper roll-off than Butterworth
    /// filters of the same order at the cost of passband ripple. The passband
    /// ripples between 0 dB and `-passband_ripple` dB; at
    /// `cutoff_frequency` the response is exactly `-passband_ripple` dB.
    ///
    /// For band-pass / band-stop use [`IirFilterDesign::chebyshev_i_band`]
    /// with [`Self::apply_iir_filter_in_place`].
    ///
    /// # Arguments
    /// - `order` - Filter order (number of poles).
    /// - `cutoff_frequency` - Passband edge in Hz; must be in (0, Nyquist).
    /// - `passband_ripple` - Maximum passband ripple in dB; must be positive.
    ///   Typical values: 0.1-1 dB.
    /// - `response` - [`FilterResponse::LowPass`] or [`FilterResponse::HighPass`].
    ///
    /// # Returns
    /// `Ok(())` on success.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `cutoff_frequency` is out of
    ///   range, `passband_ripple` is not positive, the order exceeds the
    ///   supported maximum, or `response` is a band response (which needs two
    ///   edge frequencies).
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::traits::AudioIirFiltering;
    /// use audio_samples::operations::types::FilterResponse;
    /// use non_empty_slice::NonEmptyVec;
    /// use std::num::NonZeroUsize;
    ///
    /// // 4th-order Chebyshev Type I lowpass with 0.5 dB ripple
    /// let samples = NonEmptyVec::new(vec![1.0f32, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0]).unwrap();
    /// let mut audio: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples, sample_rate!(44100));
    /// assert!(audio.chebyshev_i_in_place(
    ///     NonZeroUsize::new(4).unwrap(),
    ///     1000.0,
    ///     0.5,
    ///     FilterResponse::LowPass,
    /// ).is_ok());
    ///
    /// // 6th-order Chebyshev Type I highpass with 1.0 dB ripple
    /// let samples2 = NonEmptyVec::new(vec![1.0f32; 200]).unwrap();
    /// let mut audio2: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
    /// assert!(audio2.chebyshev_i_in_place(
    ///     NonZeroUsize::new(6).unwrap(),
    ///     2000.0,
    ///     1.0,
    ///     FilterResponse::HighPass,
    /// ).is_ok());
    /// ```
    #[inline]
    fn chebyshev_i_in_place(
        &mut self,
        order: NonZeroUsize,
        cutoff_frequency: f64,
        passband_ripple: f64,
        response: FilterResponse,
    ) -> AudioSampleResult<()> {
        let design =
            IirFilterDesign::chebyshev_i(response, order, cutoff_frequency, passband_ripple);
        self.apply_iir_filter_in_place(&design)
    }

    /// Return the frequency response at the specified frequencies.
    ///
    /// Deprecated placeholder: audio samples do not carry a filter, so this
    /// always returns a flat magnitude-1, phase-0 response. Use
    /// [`IirFilterDesign::frequency_response`] or
    /// [`SosFilter::frequency_response`] instead.
    ///
    /// # Arguments
    /// - `frequencies` - Frequencies in Hz at which to compute the response.
    ///
    /// # Returns
    /// `Ok((magnitudes, phases))` where both vectors have the same length as
    /// `frequencies`; `magnitudes` is all 1.0 and `phases` is all 0.0.
    #[inline]
    #[allow(deprecated)]
    fn frequency_response(&self, frequencies: &[f64]) -> AudioSampleResult<(Vec<f64>, Vec<f64>)> {
        Ok((vec![1.0; frequencies.len()], vec![0.0; frequencies.len()]))
    }
}

#[cfg(test)]
mod tests {
    use crate::operations::types::IirFilterType;

    // ---- test helpers for the prototype-level API ---------------------------
    use crate::operations::iir_design::{self, Zpk};
    use crate::operations::types::BesselNorm;

    struct Proto {
        ty: IirFilterType,
        order: usize,
        rp: Option<f64>,
        rs: Option<f64>,
        poles: Vec<Complex<f64>>,
        zeros: Vec<Complex<f64>>,
        gain: f64,
    }

    fn mk(ty: IirFilterType, order: usize, rp: Option<f64>, rs: Option<f64>, z: Zpk) -> Proto {
        Proto {
            ty,
            order,
            rp,
            rs,
            poles: z.poles,
            zeros: z.zeros,
            gain: z.gain,
        }
    }
    fn butterworth_prototype(n: usize) -> Proto {
        mk(
            IirFilterType::Butterworth,
            n,
            None,
            None,
            iir_design::buttap(n),
        )
    }
    fn chebyshev1_prototype(n: usize, rp: f64) -> Proto {
        mk(
            IirFilterType::ChebyshevI,
            n,
            Some(rp),
            None,
            iir_design::cheb1ap(n, rp),
        )
    }
    fn chebyshev2_prototype(n: usize, rs: f64) -> Proto {
        mk(
            IirFilterType::ChebyshevII,
            n,
            None,
            Some(rs),
            iir_design::cheb2ap(n, rs),
        )
    }
    fn bessel_prototype(n: usize) -> Proto {
        mk(
            IirFilterType::Bessel,
            n,
            None,
            None,
            iir_design::besselap(n, BesselNorm::Magnitude),
        )
    }
    fn elliptic_prototype(n: usize, rp: f64, rs: f64) -> Proto {
        mk(
            IirFilterType::Elliptic,
            n,
            Some(rp),
            Some(rs),
            iir_design::ellipap(n, rp, rs).unwrap(),
        )
    }
    #[allow(dead_code)]
    enum GainRef {
        Prototype,
    }
    fn design_from_prototype_with_gain(
        p: &Proto,
        response: FilterResponse,
        fs: f64,
        cutoff: Option<f64>,
        low: Option<f64>,
        high: Option<f64>,
        _gain: Option<GainRef>,
    ) -> SosFilter {
        design_from_prototype(p, response, fs, cutoff, low, high)
    }
    fn design_from_prototype(
        p: &Proto,
        response: FilterResponse,
        fs: f64,
        cutoff: Option<f64>,
        low: Option<f64>,
        high: Option<f64>,
    ) -> SosFilter {
        let order = NonZeroUsize::new(p.order).unwrap();
        let mut d = IirFilterDesign::butterworth_lowpass(order, cutoff.unwrap_or(1.0));
        d.filter_type = p.ty;
        d.response = response;
        d.cutoff_frequency = cutoff;
        d.low_frequency = low;
        d.high_frequency = high;
        d.passband_ripple = p.rp;
        d.stopband_attenuation = p.rs;
        SosFilter::from_design(&d, fs).unwrap()
    }
    fn allpole_mag(poles: &[Complex<f64>], gain: f64, omega: f64) -> f64 {
        let s = Complex::new(0.0, omega);
        poles
            .iter()
            .fold(Complex::new(gain, 0.0), |acc, &p| acc / (s - p))
            .norm()
    }
    use super::*;
    use crate::operations::traits::AudioIirFiltering;
    use crate::sample_rate;
    use non_empty_slice::NonEmptyVec;
    use std::f64::consts::PI;

    #[test]
    fn test_iir_filter_creation() {
        let b_coeffs = vec![1.0, 0.0, -1.0];
        let a_coeffs = vec![1.0, 0.0, 0.5];
        let filter = IirFilter::new(b_coeffs.clone(), a_coeffs.clone());

        assert_eq!(filter.b_coeffs, b_coeffs);
        assert_eq!(filter.a_coeffs, a_coeffs);
        assert_eq!(filter.x_delays.len(), 2);
        assert_eq!(filter.y_delays.len(), 2);
    }

    #[test]
    fn test_butterworth_lowpass_filter() {
        // Create a test signal with two frequency components
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Low frequency component (500 Hz) + high frequency component (5000 Hz)
            let value = (2.0 * PI * 500.0 * t).sin() + 0.5 * (2.0 * PI * 5000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply Butterworth low-pass filter with cutoff at 1000 Hz
        let result = audio.butterworth_lowpass_in_place(NonZeroUsize::new(2).unwrap(), 1000.0);
        assert!(result.is_ok());

        // The high frequency component should be attenuated
        // This is a basic test - in practice, you'd analyze the frequency content
    }

    #[test]
    fn test_butterworth_highpass_filter() {
        // Create a test signal with low and high frequency components
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Low frequency component (100 Hz) + high frequency component (2000 Hz)
            let value = (2.0 * PI * 100.0 * t).sin() + 0.5 * (2.0 * PI * 2000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply Butterworth high-pass filter with cutoff at 500 Hz
        let result = audio.butterworth_highpass_in_place(NonZeroUsize::new(2).unwrap(), 500.0);
        assert!(result.is_ok());

        // The low frequency component should be attenuated
    }

    #[test]
    fn test_butterworth_bandpass_filter() {
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Multiple frequency components
            let value = (2.0 * PI * 100.0 * t).sin()
                + (2.0 * PI * 1000.0 * t).sin()
                + (2.0 * PI * 5000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();

        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply Butterworth band-pass filter from 500 Hz to 2000 Hz
        let result =
            audio.butterworth_bandpass_in_place(NonZeroUsize::new(2).unwrap(), 500.0, 2000.0);
        assert!(result.is_ok());

        // Only frequencies between 500-2000 Hz should pass through
    }

    #[test]
    fn test_filter_with_multichannel_audio() {
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        // Create stereo test signal
        let mut left_samples = Vec::new();
        let mut right_samples = Vec::new();

        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            let left_value = (2.0 * PI * 440.0 * t).sin() + 0.5 * (2.0 * PI * 4400.0 * t).sin();
            let right_value = (2.0 * PI * 880.0 * t).sin() + 0.5 * (2.0 * PI * 8800.0 * t).sin();
            left_samples.push(left_value as f32);
            right_samples.push(right_value as f32);
        }

        let stereo_data = ndarray::Array2::from_shape_vec(
            (2, samples_count),
            [left_samples, right_samples].concat(),
        )
        .unwrap();

        let mut audio = AudioSamples::new_multi_channel(stereo_data, sample_rate!(44100)).unwrap();

        // Apply low-pass filter to stereo signal
        let result = audio.butterworth_lowpass_in_place(NonZeroUsize::new(2).unwrap(), 2000.0);
        assert!(result.is_ok());

        // Both channels should be filtered independently
    }

    #[test]
    fn test_filter_design_validation() {
        let sample_rate = 44100.0;
        let samples = NonEmptyVec::new(vec![1.0f32, 0.0, -1.0]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Test invalid cutoff frequencies
        assert!(
            audio
                .butterworth_lowpass_in_place(NonZeroUsize::new(2).unwrap(), 0.0)
                .is_err()
        );
        assert!(
            audio
                .butterworth_lowpass_in_place(NonZeroUsize::new(2).unwrap(), sample_rate / 2.0)
                .is_err()
        );
        assert!(
            audio
                .butterworth_lowpass_in_place(NonZeroUsize::new(2).unwrap(), -100.0)
                .is_err()
        );

        // Test invalid band-pass frequencies
        assert!(
            audio
                .butterworth_bandpass_in_place(NonZeroUsize::new(2).unwrap(), 2000.0, 1000.0)
                .is_err()
        );
        assert!(
            audio
                .butterworth_bandpass_in_place(NonZeroUsize::new(2).unwrap(), 0.0, 1000.0)
                .is_err()
        );
        assert!(
            audio
                .butterworth_bandpass_in_place(
                    NonZeroUsize::new(2).unwrap(),
                    1000.0,
                    sample_rate / 2.0
                )
                .is_err()
        );
    }

    #[test]
    fn test_filter_design_struct() {
        let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1000.0);
        assert_eq!(design.filter_type, IirFilterType::Butterworth);
        assert_eq!(design.response, FilterResponse::LowPass);
        assert_eq!(design.order, NonZeroUsize::new(4).unwrap());
        assert_eq!(design.cutoff_frequency, Some(1000.0));

        let design = IirFilterDesign::chebyshev_i(
            FilterResponse::HighPass,
            NonZeroUsize::new(6).unwrap(),
            2000.0,
            1.0,
        );
        assert_eq!(design.filter_type, IirFilterType::ChebyshevI);
        assert_eq!(design.response, FilterResponse::HighPass);
        assert_eq!(design.order, NonZeroUsize::new(6).unwrap());
        assert_eq!(design.cutoff_frequency, Some(2000.0));
        assert_eq!(design.passband_ripple, Some(1.0));
    }

    #[test]
    fn test_iir_filter_processing() {
        let b_coeffs = vec![1.0, 0.0, -1.0];
        let a_coeffs = vec![1.0, 0.0, 0.5];
        let mut filter = IirFilter::new(b_coeffs, a_coeffs);

        let input = vec![1.0, 0.0, -1.0, 0.0, 1.0];
        let output = filter.process_samples(&input);

        assert_eq!(output.len(), input.len());
        // First output should be 1.0 (1.0 * 1.0)
        assert_eq!(output[0], 1.0);
    }

    #[test]
    fn test_filter_reset() {
        let b_coeffs = vec![1.0, 0.5];
        let a_coeffs = vec![1.0, 0.2];
        let mut filter = IirFilter::new(b_coeffs, a_coeffs);

        // Process some samples
        filter.process_sample(1.0);
        filter.process_sample(0.5);

        // Check that delays are not zero
        assert_ne!(filter.x_delays[0], 0.0);
        assert_ne!(filter.y_delays[0], 0.0);

        // Reset filter
        filter.reset();

        // Check that delays are zero
        assert_eq!(filter.x_delays[0], 0.0);
        assert_eq!(filter.y_delays[0], 0.0);
    }

    // ========================================================================
    // SOS and high-order filter tests
    // ========================================================================

    #[test]
    fn test_sos_cascade() {
        // Test SOS filter cascade processing
        use super::SosFilter;

        let section1 = IirFilter::new(vec![0.5, 0.5], vec![1.0]);
        let section2 = IirFilter::new(vec![0.3, 0.7], vec![1.0]);

        let mut sos = SosFilter::new(vec![section1, section2]);

        // Process a simple signal
        let input = vec![1.0, 0.0, 0.0];
        let output = sos.process_samples(&input);

        assert_eq!(output.len(), 3);
        // Output should be non-zero after cascading
        assert!(output[0].abs() > 0.0);
    }

    #[test]
    fn test_sos_reset() {
        use super::SosFilter;

        let section1 = IirFilter::new(vec![1.0, 0.5], vec![1.0, 0.2]);
        let section2 = IirFilter::new(vec![1.0, 0.3], vec![1.0, 0.1]);

        let mut sos = SosFilter::new(vec![section1, section2]);

        // Process a sample
        sos.process_sample(1.0);

        // Delays should be non-zero
        assert_ne!(sos.sections[0].x_delays[0], 0.0);

        // Reset
        sos.reset();

        // All delays should be zero
        for section in &sos.sections {
            for &delay in &section.x_delays {
                assert_eq!(delay, 0.0);
            }
            for &delay in &section.y_delays {
                assert_eq!(delay, 0.0);
            }
        }
    }

    #[test]
    fn test_butterworth_order_6() {
        // Test 6th-order Butterworth lowpass filter
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Low frequency (500 Hz) + high frequency (8000 Hz)
            let value = (2.0 * PI * 500.0 * t).sin() + 0.5 * (2.0 * PI * 8000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply 6th-order Butterworth lowpass at 2000 Hz
        let result = audio.butterworth_lowpass_in_place(NonZeroUsize::new(6).unwrap(), 2000.0);
        assert!(result.is_ok(), "6th-order Butterworth should work");
    }

    #[test]
    fn test_butterworth_order_8() {
        // Test 8th-order Butterworth highpass filter
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            let value = (2.0 * PI * 100.0 * t).sin() + 0.5 * (2.0 * PI * 5000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply 8th-order Butterworth highpass at 1000 Hz
        let result = audio.butterworth_highpass_in_place(NonZeroUsize::new(8).unwrap(), 1000.0);
        assert!(result.is_ok(), "8th-order Butterworth should work");
    }

    #[test]
    fn test_butterworth_order_10() {
        // Test 10th-order Butterworth bandpass filter
        let sample_rate = 44100.0;
        let duration = 0.05;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = vec![0.0f32; samples_count];
        for (i, s) in samples.iter_mut().enumerate() {
            let t = i as f64 / sample_rate;
            *s = (2.0 * PI * 1000.0 * t).sin() as f32;
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply 10th-order Butterworth bandpass
        let result =
            audio.butterworth_bandpass_in_place(NonZeroUsize::new(10).unwrap(), 800.0, 1200.0);
        assert!(
            result.is_ok(),
            "10th-order Butterworth bandpass should work"
        );
    }

    #[test]
    fn test_chebyshev_basic() {
        // A Chebyshev Type I design applies without error.
        let samples = NonEmptyVec::new(vec![1.0f32, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Low-pass, order 4, 0.5 dB ripple.
        let result = audio.chebyshev_i_in_place(
            NonZeroUsize::new(4).unwrap(),
            1000.0,
            0.5,
            FilterResponse::LowPass,
        );
        assert!(result.is_ok(), "Chebyshev Type I should be implemented");
    }

    #[test]
    fn test_chebyshev_ripple_validation() {
        let samples = NonEmptyVec::new(vec![1.0f32; 100]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Test invalid ripple (too large)
        let result = audio.chebyshev_i_in_place(
            NonZeroUsize::new(4).unwrap(),
            1000.0,
            10.0, // Large but valid (any positive ripple is accepted)
            FilterResponse::LowPass,
        );
        assert!(result.is_ok(), "Large ripple is valid: {result:?}");

        // Test invalid ripple (zero or negative)
        let samples2 = NonEmptyVec::new(vec![1.0f32; 100]).unwrap();
        let mut audio2: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
        let result2 = audio2.chebyshev_i_in_place(
            NonZeroUsize::new(4).unwrap(),
            1000.0,
            0.0,
            FilterResponse::LowPass,
        );
        assert!(result2.is_err(), "Should reject ripple ≤ 0");
    }

    #[test]
    fn test_sos_frequency_response() {
        use super::SosFilter;

        // Create a simple SOS filter and check frequency response
        let section = IirFilter::new(vec![1.0, 0.0, 0.0], vec![1.0, 0.0, 0.0]);
        let sos = SosFilter::new(vec![section]);

        let (mag, phase) = sos.frequency_response(&[100.0, 1000.0, 10000.0], 44100.0);

        assert_eq!(mag.len(), 3);
        assert_eq!(phase.len(), 3);

        // Identity filter should have magnitude 1.0 everywhere
        for &m in &mag {
            assert!(
                (m - 1.0).abs() < 1e-10,
                "Identity filter magnitude should be 1.0"
            );
        }
    }

    #[test]
    fn test_multichannel_sos() {
        // Test that SOS filters work correctly with multi-channel audio
        let sample_rate = 44100.0;
        let duration = 0.05;
        let samples_count = (sample_rate * duration) as usize;

        let mut left_samples = Vec::new();
        let mut right_samples = Vec::new();

        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            left_samples.push((2.0 * PI * 440.0 * t).sin() as f32);
            right_samples.push((2.0 * PI * 880.0 * t).sin() as f32);
        }

        let stereo_data = ndarray::Array2::from_shape_vec(
            (2, samples_count),
            [left_samples, right_samples].concat(),
        )
        .unwrap();

        let mut audio = AudioSamples::new_multi_channel(stereo_data, sample_rate!(44100)).unwrap();

        // Apply 6th-order filter to stereo
        let result = audio.butterworth_lowpass_in_place(NonZeroUsize::new(6).unwrap(), 2000.0);
        assert!(result.is_ok(), "SOS should work with multi-channel audio");
    }

    #[test]
    fn test_order_limit() {
        // Test that order > MAX_IIR_ORDER is rejected
        let samples = NonEmptyVec::new(vec![1.0f32; 100]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        let result = audio.butterworth_lowpass_in_place(
            NonZeroUsize::new(iir_design::MAX_IIR_ORDER + 1).unwrap(),
            1000.0,
        );
        assert!(result.is_err(), "Should reject order > MAX_IIR_ORDER");
    }

    #[test]
    fn test_chebyshev_highpass() {
        // Test Chebyshev Type I highpass
        let samples = NonEmptyVec::new(vec![1.0f32; 200]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        let result = audio.chebyshev_i_in_place(
            NonZeroUsize::new(4).unwrap(),
            2000.0,
            0.5,
            FilterResponse::HighPass,
        );
        assert!(result.is_ok(), "Chebyshev highpass should work");
    }

    #[test]
    fn test_chebyshev_bandpass() {
        // Test Chebyshev Type I bandpass
        let samples = NonEmptyVec::new(vec![1.0f32; 200]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        let result = audio.chebyshev_i_in_place(
            NonZeroUsize::new(4).unwrap(),
            1000.0,
            1.0,
            FilterResponse::BandPass,
        );
        // A band response needs two edge frequencies, which `chebyshev_i_in_place`
        // does not take: band designs go through `IirFilterDesign::chebyshev_i_band`.
        assert!(
            result.is_err(),
            "chebyshev_i_in_place must reject a band response"
        );
    }

    #[test]
    fn test_butterworth_lowpass_dual_variant() {
        // The non-mutating variant must leave the original untouched and
        // produce the same result as clone + in-place.
        let samples =
            NonEmptyVec::new(vec![1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).unwrap();
        let original: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        let order = NonZeroUsize::new(2).unwrap();

        // Non-mutating: returns a new copy, leaves `original` unchanged.
        let filtered = original.butterworth_lowpass(order, 1000.0).unwrap();

        // In-place on a clone.
        let mut in_place = original.clone();
        in_place
            .butterworth_lowpass_in_place(order, 1000.0)
            .unwrap();

        assert_eq!(
            filtered.as_slice().unwrap(),
            in_place.as_slice().unwrap(),
            "non-mutating and in-place variants must produce equal results"
        );

        // The original must be untouched by the non-mutating call.
        let pristine: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(
            NonEmptyVec::new(vec![1.0f32, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0]).unwrap(),
            sample_rate!(44100),
        );
        assert_eq!(
            original.as_slice().unwrap(),
            pristine.as_slice().unwrap(),
            "non-mutating variant must not modify the original"
        );
    }

    // ========================================================================
    // Frequency-response tests for the Chebyshev and Butterworth band designs
    //
    // The dB checkpoints noted next to each assertion are the magnitude
    // responses of the reference designs (second-order sections) at
    // fs = 44100.
    // ========================================================================

    const FS: f64 = 44100.0;

    fn db(mag: f64) -> f64 {
        20.0 * mag.max(1e-12).log10()
    }

    /// Convenience: magnitude (dB) of an SOS at a single frequency.
    fn mag_db(sos: &SosFilter, freq: f64) -> f64 {
        let (m, _) = sos.frequency_response(&[freq], FS);
        db(m[0])
    }

    // ---- Chebyshev Type II low-pass ----------------------------------------

    #[test]
    fn test_cheby2_lowpass_response() {
        // order 4, stopband edge 2000 Hz, As = 40 dB.
        // Reference: 0 Hz ~ 0 dB, 2000 Hz = -40 dB, >=2000 Hz <= -40 dB,
        // 1000 Hz ~ -3.04 dB.
        let proto = chebyshev2_prototype(4, 40.0);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::LowPass,
            FS,
            Some(2000.0),
            None,
            None,
        );

        // Maximally flat passband: ~0 dB within 1 dB at DC and well below edge.
        assert!(mag_db(&sos, 0.0).abs() < 1.0, "DC: {}", mag_db(&sos, 0.0));
        assert!(
            mag_db(&sos, 100.0).abs() < 1.0,
            "100Hz: {}",
            mag_db(&sos, 100.0)
        );
        assert!(
            mag_db(&sos, 500.0).abs() < 1.0,
            "500Hz: {}",
            mag_db(&sos, 500.0)
        );

        // Stopband: at and beyond the stopband edge attenuation >= 40 dB
        // (equiripple touches exactly -40, allow tiny numerical slack).
        assert!(
            mag_db(&sos, 2000.0) <= -40.0 + 0.5,
            "2000Hz stopband: {}",
            mag_db(&sos, 2000.0)
        );
        assert!(
            mag_db(&sos, 2500.0) <= -40.0 + 0.5,
            "2500Hz stopband: {}",
            mag_db(&sos, 2500.0)
        );
        assert!(
            mag_db(&sos, 4000.0) <= -40.0 + 0.5,
            "4000Hz stopband: {}",
            mag_db(&sos, 4000.0)
        );

        // Transition: 1000 Hz ~ -3 dB (reference: -3.04). Within 1 dB.
        assert!(
            (mag_db(&sos, 1000.0) - (-3.04)).abs() < 1.0,
            "1000Hz transition: {}",
            mag_db(&sos, 1000.0)
        );
    }

    #[test]
    fn test_cheby2_lowpass_odd_order() {
        // Odd order drops one zero to infinity. order 3, edge 2000, As 40.
        // Reference: DC ~0 dB, 2000 Hz = -40 dB, 4000 Hz ~ -40 dB.
        let proto = chebyshev2_prototype(3, 40.0);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::LowPass,
            FS,
            Some(2000.0),
            None,
            None,
        );
        assert!(mag_db(&sos, 0.0).abs() < 1.0, "DC: {}", mag_db(&sos, 0.0));
        assert!(
            mag_db(&sos, 2000.0) <= -40.0 + 0.5,
            "2000Hz: {}",
            mag_db(&sos, 2000.0)
        );
        assert!(
            mag_db(&sos, 4000.0) <= -40.0 + 0.5,
            "4000Hz: {}",
            mag_db(&sos, 4000.0)
        );
    }

    // ---- Chebyshev Type II high-pass ---------------------------------------

    #[test]
    fn test_cheby2_highpass_response() {
        // order 4, stopband edge 2000 Hz, As = 40 dB.
        // Reference: 2000 Hz = -40 dB, 100 Hz = -40.2 dB (stopband),
        // 10000 Hz ~ 0 dB.
        let proto = chebyshev2_prototype(4, 40.0);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::HighPass,
            FS,
            Some(2000.0),
            None,
            None,
        );

        // Passband (well above edge): flat ~0 dB.
        assert!(
            mag_db(&sos, 10000.0).abs() < 1.0,
            "10kHz: {}",
            mag_db(&sos, 10000.0)
        );
        assert!(
            mag_db(&sos, 5000.0).abs() < 1.0,
            "5kHz: {}",
            mag_db(&sos, 5000.0)
        );

        // Stopband: at and below edge attenuation >= 40 dB.
        assert!(
            mag_db(&sos, 2000.0) <= -40.0 + 0.5,
            "2000Hz: {}",
            mag_db(&sos, 2000.0)
        );
        assert!(
            mag_db(&sos, 1000.0) <= -40.0 + 0.5,
            "1000Hz: {}",
            mag_db(&sos, 1000.0)
        );
        assert!(
            mag_db(&sos, 100.0) <= -40.0 + 0.5,
            "100Hz: {}",
            mag_db(&sos, 100.0)
        );
    }

    // ---- Butterworth band-pass (analog LP->BP transform) -------------------

    #[test]
    fn test_butterworth_bandpass_response() {
        // order 4, band [500, 2000] Hz. Geometric centre = 1000 Hz.
        // Reference: centre 0 dB, edges -3.01 dB, 100 Hz -65 dB,
        // 8000 Hz -61 dB.
        let proto = butterworth_prototype(4);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::BandPass,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
        );
        let center = (500.0_f64 * 2000.0).sqrt(); // 1000 Hz

        // ~0 dB at the geometric centre.
        assert!(
            mag_db(&sos, center).abs() < 0.5,
            "center {center}Hz: {}",
            mag_db(&sos, center)
        );

        // Edges ~ -3 dB.
        assert!(
            (mag_db(&sos, 500.0) - (-3.01)).abs() < 1.0,
            "500Hz edge: {}",
            mag_db(&sos, 500.0)
        );
        assert!(
            (mag_db(&sos, 2000.0) - (-3.01)).abs() < 1.0,
            "2000Hz edge: {}",
            mag_db(&sos, 2000.0)
        );

        // Strong attenuation outside the band.
        assert!(
            mag_db(&sos, 100.0) <= -20.0,
            "100Hz: {}",
            mag_db(&sos, 100.0)
        );
        assert!(
            mag_db(&sos, 8000.0) <= -20.0,
            "8000Hz: {}",
            mag_db(&sos, 8000.0)
        );
    }

    // ---- Butterworth band-stop (analog LP->BS transform) -------------------

    #[test]
    fn test_butterworth_bandstop_response() {
        // order 4, band [500, 2000] Hz, notch centred at 1000 Hz.
        // Reference: 1000 Hz extremely deep (< -200 dB), edges -3 dB,
        // DC and 15 kHz ~ 0 dB.
        let proto = butterworth_prototype(4);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::BandStop,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
        );
        let center = (500.0_f64 * 2000.0).sqrt();

        // Deep notch at centre.
        assert!(
            mag_db(&sos, center) <= -40.0,
            "notch center: {}",
            mag_db(&sos, center)
        );

        // ~0 dB well outside the notch.
        assert!(
            mag_db(&sos, 50.0).abs() < 1.0,
            "50Hz: {}",
            mag_db(&sos, 50.0)
        );
        assert!(
            mag_db(&sos, 100.0).abs() < 1.0,
            "100Hz: {}",
            mag_db(&sos, 100.0)
        );
        assert!(
            mag_db(&sos, 15000.0).abs() < 1.0,
            "15kHz: {}",
            mag_db(&sos, 15000.0)
        );

        // Edges ~ -3 dB.
        assert!(
            (mag_db(&sos, 500.0) - (-3.01)).abs() < 1.0,
            "500Hz edge: {}",
            mag_db(&sos, 500.0)
        );
    }

    // ---- Chebyshev I band-pass (analog LP->BP transform) -------------------

    #[test]
    fn test_cheby1_bandpass_response() {
        // order 4, band [500, 2000] Hz, rp = 0.5 dB. Centre 1000 Hz.
        // Reference: passband sits within [-0.5, 0] dB across [500,2000],
        // 100 Hz -74 dB, 5000 Hz -49 dB.
        let proto = chebyshev1_prototype(4, 0.5);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::BandPass,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
        );
        let center = (500.0_f64 * 2000.0).sqrt();

        // Within the passband, gain stays within the ripple bound of 0 dB.
        for &f in &[500.0, center, 1000.0, 2000.0] {
            let g = mag_db(&sos, f);
            assert!(
                (-0.5 - 0.2..=0.1).contains(&g),
                "passband {f}Hz gain {g} out of ripple bound"
            );
        }

        // Strong rejection outside.
        assert!(
            mag_db(&sos, 100.0) <= -30.0,
            "100Hz: {}",
            mag_db(&sos, 100.0)
        );
        assert!(
            mag_db(&sos, 5000.0) <= -30.0,
            "5000Hz: {}",
            mag_db(&sos, 5000.0)
        );
    }

    // ---- Chebyshev I band-stop ---------------------------------------------

    #[test]
    fn test_cheby1_bandstop_response() {
        // order 4, band [500, 2000] Hz, rp = 0.5 dB. Notch at 1000 Hz.
        let proto = chebyshev1_prototype(4, 0.5);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::BandStop,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
        );
        let center = (500.0_f64 * 2000.0).sqrt();

        assert!(
            mag_db(&sos, center) <= -40.0,
            "notch center: {}",
            mag_db(&sos, center)
        );
        // Passband on both sides within the ripple bound.
        assert!(mag_db(&sos, 50.0) >= -0.7, "50Hz: {}", mag_db(&sos, 50.0));
        assert!(
            mag_db(&sos, 15000.0) >= -0.7,
            "15kHz: {}",
            mag_db(&sos, 15000.0)
        );
    }

    // ---- Chebyshev II band-stop --------------------------------------------

    #[test]
    fn test_cheby2_bandstop_response() {
        // order 4, band [500, 2000] Hz, As = 40 dB. Notch at 1000 Hz.
        // Reference: across [500,2000] attenuation = -40 dB, DC and
        // 15 kHz ~ 0 dB.
        let proto = chebyshev2_prototype(4, 40.0);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::BandStop,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
        );
        let center = (500.0_f64 * 2000.0).sqrt();

        // Stopband floor across the band >= 40 dB attenuation.
        assert!(
            mag_db(&sos, center) <= -40.0 + 0.5,
            "center: {}",
            mag_db(&sos, center)
        );
        assert!(
            mag_db(&sos, 500.0) <= -40.0 + 0.5,
            "500Hz: {}",
            mag_db(&sos, 500.0)
        );
        assert!(
            mag_db(&sos, 2000.0) <= -40.0 + 0.5,
            "2000Hz: {}",
            mag_db(&sos, 2000.0)
        );

        // Maximally flat passband ~0 dB outside the band.
        assert!(
            mag_db(&sos, 50.0).abs() < 1.0,
            "50Hz: {}",
            mag_db(&sos, 50.0)
        );
        assert!(
            mag_db(&sos, 15000.0).abs() < 1.0,
            "15kHz: {}",
            mag_db(&sos, 15000.0)
        );
    }

    // ---- End-to-end dispatcher wiring (apply_iir_filter) -------------------

    #[test]
    fn test_cheby2_dispatcher_wired() {
        // Chebyshev II lowpass via the public apply_iir_filter path.
        let samples = NonEmptyVec::new(vec![1.0f32; 256]).unwrap();
        let audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));
        let design = IirFilterDesign::chebyshev_ii(
            FilterResponse::LowPass,
            NonZeroUsize::new(4).unwrap(),
            2000.0,
            40.0,
        );
        assert!(audio.apply_iir_filter(&design).is_ok());

        // And in-place band-stop.
        let samples2 = NonEmptyVec::new(vec![1.0f32; 256]).unwrap();
        let mut audio2: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
        let bs = IirFilterDesign::chebyshev_ii_band(
            FilterResponse::BandStop,
            NonZeroUsize::new(4).unwrap(),
            500.0,
            2000.0,
            40.0,
        );
        assert!(audio2.apply_iir_filter_in_place(&bs).is_ok());
    }

    #[test]
    fn test_butterworth_bandstop_dispatcher_wired() {
        // Butterworth band-stop through the dispatcher.
        let samples = NonEmptyVec::new(vec![1.0f32; 256]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));
        let mut bs =
            IirFilterDesign::butterworth_bandpass(NonZeroUsize::new(4).unwrap(), 500.0, 2000.0);
        bs.response = FilterResponse::BandStop;
        assert!(audio.apply_iir_filter_in_place(&bs).is_ok());
    }

    // ========================================================================
    // Bessel filter tests
    //
    // The dB checkpoints noted next to each assertion are the magnitude
    // responses of the magnitude-normalised reference designs at fs = 44100.
    // ========================================================================

    /// The analog Bessel prototype poles must match the magnitude-normalised
    /// reference prototype (-3 dB at ω = 1) to high precision for orders 2,4,6,8.
    #[test]
    fn test_bessel_prototype_poles_match_reference() {
        // Reference poles of the magnitude-normalised analog prototype,
        // sorted by (imag, real).
        let order4 = [
            Complex::new(-0.995208764350272, -1.257105739454664),
            Complex::new(-1.370067830551442, -0.410249717493752),
            Complex::new(-1.370067830551442, 0.410249717493752),
            Complex::new(-0.995208764350272, 1.257105739454664),
        ];
        let proto = bessel_prototype(4);
        let mut got = proto.poles.clone();
        got.sort_by(|a, b| {
            a.im.partial_cmp(&b.im)
                .unwrap()
                .then(a.re.partial_cmp(&b.re).unwrap())
        });
        assert_eq!(got.len(), 4);
        for (g, e) in got.iter().zip(order4.iter()) {
            assert!(
                (g - e).norm() < 1e-9,
                "Bessel N=4 pole mismatch: got {g}, expected {e}"
            );
        }
        assert!(proto.zeros.is_empty(), "Bessel prototype is all-pole");

        // Order 2 prototype magnitude must be exactly -3 dB at ω = 1.
        let proto2 = bessel_prototype(2);
        let mag1 = allpole_mag(&proto2.poles, proto2.gain, 1.0);
        assert!(
            (db(mag1) - (-3.0103)).abs() < 1e-3,
            "Bessel -3 dB normalization off: {} dB",
            db(mag1)
        );
    }

    #[test]
    fn test_bessel_lowpass_response() {
        // order 4, cutoff 1000 Hz. Reference: 0 Hz 0 dB, 100 -0.028, 500 -0.703,
        // 1000 -3.01, 2000 -13.53, 4000 -35.30. Monotonic, no ripple.
        let proto = bessel_prototype(4);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::LowPass,
            FS,
            Some(1000.0),
            None,
            None,
        );
        assert!(mag_db(&sos, 0.0).abs() < 0.01, "DC: {}", mag_db(&sos, 0.0));
        assert!(
            (mag_db(&sos, 500.0) - (-0.703)).abs() < 0.1,
            "500Hz: {}",
            mag_db(&sos, 500.0)
        );
        assert!(
            (mag_db(&sos, 1000.0) - (-3.01)).abs() < 0.1,
            "cutoff -3 dB: {}",
            mag_db(&sos, 1000.0)
        );
        assert!(
            (mag_db(&sos, 2000.0) - (-13.533)).abs() < 0.3,
            "2000Hz: {}",
            mag_db(&sos, 2000.0)
        );
        assert!(
            (mag_db(&sos, 4000.0) - (-35.295)).abs() < 0.5,
            "4000Hz: {}",
            mag_db(&sos, 4000.0)
        );

        // Monotonic roll-off (no ripple): magnitude strictly decreasing.
        let mut prev = mag_db(&sos, 0.0);
        for f in [50.0, 200.0, 500.0, 800.0, 1000.0, 1500.0, 2000.0, 3000.0] {
            let cur = mag_db(&sos, f);
            assert!(cur <= prev + 1e-6, "non-monotonic at {f}Hz: {cur} > {prev}");
            prev = cur;
        }
    }

    #[test]
    fn test_bessel_lowpass_flat_group_delay() {
        // The defining Bessel property: approximately flat group delay across
        // the passband. We estimate group delay by finite-differencing the
        // unwrapped phase of the SOS response.
        let proto = bessel_prototype(4);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::LowPass,
            FS,
            Some(1000.0),
            None,
            None,
        );

        // group delay τ(f) = -dφ/dω, ω = 2πf/FS. Sample finely in passband.
        let freqs: Vec<f64> = (1..=40).map(|i| i as f64 * 20.0).collect(); // 20..800 Hz
        let (_, phases) = sos.frequency_response(&freqs, FS);
        // unwrap phase
        let mut unwrapped = phases;
        for i in 1..unwrapped.len() {
            let mut d = unwrapped[i] - unwrapped[i - 1];
            while d > PI {
                d -= 2.0 * PI;
            }
            while d < -PI {
                d += 2.0 * PI;
            }
            unwrapped[i] = unwrapped[i - 1] + d;
        }
        let dw = 2.0 * PI * 20.0 / FS;
        let mut gds = Vec::new();
        for i in 1..unwrapped.len() {
            gds.push(-(unwrapped[i] - unwrapped[i - 1]) / dw);
        }
        let mean: f64 = gds.iter().sum::<f64>() / gds.len() as f64;
        // The reference group delay is ~14.8 samples and very flat across the
        // passband.
        for &g in &gds {
            assert!(
                (g - mean).abs() / mean < 0.05,
                "group delay not flat: {g} vs mean {mean}"
            );
        }
        assert!(
            (mean - 14.8).abs() < 1.0,
            "group delay mean {mean} (expected ~14.8 samples)"
        );
    }

    #[test]
    fn test_bessel_highpass_response() {
        // order 4, cutoff 1000 Hz. Reference: Nyquist 0 dB, 5000 -0.10,
        // 2000 -0.70, 1000 -3.01, 500 -13.44, 100 -65.7.
        let proto = bessel_prototype(4);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::HighPass,
            FS,
            Some(1000.0),
            None,
            None,
        );
        assert!(
            mag_db(&sos, 22050.0).abs() < 0.05,
            "Nyquist: {}",
            mag_db(&sos, 22050.0)
        );
        assert!(
            (mag_db(&sos, 2000.0) - (-0.698)).abs() < 0.1,
            "2000Hz: {}",
            mag_db(&sos, 2000.0)
        );
        assert!(
            (mag_db(&sos, 1000.0) - (-3.01)).abs() < 0.1,
            "cutoff: {}",
            mag_db(&sos, 1000.0)
        );
        assert!(
            (mag_db(&sos, 500.0) - (-13.437)).abs() < 0.4,
            "500Hz: {}",
            mag_db(&sos, 500.0)
        );
    }

    #[test]
    fn test_bessel_bandpass_response() {
        // order 4, band [500,2000], centre 1000 Hz. Reference: centre ~0 dB,
        // 100 -51 dB, 8000 -47 dB, 250 -19.5 dB.
        let proto = bessel_prototype(4);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::BandPass,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
        );
        let center = (500.0_f64 * 2000.0).sqrt();
        assert!(
            mag_db(&sos, center).abs() < 0.5,
            "centre: {}",
            mag_db(&sos, center)
        );
        assert!(
            mag_db(&sos, 100.0) <= -30.0,
            "100Hz: {}",
            mag_db(&sos, 100.0)
        );
        assert!(
            mag_db(&sos, 8000.0) <= -30.0,
            "8000Hz: {}",
            mag_db(&sos, 8000.0)
        );
    }

    #[test]
    fn test_bessel_bandstop_response() {
        // order 4, band [500,2000], notch at 1000 Hz. Reference: notch very deep,
        // DC/15 kHz ~0 dB.
        let proto = bessel_prototype(4);
        let sos = design_from_prototype(
            &proto,
            FilterResponse::BandStop,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
        );
        let center = (500.0_f64 * 2000.0).sqrt();
        assert!(
            mag_db(&sos, center) <= -40.0,
            "notch: {}",
            mag_db(&sos, center)
        );
        assert!(
            mag_db(&sos, 50.0).abs() < 0.5,
            "50Hz: {}",
            mag_db(&sos, 50.0)
        );
        assert!(
            mag_db(&sos, 15000.0).abs() < 0.5,
            "15kHz: {}",
            mag_db(&sos, 15000.0)
        );
    }

    #[test]
    fn test_bessel_dispatcher_wired() {
        let samples = NonEmptyVec::new(vec![1.0f32; 256]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));
        let design = IirFilterDesign::bessel(
            FilterResponse::LowPass,
            NonZeroUsize::new(4).unwrap(),
            1000.0,
        );
        assert!(audio.apply_iir_filter_in_place(&design).is_ok());

        let samples2 = NonEmptyVec::new(vec![1.0f32; 256]).unwrap();
        let mut audio2: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
        let bp = IirFilterDesign::bessel_band(
            FilterResponse::BandPass,
            NonZeroUsize::new(4).unwrap(),
            500.0,
            2000.0,
        );
        assert!(audio2.apply_iir_filter_in_place(&bp).is_ok());
    }

    // ========================================================================
    // Elliptic (Cauer) filter tests
    //
    // The dB checkpoints noted next to each assertion are the magnitude
    // responses of the reference designs at fs = 44100.
    // ========================================================================

    /// The analog elliptic prototype zeros/poles/gain must match the reference
    /// prototype to ≈1e-9 for both even and odd orders.
    #[test]
    fn test_elliptic_prototype_matches_reference() {
        // Reference prototype: order 4, rp = 1 dB, rs = 40 dB, cutoff 1 rad/s.
        let poles_ref = [
            Complex::new(-0.1052812646, -0.9937108112),
            Complex::new(-0.3642905959, -0.4786027676),
            Complex::new(-0.3642905959, 0.4786027676),
            Complex::new(-0.1052812646, 0.9937108112),
        ];
        let zeros_ref = [
            Complex::new(0.0, -3.5252874330),
            Complex::new(0.0, -1.6095504012),
            Complex::new(0.0, 1.6095504012),
            Complex::new(0.0, 3.5252874330),
        ];
        let k_ref = 1.000000000000e-02;

        let proto = elliptic_prototype(4, 1.0, 40.0);
        let mut p = proto.poles.clone();
        p.sort_by(|a, b| {
            a.im.partial_cmp(&b.im)
                .unwrap()
                .then(a.re.partial_cmp(&b.re).unwrap())
        });
        let mut z = proto.zeros.clone();
        z.sort_by(|a, b| {
            a.im.partial_cmp(&b.im)
                .unwrap()
                .then(a.re.partial_cmp(&b.re).unwrap())
        });
        for (g, e) in p.iter().zip(poles_ref.iter()) {
            assert!((g - e).norm() < 1e-8, "pole mismatch got {g} exp {e}");
        }
        for (g, e) in z.iter().zip(zeros_ref.iter()) {
            assert!((g - e).norm() < 1e-7, "zero mismatch got {g} exp {e}");
        }
        assert!(
            (proto.gain - k_ref).abs() < 1e-9,
            "gain mismatch got {} exp {k_ref}",
            proto.gain
        );

        // Odd order N=3, rp=0.5, rs=60: pole/zero counts and a real pole.
        let proto3 = elliptic_prototype(3, 0.5, 60.0);
        assert_eq!(proto3.poles.len(), 3, "N=3 has 3 poles");
        assert_eq!(proto3.zeros.len(), 2, "N=3 drops one zero to infinity");
        assert!(
            proto3.poles.iter().any(|p| p.im.abs() < 1e-9),
            "odd order should have a real pole"
        );
    }

    #[test]
    fn test_elliptic_lowpass_response() {
        // order 4, cutoff 2000 Hz, rp=1, rs=40. Reference: DC -1.0, 500 -0.435,
        // 1000 -0.085, 1500 -0.998, 1900 -0.013, 2000 -1.0, 2500 -18.82,
        // 4000 -40.03, 8000 -49.2.
        let proto = elliptic_prototype(4, 1.0, 40.0);
        let sos = design_from_prototype_with_gain(
            &proto,
            FilterResponse::LowPass,
            FS,
            Some(2000.0),
            None,
            None,
            Some(GainRef::Prototype),
        );
        // Passband ripple stays within [-1, 0] dB (allow tiny slack).
        for f in [0.0, 500.0, 1000.0, 1500.0, 1900.0, 2000.0] {
            let g = mag_db(&sos, f);
            assert!(
                (-1.0 - 0.1..=0.05).contains(&g),
                "passband {f}Hz gain {g} outside ripple bound"
            );
        }
        // Equiripple: the passband touches the -1 dB bound more than once.
        let touches = [0.0_f64, 1500.0, 2000.0]
            .iter()
            .filter(|&&f| (mag_db(&sos, f) - (-1.0)).abs() < 0.05)
            .count();
        assert!(
            touches >= 2,
            "expected multiple -1 dB touches, got {touches}"
        );
        // Equiripple peaks (touch 0 dB) between the -1 dB dips.
        assert!(
            mag_db(&sos, 1000.0) >= -0.2,
            "passband peak 1000Hz: {}",
            mag_db(&sos, 1000.0)
        );
        assert!(
            mag_db(&sos, 1900.0) >= -0.2,
            "passband peak 1900Hz: {}",
            mag_db(&sos, 1900.0)
        );

        // Stopband: ≥40 dB at and beyond the stopband edge.
        assert!(
            mag_db(&sos, 4000.0) <= -40.0 + 0.5,
            "4000Hz: {}",
            mag_db(&sos, 4000.0)
        );
        assert!(
            mag_db(&sos, 8000.0) <= -40.0 + 0.5,
            "8000Hz: {}",
            mag_db(&sos, 8000.0)
        );
        // Cross-check the exact reference transition value.
        assert!(
            (mag_db(&sos, 2500.0) - (-18.819)).abs() < 0.5,
            "2500Hz: {}",
            mag_db(&sos, 2500.0)
        );
    }

    #[test]
    fn test_elliptic_highpass_response() {
        // order 4, cutoff 2000 Hz, rp=1, rs=40. Reference: Nyquist -1.0,
        // 4000 -0.066, 2000 -1.0, 1500 -24.6, 1000 -40.0, 500 -53.6.
        let proto = elliptic_prototype(4, 1.0, 40.0);
        let sos = design_from_prototype_with_gain(
            &proto,
            FilterResponse::HighPass,
            FS,
            Some(2000.0),
            None,
            None,
            Some(GainRef::Prototype),
        );
        for f in [4000.0, 8000.0, 22000.0] {
            let g = mag_db(&sos, f);
            assert!((-1.1..=0.05).contains(&g), "passband {f}Hz gain {g}");
        }
        assert!(
            (mag_db(&sos, 2000.0) - (-1.0)).abs() < 0.1,
            "edge 2000Hz: {}",
            mag_db(&sos, 2000.0)
        );
        assert!(
            mag_db(&sos, 1000.0) <= -40.0 + 0.5,
            "1000Hz stopband: {}",
            mag_db(&sos, 1000.0)
        );
        assert!(
            mag_db(&sos, 500.0) <= -40.0 + 0.5,
            "500Hz stopband: {}",
            mag_db(&sos, 500.0)
        );
    }

    #[test]
    fn test_elliptic_bandpass_response() {
        // order 4, band [500,2000], rp=1, rs=40. Reference: band edges and centre
        // within ripple bound; 100 -43, 8000 -44, 250 -43 dB.
        let proto = elliptic_prototype(4, 1.0, 40.0);
        let sos = design_from_prototype_with_gain(
            &proto,
            FilterResponse::BandPass,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
            Some(GainRef::Prototype),
        );
        let center = (500.0_f64 * 2000.0).sqrt();
        for f in [500.0, center, 2000.0] {
            let g = mag_db(&sos, f);
            assert!((-1.0 - 0.2..=0.1).contains(&g), "passband {f}Hz gain {g}");
        }
        assert!(
            mag_db(&sos, 100.0) <= -40.0 + 0.5,
            "100Hz: {}",
            mag_db(&sos, 100.0)
        );
        assert!(
            mag_db(&sos, 8000.0) <= -40.0 + 0.5,
            "8000Hz: {}",
            mag_db(&sos, 8000.0)
        );
    }

    #[test]
    fn test_elliptic_bandstop_response() {
        // order 4, band [500,2000], rp=1, rs=40. Reference: notch band ≥40 dB,
        // DC/15 kHz within ripple bound.
        let proto = elliptic_prototype(4, 1.0, 40.0);
        let sos = design_from_prototype_with_gain(
            &proto,
            FilterResponse::BandStop,
            FS,
            None,
            Some(500.0),
            Some(2000.0),
            Some(GainRef::Prototype),
        );
        let center = (500.0_f64 * 2000.0).sqrt();
        assert!(
            mag_db(&sos, center) <= -40.0 + 0.5,
            "notch centre: {}",
            mag_db(&sos, center)
        );
        assert!(
            mag_db(&sos, 500.0) <= -1.0 + 0.1,
            "edge 500Hz: {}",
            mag_db(&sos, 500.0)
        );
        assert!(
            mag_db(&sos, 2000.0) <= -1.0 + 0.1,
            "edge 2000Hz: {}",
            mag_db(&sos, 2000.0)
        );
        // Passband on both sides within the ripple bound.
        assert!(mag_db(&sos, 50.0) >= -1.1, "50Hz: {}", mag_db(&sos, 50.0));
        assert!(
            mag_db(&sos, 15000.0) >= -1.1,
            "15kHz: {}",
            mag_db(&sos, 15000.0)
        );
    }

    #[test]
    fn test_elliptic_dispatcher_wired() {
        let samples = NonEmptyVec::new(vec![1.0f32; 256]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));
        let design = IirFilterDesign::elliptic(
            FilterResponse::LowPass,
            NonZeroUsize::new(4).unwrap(),
            2000.0,
            1.0,
            40.0,
        );
        assert!(audio.apply_iir_filter_in_place(&design).is_ok());

        let samples2 = NonEmptyVec::new(vec![1.0f32; 256]).unwrap();
        let mut audio2: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
        let bs = IirFilterDesign::elliptic_band(
            FilterResponse::BandStop,
            NonZeroUsize::new(4).unwrap(),
            500.0,
            2000.0,
            1.0,
            40.0,
        );
        assert!(audio2.apply_iir_filter_in_place(&bs).is_ok());
    }

    #[test]
    fn test_elliptic_validation_errors() {
        let samples = NonEmptyVec::new(vec![1.0f32; 64]).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));
        // rs must exceed rp.
        let bad = IirFilterDesign::elliptic(
            FilterResponse::LowPass,
            NonZeroUsize::new(4).unwrap(),
            2000.0,
            5.0,
            3.0,
        );
        assert!(audio.apply_iir_filter_in_place(&bad).is_err());
    }

    // ========================================================================
    // Streaming (design-once) SosFilter + zero-phase filtfilt
    // ========================================================================

    /// Streaming continuity: filtering a signal in two consecutive
    /// `process_block` halves on a single stateful SosFilter must equal
    /// filtering the whole signal in one pass.
    #[test]
    fn test_sos_streaming_block_continuity() {
        let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(6).unwrap(), 1500.0);

        // Build a non-trivial signal.
        let n = 512;
        let signal: Vec<f64> = (0..n)
            .map(|i| {
                let t = i as f64 / FS;
                (2.0 * PI * 300.0 * t).sin() + 0.4 * (2.0 * PI * 4000.0 * t).sin()
            })
            .collect();

        // One-pass reference.
        let mut sos_whole = SosFilter::from_design(&design, FS).unwrap();
        let mut whole = signal.clone();
        sos_whole.process_block(&mut whole);

        // Two consecutive halves on one streaming filter (state retained).
        let mut sos_stream = design.to_sos(FS).unwrap();
        let mut streamed = signal.clone();
        let mid = n / 2;
        let (first, second) = streamed.split_at_mut(mid);
        sos_stream.process_block(first);
        sos_stream.process_block(second);

        for (i, (a, b)) in whole.iter().zip(streamed.iter()).enumerate() {
            assert!(
                (a - b).abs() < 1e-12,
                "stream discontinuity at {i}: whole={a}, streamed={b}"
            );
        }

        // reset() restores the freshly-constructed state.
        sos_stream.reset();
        let mut after_reset = signal;
        sos_stream.process_block(&mut after_reset);
        for (a, b) in whole.iter().zip(after_reset.iter()) {
            assert!((a - b).abs() < 1e-12, "reset did not restore clean state");
        }
    }

    /// Per-sample direct-form-I reference for the `SosFilter` fast path: loads
    /// every section's state, runs each sample through all sections in order,
    /// and stores the state back.
    fn reference_process_in_place(filter: &mut SosFilter, signal: &mut [f64]) {
        let mut st: Vec<Df1> = filter.sections.iter().map(Df1::load).collect();
        for x in signal.iter_mut() {
            let mut v = *x;
            for b in &mut st {
                v = b.process(v);
            }
            *x = v;
        }
        for (section, q) in filter.sections.iter_mut().zip(&st) {
            q.store(section);
        }
    }

    /// `process_block` matches the per-sample reference bit for bit, for every
    /// section count from 1 to 12 and uneven block sizes, including the state
    /// carried from one block to the next.
    #[test]
    fn test_sos_block_matches_reference_bitwise() {
        let signal: Vec<f64> = (0..1100)
            .map(|i| {
                let t = i as f64 / FS;
                (2.0 * PI * 300.0 * t).sin() + 0.4 * (2.0 * PI * 4000.0 * t).sin()
            })
            .collect();
        let blocks = [1usize, 7, 64, 3, 200, 0, 129, 696];
        assert_eq!(blocks.iter().sum::<usize>(), signal.len());

        for order in 1..=24 {
            let design =
                IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(order).unwrap(), 1500.0);
            let mut fast = SosFilter::from_design(&design, FS).unwrap();
            let mut reference = fast.clone();
            let mut out_fast = signal.clone();
            let mut out_ref = signal.clone();
            let mut start = 0;
            for &len in &blocks {
                fast.process_block(&mut out_fast[start..start + len]);
                reference_process_in_place(&mut reference, &mut out_ref[start..start + len]);
                start += len;
                for (a, b) in fast.sections.iter().zip(&reference.sections) {
                    let bits = |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
                    assert_eq!(bits(&a.x_delays), bits(&b.x_delays), "order {order}");
                    assert_eq!(bits(&a.y_delays), bits(&b.y_delays), "order {order}");
                }
            }
            for (i, (a, b)) in out_fast.iter().zip(&out_ref).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "order {order}, sample {i}");
            }
        }
    }

    /// A test signal of `channels` channels and `n` frames in sample type `T`:
    /// a low sine that differs per channel plus a 6 kHz sine.
    fn chunk_test_data<T: StandardSample>(channels: usize, n: usize) -> ndarray::Array2<T> {
        ndarray::Array2::from_shape_fn((channels, n), |(c, i)| {
            let t = i as f64 / FS;
            let v = 0.5 * (2.0 * PI * (200.0 + 150.0 * c as f64) * t).sin()
                + 0.4 * (2.0 * PI * 6000.0 * t).sin();
            let v: T = (0.9 * v).convert_to();
            v
        })
    }

    /// The same signal as audio.
    fn chunk_test_signal<T: StandardSample>(channels: usize, n: usize) -> AudioSamples<'static, T> {
        let data = chunk_test_data::<T>(channels, n);
        if channels == 1 {
            AudioSamples::new_mono(data.row(0).to_owned(), sample_rate!(44100)).unwrap()
        } else {
            AudioSamples::new_multi_channel(data, sample_rate!(44100)).unwrap()
        }
    }

    /// Filter `whole` in chunks of `chunk` frames and check every chunk equals
    /// the same frames of `whole` filtered in one call.
    fn check_chunked_equals_whole<T: StandardSample>(channels: usize, chunk: usize) {
        let n = 1000;
        let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(5).unwrap(), 1500.0);
        let whole = chunk_test_signal::<T>(channels, n);
        let reference = whole.apply_iir_filter(&design).unwrap();
        let mut filter = MultiChannelSosFilter::from_design(
            &design,
            FS,
            NonZeroU32::new(channels as u32).unwrap(),
        )
        .unwrap();

        for pass in 0..2 {
            for start in (0..n).step_by(chunk) {
                let end = (start + chunk).min(n);
                let input = whole.slice_samples(start..end).unwrap();
                let out = if start % (2 * chunk) == 0 {
                    filter.process(&input).unwrap()
                } else {
                    let mut c = input.into_owned();
                    filter.process_in_place(&mut c).unwrap();
                    c
                };
                let expected = reference.slice_samples(start..end).unwrap();
                assert_eq!(out.num_channels(), expected.num_channels());
                assert!(
                    out.to_interleaved_vec() == expected.to_interleaved_vec(),
                    "{} x{channels}, chunk {chunk}, pass {pass}, frames {start}..{end}",
                    std::any::type_name::<T>()
                );
            }
            // After a reset the second pass must repeat the first.
            filter.reset();
        }
    }

    #[test]
    fn test_multichannel_sos_chunked_equals_whole() {
        for channels in [1, 2, 3, 5] {
            for chunk in [1, 37, 256, 1000] {
                check_chunked_equals_whole::<u8>(channels, chunk);
                check_chunked_equals_whole::<i16>(channels, chunk);
                check_chunked_equals_whole::<crate::I24>(channels, chunk);
                check_chunked_equals_whole::<i32>(channels, chunk);
                check_chunked_equals_whole::<f32>(channels, chunk);
                check_chunked_equals_whole::<f64>(channels, chunk);
            }
        }
    }

    /// Multi-channel audio whose samples are not one contiguous block is
    /// filtered the same as contiguous audio.
    #[test]
    fn test_multichannel_sos_non_contiguous() {
        let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1500.0);
        let whole = chunk_test_signal::<f32>(2, 500);
        let reference = whole.apply_iir_filter(&design).unwrap();

        // Column-major storage: each channel's samples are strided.
        let data = chunk_test_data::<f32>(2, 500);
        let mut fortran = ndarray::Array2::<f32>::zeros(ndarray::ShapeBuilder::f(data.raw_dim()));
        fortran.assign(&data);
        let mut audio = AudioSamples::new_multi_channel(fortran, sample_rate!(44100)).unwrap();
        assert!(audio.as_multi_channel().unwrap().as_slice().is_none());

        let mut filter =
            MultiChannelSosFilter::from_design(&design, FS, NonZeroU32::new(2).unwrap()).unwrap();
        filter.process_in_place(&mut audio).unwrap();
        assert!(audio.to_interleaved_vec() == reference.to_interleaved_vec());
    }

    /// A chunk with another channel count is an error that leaves the chunk
    /// and the filter state unchanged.
    #[test]
    fn test_multichannel_sos_channel_mismatch() {
        let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 1500.0);
        let mut filter =
            MultiChannelSosFilter::from_design(&design, FS, NonZeroU32::new(2).unwrap()).unwrap();
        let stereo = chunk_test_signal::<f32>(2, 300);
        let mut fresh = filter.clone();
        let expected = fresh.process(&stereo).unwrap();

        for channels in [1, 3] {
            let original = chunk_test_signal::<f32>(channels, 300);
            let mut chunk = original.clone();
            let err = filter.process_in_place(&mut chunk).unwrap_err();
            assert!(matches!(
                err,
                AudioSampleError::Layout(LayoutError::DimensionMismatch { .. })
            ));
            assert!(chunk.to_interleaved_vec() == original.to_interleaved_vec());
            assert!(filter.process(&original).is_err());
        }
        // The state is still the initial one.
        assert!(
            filter.process(&stereo).unwrap().to_interleaved_vec() == expected.to_interleaved_vec()
        );
    }

    #[test]
    fn test_multichannel_sos_invalid_coefficients() {
        let two = NonZeroU32::new(2).unwrap();
        assert!(MultiChannelSosFilter::new(&[], two).is_err());
        assert!(MultiChannelSosFilter::new(&[[1.0, 0.0, 0.0, 0.0, 0.0, 0.0]], two).is_err());
        assert!(MultiChannelSosFilter::new(&[[f64::NAN, 0.0, 0.0, 1.0, 0.0, 0.0]], two).is_err());
        let non_biquad = SosFilter::new(vec![IirFilter::new(vec![1.0; 4], vec![1.0])]);
        assert!(MultiChannelSosFilter::from_sos_filter(&non_biquad, two).is_err());
    }

    /// Zero phase: a symmetric input stays symmetric after filtfilt, and the
    /// cross-correlation peak with the input is at lag 0. Contrast with the
    /// single-pass filter, which group-delays the signal (peak at lag > 0).
    #[test]
    fn test_filtfilt_zero_phase_symmetry() {
        let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 2000.0);

        // Symmetric input: a centred triangular burst on a zero background.
        let n = 401usize;
        let center = n / 2;
        let mut sig = vec![0.0f64; n];
        for (i, s) in sig.iter_mut().enumerate() {
            let d = (i as isize - center as isize).abs();
            if d <= 20 {
                *s = 20.0 - d as f64;
            }
        }
        // sig is exactly symmetric about `center`.

        // --- filtfilt: must remain symmetric ---
        let samples = NonEmptyVec::new(sig.iter().map(|&v| v as f32).collect()).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));
        audio.filtfilt_in_place(&design).unwrap();
        let ff: Vec<f64> = audio
            .as_slice()
            .unwrap()
            .iter()
            .map(|&v| v as f64)
            .collect();

        // Symmetry: ff[center - k] ≈ ff[center + k].
        let mut max_asym = 0.0f64;
        for k in 0..=center.min(n - 1 - center) {
            max_asym = max_asym.max((ff[center - k] - ff[center + k]).abs());
        }
        let peak = ff.iter().cloned().fold(0.0f64, |a, b| a.max(b.abs()));
        assert!(
            max_asym < 1e-4 * peak.max(1e-9),
            "filtfilt broke symmetry: max_asym={max_asym}, peak={peak}"
        );

        // Cross-correlation peak between input and filtfilt output at lag 0.
        let best_lag_ff = best_xcorr_lag(&sig, &ff, 40);
        assert_eq!(best_lag_ff, 0, "filtfilt should have zero group delay");

        // --- single-pass: DOES delay (peak at positive lag) ---
        let samples2 = NonEmptyVec::new(sig.iter().map(|&v| v as f32).collect()).unwrap();
        let mut audio2: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples2, sample_rate!(44100));
        audio2.apply_iir_filter_in_place(&design).unwrap();
        let sp: Vec<f64> = audio2
            .as_slice()
            .unwrap()
            .iter()
            .map(|&v| v as f64)
            .collect();
        let best_lag_sp = best_xcorr_lag(&sig, &sp, 40);
        assert!(
            best_lag_sp > 0,
            "single-pass filter should be group-delayed, got lag {best_lag_sp}"
        );
    }

    /// Magnitude: the effective filtfilt magnitude is the SQUARE of the
    /// single-pass magnitude (≈ 2x the single-pass attenuation in dB), at both
    /// a passband and a stopband frequency.
    #[test]
    fn test_filtfilt_magnitude_is_squared() {
        let design = IirFilterDesign::butterworth_lowpass(NonZeroUsize::new(4).unwrap(), 2000.0);
        let sos = SosFilter::from_design(&design, FS).unwrap();

        // Pass a pure tone through filtfilt and measure the steady-state
        // amplitude ratio; compare to the squared single-pass |H|.
        for &freq in &[500.0f64, 6000.0] {
            let n = 8192usize;
            let sig: Vec<f64> = (0..n)
                .map(|i| (2.0 * PI * freq * (i as f64) / FS).sin())
                .collect();

            let samples = NonEmptyVec::new(sig.iter().map(|&v| v as f32).collect()).unwrap();
            let mut audio: AudioSamples<'_, f32> =
                AudioSamples::from_mono_vec(samples, sample_rate!(44100));
            audio.filtfilt_in_place(&design).unwrap();
            let out: Vec<f64> = audio
                .as_slice()
                .unwrap()
                .iter()
                .map(|&v| v as f64)
                .collect();

            // Steady-state amplitude over the central region (avoid any edges).
            let lo = n / 4;
            let hi = 3 * n / 4;
            let amp_out = out[lo..hi]
                .iter()
                .cloned()
                .fold(0.0f64, |a, b| a.max(b.abs()));
            let measured_db = db(amp_out); // input amplitude is 1.0

            // Single-pass magnitude (linear) -> squared -> dB.
            let (m, _) = sos.frequency_response(&[freq], FS);
            let single_db = db(m[0]);
            let expected_db = 2.0 * single_db;

            assert!(
                (measured_db - expected_db).abs() < 1.0,
                "freq {freq}: filtfilt {measured_db:.2} dB vs expected square {expected_db:.2} dB (single {single_db:.2})"
            );
        }
    }

    /// Cross-correlation lag (in `-max_lag..=max_lag`) at which `b` best aligns
    /// with `a`; positive lag means `b` is delayed relative to `a`.
    fn best_xcorr_lag(a: &[f64], b: &[f64], max_lag: isize) -> isize {
        let n = a.len() as isize;
        let mut best_lag = 0isize;
        let mut best_val = f64::NEG_INFINITY;
        for lag in -max_lag..=max_lag {
            let mut acc = 0.0;
            // j = i + lag: positive `lag` means `b` is shifted later (delayed)
            // relative to `a`, so a group-delayed `b` peaks at positive lag.
            for i in 0..n {
                let j = i + lag;
                if j >= 0 && j < n {
                    acc += a[i as usize] * b[j as usize];
                }
            }
            if acc > best_val {
                best_val = acc;
                best_lag = lag;
            }
        }
        best_lag
    }
}
