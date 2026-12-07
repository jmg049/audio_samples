//! Parametric equalisation: peak (boost or cut), shelving and pass or stop filters
//! organised into bands, as the methods of [`AudioParametricEq`]. A
//! [`ParametricEq`] holds any number of [`EqBand`]s, applied in sequence by
//! [`apply_parametric_eq`][AudioParametricEq::apply_parametric_eq]; single-band
//! methods such as [`apply_peak_filter`][AudioParametricEq::apply_peak_filter] and
//! [`apply_low_shelf`][AudioParametricEq::apply_low_shelf] need no `ParametricEq`.
//!
//! ```
//! use audio_samples::operations::types::{EqBand, ParametricEq};
//! use audio_samples::{AudioParametricEq, sample_rate, sine_wave};
//! use std::time::Duration;
//!
//! let audio = sine_wave::<f32>(1000.0, Duration::from_millis(100), sample_rate!(44100), 0.25)?;
//!
//! let mut eq = ParametricEq::new();
//! eq.add_band(EqBand::peak(1000.0, 6.0, 2.0)); // +6 dB at 1 kHz, Q 2
//! eq.add_band(EqBand::low_shelf(100.0, -2.0, 0.707)); // -2 dB below 100 Hz
//! let shaped = audio.apply_parametric_eq(&eq)?;
//! assert_eq!(shaped.samples_per_channel(), audio.samples_per_channel());
//!
//! // The peak band's gain at its centre frequency is exactly +6 dB.
//! let (mag, _phase) = audio.eq_frequency_response(&eq, &[1000.0])?;
//! assert!((20.0 * mag[0].log10() - 6.0).abs() < 0.1);
//! # Ok::<(), audio_samples::AudioSampleError>(())
//! ```
//!
//! ## How it works
//!
//! Each band is a biquad designed with the RBJ cookbook formulas and run in
//! transposed direct form II. A peak band's gain at its centre frequency is
//! exactly `gain_db`; a shelf reaches `gain_db / 2` at its corner frequency.

use num_traits::FloatConst;

use crate::operations::iir_filtering::{IirFilter, apply_sos_to_audio};
use crate::operations::traits::AudioParametricEq;
use crate::operations::types::{EqBand, EqBandType, ParametricEq, ThreeBandEqConfig};
use crate::traits::StandardSample;
use crate::utils::audio_math::db_to_amplitude as db_to_linear;
use crate::{AudioSampleResult, AudioSamples};

impl<T> AudioParametricEq for AudioSamples<'_, T>
where
    T: StandardSample,
{
    /// Applies a multi-band parametric EQ to the signal.
    ///
    /// Each enabled band in `eq` is applied in sequence using the RBJ biquad filter
    /// coefficients appropriate for its type. An optional output gain is applied after
    /// all bands. If the EQ is bypassed, the signal is returned unchanged.
    ///
    /// # Arguments
    ///
    /// - `eq` - The parametric EQ configuration. All enabled bands are validated before
    ///   processing begins.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success. The audio is modified in place.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter] if any enabled band fails validation
    /// (e.g. frequency above the Nyquist limit, Q factor ≤ 0, or gain out of range).
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, AudioParametricEq, sample_rate};
    /// use audio_samples::operations::types::{ParametricEq, EqBand};
    /// use ndarray::Array1;
    ///
    /// let data = Array1::from_elem(512, 0.5f32);
    /// let mut audio = AudioSamples::new_mono(data, sample_rate!(44100))?;
    ///
    /// let mut eq = ParametricEq::new();
    /// eq.add_band(EqBand::peak(1000.0, 3.0, 2.0));
    /// audio.apply_parametric_eq_in_place(&eq)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn apply_parametric_eq_in_place(&mut self, eq: &ParametricEq) -> AudioSampleResult<()> {
        let sample_rate = self.sample_rate_hz();
        if eq.is_bypassed() {
            return Ok(());
        }

        // Validate the EQ configuration
        let eq = eq.clone().validate(sample_rate)?;

        // Cascade every enabled band into one SOS filter and apply it in a
        // single pass over the data (identical to applying the bands one by
        // one, but each sample is read and written only once).
        let mut sos: Vec<[f64; 6]> = eq
            .bands
            .iter()
            .filter(|band| band.is_enabled())
            .map(|band| eq_band_sos(band, sample_rate))
            .collect();

        // The output gain is folded into the cascade so integer samples are
        // converted only once.
        if eq.output_gain_db != 0.0 {
            let gain = db_to_linear(eq.output_gain_db);
            match sos.first_mut() {
                Some(first) => first[..3].iter_mut().for_each(|c| *c *= gain),
                None => sos.push([gain, 0.0, 0.0, 1.0, 0.0, 0.0]),
            }
        }
        if !sos.is_empty() {
            apply_sos_to_audio(self, &sos);
        }

        Ok(())
    }

    /// Applies a single EQ band filter to the signal.
    ///
    /// Designs and applies one biquad filter for the given [`EqBand`] using RBJ cookbook
    /// formulas. All seven band types are supported: `Peak`, `LowShelf`, `HighShelf`,
    /// `LowPass`, `HighPass`, `BandPass`, and `BandStop`. Multi-channel audio is
    /// processed per channel with filter state reset between channels.
    ///
    /// If the band is disabled, the signal is returned unchanged.
    ///
    /// # Arguments
    ///
    /// - `band` - The EQ band to apply, including its type, frequency, gain, and Q factor.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success. The audio is modified in place.
    ///
    /// # Errors
    ///
    /// - [crate::AudioSampleError::Parameter] if band validation fails (frequency above Nyquist,
    ///   Q ≤ 0, or gain out of range).
    /// - [crate::AudioSampleError::Layout] if the underlying sample buffer is non-contiguous.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, AudioParametricEq, sample_rate};
    /// use audio_samples::operations::types::EqBand;
    /// use ndarray::Array1;
    ///
    /// let data = Array1::from_elem(512, 0.5f32);
    /// let mut audio = AudioSamples::new_mono(data, sample_rate!(44100))?;
    /// // Boost at 2 kHz by 4 dB with Q of 1.5
    /// audio.apply_eq_band_in_place(&EqBand::peak(2000.0, 4.0, 1.5))?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn apply_eq_band_in_place(&mut self, band: &EqBand) -> AudioSampleResult<()> {
        let sample_rate = self.sample_rate_hz();
        if !band.is_enabled() {
            return Ok(());
        }

        // Validate band parameters
        band.validate(sample_rate)?;

        // Design the RBJ biquad and run it as a transposed-direct-form-II
        // section over every channel (zero initial state per channel).
        let sos = [eq_band_sos(band, sample_rate)];
        apply_sos_to_audio(self, &sos);

        Ok(())
    }

    /// Applies a peak (bell) filter at the specified centre frequency.
    ///
    /// A peak filter boosts or cuts a band of frequencies centred around `frequency`
    /// (RBJ cookbook peaking EQ; the gain at `frequency` is exactly `gain_db`).
    /// Positive `gain_db` creates a boost (peak); negative creates a cut (dip). For a
    /// true notch (a zero of transmission) use an [`EqBand::band_stop`] band. The
    /// Q factor controls bandwidth: higher Q values produce a narrower effect.
    ///
    /// # Arguments
    ///
    /// - `frequency` - Centre frequency in Hz. Must be in `(0, Nyquist)`.
    /// - `gain_db` - Gain in dB. Positive boosts, negative cuts.
    /// - `q_factor` - Quality factor controlling bandwidth. Must be > 0.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success. The audio is modified in place.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter] if `frequency`, `gain_db`, or `q_factor`
    /// fail band validation.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, AudioParametricEq, sample_rate};
    /// use ndarray::Array1;
    ///
    /// let data = Array1::from_elem(512, 0.5f32);
    /// let mut audio = AudioSamples::new_mono(data, sample_rate!(44100))?;
    /// // Boost at 880 Hz by 6 dB with Q of 2.0
    /// audio.apply_peak_filter_in_place(880.0, 6.0, 2.0)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn apply_peak_filter_in_place(
        &mut self,
        frequency: f64,
        gain_db: f64,
        q_factor: f64,
    ) -> AudioSampleResult<()> {
        let band = EqBand::peak(frequency, gain_db, q_factor);
        self.apply_eq_band_in_place(&band)
    }

    /// Applies a low shelf filter that boosts or cuts frequencies below `frequency`.
    ///
    /// Frequencies well below the corner frequency receive `gain_db` of boost or
    /// cut, with a transition region controlled by `q_factor`; at the corner
    /// frequency itself the gain is `gain_db / 2` (RBJ cookbook shelf). The shelf
    /// levels off smoothly as frequency approaches zero.
    ///
    /// # Arguments
    ///
    /// - `frequency` - Corner (half-gain) frequency in Hz. Must be in `(0, Nyquist)`.
    /// - `gain_db` - Shelf gain in dB. Positive boosts, negative cuts.
    /// - `q_factor` - Shelf slope control. `0.707` (shelf slope `S = 1`) gives the
    ///   steepest shelf without overshoot.
    ///   Must be > 0.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success. The audio is modified in place.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter] if any parameter fails band validation.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, AudioParametricEq, sample_rate};
    /// use ndarray::Array1;
    ///
    /// let data = Array1::from_elem(512, 0.5f32);
    /// let mut audio = AudioSamples::new_mono(data, sample_rate!(44100))?;
    /// // Cut -3 dB below 200 Hz
    /// audio.apply_low_shelf_in_place(200.0, -3.0, 0.707)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn apply_low_shelf_in_place(
        &mut self,
        frequency: f64,
        gain_db: f64,
        q_factor: f64,
    ) -> AudioSampleResult<()> {
        let band = EqBand::low_shelf(frequency, gain_db, q_factor);
        self.apply_eq_band_in_place(&band)
    }

    /// Applies a high shelf filter that boosts or cuts frequencies above `frequency`.
    ///
    /// Frequencies well above the corner frequency receive `gain_db` of boost or
    /// cut, with a transition region controlled by `q_factor`; at the corner
    /// frequency itself the gain is `gain_db / 2` (RBJ cookbook shelf). The shelf
    /// levels off smoothly as frequency approaches the Nyquist limit.
    ///
    /// # Arguments
    ///
    /// - `frequency` - Corner (half-gain) frequency in Hz. Must be in `(0, Nyquist)`.
    /// - `gain_db` - Shelf gain in dB. Positive boosts, negative cuts.
    /// - `q_factor` - Shelf slope control. `0.707` (shelf slope `S = 1`) gives the
    ///   steepest shelf without overshoot.
    ///   Must be > 0.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success. The audio is modified in place.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter] if any parameter fails band validation.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, AudioParametricEq, sample_rate};
    /// use ndarray::Array1;
    ///
    /// let data = Array1::from_elem(512, 0.5f32);
    /// let mut audio = AudioSamples::new_mono(data, sample_rate!(44100))?;
    /// // Boost +4 dB above 8 kHz
    /// audio.apply_high_shelf_in_place(8000.0, 4.0, 0.707)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn apply_high_shelf_in_place(
        &mut self,
        frequency: f64,
        gain_db: f64,
        q_factor: f64,
    ) -> AudioSampleResult<()> {
        let band = EqBand::high_shelf(frequency, gain_db, q_factor);
        self.apply_eq_band_in_place(&band)
    }

    /// Applies a three-band EQ (low shelf, mid peak, high shelf) in a single call.
    ///
    /// Constructs a [`ParametricEq`] with three bands and applies it:
    /// - A low shelf affecting frequencies below `low_freq`.
    /// - A peak filter centred at `mid_freq`.
    /// - A high shelf affecting frequencies above `high_freq`.
    ///
    /// This mirrors the EQ section found on most mixers and channel strips.
    ///
    /// # Arguments
    ///
    /// - `config` - Three-band EQ parameters (low/mid/high frequencies and gains,
    ///   plus the mid Q). Use [`ThreeBandEqConfig::new`] or the
    ///   [`ThreeBandEqConfig::flat`] preset.
    ///
    /// # Returns
    ///
    /// `Ok(())` on success. The audio is modified in place.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter] if the configuration fails
    /// [`ThreeBandEqConfig::validate`] or if any band's frequency exceeds Nyquist.
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, AudioParametricEq, sample_rate};
    /// use audio_samples::operations::types::ThreeBandEqConfig;
    /// use ndarray::Array1;
    ///
    /// let data = Array1::from_elem(512, 0.5f32);
    /// let mut audio = AudioSamples::new_mono(data, sample_rate!(44100))?;
    /// // Low shelf -2 dB at 200 Hz, mid peak +3 dB at 1 kHz (Q=2), high shelf +1 dB at 4 kHz
    /// let config = ThreeBandEqConfig::new(200.0, -2.0, 1000.0, 3.0, 2.0, 4000.0, 1.0);
    /// audio.apply_three_band_eq_in_place(&config)?;
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn apply_three_band_eq_in_place(
        &mut self,
        config: &ThreeBandEqConfig,
    ) -> AudioSampleResult<()> {
        config.validate()?;
        let eq = ParametricEq::three_band(
            config.low_freq,
            config.low_gain,
            config.mid_freq,
            config.mid_gain,
            config.mid_q,
            config.high_freq,
            config.high_gain,
        );
        self.apply_parametric_eq_in_place(&eq)
    }

    /// Computes the combined magnitude and phase response of a parametric EQ.
    ///
    /// Evaluates each enabled band's biquad filter at every frequency in `frequencies`
    /// and combines the results: magnitudes are multiplied and phases are summed. The
    /// EQ's output gain is applied to the combined magnitude. Disabled bands are skipped.
    ///
    /// This method does not modify the audio signal; it is purely analytical.
    ///
    /// # Arguments
    ///
    /// - `eq` - The parametric EQ whose frequency response to compute.
    /// - `frequencies` - Frequencies in Hz at which to evaluate the response. An empty
    ///   slice returns empty vectors.
    ///
    /// # Returns
    ///
    /// A tuple `(magnitudes, phases)` where:
    /// - `magnitudes` - Linear magnitude response at each frequency (1.0 = unity gain).
    /// - `phases` - Phase response in radians at each frequency.
    ///
    /// Both vectors have the same length as `frequencies`.
    ///
    /// # Errors
    ///
    /// Returns [crate::AudioSampleError::Parameter] if any enabled band fails to design
    /// a filter (e.g. frequency above the Nyquist limit).
    ///
    /// # Example
    ///
    /// ```
    /// use audio_samples::{AudioSamples, AudioParametricEq, sample_rate};
    /// use audio_samples::operations::types::{ParametricEq, EqBand};
    /// use ndarray::Array1;
    ///
    /// let audio = AudioSamples::new_mono(
    ///     Array1::from_elem(512, 0.5f32), sample_rate!(44100),
    /// )?;
    ///
    /// let mut eq = ParametricEq::new();
    /// eq.add_band(EqBand::peak(1000.0, 6.0, 2.0));
    ///
    /// let freqs = [100.0_f64, 500.0, 1000.0, 5000.0];
    /// let (magnitudes, phases) = audio.eq_frequency_response(&eq, &freqs)?;
    /// assert_eq!(magnitudes.len(), 4);
    /// // At the peak frequency, magnitude should be boosted above unity
    /// assert!(magnitudes[2] > 1.0);
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    #[inline]
    fn eq_frequency_response(
        &self,
        eq: &ParametricEq,
        frequencies: &[f64],
    ) -> AudioSampleResult<(Vec<f64>, Vec<f64>)> {
        let mut combined_magnitude = vec![1.0; frequencies.len()];
        let mut combined_phase = vec![0.0; frequencies.len()];
        let sample_rate = self.sample_rate().get();
        for band in &eq.bands {
            if !band.is_enabled() {
                continue;
            }

            let (b_coeffs, a_coeffs) = design_eq_band_filter(band, f64::from(sample_rate));
            let filter = IirFilter::new(b_coeffs, a_coeffs);
            let (magnitude, phase) = filter.frequency_response(frequencies, f64::from(sample_rate));

            // Combine responses (multiply magnitudes, add phases)
            for i in 0..frequencies.len() {
                combined_magnitude[i] *= magnitude[i];
                combined_phase[i] += phase[i];
            }
        }

        // Apply output gain
        if eq.output_gain_db != 0.0 {
            let output_gain_linear = db_to_linear(eq.output_gain_db);
            for magnitude in &mut combined_magnitude {
                *magnitude *= output_gain_linear;
            }
        }

        Ok((combined_magnitude, combined_phase))
    }
}

/// RBJ biquad for `band` as an SOS row `[b0, b1, b2, 1, a1, a2]`.
fn eq_band_sos(band: &EqBand, sample_rate: f64) -> [f64; 6] {
    let (b, a) = design_eq_band_filter(band, sample_rate);
    [b[0], b[1], b[2], a[0], a[1], a[2]]
}

/// Design a filter for a parametric EQ band.
pub(crate) fn design_eq_band_filter(band: &EqBand, sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    match band.band_type {
        EqBandType::Peak => {
            design_peak_filter(band.frequency, band.gain_db, band.q_factor, sample_rate)
        }
        EqBandType::LowShelf => {
            design_low_shelf_filter(band.frequency, band.gain_db, band.q_factor, sample_rate)
        }
        EqBandType::HighShelf => {
            design_high_shelf_filter(band.frequency, band.gain_db, band.q_factor, sample_rate)
        }
        EqBandType::LowPass => design_lowpass_filter(band.frequency, band.q_factor, sample_rate),
        EqBandType::HighPass => design_highpass_filter(band.frequency, band.q_factor, sample_rate),
        EqBandType::BandPass => design_bandpass_filter(band.frequency, band.q_factor, sample_rate),
        EqBandType::BandStop => design_bandstop_filter(band.frequency, band.q_factor, sample_rate),
    }
}

/// Design a peaking (bell) filter using the RBJ (Robert Bristow-Johnson) cookbook formulas.
fn design_peak_filter(
    frequency: f64,
    gain_db: f64,
    q_factor: f64,
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>) {
    let a = 10.0f64.powf(gain_db / 40.0); // sqrt of linear gain
    let omega = 2.0 * std::f64::consts::PI * frequency / sample_rate;
    let (sin_omega, cos_omega) = omega.sin_cos();
    let alpha = sin_omega / (2.0 * q_factor);

    // RBJ peak filter coefficients
    let b0 = 1.0 + alpha * a;
    let b1 = -2.0 * cos_omega;
    let b2 = 1.0 - alpha * a;
    let a0 = 1.0 + alpha / a;
    let a1 = -2.0 * cos_omega;
    let a2 = 1.0 - alpha / a;

    // Normalize by a0
    let b_coeffs = vec![b0 / a0, b1 / a0, b2 / a0];
    let a_coeffs = vec![1.0, a1 / a0, a2 / a0];

    (b_coeffs, a_coeffs)
}

/// Design a low shelf filter using the RBJ cookbook formulas.
fn design_low_shelf_filter(
    frequency: f64,
    gain_db: f64,
    q_factor: f64,
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>) {
    let a = 10.0f64.powf(gain_db / 40.0); // sqrt of linear gain
    let omega = 2.0 * std::f64::consts::PI * frequency / sample_rate;
    let (sin_omega, cos_omega) = omega.sin_cos();
    let alpha = sin_omega / (2.0 * q_factor);
    // RBJ cookbook: 2·sqrt(A)·alpha.
    let sqrt_2a = 2.0 * a.sqrt();

    // RBJ low shelf filter coefficients
    let b0 = a * ((a - 1.0).mul_add(-cos_omega, a + 1.0) + sqrt_2a * alpha);
    let b1 = 2.0 * a * (a + 1.0).mul_add(-cos_omega, a - 1.0);
    let b2 = a * ((a - 1.0).mul_add(-cos_omega, a + 1.0) - sqrt_2a * alpha);
    let a0 = (a - 1.0).mul_add(cos_omega, a + 1.0) + sqrt_2a * alpha;
    let a1 = -2.0 * (a + 1.0).mul_add(cos_omega, a - 1.0);
    let a2 = (a - 1.0).mul_add(cos_omega, a + 1.0) - sqrt_2a * alpha;

    // Normalize by a0
    let b_coeffs = vec![b0 / a0, b1 / a0, b2 / a0];
    let a_coeffs = vec![1.0, a1 / a0, a2 / a0];

    (b_coeffs, a_coeffs)
}

/// Design a high shelf filter using the RBJ cookbook formulas.
fn design_high_shelf_filter(
    frequency: f64,
    gain_db: f64,
    q_factor: f64,
    sample_rate: f64,
) -> (Vec<f64>, Vec<f64>) {
    let a = 10.0f64.powf(gain_db / 40.0); // sqrt of linear gain
    let omega = 2.0 * f64::PI() * frequency / sample_rate;
    let (sin_omega, cos_omega) = omega.sin_cos();
    let alpha = sin_omega / (2.0 * q_factor);
    // RBJ cookbook: 2·sqrt(A)·alpha.
    let sqrt_2a = 2.0 * a.sqrt();

    // RBJ high shelf filter coefficients
    let b0 = a * ((a - 1.0).mul_add(cos_omega, a + 1.0) + sqrt_2a * alpha);
    let b1 = -2.0 * a * (a + 1.0).mul_add(cos_omega, a - 1.0);
    let b2 = a * ((a - 1.0).mul_add(cos_omega, a + 1.0) - sqrt_2a * alpha);
    let a0 = (a - 1.0).mul_add(-cos_omega, a + 1.0) + sqrt_2a * alpha;
    let a1 = 2.0 * (a + 1.0).mul_add(-cos_omega, a - 1.0);
    let a2 = (a - 1.0).mul_add(-cos_omega, a + 1.0) - sqrt_2a * alpha;

    // Normalize by a0
    let b_coeffs = vec![b0 / a0, b1 / a0, b2 / a0];
    let a_coeffs = vec![1.0, a1 / a0, a2 / a0];

    (b_coeffs, a_coeffs)
}

/// Design a low-pass filter using the RBJ cookbook formulas.
fn design_lowpass_filter(frequency: f64, q_factor: f64, sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let omega = 2.0 * std::f64::consts::PI * frequency / sample_rate;
    let (sin_omega, cos_omega) = omega.sin_cos();
    let alpha = sin_omega / (2.0 * q_factor);

    // RBJ low-pass filter coefficients
    let b0 = (1.0 - cos_omega) / 2.0;
    let b1 = 1.0 - cos_omega;
    let b2 = (1.0 - cos_omega) / 2.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_omega;
    let a2 = 1.0 - alpha;

    // Normalize by a0
    let b_coeffs = vec![b0 / a0, b1 / a0, b2 / a0];
    let a_coeffs = vec![1.0, a1 / a0, a2 / a0];

    (b_coeffs, a_coeffs)
}

/// Design a high-pass filter using the RBJ cookbook formulas.
fn design_highpass_filter(frequency: f64, q_factor: f64, sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let omega = 2.0 * std::f64::consts::PI * frequency / sample_rate;
    let (sin_omega, cos_omega) = omega.sin_cos();
    let alpha = sin_omega / (2.0 * q_factor);

    // RBJ high-pass filter coefficients
    let b0 = f64::midpoint(1.0, cos_omega);
    let b1 = -(1.0 + cos_omega);
    let b2 = f64::midpoint(1.0, cos_omega);
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_omega;
    let a2 = 1.0 - alpha;

    // Normalize by a0
    let b_coeffs = vec![b0 / a0, b1 / a0, b2 / a0];
    let a_coeffs = vec![1.0, a1 / a0, a2 / a0];

    (b_coeffs, a_coeffs)
}

/// Design a band-pass filter using the RBJ cookbook formulas.
fn design_bandpass_filter(frequency: f64, q_factor: f64, sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let omega = 2.0 * f64::PI() * frequency / sample_rate;
    let (sin_omega, cos_omega) = omega.sin_cos();

    let alpha = sin_omega / (2.0 * q_factor);

    // RBJ band-pass filter coefficients
    let b0 = alpha;
    let b1 = 0.0;
    let b2 = -alpha;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_omega;
    let a2 = 1.0 - alpha;

    // Normalize by a0
    let b_coeffs = vec![b0 / a0, b1 / a0, b2 / a0];
    let a_coeffs = vec![1.0, a1 / a0, a2 / a0];

    (b_coeffs, a_coeffs)
}

/// Design a band-stop (notch) filter using the RBJ cookbook formulas.
fn design_bandstop_filter(frequency: f64, q_factor: f64, sample_rate: f64) -> (Vec<f64>, Vec<f64>) {
    let omega = 2.0 * std::f64::consts::PI * frequency / sample_rate;
    let (sin_omega, cos_omega) = omega.sin_cos();

    let alpha = sin_omega / (2.0 * q_factor);

    // RBJ band-stop filter coefficients
    let b0 = 1.0;
    let b1 = -2.0 * cos_omega;
    let b2 = 1.0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos_omega;
    let a2 = 1.0 - alpha;

    // Normalize by a0
    let b_coeffs = vec![b0 / a0, b1 / a0, b2 / a0];
    let a_coeffs = vec![1.0, a1 / a0, a2 / a0];

    (b_coeffs, a_coeffs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::operations::traits::AudioParametricEq;
    use crate::sample_rate;
    use crate::utils::audio_math::amplitude_to_db as linear_to_db;
    use non_empty_slice::{NonEmptyVec, non_empty_vec};
    use std::f64::consts::PI;

    #[test]
    fn test_apply_eq_band_multichannel_matches_per_channel_mono() {
        // The multi-channel apply_eq_band branch must filter each channel
        // independently, identically to applying the band to that channel on
        // its own (a flattened all-channels buffer would index out of
        // bounds).
        let sr = 44100.0;
        let n = 256usize;
        let ch0: Vec<f32> = (0..n)
            .map(|i| (2.0 * PI * 440.0 * (i as f64 / sr)).sin() as f32)
            .collect();
        let ch1: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 880.0 * (i as f64 / sr)).sin() as f32)
            .collect();

        let stereo_arr =
            ndarray::Array2::from_shape_fn((2, n), |(c, i)| if c == 0 { ch0[i] } else { ch1[i] });
        let mut stereo = AudioSamples::new_multi_channel(stereo_arr, sample_rate!(44100)).unwrap();

        let band = EqBand::peak(880.0, 6.0, 2.0);
        // Must not panic.
        stereo.apply_eq_band_in_place(&band).unwrap();

        // Reference: filter each channel as an independent mono signal.
        let mut mono0: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(NonEmptyVec::new(ch0).unwrap(), sample_rate!(44100));
        let mut mono1: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(NonEmptyVec::new(ch1).unwrap(), sample_rate!(44100));
        mono0.apply_eq_band_in_place(&band).unwrap();
        mono1.apply_eq_band_in_place(&band).unwrap();

        let out = stereo.as_multi_channel().unwrap();
        let r0 = mono0.as_slice().unwrap();
        let r1 = mono1.as_slice().unwrap();
        for i in 0..n {
            assert!((out[(0, i)] - r0[i]).abs() < 1e-6, "ch0 sample {i}");
            assert!((out[(1, i)] - r1[i]).abs() < 1e-6, "ch1 sample {i}");
        }
    }

    #[test]
    fn test_peak_filter() {
        // Create a test signal with multiple frequency components
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Mix of frequencies: 440Hz, 880Hz, 1760Hz
            let value = (2.0 * PI * 440.0 * t).sin()
                + (2.0 * PI * 880.0 * t).sin()
                + (2.0 * PI * 1760.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply peak filter at 880Hz with +6dB gain
        let result = audio.apply_peak_filter_in_place(880.0, 6.0, 2.0);
        assert!(result.is_ok());
    }

    #[test]
    fn test_low_shelf_filter() {
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Mix of low and high frequencies
            let value = (2.0 * PI * 100.0 * t).sin()
                + (2.0 * PI * 1000.0 * t).sin()
                + (2.0 * PI * 5000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply low shelf filter at 500Hz with -3dB gain
        let result = audio.apply_low_shelf_in_place(500.0, -3.0, 0.707);
        assert!(result.is_ok());
    }

    #[test]
    fn test_high_shelf_filter() {
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Mix of low and high frequencies
            let value = (2.0 * PI * 100.0 * t).sin()
                + (2.0 * PI * 1000.0 * t).sin()
                + (2.0 * PI * 5000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply high shelf filter at 2000Hz with +4dB gain
        let result = audio.apply_high_shelf_in_place(2000.0, 4.0, 0.707);
        assert!(result.is_ok());

        // High frequencies should be boosted
    }

    #[test]
    fn test_three_band_eq() {
        let sample_rate = 44100.0;
        let duration = 0.1;
        let samples_count = (sample_rate * duration) as usize;

        let mut samples = Vec::new();
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            // Wide frequency range
            let value = (2.0 * PI * 100.0 * t).sin()
                + (2.0 * PI * 1000.0 * t).sin()
                + (2.0 * PI * 5000.0 * t).sin();
            samples.push(value as f32);
        }
        let samples = NonEmptyVec::new(samples).unwrap();
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(samples, sample_rate!(44100));

        // Apply 3-band EQ: low shelf at 200Hz (-2dB), mid peak at 1kHz (+3dB), high shelf at 4kHz (+1dB)
        let config = ThreeBandEqConfig::new(200.0, -2.0, 1000.0, 3.0, 2.0, 4000.0, 1.0);
        let result = audio.apply_three_band_eq_in_place(&config);
        assert!(result.is_ok());

        // Should apply all three bands
    }

    #[test]
    fn test_three_band_eq_config_validate_rejects_bad_input() {
        // Non-positive frequency.
        assert!(
            ThreeBandEqConfig::new(0.0, 0.0, 1000.0, 0.0, 1.0, 4000.0, 0.0)
                .validate()
                .is_err()
        );
        // Mis-ordered frequencies (mid below low).
        assert!(
            ThreeBandEqConfig::new(2000.0, 0.0, 1000.0, 0.0, 1.0, 4000.0, 0.0)
                .validate()
                .is_err()
        );
        // Non-positive mid Q.
        assert!(
            ThreeBandEqConfig::new(200.0, 0.0, 1000.0, 0.0, 0.0, 4000.0, 0.0)
                .validate()
                .is_err()
        );
        // A valid config passes.
        assert!(ThreeBandEqConfig::flat().validate().is_ok());
    }

    #[test]
    fn test_parametric_eq_configuration() {
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(non_empty_vec![1.0f32, 0.0, -1.0], sample_rate!(44100));

        let mut eq = ParametricEq::new();
        eq.add_band(EqBand::peak(1000.0, 3.0, 2.0));
        eq.add_band(EqBand::low_shelf(100.0, -2.0, 0.707));
        eq.set_output_gain(1.0);

        let result = audio.apply_parametric_eq_in_place(&eq);
        assert!(result.is_ok());

        // Check EQ configuration
        assert_eq!(eq.band_count(), 2);
        assert_eq!(eq.output_gain_db, 1.0);
        assert!(!eq.is_bypassed());
    }

    #[test]
    fn test_eq_band_validation() {
        let sample_rate = 44100.0;

        // Test valid band
        let valid_band = EqBand::peak(1000.0, 3.0, 2.0);
        assert!(valid_band.validate(sample_rate).is_ok());

        // Test invalid frequency (too high)
        let invalid_band = EqBand::peak(sample_rate, 3.0, 2.0);
        assert!(invalid_band.validate(sample_rate).is_err());

        // Test invalid Q factor
        let invalid_band = EqBand::peak(1000.0, 3.0, 0.0);
        assert!(invalid_band.validate(sample_rate).is_err());

        // Test extreme gain
        let extreme_band = EqBand::peak(1000.0, 50.0, 2.0);
        assert!(extreme_band.validate(sample_rate).is_err());
    }

    #[test]
    fn test_eq_band_enable_disable() {
        let mut band = EqBand::peak(1000.0, 3.0, 2.0);

        assert!(band.is_enabled());

        band.set_enabled(false);
        assert!(!band.is_enabled());

        band.set_enabled(true);
        assert!(band.is_enabled());
    }

    #[test]
    fn test_parametric_eq_bypass() {
        let mut audio: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(non_empty_vec![1.0f32, 0.5, -0.5], sample_rate!(44100));
        let original_samples = audio.data().clone();

        let mut eq = ParametricEq::new();
        eq.add_band(EqBand::peak(1000.0, 10.0, 2.0)); // Large gain
        eq.set_bypassed(true);

        let result = audio.apply_parametric_eq_in_place(&eq);
        assert!(result.is_ok());

        // Audio should be unchanged when bypassed
        match (audio.data(), &original_samples) {
            (crate::AudioData::Mono(new), crate::AudioData::Mono(orig)) => {
                assert_eq!(new, orig);
            }
            _ => panic!("Expected mono audio"),
        }
    }

    #[test]
    fn test_db_linear_conversion() {
        assert!((db_to_linear(0.0_f64) - 1.0).abs() < 1e-10);
        assert!((db_to_linear(20.0_f64) - 10.0).abs() < 1e-10);
        assert!((db_to_linear(-20.0_f64) - 0.1).abs() < 1e-10);

        assert!((linear_to_db(1.0_f64) - 0.0).abs() < 1e-10);
        assert!((linear_to_db(10.0_f64) - 20.0).abs() < 1e-10);
        assert!((linear_to_db(0.1_f64) - (-20.0)).abs() < 1e-10);
    }

    /// `design_peak_filter` must use base `10.0` for the intermediate gain
    /// `A = 10^(g/40)`. Verify the recovered `A` matches that base. We recover `A` from
    /// the un-normalised RBJ coefficients:
    ///   b0 = 1 + alpha*A,  a0 = 1 + alpha/A
    /// Re-deriving alpha and A from the *normalised* returned coefficients is
    /// awkward, so we instead assert against the closed form by reconstructing
    /// the un-normalised values via the known omega/alpha for the test inputs.
    #[test]
    fn test_peak_filter_gain_base_is_10() {
        let frequency = 1000.0_f64;
        let gain_db = 12.0_f64;
        let q_factor = 1.0_f64;
        let sample_rate = 48000.0_f64;

        let expected_a = 10.0_f64.powf(gain_db / 40.0);
        // A nearby base gives a measurably different A, so the check below can
        // tell the two apart.
        let near_a = 10.04_f64.powf(gain_db / 40.0);
        assert!(
            (expected_a - near_a).abs() > 1e-4,
            "test premise: bases 10 and 10.04 must give measurably different A"
        );

        let (b, a) = design_peak_filter(frequency, gain_db, q_factor, sample_rate);

        // Recompute omega/alpha exactly as the function does.
        let omega = 2.0 * PI * frequency / sample_rate;
        let (sin_omega, cos_omega) = omega.sin_cos();
        let alpha = sin_omega / (2.0 * q_factor);

        // Returned coeffs are normalised by a0_unnorm = 1 + alpha/A.
        // a[1] = -2*cos_omega / a0_unnorm  =>  a0_unnorm = -2*cos_omega / a[1].
        let a0_unnorm = -2.0 * cos_omega / a[1];
        let recovered_a = alpha / (a0_unnorm - 1.0);

        assert!(
            (recovered_a - expected_a).abs() < 1e-9,
            "recovered A = {recovered_a}, expected {expected_a} (10.0 base)"
        );

        // Sanity: b0 = (1 + alpha*A) / a0_unnorm.
        let expected_b0 = (1.0 + alpha * expected_a) / a0_unnorm;
        assert!((b[0] - expected_b0).abs() < 1e-9);
    }

    #[test]
    fn test_five_band_eq() {
        let eq = ParametricEq::five_band();
        assert_eq!(eq.band_count(), 5);

        // Check default frequencies
        assert_eq!(eq.get_band(0).unwrap().frequency, 100.0);
        assert_eq!(eq.get_band(1).unwrap().frequency, 300.0);
        assert_eq!(eq.get_band(2).unwrap().frequency, 1000.0);
        assert_eq!(eq.get_band(3).unwrap().frequency, 3000.0);
        assert_eq!(eq.get_band(4).unwrap().frequency, 8000.0);
    }

    #[test]
    fn test_apply_peak_filter_dual_variant() {
        let sample_rate = 44100.0;
        let samples_count = 1024;
        let mut samples = Vec::with_capacity(samples_count);
        for i in 0..samples_count {
            let t = i as f64 / sample_rate;
            samples.push((2.0 * PI * 880.0 * t).sin() as f32);
        }
        let original: AudioSamples<'_, f32> = AudioSamples::from_mono_vec(
            NonEmptyVec::new(samples.clone()).unwrap(),
            sample_rate!(44100),
        );

        // Non-mutating: returns a new copy, leaves `original` unchanged.
        let filtered = original.apply_peak_filter(880.0, 6.0, 2.0).unwrap();

        // In-place on a clone produces an equal result.
        let mut in_place = original.clone();
        in_place
            .apply_peak_filter_in_place(880.0, 6.0, 2.0)
            .unwrap();

        assert_eq!(
            filtered.as_slice().unwrap(),
            in_place.as_slice().unwrap(),
            "non-mutating and in-place variants must produce equal results"
        );

        // The original is untouched by the non-mutating call.
        let pristine: AudioSamples<'_, f32> =
            AudioSamples::from_mono_vec(NonEmptyVec::new(samples).unwrap(), sample_rate!(44100));
        assert_eq!(
            original.as_slice().unwrap(),
            pristine.as_slice().unwrap(),
            "non-mutating variant must not modify the original"
        );
    }
}
