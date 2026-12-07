//! Beat tracking on a fixed tempo grid: [`AudioBeatTracking`] and its helpers.
//!
//! [`AudioBeatTracking::detect_beats`] places a rigid beat grid at a tempo you
//! give it, anchored at the strongest onset, and
//! [`AudioBeatTracking::estimate_tempo`] estimates a tempo by autocorrelation of
//! the onset envelope. For tempo estimation and dynamic-programming beat
//! tracking that follows the onsets, use
//! [`AudioRhythm::beat_track`](crate::AudioRhythm::beat_track) (see
//! [Choosing between overlapping APIs](crate::operations#choosing-between-overlapping-apis)).
//! [`track_beats_core`] runs the grid placement on an onset envelope you have
//! already computed.
//!
//! ```
//! use audio_samples::operations::beat::track_beats_core;
//! use non_empty_slice::NonEmptyVec;
//! use std::num::NonZeroUsize;
//! use audio_samples::nzu;
//!
//! // An onset envelope with a spike every beat at 120 BPM
//! // (hop 512 at 44.1 kHz: 43.07 frames per beat), starting at frame 10.
//! let ibi = 60.0 * 44100.0 / (120.0 * 512.0);
//! let mut env = vec![0.0f64; 300];
//! for k in 0..7 {
//!     env[(10.0 + k as f64 * ibi).round() as usize] = 1.0;
//! }
//! let onset = NonEmptyVec::new(env)?;
//!
//! let beats = track_beats_core(&onset, 120.0, 44100.0, nzu!(512), None)?;
//! assert_eq!(beats.len(), 7);
//! assert!((beats[1] - beats[0] - 0.5).abs() < 0.02); // 0.5 s apart
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! ## Conventions
//!
//! The onset envelope has one value per frame, at `f_s/H` frames per second
//! (H = `hop_size` samples). A tempo of B beats per minute is an inter-beat
//! interval of `IBI = 60·f_s/(B·H)` frames, generally fractional.
//!
//! ## Limitations
//!
//! - [`AudioBeatTracking::estimate_tempo`] searches integer autocorrelation lags
//!   L, so its estimates lie on the grid `60·f_s/(H·L)` BPM and may be off by a
//!   factor of 2 (or 3), an octave error. The log-normal prior only biases the
//!   choice towards 120 BPM.
//! - [`track_beats_core`] uses the exact (fractional) IBI, so rounding does not
//!   accumulate, but the grid does not adapt to tempo changes.

use std::num::NonZeroUsize;

use non_empty_slice::{NonEmptySlice, NonEmptyVec};

use crate::{
    AudioOnsetDetection, AudioSampleError, AudioSampleResult, AudioSamples, ParameterError,
    operations::{onset::OnsetDetectionConfig, traits::AudioBeatTracking},
    traits::StandardSample,
};

/// Results of a beat tracking analysis.
///
/// Holds the tempo the beat grid was built at and the detected beat
/// timestamps returned by [`AudioBeatTracking::detect_beats`].
///
/// # Ordering
///
/// `beat_times` is sorted chronologically (ascending) and contains no
/// duplicates.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BeatTrackingData {
    /// The tempo, in beats per minute, at which the beats were tracked.
    ///
    /// [`AudioBeatTracking::detect_beats`] does not estimate the tempo: this is
    /// `config.tempo_bpm`, the tempo the caller asked for. Use
    /// [`AudioBeatTracking::estimate_tempo`] to estimate it from the signal.
    pub tempo_bpm: f64,
    /// Beat timestamps in seconds, sorted ascending.
    pub beat_times: Vec<f64>,
    /// The configuration used to produce this result.
    pub config: BeatTrackingConfig,
}

impl BeatTrackingData {
    /// Create a `BeatTrackingData` from pre-computed components.
    ///
    /// # Arguments
    /// - `tempo_bpm` - Tempo in beats per minute at which the beats were
    ///   tracked.
    /// - `beat_times` - Beat timestamps in seconds, sorted ascending.
    /// - `config` - The [`BeatTrackingConfig`] used to produce this
    ///   result.
    ///
    /// # Returns
    /// A new [`BeatTrackingData`].
    #[inline]
    #[must_use]
    pub const fn new(tempo_bpm: f64, beat_times: Vec<f64>, config: BeatTrackingConfig) -> Self {
        Self {
            tempo_bpm,
            beat_times,
            config,
        }
    }
}

impl core::fmt::Display for BeatTrackingData {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        writeln!(f, "Tempo: {:.2} BPM", self.tempo_bpm)?;
        writeln!(f, "Detected Beats (s):")?;
        for &time in &self.beat_times {
            writeln!(f, "{time:.3}")?;
        }
        Ok(())
    }
}

/// Configuration for beat detection.
///
/// Controls the target tempo, timing tolerance, and the underlying
/// onset detection pipeline.  Pass to
/// [`AudioBeatTracking::detect_beats`].
///
/// # Invariants
/// - `tempo_bpm` must be positive (> 0).
/// - `tolerance`, when `Some`, should be positive and smaller than
///   the inter-beat interval.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub struct BeatTrackingConfig {
    /// Target tempo in beats per minute; must be > 0.
    pub tempo_bpm: f64,
    /// Beat timing tolerance in seconds.
    ///
    /// The beat tracker searches for a local onset peak within
    /// ±`tolerance` seconds of each expected beat position.
    /// When `None`, defaults to 10 % of the inter-beat interval.
    pub tolerance: Option<f64>,
    /// Configuration forwarded to the onset detection pipeline.
    pub onset_config: OnsetDetectionConfig,
}

impl BeatTrackingConfig {
    /// Create a new [`BeatTrackingConfig`].
    ///
    /// # Arguments
    /// - `tempo_bpm` - Target tempo in beats per minute; must be > 0.
    /// - `tolerance` - Beat timing tolerance in seconds.  When `None`,
    ///   the tracker defaults to 10 % of the inter-beat interval.
    /// - `onset_config` - Configuration for the onset detection
    ///   pipeline.
    ///
    /// # Returns
    /// A new [`BeatTrackingConfig`].
    #[inline]
    #[must_use]
    pub const fn new(
        tempo_bpm: f64,
        tolerance: Option<f64>,
        onset_config: OnsetDetectionConfig,
    ) -> Self {
        Self {
            tempo_bpm,
            tolerance,
            onset_config,
        }
    }
}

impl<T> AudioBeatTracking for AudioSamples<'_, T>
where
    T: StandardSample,
{
    /// Detect beat positions in the audio signal at the target tempo.
    ///
    /// Computes an onset strength envelope from the signal using the
    /// onset detection configuration in `config`, then locates beat
    /// frames by walking forward and backward from the global onset
    /// peak in steps of one inter-beat interval (see [`track_beats_core`]:
    /// expected beat k is at `peak ± k·IBI` frames with the exact,
    /// fractional `IBI = 60·f_s/(tempo_bpm·hop_size)`, refined to the
    /// largest envelope value within ±`tolerance`). The grid is rigid, so
    /// `config.tempo_bpm` must be accurate: a tempo error of ΔB BPM shifts
    /// beat k by about `k·60·ΔB/B²` seconds.
    ///
    /// # Arguments
    /// - `config` - Beat tracking configuration: target tempo,
    ///   optional timing tolerance, and onset detection parameters.
    ///
    /// # Returns
    /// A [`BeatTrackingData`] containing the target tempo
    /// (`config.tempo_bpm`, echoed: the tempo is not estimated here) and the
    /// detected beat timestamps in seconds, sorted ascending.
    ///
    /// # Errors
    /// - [crate::AudioSampleError::Parameter] - if `config.tempo_bpm` is
    ///   ≤ 0 or if the inter-beat interval is too small relative to
    ///   the hop size.
    ///
    /// # Examples
    /// ```
    /// use audio_samples::{AudioSamples, sample_rate};
    /// use audio_samples::operations::beat::BeatTrackingConfig;
    /// use audio_samples::operations::onset::OnsetDetectionConfig;
    /// use audio_samples::operations::traits::AudioBeatTracking;
    /// use ndarray::Array1;
    ///
    /// // Clicks every 0.5 s (120 BPM) for 4 s.
    /// let sr = 22_050;
    /// let mut x = vec![0.0f32; 4 * sr];
    /// for k in 0..8 {
    ///     for i in 0..256 {
    ///         x[k * sr / 2 + i] = 0.9 * (-(i as f32) / 32.0).exp() * (0.43 * i as f32).sin();
    ///     }
    /// }
    /// let audio = AudioSamples::new_mono(Array1::from_vec(x), sample_rate!(22050))?;
    ///
    /// let config = BeatTrackingConfig::new(120.0, None, OnsetDetectionConfig::default());
    /// let result = audio.detect_beats(&config)?;
    /// assert_eq!(result.tempo_bpm, 120.0); // the requested tempo
    /// assert!(!result.beat_times.is_empty());
    /// assert!(result.beat_times.windows(2).all(|w| w[0] < w[1]));
    /// # Ok::<(), Box<dyn std::error::Error>>(())
    /// ```
    fn detect_beats(&self, config: &BeatTrackingConfig) -> AudioSampleResult<BeatTrackingData> {
        let sr = self.sample_rate_hz();

        // Decide channel strategy explicitly
        let onset = onset_strength_envelope(self, &config.onset_config, None)?;

        let beats = track_beats_core(
            &onset,
            config.tempo_bpm,
            sr,
            config.onset_config.hop_size,
            config.tolerance,
        )?;

        Ok(BeatTrackingData {
            tempo_bpm: config.tempo_bpm,
            beat_times: beats,
            config: config.clone(),
        })
    }

    /// Estimate the dominant tempo of the signal in beats per minute.
    ///
    /// # Algorithm
    /// 1. Compute the onset strength envelope (reusing
    ///    [`onset_strength_envelope`]).
    /// 2. Mean-subtract the envelope and compute its autocorrelation by direct
    ///    summation for every lag in the plausible range.
    /// 3. The envelope frame rate is `sample_rate / hop_size`. A lag of `L`
    ///    frames corresponds to a period of `L / frame_rate` seconds, i.e.
    ///    `60 · frame_rate / L` BPM. Restrict the lag search to the window that
    ///    maps into `[MIN_BPM, MAX_BPM] = [40, 240]`.
    /// 4. Weight each lag's autocorrelation by a log-normal tempo prior centred
    ///    on `PRIOR_BPM = 120` with a standard deviation of one octave (in
    ///    log2-BPM space). A periodic envelope correlates almost
    ///    as strongly at twice/half the true period; the prior only biases the
    ///    choice toward tempi near 120 BPM and cannot guarantee the right
    ///    octave: ×2, ×½ (and ×⅓) errors remain possible, e.g. for click
    ///    tracks at 80 or 174 BPM.
    /// 5. Pick the lag L with the largest weighted score and convert to BPM as
    ///    `60·f_s/(hop_size·L)`; the resolution is that of the integer-lag grid
    ///    (at hop 512 and 44.1 kHz, 117.45 / 120.19 / 123.05 BPM around 120).
    ///
    /// `config.tempo_bpm` is ignored; only `config.onset_config` is used.
    fn estimate_tempo(&self, config: &BeatTrackingConfig) -> AudioSampleResult<f64> {
        const MIN_BPM: f64 = 40.0;
        const MAX_BPM: f64 = 240.0;
        // Log-normal tempo prior: centre and spread in log2-BPM.
        const PRIOR_BPM: f64 = 120.0;
        const PRIOR_STD_OCTAVES: f64 = 1.0;

        let sr = self.sample_rate_hz();
        let hop = config.onset_config.hop_size.get() as f64;
        // Envelope frame rate in frames per second.
        let frame_rate = sr / hop;

        let env = onset_strength_envelope(self, &config.onset_config, None)?;
        let env: &[f64] = &env;
        let len = env.len();

        // Mean-subtract so a constant offset (DC) does not dominate the
        // autocorrelation and bias toward lag 0.
        let mean = env.iter().sum::<f64>() / len as f64;
        let centered: Vec<f64> = env.iter().map(|&x| x - mean).collect();

        // BPM -> lag (frames): lag = 60 * frame_rate / bpm. Higher BPM -> smaller
        // lag, so MAX_BPM gives the min lag and MIN_BPM the max lag.
        let min_lag = ((60.0 * frame_rate / MAX_BPM).floor() as usize).max(1);
        let max_lag_raw = (60.0 * frame_rate / MIN_BPM).ceil() as usize;
        // Cannot correlate at a lag with no overlap.
        let max_lag = max_lag_raw.min(len.saturating_sub(1));

        if min_lag >= len || max_lag < min_lag {
            return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
                "signal",
                "onset envelope too short to estimate tempo in the 40-240 BPM range",
            )));
        }

        let log_prior = PRIOR_BPM.log2();
        let mut best_lag = min_lag;
        let mut best_score = f64::NEG_INFINITY;
        for lag in min_lag..=max_lag {
            let mut acc = 0.0;
            for i in lag..len {
                acc += centered[i] * centered[i - lag];
            }
            // Normalise by the number of overlapping terms so long-lag (low-BPM)
            // sums are not penalised purely for having fewer products.
            let acc = acc / (len - lag) as f64;
            if acc <= 0.0 {
                continue;
            }
            let bpm = 60.0 * frame_rate / lag as f64;
            // Log-normal prior weight in log2-BPM space.
            let z = (bpm.log2() - log_prior) / PRIOR_STD_OCTAVES;
            let weight = (-0.5 * z * z).exp();
            let score = acc * weight;
            if score > best_score {
                best_score = score;
                best_lag = lag;
            }
        }

        let bpm = 60.0 * frame_rate / best_lag as f64;
        Ok(bpm)
    }
}

/// Half-width `w`, in frames, of the moving average used by
/// [`onset_strength_envelope`] (the average spans `2·w + 1` frames).
const ENVELOPE_SMOOTHING_HALF_WIDTH_FRAMES: usize = 3;

/// Compute a smoothed, log-compressed onset strength envelope.
///
/// Runs the onset detection function on `audio` (see
/// [`AudioOnsetDetection::onset_detection_function`]), smooths it with a
/// centred moving average over `2·w + 1 = 7` frames (`w = 3`, truncated at
/// the signal edges), then maps each smoothed value `x` through
/// `ln(1 + μ·x)` to compress the dynamic range.
///
/// `config.window_size` is the CQT analysis window in samples and does not
/// affect the smoothing length.
///
/// # Arguments
/// - `audio` - Input audio signal.
/// - `config` - Onset detection configuration.
/// - `log_compression` - Compression factor μ in `ln(1 + μ × x)`.
///   Defaults to `0.5` when `None`.
///
/// # Returns
/// A non-empty vector of onset strength values, one per analysis
/// frame.
///
/// # Errors
/// - Propagates any error from the underlying onset detection
///   function.
pub fn onset_strength_envelope<T>(
    audio: &AudioSamples<'_, T>,
    config: &OnsetDetectionConfig,
    log_compression: Option<f64>,
) -> AudioSampleResult<NonEmptyVec<f64>>
where
    T: StandardSample,
{
    let (_times, odf) = audio.onset_detection_function(config)?;
    let odf = odf.to_vec();
    // Centred moving average over 2·w + 1 frames. The half-width is a fixed
    // number of FRAMES; it must not be taken from `config.window_size`, which is
    // the CQT analysis window length in SAMPLES.
    let window = ENVELOPE_SMOOTHING_HALF_WIDTH_FRAMES;
    let mut smoothed = vec![0.0; odf.len()];
    for (i, _) in odf.iter().enumerate() {
        let start = i.saturating_sub(window);
        let end: usize = (i + window + 1).min(odf.len());
        let acc: f64 = odf
            .iter()
            .skip(start)
            .take(end - start)
            .fold(0.0, |acc, x| acc + *x);
        smoothed[i] = acc / (end - start) as f64;
    }

    let compression = log_compression.unwrap_or(0.5);

    let env: Vec<f64> = smoothed
        .iter()
        .map(|&x| (compression * x).ln_1p())
        .collect();

    // safety: odf is non-empty, so env is non-empty
    let env = unsafe { NonEmptyVec::new_unchecked(env) };
    Ok(env)
}

#[inline]
fn peak_index(slice: &[f64]) -> usize {
    let mut best_i = 0usize;
    let mut best_v = f64::NEG_INFINITY;

    // Manual loop beats iterator chains for branch predictability and inlining
    for i in 0..slice.len() {
        // safety: i is in bounds of slice
        let v = unsafe { *slice.get_unchecked(i) };
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }

    best_i
}

/// Core beat tracking kernel operating on a pre-computed onset envelope.
///
/// Finds the global peak of `onset` (frame p), then visits the expected
/// beat positions `round(p ± k·IBI)` for k = 1, 2, … while they lie inside
/// the envelope, with the exact (fractional) inter-beat interval
/// `IBI = 60·sample_rate/(tempo_bpm·hop_size)` frames, so rounding does not
/// accumulate along the grid.  At each expected position the largest
/// envelope value within ±tolerance frames is selected; the grid itself is
/// not re-anchored on the selected peaks.
///
/// Beat times are returned in chronological order, without
/// duplicates (two expected positions that snap to the same onset
/// frame give one beat).
///
/// # Arguments
/// - `onset` - Pre-computed onset strength envelope, one value per
///   analysis frame.
/// - `tempo_bpm` - Target tempo in beats per minute; must be > 0.
/// - `sample_rate` - Sample rate of the original audio in Hz.
/// - `hop_size` - Number of audio samples per analysis frame.
/// - `tolerance_seconds` - Half-width of the local search window in
///   seconds.  When `None`, defaults to 10 % of the inter-beat
///   interval (minimum 1 frame).
///
/// # Returns
/// Beat timestamps in seconds, sorted ascending.
///
/// # Errors
/// - [crate::AudioSampleError::Parameter] - if `tempo_bpm` is ≤ 0 or if
///   the inter-beat interval rounds to 0 frames (IBI < 0.5 frame).
///
/// # Examples
/// ```
/// use audio_samples::operations::beat::track_beats_core;
/// use non_empty_slice::NonEmptyVec;
/// use std::num::NonZeroUsize;
/// use audio_samples::nzu;
///
/// // Spikes 43 frames apart (120 BPM at hop 512, 44.1 kHz).
/// let mut env = vec![0.0f64; 100];
/// env[5] = 1.0;
/// env[48] = 1.0;
/// env[91] = 1.0;
/// let onset = NonEmptyVec::new(env)?;
/// let beats = track_beats_core(
///     &onset,
///     120.0,
///     44100.0,
///     nzu!(512),
///     None,
/// )?;
/// assert_eq!(beats.len(), 3);
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[inline]
pub fn track_beats_core(
    onset: &NonEmptySlice<f64>,
    tempo_bpm: f64,
    sample_rate: f64,
    hop_size: NonZeroUsize,
    tolerance_seconds: Option<f64>,
) -> AudioSampleResult<Vec<f64>> {
    if !(tempo_bpm.is_finite() && tempo_bpm > 0.0) {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "tempo_bpm",
            format!("got {tempo_bpm}; the tempo must be a finite number above 0 BPM"),
        )));
    }
    if !(sample_rate.is_finite() && sample_rate > 0.0) {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "sample_rate",
            format!("got {sample_rate}; the sample rate must be a finite number above 0 Hz"),
        )));
    }
    if let Some(t) = tolerance_seconds
        && !t.is_finite()
    {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "tolerance_seconds",
            format!("got {t}; pass a finite tolerance in seconds, or None"),
        )));
    }

    // --- Timing model ---
    let hop_time = hop_size.get() as f64 / sample_rate;
    let ibi_seconds = 60.0 / tempo_bpm;

    // Exact (fractional) inter-beat interval in frames. Expected beat positions
    // are computed as `start + k·ibi_exact` and only then rounded, so rounding
    // error does not accumulate along the grid.
    let ibi_exact = ibi_seconds / hop_time;
    let ibi_frames = ibi_exact.round() as isize;
    if ibi_frames <= 0 {
        return Err(AudioSampleError::Parameter(ParameterError::invalid_value(
            "tempo_bpm",
            format!(
                "a tempo of {tempo_bpm} BPM puts beats less than one frame apart ({hop_time} s per frame); lower the tempo or the hop size"
            ),
        )));
    }

    let tol_frames = tolerance_seconds
        .map_or_else(
            || (ibi_frames as f64 * 0.1).round() as isize,
            |t| (t / hop_time).round() as isize,
        )
        .max(1);

    let len = onset.len().get() as isize;

    // --- Starting peak ---
    let mut start = 0isize;
    let mut best_v = f64::NEG_INFINITY;
    for i in 0..onset.len().get() {
        // safety: i is in bounds of onset
        let v = unsafe { *onset.get_unchecked(i) };
        if v > best_v {
            best_v = v;
            start = i as isize;
        }
    }

    // Conservative capacity estimate
    let est_beats = (len / ibi_frames).max(1) as usize;
    let mut beat_frames = Vec::with_capacity(est_beats);
    beat_frames.push(start);

    // --- Forward tracking ---
    // The k-th expected beat is at `start + k·ibi_exact` (rounded to a frame).
    // `ibi_exact ≥ 0.5` (since `ibi_frames ≥ 1`), so `center` grows without
    // bound and the loop always terminates, even when the detected peak falls
    // behind the expected position.
    let mut k = 1usize;
    loop {
        let center = (ibi_exact.mul_add(k as f64, start as f64)).round() as isize;
        if center >= len {
            break;
        }
        k += 1;

        let lo = (center - tol_frames).max(0) as usize;
        // Clamp `hi` so the window is always a valid, non-empty slice: clamping can
        // otherwise push `hi` below `lo` (or to `lo`), which would panic in `peak_index`.
        // `len` is the slice length, so `hi` never exceeds the slice bounds.
        let hi = (center + tol_frames).min(len).max(lo as isize + 1).min(len) as usize;

        let rel = peak_index(&onset[lo..hi]) as isize;
        beat_frames.push(lo as isize + rel);
    }

    // --- Backward tracking ---
    let mut k = 1usize;
    loop {
        let center = (ibi_exact.mul_add(-(k as f64), start as f64)).round() as isize;
        if center < 0 {
            break;
        }
        k += 1;

        let lo = (center - tol_frames).max(0) as usize;
        // Clamp `hi` so the window is always a valid, non-empty slice (see forward pass).
        let hi = (center + tol_frames).min(len).max(lo as isize + 1).min(len) as usize;

        let rel = peak_index(&onset[lo..hi]) as isize;
        beat_frames.push(lo as isize + rel);
    }

    // --- Chronological order ---
    // The walk visits the peak, then the forward beats, then the backward beats
    // in reverse; sort, and drop repeats (a wide tolerance can land two expected
    // positions on the same onset frame).
    beat_frames.sort_unstable();
    beat_frames.dedup();

    // --- Convert to seconds ---
    let times = beat_frames
        .into_iter()
        .map(|f| f as f64 * hop_time)
        .collect();

    Ok(times)
}

#[cfg(test)]
mod tests {
    use super::*;
    use non_empty_slice::NonEmptyVec;
    use proptest::prelude::*;

    fn synthetic_onset(len: usize) -> NonEmptyVec<f64> {
        // Simple periodic peaks with noise
        let mut v = vec![0.0; len];
        for i in (0..len).step_by(20) {
            v[i] = 1.0;
        }
        NonEmptyVec::new(v).unwrap()
    }

    proptest! {
        #[test]
        fn beat_times_are_finite_and_non_negative(
            len in 64usize..2048,
            tempo in 40.0f64..240.0,
            sr in 8_000.0f64..96_000.0,
            hop in 1usize..2048,
        ) {
            let onset = synthetic_onset(len);
            let hop = NonZeroUsize::new(hop).unwrap();
            let beats = track_beats_core(
                &onset,
                tempo,
                sr,
                hop,
                None,
            ).unwrap();

            for &t in &beats {
                prop_assert!(t.is_finite());
                prop_assert!(t >= 0.0);
            }
        }

        #[test]
        fn beat_times_within_signal_bounds(
            len in 64usize..4096,
            tempo in 40.0f64..240.0,
            sr in 8_000.0f64..96_000.0,
            hop in 1usize..1024,
        ) {
            let onset = synthetic_onset(len);
            let duration = (len as f64 * hop as f64) / sr;
            let hop = NonZeroUsize::new(hop).unwrap();
            let beats = track_beats_core(
                &onset,
                tempo,
                sr,
                hop,
                None,
            ).unwrap();

            for &t in &beats {
                prop_assert!(t <= duration + 1e-6);
            }
        }

        #[test]
        fn global_peak_is_a_beat(
            len in 128usize..2048,
            tempo in 60.0f64..180.0,
            sr in 16_000.0f64..48_000.0,
            hop in 1usize..1024,
        ) {
            let hop = NonZeroUsize::new(hop).unwrap();
            let onset = vec![0.0; len];
            let mut onset = NonEmptyVec::new(onset).unwrap();
            let peak_idx = len / 3;
            onset[peak_idx] = 10.0;

            let beats = track_beats_core(
                &onset,
                tempo,
                sr,
                hop,
                None,
            ).unwrap();

            prop_assert!(beats
                .iter()
                .any(|t| (t * sr / hop.get() as f64).round() as usize == peak_idx));
        }

        /// Beat times come back in chronological order without duplicates, not in
        /// detection order (global peak, forward beats, then backward beats).
        #[test]
        fn beat_times_are_sorted_and_unique(
            len in 256usize..4096,
            tempo in 60.0f64..180.0,
            sr in 16_000.0f64..48_000.0,
            hop in 1usize..512,
            tolerance in proptest::option::of(0.0f64..2.0),
        ) {
            let onset = synthetic_onset(len);
            let hop = NonZeroUsize::new(hop).unwrap();
            let beats = track_beats_core(
                &onset,
                tempo,
                sr,
                hop,
                tolerance,
            ).unwrap();

            for pair in beats.windows(2) {
                prop_assert!(pair[0] < pair[1], "not strictly increasing: {:?}", pair);
            }
        }

        /// `track_beats_core` must never panic when the tolerance window clamps to an empty
        /// or inverted `[lo, hi)` range. The test drives it with tiny signals, extreme
        /// tolerances (huge and ~0), and large hops so the `peak_index(&onset[lo..hi])`
        /// slicing is exercised at the edges.
        #[test]
        fn edge_windows_do_not_panic(
            len in 1usize..32,
            tempo in 40.0f64..240.0,
            sr in 8_000.0f64..96_000.0,
            hop in 1usize..4096,
            tol in prop::option::of(0.0f64..100.0),
        ) {
            let onset = synthetic_onset(len);
            let hop = NonZeroUsize::new(hop).unwrap();
            // Must not panic regardless of how the window clamps.
            let _ = track_beats_core(&onset, tempo, sr, hop, tol);
        }
    }

    /// A single-frame onset with a huge tolerance forces `hi` to clamp to `len`,
    /// which must not hand an empty or inverted slice to `peak_index` or panic.
    #[test]
    fn single_frame_huge_tolerance_no_panic() {
        let onset = NonEmptyVec::new(vec![1.0f64]).unwrap();
        let hop = NonZeroUsize::new(512).unwrap();
        // Huge tolerance dwarfs the 1-frame signal.
        let beats = track_beats_core(&onset, 120.0, 44_100.0, hop, Some(1000.0))
            .expect("single-frame edge case must not error");
        assert!(beats.iter().all(|t| t.is_finite() && *t >= 0.0));
    }

    /// `estimate_tempo` on a synthesized click train at a known BPM should
    /// recover the fundamental tempo within ~5%. Octave errors are NOT accepted
    /// here - the autocorrelation peak in the 40-240 BPM window is asserted to be
    /// the fundamental (120 BPM).
    /// `detect_beats` returns the beats in chronological order, not in detection
    /// order (global peak first, then forward, then backward beats); `tempo_bpm` is
    /// the requested tempo.
    #[test]
    fn detect_beats_returns_sorted_times() {
        use crate::{AudioSamples, sample_rate};
        use ndarray::Array1;

        let sr = 22_528.0;
        let n = (sr * 6.0) as usize;
        let period = (sr * 0.5) as usize; // 120 BPM
        let mut data = vec![0.0f64; n];
        let mut seed = 0x9E37_79B9u64;
        // Start late so that the strongest click is in the middle and the
        // tracker has to walk backwards.
        let mut click = period / 2;
        let mut gain = 0.3;
        while click < n {
            for k in 0..256 {
                if click + k < n {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let r = ((seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0;
                    data[click + k] += gain * (-(k as f64) / 24.0).exp() * r;
                }
            }
            gain = if click > n / 2 && click < n / 2 + period {
                0.9
            } else {
                0.3
            };
            click += period;
        }
        let audio = AudioSamples::new_mono(Array1::from(data), sample_rate!(22528)).unwrap();
        let config = BeatTrackingConfig::new(120.0, None, OnsetDetectionConfig::default());
        let result = audio.detect_beats(&config).unwrap();

        assert!(result.beat_times.len() > 5);
        for pair in result.beat_times.windows(2) {
            assert!(
                pair[0] < pair[1],
                "beats not sorted: {:?}",
                result.beat_times
            );
        }
        assert_eq!(result.tempo_bpm, 120.0);
    }

    #[test]
    fn test_estimate_tempo_click_train_120bpm() {
        use crate::{AudioSamples, sample_rate};
        use ndarray::Array1;

        // Sample rate chosen so the default onset hop (512) gives a frame rate of
        // exactly 44 fps; at 120 BPM each beat is then exactly 22 frames apart,
        // avoiding sub-frame quantisation of the click positions.
        let sr = 22_528.0;
        let bpm = 120.0;
        let dur_secs = 6.0;
        let n = (sr * dur_secs) as usize;
        let period = (sr * 60.0 / bpm) as usize; // 11264 samples = 22 hops

        // Percussive click train: short, broadband noise bursts at each beat so
        // the energy onset detector fires cleanly on every beat.
        let mut data = vec![0.0f64; n];
        let mut seed = 0x1234_5678u64;
        let mut click = 0usize;
        while click < n {
            for k in 0..256 {
                if click + k < n {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    let r = ((seed >> 33) as f64 / (1u64 << 31) as f64) - 1.0;
                    let env = (-(k as f64) / 24.0).exp();
                    data[click + k] += 0.9 * env * r;
                }
            }
            click += period;
        }

        let audio = AudioSamples::new_mono(Array1::from(data), sample_rate!(22528)).unwrap();

        let config = BeatTrackingConfig::new(
            bpm, // ignored by estimate_tempo
            None,
            OnsetDetectionConfig::default(),
        );

        let est = audio.estimate_tempo(&config).expect("tempo estimate");
        let rel_err = (est - bpm).abs() / bpm;
        // Assert the fundamental tempo, not an octave: the log-normal prior in
        // estimate_tempo disambiguates the autocorrelation's octave peaks.
        assert!(
            rel_err < 0.05,
            "estimated tempo {est} BPM should be within 5% of {bpm} BPM (rel_err {rel_err:.3})"
        );
    }
}
