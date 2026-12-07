//! NaN and infinite parameters are rejected by the same checks that reject
//! out-of-range values. A comparison with NaN is always false, so a check
//! written as `x < lo || x > hi` lets NaN through.

// Test code: unwrap, expect and panic report a failed check.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]

use audio_samples::{AudioSampleError, ParameterError};

// Each test is gated on the feature it exercises, so which helpers are used
// depends on the enabled features.
#[allow(dead_code)]
const BAD: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];

#[allow(dead_code)]
fn is_param_err<T: std::fmt::Debug>(r: Result<T, AudioSampleError>) -> bool {
    matches!(r, Err(AudioSampleError::Parameter(_)))
}

#[allow(dead_code)]
fn is_out_of_range<T: std::fmt::Debug>(r: Result<T, AudioSampleError>) -> bool {
    matches!(
        r,
        Err(AudioSampleError::Parameter(
            ParameterError::OutOfRange { .. }
        ))
    )
}

#[cfg(feature = "vad")]
#[test]
fn vad_config_rejects_nan() {
    use audio_samples::operations::types::VadConfig;
    for v in BAD {
        let mut c = VadConfig::default();
        c.zcr_min = v;
        assert!(is_param_err(c.validate()), "zcr_min {v}");
        let mut c = VadConfig::default();
        c.zcr_max = v;
        assert!(is_param_err(c.validate()), "zcr_max {v}");
        let mut c = VadConfig::default();
        c.speech_band_low_hz = v;
        assert!(is_param_err(c.validate()), "speech_band_low_hz {v}");
        let mut c = VadConfig::default();
        c.speech_band_high_hz = v;
        assert!(is_param_err(c.validate()), "speech_band_high_hz {v}");
        let mut c = VadConfig::default();
        c.spectral_ratio_threshold = v;
        assert!(
            is_out_of_range(c.validate()),
            "spectral_ratio_threshold {v}"
        );

        let c = VadConfig::default();
        assert!(is_param_err(c.with_zcr_min(v)), "with_zcr_min {v}");
        assert!(is_param_err(c.with_zcr_max(v)), "with_zcr_max {v}");
        assert!(is_param_err(c.with_speech_band_low_hz(v)));
        assert!(is_param_err(c.with_speech_band_high_hz(v)));
        assert!(is_out_of_range(c.with_spectral_ratio_threshold(v)));
    }
}

#[cfg(feature = "dynamic-range")]
#[test]
fn dynamics_configs_reject_nan() {
    use audio_samples::operations::types::{
        CompressorConfig, ExpanderConfig, GateConfig, LimiterConfig,
    };
    const FS: f64 = 48_000.0;
    for v in BAD {
        type Set = fn(&mut CompressorConfig, f64);
        let ranged: [(&str, Set); 5] = [
            ("attack_ms", |c, v| c.attack_ms = v),
            ("release_ms", |c, v| c.release_ms = v),
            ("makeup_gain_db", |c, v| c.makeup_gain_db = v),
            ("knee_width_db", |c, v| c.knee_width_db = v),
            ("lookahead_ms", |c, v| c.lookahead_ms = v),
        ];
        for (name, set) in ranged {
            let mut c = CompressorConfig::default();
            set(&mut c, v);
            assert!(is_out_of_range(c.validate(FS)), "compressor {name} {v}");
        }
        let mut c = CompressorConfig::default();
        c.threshold_db = f64::NAN;
        assert!(is_param_err(c.validate(FS)), "compressor threshold_db NaN");
        let mut c = CompressorConfig::default();
        c.ratio = f64::NAN;
        assert!(is_param_err(c.validate(FS)), "compressor ratio NaN");

        type SetL = fn(&mut LimiterConfig, f64);
        let ranged: [(&str, SetL); 4] = [
            ("attack_ms", |c, v| c.attack_ms = v),
            ("release_ms", |c, v| c.release_ms = v),
            ("knee_width_db", |c, v| c.knee_width_db = v),
            ("lookahead_ms", |c, v| c.lookahead_ms = v),
        ];
        for (name, set) in ranged {
            let mut c = LimiterConfig::default();
            set(&mut c, v);
            assert!(is_out_of_range(c.validate(FS)), "limiter {name} {v}");
        }
        let mut c = LimiterConfig::default();
        c.ceiling_db = f64::NAN;
        assert!(is_param_err(c.validate(FS)), "limiter ceiling_db NaN");

        let mut c = GateConfig::default();
        c.attack_ms = v;
        assert!(is_out_of_range(c.validate()), "gate attack_ms {v}");
        let mut c = GateConfig::default();
        c.release_ms = v;
        assert!(is_out_of_range(c.validate()), "gate release_ms {v}");
        let mut c = GateConfig::default();
        c.ratio = f64::NAN;
        assert!(is_param_err(c.validate()), "gate ratio NaN");

        let mut c = ExpanderConfig::default();
        c.attack_ms = v;
        assert!(is_out_of_range(c.validate()), "expander attack_ms {v}");
        let mut c = ExpanderConfig::default();
        c.release_ms = v;
        assert!(is_out_of_range(c.validate()), "expander release_ms {v}");
        let mut c = ExpanderConfig::default();
        c.ratio = f64::NAN;
        assert!(is_param_err(c.validate()), "expander ratio NaN");
    }
}

#[cfg(feature = "peak-picking")]
#[test]
fn peak_picking_configs_reject_nan() {
    use audio_samples::operations::types::{AdaptiveThresholdConfig, PeakPickingConfig};
    for v in BAD {
        let mut c = AdaptiveThresholdConfig::default();
        c.percentile = v;
        assert!(is_out_of_range(c.validate()), "percentile {v}");
        let mut c = PeakPickingConfig::default();
        c.pre_emphasis_coeff = v;
        assert!(is_out_of_range(c.validate()), "pre_emphasis_coeff {v}");
    }
    let mut c = AdaptiveThresholdConfig::default();
    c.delta = f64::NAN;
    assert!(is_param_err(c.validate()), "delta NaN");
    let mut c = AdaptiveThresholdConfig::default();
    c.min_threshold = f64::NAN;
    assert!(is_param_err(c.validate()), "min_threshold NaN");
    let mut c = AdaptiveThresholdConfig::default();
    c.max_threshold = f64::NAN;
    assert!(is_param_err(c.validate()), "max_threshold NaN");
}

#[cfg(feature = "parametric-eq")]
#[test]
fn three_band_eq_rejects_nan() {
    use audio_samples::operations::types::ThreeBandEqConfig;
    for v in BAD {
        let mut c = ThreeBandEqConfig::default();
        c.mid_freq = v;
        assert!(is_param_err(c.validate()), "mid_freq {v}");
        let mut c = ThreeBandEqConfig::default();
        c.mid_q = v;
        assert!(is_param_err(c.validate()), "mid_q {v}");
    }
}

#[cfg(feature = "editing")]
#[test]
fn perturbation_rejects_nan() {
    use audio_samples::operations::types::PerturbationMethod;
    for v in BAD {
        assert!(is_param_err(
            PerturbationMethod::random_gain(v, 0.0).validate(48_000.0)
        ));
        assert!(is_param_err(
            PerturbationMethod::random_gain(-6.0, v).validate(48_000.0)
        ));
        assert!(is_out_of_range(
            PerturbationMethod::high_pass_filter(v).validate(48_000.0)
        ));
        assert!(is_out_of_range(
            PerturbationMethod::pitch_shift(v, false).validate(48_000.0)
        ));
    }
}

#[cfg(feature = "decomposition")]
#[test]
fn hpss_rejects_nan_mask_softness() {
    use audio_samples::operations::hpss::HpssConfig;
    for v in BAD {
        let mut c = HpssConfig::default();
        c.mask_softness = v;
        assert!(is_param_err(c.validate(48_000.0)), "mask_softness {v}");
    }
}

#[cfg(feature = "onset-detection")]
#[test]
fn complex_onset_rejects_nan_weights() {
    use audio_samples::operations::onset::ComplexOnsetConfig;
    for v in BAD {
        let mut c = ComplexOnsetConfig::default();
        c.magnitude_weight = v;
        assert!(is_out_of_range(c.validate()), "magnitude_weight {v}");
        let mut c = ComplexOnsetConfig::default();
        c.phase_weight = v;
        assert!(is_out_of_range(c.validate()), "phase_weight {v}");
    }
}

#[cfg(feature = "editing")]
#[test]
fn pad_rejects_nan_and_infinite_durations() {
    use audio_samples::{AudioEditing, AudioSamples, sample_rate};
    let audio = AudioSamples::new_mono(ndarray::array![0.0f32, 1.0], sample_rate!(8000)).unwrap();
    for v in BAD {
        assert!(is_param_err(audio.pad(v, 0.0, 0.0)), "pad start {v}");
        assert!(is_param_err(audio.pad(0.0, v, 0.0)), "pad end {v}");
    }
}

#[cfg(feature = "pitch-analysis")]
#[test]
fn pitch_detection_rejects_nan_frequencies() {
    use audio_samples::{AudioPitchAnalysis, AudioSamples, sample_rate};
    let audio = AudioSamples::new_mono(
        ndarray::Array1::from_iter((0..4096).map(|i| (i as f64 * 0.05).sin())),
        sample_rate!(16000),
    )
    .unwrap();
    for v in BAD {
        assert!(is_param_err(audio.detect_pitch_yin(0.1, v, 1000.0)));
        assert!(is_param_err(audio.detect_pitch_yin(0.1, 50.0, v)));
        assert!(is_param_err(audio.detect_pitch_autocorr(v, 1000.0)));
        assert!(is_param_err(audio.detect_pitch_autocorr(50.0, v)));
    }
}

#[cfg(all(feature = "transforms", feature = "statistics"))]
#[test]
fn spectral_rolloff_rejects_nan() {
    use audio_samples::{AudioSamples, AudioStatistics, ChannelReduction, sample_rate};
    let audio = AudioSamples::new_mono(
        ndarray::Array1::from_iter((0..4096).map(|i| (i as f64 * 0.05).sin())),
        sample_rate!(16000),
    )
    .unwrap();
    assert!(is_out_of_range(
        audio.spectral_rolloff(f64::NAN, ChannelReduction::default())
    ));
}

#[cfg(feature = "editing")]
#[test]
fn trim_split_and_fades_reject_nan_and_infinite_times() {
    use audio_samples::operations::types::FadeCurve;
    use audio_samples::{AudioEditing, AudioSamples, sample_rate};
    let audio = AudioSamples::new_mono(ndarray::Array1::from_elem(800, 0.5f32), sample_rate!(8000))
        .unwrap();
    for v in BAD {
        assert!(is_param_err(audio.trim(v, 0.05)), "trim start {v}");
        assert!(is_param_err(audio.trim(0.0, v)), "trim end {v}");
        assert!(is_param_err(audio.split(v)), "split {v}");
        assert!(
            is_param_err(audio.fade_in(v, FadeCurve::Linear)),
            "fade_in {v}"
        );
        assert!(
            is_param_err(audio.fade_out(v, FadeCurve::Linear)),
            "fade_out {v}"
        );
    }
}

#[cfg(feature = "pitch-analysis")]
#[test]
fn harmonic_analysis_rejects_nan_fundamental() {
    use audio_samples::{AudioPitchAnalysis, AudioSamples, nzu, sample_rate};
    let audio = AudioSamples::new_mono(
        ndarray::Array1::from_iter((0..4096).map(|i| (i as f64 * 0.05).sin())),
        sample_rate!(16000),
    )
    .unwrap();
    for v in BAD {
        assert!(is_param_err(audio.harmonic_to_noise_ratio(
            v,
            nzu!(4),
            None,
            None
        )));
        assert!(is_param_err(audio.harmonic_analysis(
            v,
            nzu!(4),
            0.1,
            None,
            None
        )));
    }
}

#[cfg(feature = "onset-detection")]
#[test]
fn onset_configs_reject_nan_log_compression() {
    use audio_samples::operations::onset::{ComplexOnsetConfig, SpectralFluxConfig};
    for v in BAD {
        let mut c = SpectralFluxConfig::complex();
        c.log_compression = v;
        assert!(is_param_err(c.validate()), "spectral flux {v}");
        let mut c = ComplexOnsetConfig::default();
        c.log_compression = v;
        assert!(is_param_err(c.validate()), "complex {v}");
    }
}

#[cfg(feature = "beat-tracking")]
#[test]
fn track_beats_core_rejects_nan_tempo_and_rate() {
    use audio_samples::nzu;
    use audio_samples::operations::beat::track_beats_core;
    use non_empty_slice::NonEmptySlice;
    let onset = vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0];
    let onset = NonEmptySlice::new(&onset).unwrap();
    for v in BAD {
        assert!(
            is_param_err(track_beats_core(onset, v, 100.0, nzu!(1), None)),
            "tempo {v}"
        );
        assert!(
            is_param_err(track_beats_core(onset, 120.0, v, nzu!(1), None)),
            "rate {v}"
        );
        assert!(
            is_param_err(track_beats_core(onset, 120.0, 100.0, nzu!(1), Some(v))),
            "tolerance {v}"
        );
    }
}
