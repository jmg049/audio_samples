//! Generators reject parameters that would give NaN or infinite samples, and
//! durations whose sample count does not fit in memory, with a parameter error
//! that names the argument. They never panic on these inputs.

// Test code: unwrap, expect and panic report a failed check.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]

use std::num::NonZeroU32;
use std::time::Duration;

use audio_samples::utils::generation::{
    ExampleClip, ToneComponent, am_signal, chirp, compound_tone, cosine_wave, example_clip,
    exponential_chirp, fm_signal, impulse, sawtooth_wave, sawtooth_wave_bandlimited, silence,
    sine_wave, square_wave, square_wave_bandlimited, triangle_wave, triangle_wave_bandlimited,
};
use audio_samples::{
    AudioSampleError, AudioSampleResult, AudioSamples, ParameterError, sample_rate,
};
use non_empty_slice::NonEmptySlice;

const BAD: [f64; 3] = [f64::NAN, f64::INFINITY, f64::NEG_INFINITY];
const SR: NonZeroU32 = sample_rate!(8000);
const D: Duration = Duration::from_millis(10);

/// The error is a parameter error naming `name`.
fn assert_names(r: AudioSampleResult<AudioSamples<'static, f32>>, name: &str, what: &str) {
    match r {
        Err(AudioSampleError::Parameter(
            ParameterError::InvalidValue { parameter, .. }
            | ParameterError::OutOfRange { parameter, .. },
        )) => assert_eq!(parameter, name, "{what}"),
        Err(e) => panic!("{what}: wrong error {e:?}"),
        Ok(_) => panic!("{what}: accepted"),
    }
}

#[test]
fn non_finite_frequency_amplitude_and_phase_are_rejected() {
    for v in BAD {
        let w = format!("{v}");
        assert_names(sine_wave(v, D, SR, 0.5), "frequency", &w);
        assert_names(sine_wave(440.0, D, SR, v), "amplitude", &w);
        assert_names(cosine_wave(v, D, SR, 0.5), "frequency", &w);
        assert_names(cosine_wave(440.0, D, SR, v), "amplitude", &w);
        assert_names(square_wave(v, D, SR, 0.5), "frequency", &w);
        assert_names(square_wave(440.0, D, SR, v), "amplitude", &w);
        assert_names(sawtooth_wave(v, D, SR, 0.5), "frequency", &w);
        assert_names(sawtooth_wave(440.0, D, SR, v), "amplitude", &w);
        assert_names(triangle_wave(v, D, SR, 0.5), "frequency", &w);
        assert_names(triangle_wave(440.0, D, SR, v), "amplitude", &w);
        assert_names(square_wave_bandlimited(v, D, SR, 0.5), "frequency", &w);
        assert_names(square_wave_bandlimited(440.0, D, SR, v), "amplitude", &w);
        assert_names(sawtooth_wave_bandlimited(v, D, SR, 0.5), "frequency", &w);
        assert_names(sawtooth_wave_bandlimited(440.0, D, SR, v), "amplitude", &w);
        assert_names(triangle_wave_bandlimited(v, D, SR, 0.5), "frequency", &w);
        assert_names(triangle_wave_bandlimited(440.0, D, SR, v), "amplitude", &w);
        assert_names(chirp(v, 1000.0, D, SR, 0.5), "start_freq", &w);
        assert_names(chirp(100.0, v, D, SR, 0.5), "end_freq", &w);
        assert_names(chirp(100.0, 1000.0, D, SR, v), "amplitude", &w);
        assert_names(exponential_chirp(100.0, 1000.0, D, SR, v), "amplitude", &w);
        assert_names(fm_signal(v, 5.0, 1.0, D, SR, 0.5), "carrier_freq", &w);
        assert_names(fm_signal(440.0, v, 1.0, D, SR, 0.5), "modulator_freq", &w);
        assert_names(fm_signal(440.0, 5.0, v, D, SR, 0.5), "modulation_index", &w);
        assert_names(fm_signal(440.0, 5.0, 1.0, D, SR, v), "amplitude", &w);
        assert_names(am_signal(v, 5.0, 0.5, D, SR, 0.5), "carrier_freq", &w);
        assert_names(am_signal(440.0, v, 0.5, D, SR, 0.5), "modulator_freq", &w);
        assert_names(am_signal(440.0, 5.0, v, D, SR, 0.5), "modulation_depth", &w);
        assert_names(am_signal(440.0, 5.0, 0.5, D, SR, v), "amplitude", &w);
        assert_names(impulse(D, SR, v, 0.0), "amplitude", &w);
        assert_names(impulse(D, SR, 1.0, v), "position", &w);

        let freq = [ToneComponent::new(440.0, 1.0), ToneComponent::new(v, 1.0)];
        let amp = [ToneComponent::new(440.0, v)];
        assert_names(
            compound_tone(NonEmptySlice::new(&freq).unwrap(), D, SR),
            "components[1].frequency",
            &w,
        );
        assert_names(
            compound_tone(NonEmptySlice::new(&amp).unwrap(), D, SR),
            "components[0].amplitude",
            &w,
        );
    }
}

#[test]
fn am_signal_rejects_negative_modulation_depth() {
    // (1 + m) is the normaliser, so m = -1 divides by zero.
    for m in [-1.0, -0.5] {
        assert_names(
            am_signal(440.0, 5.0, m, D, SR, 0.5),
            "modulation_depth",
            "negative depth",
        );
    }
}

#[test]
fn impulse_rejects_negative_position() {
    for p in [-1.0, -1e-9] {
        assert_names(impulse(D, SR, 1.0, p), "position", "negative position");
    }
    // A position past the end is documented to give silence.
    let past: AudioSamples<'static, f32> = impulse(D, SR, 1.0, 10.0).unwrap();
    assert!(past.as_mono().unwrap().iter().all(|&x| x == 0.0));
}

#[test]
fn a_duration_too_long_to_allocate_is_an_error() {
    let huge = Duration::MAX;
    let comps = [ToneComponent::new(440.0, 1.0)];
    let comps = NonEmptySlice::new(&comps).unwrap();
    assert_names(sine_wave(440.0, huge, SR, 0.5), "duration", "sine_wave");
    assert_names(cosine_wave(440.0, huge, SR, 0.5), "duration", "cosine_wave");
    assert_names(square_wave(440.0, huge, SR, 0.5), "duration", "square_wave");
    assert_names(
        sawtooth_wave(440.0, huge, SR, 0.5),
        "duration",
        "sawtooth_wave",
    );
    assert_names(
        triangle_wave(440.0, huge, SR, 0.5),
        "duration",
        "triangle_wave",
    );
    assert_names(
        square_wave_bandlimited(440.0, huge, SR, 0.5),
        "duration",
        "square bl",
    );
    assert_names(
        sawtooth_wave_bandlimited(440.0, huge, SR, 0.5),
        "duration",
        "saw bl",
    );
    assert_names(
        triangle_wave_bandlimited(440.0, huge, SR, 0.5),
        "duration",
        "tri bl",
    );
    assert_names(chirp(100.0, 1000.0, huge, SR, 0.5), "duration", "chirp");
    assert_names(
        exponential_chirp(100.0, 1000.0, huge, SR, 0.5),
        "duration",
        "exp chirp",
    );
    assert_names(
        fm_signal(440.0, 5.0, 1.0, huge, SR, 0.5),
        "duration",
        "fm_signal",
    );
    assert_names(
        am_signal(440.0, 5.0, 0.5, huge, SR, 0.5),
        "duration",
        "am_signal",
    );
    assert_names(impulse(huge, SR, 1.0, 0.0), "duration", "impulse");
    assert_names(compound_tone(comps, huge, SR), "duration", "compound_tone");
    assert_names(silence(huge, SR), "duration", "silence");
    assert_names(
        example_clip(ExampleClip::Speech, huge, SR),
        "duration",
        "example_clip",
    );
    // Fits in `usize` but not in memory as `f32` samples.
    let too_many_bytes = Duration::from_secs(u64::MAX / 8000 / 2);
    assert_names(silence(too_many_bytes, SR), "duration", "silence, bytes");
}

#[cfg(feature = "random-generation")]
#[test]
fn noise_generators_reject_bad_parameters() {
    use audio_samples::utils::generation::{
        brown_noise, exponential_bursts, pink_noise, white_noise,
    };
    for v in BAD {
        let w = format!("{v}");
        assert_names(white_noise(D, SR, v, Some(1)), "amplitude", &w);
        assert_names(pink_noise(D, SR, v, Some(1)), "amplitude", &w);
        assert_names(brown_noise(D, SR, v, 0.5, Some(1)), "step", &w);
        assert_names(brown_noise(D, SR, 0.02, v, Some(1)), "amplitude", &w);
        assert_names(exponential_bursts(v, 30.0, D, SR, 0.5), "burst_rate", &w);
        assert_names(exponential_bursts(2.0, v, D, SR, 0.5), "decay_rate", &w);
        assert_names(exponential_bursts(2.0, 30.0, D, SR, v), "amplitude", &w);
    }
    assert_names(
        exponential_bursts(0.0, 30.0, D, SR, 0.5),
        "burst_rate",
        "zero rate",
    );
    assert_names(
        exponential_bursts(-2.0, 30.0, D, SR, 0.5),
        "burst_rate",
        "negative rate",
    );
    assert_names(
        exponential_bursts(2.0, -1.0, D, SR, 0.5),
        "decay_rate",
        "negative decay",
    );
    let huge = Duration::MAX;
    assert_names(
        white_noise(huge, SR, 0.5, Some(1)),
        "duration",
        "white_noise",
    );
    assert_names(pink_noise(huge, SR, 0.5, Some(1)), "duration", "pink_noise");
    assert_names(
        brown_noise(huge, SR, 0.02, 0.5, Some(1)),
        "duration",
        "brown_noise",
    );
    assert_names(
        exponential_bursts(2.0, 30.0, huge, SR, 0.5),
        "duration",
        "bursts",
    );
}

#[cfg(feature = "channels")]
#[test]
fn multichannel_generators_reject_bad_parameters() {
    use audio_samples::nzu;
    use audio_samples::utils::generation::{
        multichannel_compound_tone, stereo_chirp, stereo_silence, stereo_sine_wave,
    };
    assert_names(
        stereo_sine_wave(f64::NAN, D, SR, 0.5),
        "frequency",
        "stereo sine",
    );
    assert_names(
        stereo_chirp(100.0, f64::NAN, D, SR, 0.5),
        "end_freq",
        "stereo chirp",
    );
    assert_names(
        stereo_silence(Duration::MAX, SR),
        "duration",
        "stereo silence",
    );
    let comps = [ToneComponent::new(f64::NAN, 1.0)];
    assert_names(
        multichannel_compound_tone(NonEmptySlice::new(&comps).unwrap(), D, SR, nzu!(4)),
        "components[0].frequency",
        "multichannel",
    );
    // Each channel fits, but all channels together do not.
    let half = Duration::from_secs(u64::MAX / 8000 / 16);
    let one = [ToneComponent::new(440.0, 1.0)];
    assert_names(
        multichannel_compound_tone(NonEmptySlice::new(&one).unwrap(), half, SR, nzu!(16)),
        "duration",
        "multichannel bytes",
    );
}

#[cfg(feature = "editing")]
#[test]
fn builder_returns_the_first_bad_segment_error_from_build() {
    use audio_samples::utils::generation::MonoSampleBuilder;
    let r = MonoSampleBuilder::<f32>::new(SR)
        .sine_wave(440.0, D, 0.5)
        .sine_wave(f64::NAN, D, 0.5)
        .square_wave(440.0, D, f64::INFINITY)
        .build();
    assert_names(r, "frequency", "builder");
}
