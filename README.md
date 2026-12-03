<div align="center">

# AudioSamples

## Typed, invariant-preserving audio processing for Rust

<img src="logo.png" title="AudioSamples Logo -- Ferrous' Mustachioed Cousin From East Berlin, Eisenhaltig" width="200"/>

[![Crates.io][crate-img]][crate] [![Docs.rs][docs-img]][docs] [![License: MIT][license-img]][license] [![DOI][doi-img]][doi]

</div>

---

## Overview

Most audio libraries represent audio as a bare buffer. In Python it is usually
an array whose `dtype` is explicit but whose meaning is not: the sample rate,
amplitude range, channel layout, and interleaving are stored elsewhere, if they
are tracked at all. Rust libraries provide fast, safe primitives, but the caller
still manages the raw buffer, writes the conversions, and keeps track of those
conventions. Mismatches between them, such as a stale sample rate after
resampling or a buffer that was interleaved when the next stage expected planar,
are a recurring source of bugs.

`audio_samples` puts that metadata in the type. [`AudioSamples<T>`] pairs the
PCM data with its sample rate, channel count, and memory layout, and every
operation either preserves those invariants or updates them explicitly. The
sample type `T` (`u8`, `i16`, [`I24`], `i32`, `f32`, `f64`) is part of the type,
so format and bit-depth conversions are checked and scaled correctly rather than
left to ad hoc casts.

---

## Installation

```bash
cargo add audio_samples
```

The default feature set (`bare-bones`) is the core types and traits with no
optional dependencies. Add features for the operations you need; see
[Features](#features).

Changes between versions are listed in [CHANGELOG.md](CHANGELOG.md).

---

## Quick Start

### Creating audio

Build `AudioSamples` from an `ndarray`, or generate a signal. Construction is
fallible because the data, channel count, and sample rate must agree.

```rust
use audio_samples::{AudioSamples, sample_rate, sine_wave};
use ndarray::array;
use std::time::Duration;

fn main() -> audio_samples::AudioSampleResult<()> {
    // Mono, from a slice of samples.
    let _mono = AudioSamples::new_mono(array![0.1f32, 0.5, -0.3, 0.8], sample_rate!(44_100))?;

    // Stereo, from a 2-D (channels x samples) array.
    let _stereo = AudioSamples::<f32>::new_multi_channel(
        array![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        sample_rate!(44_100),
    )?;

    // Or generate one: a 440 Hz sine, 1 second, amplitude 0.5.
    let _tone = sine_wave::<f32>(440.0, Duration::from_secs(1), sample_rate!(44_100), 0.5);
    Ok(())
}
```

Generators cover the classic oscillators plus logarithmic chirps
(`exponential_chirp`), band-limited square/sawtooth/triangle waves, FM
(`fm_signal`), and white/pink/brown noise.

### A processing pipeline

Operations carry the sample rate and channel layout with the data and chain
through the borrowing API. Here two tones are mixed, the low one is filtered
out, the result is peak-normalized, and its level is read back. Enable the
`processing` feature.

```rust
use audio_samples::{AudioProcessing, AudioStatistics, NormalizationConfig, sample_rate, sine_wave};
use std::time::Duration;

fn main() -> audio_samples::AudioSampleResult<()> {
    let sr = sample_rate!(44_100);
    let dur = Duration::from_secs(1);

    // 100 Hz and 5 kHz, mixed.
    let signal = sine_wave::<f32>(100.0, dur, sr, 0.5) + sine_wave::<f32>(5_000.0, dur, sr, 0.5);

    // High-pass above 1 kHz, then peak-normalize. Each step returns a new value.
    let cleaned = signal
        .high_pass_filter(1_000.0)?
        .normalize(NormalizationConfig::peak(1.0))?;

    println!(
        "{} channel(s) at {} Hz, peak {:.3}, rms {:.3}",
        cleaned.num_channels().get(),
        cleaned.sample_rate().get(),
        cleaned.peak(),
        cleaned.rms(),
    );

    // The `*_in_place` variants mutate instead of returning a new value.
    let mut buf = cleaned;
    buf.scale_in_place(0.5);
    Ok(())
}
```

### Type conversions

Conversions are audio-aware: integer PCM is scaled to and from the float
`[-1.0, 1.0]` range rather than cast blindly.

```rust
use audio_samples::{AudioTypeConversion, sample_rate, sine_wave};
use std::time::Duration;

let pcm = sine_wave::<i16>(440.0, Duration::from_secs(1), sample_rate!(44_100), 0.8); // i16 PCM
let as_float = pcm.as_f32();   // scaled into [-1.0, 1.0]
let _back = as_float.as_i16(); // and back to i16
```

### Spectral analysis

Enable the `transforms` feature for FFT/STFT and the spectral feature suite.

```rust
use audio_samples::{AudioStatistics, AudioTransforms, ChannelReduction, nzu, sample_rate, sine_wave};
use spectrograms::{StftParams, WindowType};
use std::time::Duration;

fn main() -> audio_samples::AudioSampleResult<()> {
    let audio = sine_wave::<f32>(440.0, Duration::from_millis(200), sample_rate!(44_100), 0.8);

    // Short-time Fourier transform.
    let params = StftParams::new(nzu!(1024), nzu!(256), WindowType::Hanning, true)?;
    let _stft = audio.stft(&params)?;

    // A derived spectral feature (brightness), in Hz.
    let centroid = audio.spectral_centroid(ChannelReduction::Average)?;
    println!("spectral centroid: {centroid:.0} Hz");
    Ok(())
}
```

The full transform set (FFT, MFCC, chromagram, CQT, PSD, inverse STFT) and the
rest of the spectral features are listed under [Features](#features).

For results that match librosa 1.0 (periodic windows, multichannel
`(channels, features, frames)` arrays, librosa's defaults through each config's
`librosa()` constructor), use the librosa-compatible traits instead:
`AudioSpectrum`, `AudioFeatures`, `AudioTonal`, `AudioConstantQ`, `AudioRhythm`,
`AudioEffects` and `AudioPitchTracking`. Their outputs are `f32` for `u8`,
`i16`, `I24` and `f32` audio and `f64` for `i32` and `f64` audio. See the
[migration guide](documentation/LIBROSA_MIGRATION.md).

---

## <a name="features">Features</a>

The default feature is `bare-bones`: the core types and traits, no optional
dependencies. Enable the rest as needed.

### Core operations

| Feature         | Description                                                                           |
| --------------- | ------------------------------------------------------------------------------------- |
| `statistics`    | Peak, RMS, mean, variance, zero-crossings; the spectral feature suite (centroid, rolloff, bandwidth, flatness, contrast, slope, crest) when `transforms` is also enabled |
| `processing`    | Normalization, scaling, clipping, DC-offset removal (requires `statistics`)           |
| `editing`       | Trim, pad, reverse, fade, concatenate, perturb (requires `statistics`, `random-generation`) |
| `channels`      | Interleave/deinterleave, mono/stereo conversion, channel extraction                   |
| `iir-filtering` | Butterworth, Chebyshev I and II, Elliptic (Cauer), and Bessel filters; low-, high-, band-pass and band-stop responses; zero-phase `filtfilt`; design-once streaming `SosFilter`. Designs and outputs are checked against golden reference fixtures (`tests/filter_reference.rs`) |
| `parametric-eq` | Parametric EQ bands and `ThreeBandEqConfig` (requires `iir-filtering`)                 |
| `dynamic-range` | Compression, limiting, gating, expansion via config structs, with side-chain support  |
| `envelopes`     | Amplitude, RMS, and attack-decay envelope followers                                   |
| `vad`           | Voice activity detection                                                              |

### Spectral and analysis

| Feature           | Description                                                                 |
| ----------------- | --------------------------------------------------------------------------- |
| `transforms`      | FFT, STFT and inverse STFT, MFCC, chromagram, CQT, power spectral density; librosa-compatible STFT/ISTFT, mel spectrogram, MFCC, dB scaling, mel filterbanks and windows (`AudioSpectrum`); binaural ITD, IPD, ILD and ILR spectrograms of stereo audio (`AudioBinaural`); with `resampling`, librosa-compatible CQT/VQT (`AudioConstantQ`) |
| `psychoacoustic`  | Bark/Mel band layouts, absolute threshold of hearing, masking thresholds, SMR (requires `transforms`) |
| `pitch-analysis`  | YIN, autocorrelation and harmonic product spectrum pitch detection and tracking; librosa-compatible frame-wise YIN and pYIN (`AudioPitchTracking`) (requires `transforms`, `sequence`) |
| `onset-detection` | Onset detection (requires `transforms`, `peak-picking`, `processing`)        |
| `beat-tracking`   | Beat tracking and tempo estimation (`estimate_tempo`); librosa-compatible onset strength/detection, tempograms, tempo, dynamic-programming beat tracking and PLP (`AudioRhythm`) |
| `peak-picking`    | Peak picking on onset-strength envelopes                                     |
| `decomposition`   | Harmonic/percussive source separation (requires `onset-detection`)           |
| `feature-extraction` | librosa-compatible frame-wise spectral features, RMS, ZCR, PCEN, weightings (`AudioFeatures`) and chroma / tuning (`AudioTonal`) (requires `transforms`) |
| `effects`         | librosa-compatible time stretch, pitch shift, pre-/de-emphasis, dB trim/split, remix, HPSS, Griffin-Lim (`AudioEffects`) (requires `transforms`, `resampling`, `editing`, `sequence`) |
| `sequence`        | DTW, Viterbi, transition matrices, recurrence matrices, RQA, `sync` |
| `linalg`          | Symmetric eigenproblem, SVD, randomized SVD, pseudo-inverse, non-negative least squares |
| `feature-inversion` | Mel and MFCC inversion to spectrograms and audio (requires `feature-extraction`, `effects`, `linalg`) |
| `factorization`   | Non-negative matrix factorisation and `decompose` (requires `linalg`) |
| `pitch-filterbank` | Multirate semitone filterbank and IIR time-frequency representation (`iirt`) (requires `iir-filtering`, `resampling`, `transforms`) |
| `mellin`          | Fast Mellin (scale) transform (requires `transforms`) |
| `segmentation`    | Path enhancement, temporally constrained clustering, subsegmentation (requires `sequence`, `transforms`) |

### Utility

| Feature             | Description                                                          |
| ------------------- | -------------------------------------------------------------------- |
| `resampling`        | Delay-free windowed-sinc sample-rate conversion                      |
| `random-generation` | White, pink, and brown noise generators                              |
| `parallel`          | Parallel codec encoding and decoding with `rayon`                    |
| `silk-celt-codec`   | Teaching codec with a SILK speech mode, a CELT music mode and a hybrid mode; not Opus and not bitstream compatible |
| `fixed-size-audio`  | Stack-allocated fixed-size buffers                                   |
| `dlpack`            | Zero-copy exchange with PyTorch, JAX, NumPy, libtorch and other tensor libraries through DLPack (`audio_samples::dlpack`); no extra dependencies |
| `plotting`          | Interactive HTML plots (waveform, spectrum, phase, spectrogram, Lissajous) via plotly |
| `static-plots`      | PNG/SVG export (requires `plotting`; see [PLOTTING.md](PLOTTING.md)) |
| `html_view`         | Show plots in a native window through the `html_view` crate           |
| `fancy`             | Coloured caret-underline error rendering through `miette`            |
| `python`            | Turns on `i24/pyo3`; the Python bindings are in `audio_samples_python` |
| `simd`              | SIMD-accelerated sample conversions via the `wide` crate (stable; results are bit-identical to the scalar path) |
| `educational`       | The explain API (`audio_samples::educational`): configurations and topics describe their formulas, numbers and warnings; with `full_no_plotting`, also the learning guide (`audio_samples::guide`) |

### Bundles

| Feature            | Description                  |
| ------------------ | ---------------------------- |
| `full`             | `full_no_plotting` and `plotting`. Leaves out `educational`, `fancy`, `simd`, `static-plots`, `html_view` and `python` |
| `full_no_plotting` | Every feature above except `plotting` and the ones `full` leaves out |

---

## Documentation

Full API documentation: [https://docs.rs/audio_samples](https://docs.rs/audio_samples).
Architecture notes are in [documentation/ARCHITECTURE.md](documentation/ARCHITECTURE.md).
Coming from librosa? [Moving from librosa](https://github.com/jmg049/audio_samples_python/blob/main/docs/source/moving_from_librosa.rst)
compares the two on measurements, shows a pipeline in both and lists what is worse
here. [documentation/MOVING_FROM_LIBROSA_RUST.md](documentation/MOVING_FROM_LIBROSA_RUST.md)
is its Rust companion, and [documentation/LIBROSA_MIGRATION.md](documentation/LIBROSA_MIGRATION.md)
maps every librosa 1.0 function to its counterpart here, lists the differences,
and explains the golden-fixture suite that checks agreement with librosa.

---

## Learning with audio_samples

The crate is also teaching material for a speech and audio processing course:

- **The learning guide**, fourteen chapters from sampling and aliasing to
  psychoacoustics and codecs. It is the `audio_samples::guide` module in the
  API documentation (built with `--features educational,full_no_plotting`);
  the Markdown sources are in
  [documentation/guide/](documentation/guide/README.md), which also lists the
  dependencies needed to run the snippets in your own crate. Every code block
  is a doctest, so every number in the text is checked.
- **[The illustrated book](https://jmg049.github.io/audio_samples/)**: the same chapters as an mdBook with
  figures (waveforms, spectra, filter responses, pole-zero plots, spectrograms,
  ...) computed by the library from the calculations each chapter asserts. Build
  it locally with `book/build.sh`; see [book/README.md](book/README.md).
- **Labs**: one runnable program per chapter,
  `examples/tutorial_NN_<topic>.rs`, for example
  `cargo run --release --example tutorial_01_sampling_aliasing --features educational,full_no_plotting`.
- **The explain API** (`educational` feature): `Explain`/`ExplainFor` on
  parameter types and the functions in `educational::topics` return a
  document with the formula the code evaluates, every symbol with its unit,
  the derived numbers for your configuration and warnings about suspicious
  settings. `cargo run --example explain --features educational,full_no_plotting -- all`
  prints all of them.
- **Python notebooks**: the same fourteen chapters as Jupyter notebooks in the
  [Python bindings](https://github.com/jmg049/audio_samples_python)
  (`docs/source/tutorials/`).
- **For instructors**: [documentation/guide/FOR_INSTRUCTORS.md](documentation/guide/FOR_INSTRUCTORS.md)
  covers lab sizing, conventions that differ from other references, and known
  limitations.

---

## Examples

The repository includes runnable examples in `examples/`, each annotated with
its required feature flags. Run one with, for example:

```bash
cargo run --example transforms --features transforms,statistics
```

A larger demo is in a separate repository:

- [DTMF encoder and decoder](https://github.com/jmg049/dtmf-demo)

---

## Companion Crates

- [`audio_samples_io`](https://github.com/jmg049/audio_samples_io): audio file decoding and encoding
- [`audio_samples_streaming`](https://github.com/jmg049/audio_samples_streaming): streaming functionality
- [`audio_samples_ml`](https://github.com/jmg049/audio_samples_ml): audio machine learning such as STT and TTS.
- [`audio_samples_qoe`](https://github.com/jmg049/audio_samples_qoe): audio Quality of Experience (qoe) metrics.
- [`audio_samples_python`](https://github.com/jmg049/audio_samples_python): Python bindings
- [`spectrograms`](https://github.com/jmg049/Spectrograms): spectrograms and time-frequency transforms (used by the `transforms` feature)
- [`i24`](https://github.com/jmg049/i24): 24-bit signed integer type for Rust
- [`dtmf_tones`](https://github.com/jmg049/dtmf_tones): `no_std` DTMF keypad frequencies

---

## License

MIT.

---

## Citing

If you use AudioSamples in research, please cite:

```bibtex
@inproceedings{geraghty2026audio,
  author    = {Geraghty, Jack and Golpayegani, Fatemeh and Hines, Andrew},
  title     = {Audio Made Simple: A Modern Framework for Audio Processing},
  booktitle = {Proceedings of the ACM Multimedia Systems Conference 2026},
  series    = {MMSys '26},
  year      = {2026},
  pages     = {436--442},
  numpages  = {7},
  isbn      = {9798400724817},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  location  = {Hong Kong},
  url       = {https://doi.org/10.1145/3793853.3799811},
  doi       = {10.1145/3793853.3799811}
}
```

---

## Contributing

Contributions are welcome. Please open an issue or pull request, and see
[CONTRIBUTING.md](CONTRIBUTING.md) for guidance.

[crate]: https://crates.io/crates/audio_samples
[crate-img]: https://img.shields.io/crates/v/audio_samples?style=for-the-badge&color=009E73&label=crates.io
[docs]: https://docs.rs/audio_samples
[docs-img]: https://img.shields.io/badge/docs.rs-online-009E73?style=for-the-badge&labelColor=gray
[license-img]: https://img.shields.io/crates/l/audio_samples?style=for-the-badge&label=license&labelColor=gray
[license]: https://github.com/jmg049/audio_samples/blob/main/LICENSE
[doi-img]: https://img.shields.io/badge/DOI-10.1145%2F3793853.3799811-009E73?style=for-the-badge&labelColor=gray
[doi]: https://doi.org/10.1145/3793853.3799811
