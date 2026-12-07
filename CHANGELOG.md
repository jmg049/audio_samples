# Changelog

All notable changes to this project are documented here.

## Unreleased

### Added

- `AudioSamples::try_from_iter_with_channels` returns an error when the sample count is
  not a multiple of the channel count.

- `PitchDetectionMethod::HarmonicProduct` works in `track_pitch`, through the new
  `hps_pitch_detection`. It was an error before.

- `AudioBinaural` (feature `transforms`) computes the binaural spectrograms of the
  `spectrograms` crate from stereo audio: interaural time, phase and level differences and
  the interaural level ratio (`itd_spectrogram`, `ipd_spectrogram`, `ild_spectrogram`,
  `ilr_spectrogram`), and the ITD and ILR differences between a test and a reference
  signal. It returns an error for audio that is not stereo, for parameters at another
  sample rate, and for a frequency range that covers no STFT bins.

- The `dlpack` feature exchanges audio with other tensor libraries through DLPack 1.1:
  `AudioDlpack::into_dlpack` moves owned audio into a tensor without copying, and
  `DlpackTensor::as_audio` and `into_audio` read a tensor back. Both the 1.x and the
  pre-1.0 C structs are accepted and produced. A tensor whose data type is not the
  requested sample type, that is not in CPU memory, or that is not 1-D or 2-D is an error.
  `I24` audio has no DLPack type and is an error.

- `MultiChannelSosFilter` (feature `iir-filtering`) filters `AudioSamples` chunk by
  chunk, keeping the state of every channel between chunks, so the result equals filtering
  the whole signal with `apply_iir_filter`, bit for bit. It works in place in every sample
  type without allocating. `reset` starts again from silence, and a chunk with another
  channel count is an error.

- `AudioSamples::truncate_frames` shortens audio to its first frames, and
  `AudioSamples::resize_frames` sets the number of frames like `Vec::resize`. Owned audio
  keeps its allocation, so a reader can reuse one buffer for a short last chunk and grow it
  back for the next stream without allocating. Mono, planar and interleaved audio keep their
  layout. `truncate_frames` returns `ParameterError::OutOfRange` for more frames than the
  audio has.

### Changed

- Plotting is in its own crate, `audio_samples_plotting`. This is a breaking change.
  The `plotting`, `static-plots` and `html_view` features are gone, and so are the
  `operations::plotting` module, the `AudioPlotting` trait and the plot types that
  `operations` re-exported. Add `audio_samples_plotting` and import `AudioPlotting`
  and the plot types from it; the names are the same. The plotting examples and tests
  moved with it.
- `full` now holds every operation feature directly, and `full_no_plotting` is gone.
- `StandardSample` no longer requires `MaybeSerdeAudioSample`, and that trait and the
  optional `serde` dependency are removed. Only `static-plots` used them.
- Explanation documents get their before and after waveform panels from a renderer
  set with `educational::set_waveform_renderer` (type `educational::WaveformRenderer`).
  Without one the cards have no panels. `audio_samples_plotting` provides a renderer.

- The teaching codec is renamed so that it cannot be mistaken for Opus: the module
  `codecs::opus` is `codecs::silk_celt`, the feature `opus-codec` is `silk-celt-codec`, and
  `OpusCodec`, `OpusConfig`, `OpusMode`, `OpusBandwidth`, `OpusStereoCodec` and the encoded
  types are `SilkCeltCodec` and so on (`detect_opus_mode` is `detect_silk_celt_mode`). Error
  operation names read `silk_celt encode` instead of `opus encode`.

- `SosFilter::process_samples_in_place` and `process_block` no longer allocate on each
  call, so streaming block by block allocates nothing. The output is unchanged, bit for
  bit.

- Errors use the most specific variant, and their messages give the offending value and
  how to fix it. Code that matches on variants may need updating:
  - `AudioSamples`: a wrong channel count in `replace_data`, `replace_with_multi`,
    `replace_with_vec_channels`, `from_mono_channels`, `StereoAudioSamples::new` and
    `StereoAudioSamples::try_from` returns `LayoutError::ChannelCountUnsupported`
    (was `ParameterError::InvalidValue`). Mixing mono and multi-channel data in the
    `replace_*` methods, and `TryInto<Array2>` on mono audio, return
    `LayoutError::IncompatibleFormat`. `TryInto<Array1>` on multi-channel audio returns
    `ChannelCountUnsupported`. A sample count that does not divide by the channel count
    in `replace_with_vec` and `replace_with_vec_channels` returns
    `AudioSampleError::InvalidNumberOfSamples`.
  - The panics from `+`, `-`, `*` and `/` on audio of different sizes give both sizes.
  - Parsing `FadeCurve`, `SpectrogramScale`, `PitchDetectionMethod`, `IirFilterType`,
    `FilterResponse`, `BesselNorm`, `EqBandType`, `KneeType`, `DynamicRangeMethod`,
    `AdaptiveThresholdMethod` and `NoiseColor` from text returns
    `AudioSampleError::EnumParse` (was `AudioSampleError::Parse`), like the other enums.
  - `EnumParseError` and `NoteParseError` messages include the input, and
    `EnumParseError` lists the accepted values in its message too.
  - Configuration `validate` methods (VAD, EQ, side chain, compressor, limiter, gate,
    expander, adaptive threshold, onset, perturbation) name the field and give its value.
    Numeric bounds return `ParameterError::OutOfRange` (was `InvalidValue`).
  - Editing: `concatenate` and `mix` return `LayoutError::ChannelCountUnsupported` when
    the inputs differ in channel count, and `concatenate` returns
    `LayoutError::IncompatibleFormat` when mono and one-channel multi-channel inputs are
    mixed (both were `ParameterError::InvalidValue`). `trim` returns
    `ParameterError::OutOfRange` for an end time past the end of the audio. Errors name
    the argument instead of `parameter`.
  - `utils::comparison`: signals of different shapes return `LayoutError::DimensionMismatch`
    with both shapes, and `align_signals` returns `LayoutError::ChannelCountUnsupported`
    (both were `ParameterError::InvalidValue`). Comparing mono with one-channel
    multi-channel audio returns `LayoutError::IncompatibleFormat`.
  - `pan` and `balance` on audio that is not stereo, `cross_correlation` on signals with
    different channel counts, and `Median` normalisation of multi-channel audio return
    `LayoutError::ChannelCountUnsupported` (was `ParameterError::InvalidValue`).
  - `track_pitch` returns `AudioSampleError::Unsupported` for a method it does not
    implement, and `ProcessingError::InsufficientData` when the audio is shorter than
    the window (both were `ParameterError::InvalidValue`).
  - `deinterleave` returns `AudioSampleError::EmptyData` for an empty buffer and
    `AudioSampleError::InvalidNumberOfSamples` when the length does not divide by the
    channel count.
  - `pick_peaks` returns the configuration's own validation error instead of wrapping
    it in `ParameterError::InvalidValue`.
  - IIR filter design reports a numerically degenerate specification as
    `ProcessingError::AlgorithmFailure`.
  - `simd_conversions`: input and output slices of different lengths return
    `LayoutError::DimensionMismatch`, and lengths that do not divide by the channel count
    return `AudioSampleError::InvalidNumberOfSamples` (both were
    `ParameterError::InvalidValue`).
  - `StreamingResampler::process_chunk` returns `LayoutError::ChannelCountUnsupported`
    for a chunk with the wrong channel count (was `ParameterError::InvalidValue`).
  - `midi_to_note` returns `ParameterError::OutOfRange` for a note above 127.
  - The codecs (`PerceptualCodec`, `StereoPerceptualCodec`, `SilkCeltCodec`,
    `SilkCeltStereoCodec`) and the psychoacoustic analysis return
    `LayoutError::ChannelCountUnsupported` for a wrong channel count, as does the
    Lissajous plot (all were `ParameterError::InvalidValue`).
  - Saving a spectrogram plot as an image without the `static-plots` feature names that
    feature (it named `plotly_static`, which is not a feature of this crate).

- Library code no longer calls `unwrap`, `expect`, `panic!` or `unreachable!` on internal
  invariants. Where a function returns a `Result`, a broken invariant is now an error,
  usually `LayoutError::NonContiguous` for a buffer that should be one slice. The
  `HpssConfig` presets build their STFT parameters with `StftParams::const_new`, which
  checks the values at compile time (needs a `spectrograms` release that has it).

- Breaking: `+`, `-`, `*` and `/` between two `AudioSamples` (and between two
  `AudioData`) return an `AudioSampleResult` instead of panicking. Different sample rates
  or lengths are a `ParameterError::InvalidValue`, different channel counts a
  `LayoutError::ChannelCountUnsupported`. The audio-with-audio `+=`, `-=`, `*=` and `/=`
  are removed; use `add_in_place`, `sub_in_place`, `mul_in_place` and `div_in_place`,
  which return a `Result` and leave the audio unchanged on error. `add_unchecked` and the
  other `unsafe` `*_unchecked` and `*_in_place_unchecked` methods skip the checks.
  Operators and assign operators with a single sample value (`audio * 0.5`,
  `audio += 0.1`) are unchanged. An owned left-hand side is now updated in place instead
  of being copied. Migration: `a + b` becomes `(a + b)?`, a chain `a + b + c` becomes
  `((a + b)? + c)?`, and `a += b` becomes `a.add_in_place(&b)?`.

- `audio[i]` on multi-channel audio is the sample at position `i` in planar order
  (the order of `as_slice`), `audio[(i / n, i % n)]` with `n` samples per channel. It
  panicked before. An out-of-range index still panics, like slice indexing.

### Fixed

- The crate builds without warnings when `statistics` is on and `transforms` is off, as
  in `audio_samples_io`'s feature set. An unused import made Clippy with `-D warnings`
  fail.

- `example_clip` returns one sample for a duration shorter than one sample, like the
  generators. It panicked.

- `StreamingResampler::new` no longer panics when the two rates are equal at `Medium`,
  `High` or `VeryHigh`; the stream copies its input. Construction for extreme upsampling
  (1 Hz to 48 kHz at `VeryHigh` took 19 s) is now immediate: block-DFT plans are limited
  to an inverse transform of 2^19 points, and larger ratios use the two-stage plan.

- Reversing, fading, `apply_to_channel_data`, `try_apply_to_channel_data` and
  `apply_to_windows` work on mono audio whose samples are not contiguous in memory, and
  `as_slice_mut` returns `None` for it. They panicked. Reversing and fading also work on
  such multi-channel audio.

- Parameter checks reject NaN, and infinity where it is out of range, with the error an
  out-of-range value gets. A check like `x < lo || x > hi` is false for NaN, so NaN passed.
  This covers the VAD, compressor, limiter, gate, expander, three-band EQ, adaptive
  threshold, peak picking, perturbation, HPSS and complex onset configurations, `pad`,
  `spectral_rolloff`, `detect_pitch_yin`, `detect_pitch_autocorr` and `track_pitch`.
  The checks in `trim`, `split`, `fade_in`, `fade_out` (and their in-place forms),
  `harmonic_to_noise_ratio`, `harmonic_analysis`, `SpectralFluxConfig::validate`,
  `ComplexOnsetConfig::validate` and `track_beats_core` were one-sided (such as
  `x <= 0.0`), so NaN passed them. They now reject NaN and infinite values with the same
  error. `track_beats_core` also rejects a sample rate that is not a finite number above
  0, and a tolerance that is not finite.

- `MonoData::as_slice_mut` (reached through `as_mono_mut`) returns
  `Option<&mut [T]>`, `None` when the samples are not contiguous in memory, like
  `MultiData::as_slice_mut` and `AudioSamples::as_slice_mut`. It returned `&mut [T]` and
  panicked on such audio. Callers need to handle the `None`.

- `interleave_channels` puts input `i` in output channel `i`. It filled the output rows
  with the frame-by-frame interleaved stream, so each channel held samples from every
  input. It also copies inputs whose samples are not contiguous in memory (it returned
  `LayoutError::NonContiguous`), and returns `LayoutError::ChannelCountUnsupported` for
  an input with more than one channel instead of producing wrong data.

- `exponential_chirp` returns `AudioSampleResult<AudioSamples>`. A start or end
  frequency that is not above 0 Hz, or is not finite, returns
  `ParameterError::InvalidValue`. It panicked. Callers need to handle the `Result`.

- `square_wave_bandlimited`, `sawtooth_wave_bandlimited` and `triangle_wave_bandlimited`
  return silence at 0 Hz and the inverted wave at a negative frequency. At 0 Hz or below
  they never returned.

- Band-limited square, sawtooth and triangle waves at very low frequencies no longer take
  very long. They summed one `sin` per harmonic per sample, so a 0.01 Hz wave at 48 kHz
  needed millions of `sin` calls per sample. Above harmonic number 2048 the sum is now
  computed with FFTs (a chirp-z transform), whose cost grows with the number of samples
  times the logarithm of the harmonic count. The result matches the term-by-term sum to
  within 1e-9 times the amplitude. Waves with at most 2048 harmonics, which covers
  fundamentals above about 12 Hz at 48 kHz, are bit-identical to before. Harmonics stop at
  number 262144, so below `sample_rate / 524288` (about 0.09 Hz at 48 kHz) the highest
  harmonic is below Nyquist.

- Every signal generator returns `AudioSampleResult<AudioSamples>` and checks its
  arguments once per call. Callers need to handle the `Result`. This is a breaking change.
  The code in the API docs, the guide, the README, `examples/` and `benches/` handles it
  with `?`, never `unwrap`.
  The functions are `sine_wave`, `cosine_wave`, `square_wave`, `sawtooth_wave`,
  `triangle_wave`, `square_wave_bandlimited`, `sawtooth_wave_bandlimited`,
  `triangle_wave_bandlimited`, `chirp`, `fm_signal`, `am_signal`, `impulse`,
  `compound_tone`, `silence`, `example_clip`, `white_noise`, `pink_noise`, `brown_noise`,
  `exponential_bursts`, `stereo_sine_wave`, `stereo_chirp`, `stereo_silence` and
  `multichannel_compound_tone`. The errors:
  - `ParameterError::InvalidValue` for a NaN or infinite frequency, amplitude, modulation
    index, step or `ToneComponent` field. These gave NaN samples.
  - `ParameterError::OutOfRange` for an `impulse` position below 0 (it put the impulse at
    sample 0), an `am_signal` modulation depth below 0 (-1 divided by zero), and an
    `exponential_bursts` burst rate not above 0 or decay rate below 0.
  - `ParameterError::OutOfRange` for a `duration` whose samples take more bytes than one
    allocation can hold, and `ParameterError::InvalidValue` when the allocator cannot
    reserve them. The sample count saturated, and allocating panicked or aborted.
  `exponential_chirp` also rejects a NaN or infinite amplitude. `MonoSampleBuilder` keeps
  its signatures: a generator method with bad arguments adds nothing, and `build` returns
  the first such error. `example_clip` counts its samples in exact integer arithmetic,
  like the other generators.

## 3.0.0

A breaking release. Code written for 2.0 needs the changes listed under
*Changed*: removed `OnsetDetectionConfig` fields and `NdResult` methods, the
fixed-size buffer types' mutable access, onset presets that take the sample rate,
the one-line `Display` format, and setters and lookups that now return errors
instead of panicking. *Output changes in released (2.0.x) APIs* lists operations
whose results change for the same input.

Requires `spectrograms` 2.2.1 and `i24` 2.3.6. spectrograms 2.2 fixes the Kaiser
window for β > 3.75, spaces gammatone and ERB filters on the ERB-number scale, and
centres CQT kernels in the frame (events were reported early). In 2.2.1 a mel
spectrogram's `frequencies()` axis gives the filterbank's band centres for any
`f_min`/`f_max` (it assumed 0 Hz to Nyquist), uncentred frames are timed at their
centre rather than their start, and a CQT whose `f_min` is at or above Nyquist is
an error. Those outputs change. Neither crate enables pyo3's `experimental-inspect` any more.

- **`ResamplingQuality::VeryHigh`**: windowed sinc with a 185 dB stopband from the Nyquist
  frequency on (ripple below 1e-9) and its passband to 0.95 of the lower Nyquist frequency for
  decimation by a power of two, 0.98 for other ratios whose terms have no prime factor above 7
  (1 : 2, 22050 to 16000 Hz, 44100 to 48000 Hz) and 0.996 for the rest (pitch shifts, 44100 to
  44101 Hz), where it is flat to 2e-11 at 0.995. Interpolated stage-two tables (ratios with more
  than 2^15 output phases) are interpolated quadratically at this tier, so they reach its
  stopband. With `f32` samples the result is limited by `f32` rounding (about -140 dB). Parsed
  from `"very_high"` or `"vhq"`.
- **Long stage-one filters run by FFT up to 2^16 taps** (was 2^14): decimation by up to about
  700 : 1 at `High` no longer falls back to the direct filter. Such stages keep a second, smaller
  transform for short inputs, and the transform size model now favours sizes up to 2^17 points
  for long filters.
- **`StreamingResampler` equals `resample` for pitch-shift ratios too.** Downsampling by a ratio
  whose terms have a prime factor above 7 (22050 to 17501 Hz and the like) now uses one plan for
  every input length (the first stage at the input rate), so the stream gives `resample`'s output
  to rounding from its first sample, holding back only the filters' look-ahead. Inputs of one to
  three cycles of such a ratio read each row of the interpolation table once for two outputs.
- **`AudioSamples` implements `audioadapter` 5's `Adapter`** (previously `audioadapter` 3, through
  `rubato` 3). The `resampling` feature no longer depends on `rubato` or `audioadapter-buffers`.
- **Conversion by a ratio whose terms have no prime factor above 7 runs block by block in the
  frequency domain** (22050 to 16000 or 8000 Hz, 44100 or 48000 to 16000 Hz, 48000 to 44100 Hz,
  16000 to 22050 Hz, 44100 to 48000 Hz and the like; decimation by a power of two and 1 : 2
  upsampling keep their own paths). Each output is the
  windowed-sinc filter evaluated at its exact position, without the second, interpolating stage;
  the filter's response above the lower Nyquist frequency is dropped instead of aliased into the
  band or left as images.
  Outputs change at the stopband level (about 1e-8 on 22050 to 8000 Hz), stopbands measure
  equal or lower, and 10 s conversions take 40-55 % less time. `StreamingResampler` converts the
  same blocks, so it still matches `resample`, but for these ratios it holds back up to one
  block of input (a few thousand samples) before it returns output.
- **`resample_scaled`** resamples float audio and multiplies each output sample by a gain as it
  is written, the same values as multiplying afterwards without the second pass.

- **`wavelet_lengths_with_alpha` and `wavelet_with_alpha` accept one frequency.** The
  bandwidths are given, so the two-frequency minimum, which exists to derive them from the
  spacing, no longer applies. `wavelet_lengths` and `wavelet` still need two.
- **More of librosa's option values.** `operations::transforms::magphase_powf` takes any
  `power`. `constant_q::griffinlim_cqt_random` starts Griffin-Lim from random phases
  (`init="random"`, this crate's RNG). `spectral_{centroid,bandwidth,rolloff}_from_spectrogram_with_freqs`
  and `poly_features_from_spectrogram_with_freqs` take a frequency for every bin of every frame.
  `rhythm::onset_strength_multi_slices` / `onset_strength_multi_from_db_slices` and
  `sequence::sync_slices` / `sync_slices_with` take `ndarray::Slice`s. `rhythm::metrogram_per_bin`
  is `metrogram(aggregate=None)`. `effects::nn_filter_sparse` takes a compressed sparse column
  matrix (`SparseRecurrence`, with `i32` or `i64` indices), and `nn_filter_with`,
  `nn_filter_sparse_with` and `nn_filter_recurrence_with` any aggregate. `effects::trim_db_with`,
  `split_db_with` and `nonsilent_frames_with` take closures for the reference level and the
  channel combination. Each is checked against librosa 1.0.0 golden fixtures.
- **`trim_db`, `split_db` and `nonsilent_frames` sum each frame from hop-long blocks** when the
  frame length and padding are whole hops (the defaults), so every square is summed once. A frame
  whose level lies within round-off of the threshold can be classified differently than before.
- **Minimum supported Rust version is now 1.95**, the version the `non-empty-slice`,
  `non-empty-iter` and `non-zero-size` dependencies require.
- **Everything else librosa 1.0 computes.** New modules: `operations::linalg` (feature `linalg`:
  `nnls`, `nnls_matrix`, `pinv`, `eigh`, `svd`, `randomized_svd`); `operations::inverse` (feature
  `feature-inversion`: `mel_to_stft`, `mel_to_audio`, `mfcc_to_mel`, `mfcc_to_audio`);
  `operations::factorization` (feature `factorization`: `nmf`, `nmf_transform`, `decompose`, with
  coordinate descent and multiplicative updates and the NNDSVD initialisations);
  `operations::pitch_filterbank` (feature `pitch-filterbank`: `mr_frequencies`,
  `semitone_filterbank`, `iirt`); `operations::mellin` (feature `mellin`: `mellin_transform`);
  `operations::segment` (feature `segmentation`: `diagonal_filter`, `path_enhance`,
  `timelag_filter`, `agglomerative`, `subsegment`); `operations::plotting::matrix` (`plot_matrix`,
  `plot_waveform_bars`, `plot_waveform_f0`); `utils::array_ops` (`localmax`, `localmin`,
  `match_events`, `match_intervals`, `interp1d`, `pad_center`, `axis_sort`, `sparsify_rows`,
  `zero_crossings`, `tone`, `chirp` and others); `utils::notation` (tuning systems, the Functional Just System, svara, mela and thaat
  names, and `midi_name` with `octave`, `cents`, `key` and `unicode`). Also
  `sequence::path_to_steps`, `audio_math::blocks_to_{frames,samples,time}`,
  `audio_math::note_to_midi_fractional`, `ExampleClip::description`,
  `constant_q::vqt_with_intervals` for bins in any tuning system, and
  `constant_q::{wavelet_with_alpha, wavelet_lengths_with_alpha}` for explicit bandwidths. All of
  them are checked against librosa 1.0.0 golden fixtures; `documentation/LIBROSA_MIGRATION.md`
  maps each librosa name.
- **Integer arithmetic saturates.** `+`, `-`, `*`, `/` and negation of integer `AudioSamples` overflowed the
  sample type, which panicked in a debug build and wrapped in a release build; dividing by zero panicked. They now saturate
  at the type's limits, and an integer divided by zero gives the limit with its sign (zero divided by zero gives
  zero). `u8` is offset binary, so its arithmetic works on the offset value and 128 is the neutral element of `+`.
- **Example clips.** `utils::generation::example_clip` renders named clips of music and speech
  (`ExampleClip::{Chords, DrumLoop, ChordsAndDrums, Speech, NoisyRecording}`) at any sample rate,
  duration and sample type. Nothing is stored or downloaded. Rendering uses only basic IEEE 754
  arithmetic, so the same arguments give the same bytes on any platform with IEEE 754 `f64`
  (checked on x86-64 glibc and musl, and on aarch64 musl under QEMU). `EXAMPLE_TEMPO_BPM`,
  `EXAMPLE_NOISY_SNR_DB` and `example_speech_f0` give the known contents.
- **Faster, with the same results.** The median filter behind `hpss_masks` and `hpss_magnitude` slides a
  sorted window. `melspectrogram` and `mfcc_frames` project each block of frames rather than
  holding the whole spectrogram. `to_mono` makes one pass over interleaved stereo.
- **Plotting.** A spectrogram zoomed below 1 kHz is labelled in kHz, the unit of its values.
- **librosa-compatible API.** A librosa 1.0-compatible API alongside the existing one:
  the `AudioSpectrum`, `AudioFeatures`, `AudioTonal`, `AudioConstantQ`,
  `AudioRhythm`, `AudioEffects` and `AudioPitchTracking` traits, the
  `operations::sequence` module and librosa unit conversions in
  `utils::audio_math`, with new features `feature-extraction`, `effects` and
  `sequence` (all in `full_no_plotting`). Every new config has a `librosa()`
  constructor with librosa's defaults; `Default` equals it except where librosa's
  default changes the data without being asked (see *librosa-compatible API:
  precision and defaults*). Outputs are `(channels, features, frames)` arrays in
  the input's float type (`f32` for `u8`/`i16`/`I24`/`f32` audio, `f64` for
  `i32`/`f64`), and results are verified against librosa 1.0.0 golden fixtures
  (`tests/analysis_reference/`). Bugs in existing analysis code are fixed as
  well (YIN, `estimate_key`, autocorrelation, mu-law, the resampler, ...; see
  *Fixed*), and the default onset peak picker finds onsets (see *Changed*). `documentation/LIBROSA_MIGRATION.md`
  (rendered as the `librosa_migration` module on docs.rs) maps every librosa
  function to its counterpart and lists every difference.

### Output changes in released (2.0.x) APIs

These change the output of existing operations for **integer** sample types
(`u8`, `i16`, `I24`, `i32`). Output for `f32` and `f64` audio is unchanged
except for the resampler (below).

- **`normalize` with `NormalizationMethod::ZScore` returns
  `AudioSampleError::Unsupported` for integer sample types.** It used to return
  z-scores truncated to the integers -1..=1, which is silence. Convert first
  with `to_format::<f64>()`.
- **`to_mono(MonoConversionMethod::Weighted(..))` and
  `to_mono(MonoConversionMethod::Center)` returned all-zero output** for integer
  audio; they now return the weighted sum and the channel average.
- `normalize` with `Mean` or `Median`, and `remove_dc_offset`, round integer
  results to the nearest value and saturate, instead of truncating toward zero
  (Mean of `[1, 2, 4]` as `i16` is now `[-1, 0, 2]`, was `[-1, 0, 1]`). `I24`
  no longer wraps on overflow.
- `resample`, `resample_by_ratio` and `StreamingResampler` (windowed-sinc
  tiers) evaluate the same filter specification as a two-stage cascade (FFT
  low-pass, then a short interpolator) and compute in the sample type's float
  (`f32` for `f32`, `i16`, `I24`, `u8`). This changes `f32` and `f64` output
  too: by about 1e-15 of the peak for 2:1 and 1:2, up to 3.5e-8 (f64) for
  other ratios, and by f32 round-off (about 4e-7) for `f32` input. Passband
  ripple, passband edge and stopband attenuation are unchanged (measured within
  0.5 dB).
- `to_mono(Average)`, `to_stereo(StereoConversionMethod::Pan(..))`, `pan` and
  `balance` round and saturate integer results instead of truncating. `pan` and
  `balance` no longer wrap `I24` on overflow, and for `u8` they scale around the
  mid-scale value 128.

### librosa-compatible API: precision and defaults

The librosa-compatible API is unreleased, so these are changes to the
`[Unreleased]` additions listed below, not to 2.0.x.

- **`magphase` computes `|D|` as `sqrt(re² + im²)`** in one vectorised pass
  (`hypot` only where the squares overflow or underflow), about 2-3x faster.
  The magnitude differs from `hypot` by at most 1 ulp (about 11% of the values
  of a 10 s STFT change, max relative change 2.2e-16), and the phase, divided
  by it, by at most 1-2 ulp.
- **`phase_vocoder` / `phase_vocoder_at` in `f64` carry the phase as a unit
  phasor** (`D / |D|` products) instead of summing `atan2` angles and taking
  `cos` / `sin`: the same quantity without the transcendental calls (about 6x
  faster). Output differs from the angle form by round-off (2.6e-14 of the peak
  on a 10 s STFT), within the existing 1e-9 agreement with librosa. `f32`
  keeps librosa's float32 angle arithmetic and is unchanged.

- **Analysis output follows the input precision.** The traits gain
  `type Float` (= `T::Float`), and their outputs are `Array*<Self::Float>` /
  `Array*<Complex<Self::Float>>`: `f32` for `u8`, `i16`, `I24` and `f32` audio,
  `f64` for `i32` and `f64` audio. The computation runs natively in that type,
  so `f32` analysis needs half the memory. The free functions on arrays are
  generic over `F: AudioFloat` and return the element type of their input;
  untyped float literals passed to them can need a suffix (`1.0_f64`). Filter
  tables (windows, mel and chroma bases, wavelets, weightings) stay `f64`
  functions and are rounded once when applied. Tempo, tuning estimates and
  event times stay `f64`. Result structs take a type parameter defaulting to
  `f64` (`PyinResult<F>`, `ReassignedSpectrogram<F>`, `DtwResult<F>`,
  `RqaResult<F>`, `ViterbiResult<F>`, `ViterbiBinaryResult<F>`,
  `FrequencyGrid<'a, F>`); unconstrained `transition_*` calls need `::<f64>`.
  Exceptions that compute in `f64` and round once: LPC's Burg recursion,
  the analysis STFT of `time_stretch` / `pitch_shift`, the polynomial fit of
  `poly_features`, and the resampling inside `pitch_shift` and the CQT.
- **Audio-returning operations return the input's sample type.**
  `AudioSpectrum::istft_matrix`, `AudioConstantQ::icqt`,
  `AudioConstantQ::griffinlim_cqt` and `AudioEffects::griffinlim_audio` return
  `AudioSamples<Self::Sample>` (they returned `AudioSamples<f64>`), and
  `operations::effects::clicks` is generic: `clicks::<T>`. The `AudioEffects`
  methods (`time_stretch`, `pitch_shift`, `preemphasis`, `trim_db`, `remix`,
  `harmonic`, ...) compute in `T::Float` instead of `f64`; `i16` results are
  within 1 LSB of the `f64` path re-quantised.
- **`librosa()` constructors** on every librosa-compatible config return
  librosa 1.0's defaults exactly (`DbConfig::librosa_power()` /
  `librosa_amplitude()` for the dB configs; `YinConfig::librosa(fmin, fmax)` and
  `PyinConfig::librosa(fmin, fmax)`). The golden-fixture tests use them.
- **Defaults that no longer follow librosa,** because librosa's default changes
  the data without being asked:
  - `DbConfig::power()` / `amplitude()` (and so `DbConfig::default()` and
    `MfccConfig::default()`) apply no dynamic-range floor (librosa:
    `top_db=80`).
  - `ChromaStftConfig.tuning` and `ChromaCqtConfig.tuning` (and
    `ChromaCensConfig`, `TonnetzConfig`) default to `Some(0.0)`; `None` still
    estimates the tuning from the signal (librosa's default).
  - `BeatTrackConfig.trim` defaults to `false` (librosa: `True`, which drops
    weak leading and trailing beats).
  - `GriffinLimInit::default()` is `Random(Some(0))`, so repeated calls give
    the same output (librosa: unseeded).
- **Values the caller must give:** `YinConfig` and `PyinConfig` have no
  `Default` (`new(fmin, fmax)`; librosa requires both, the crate used to
  supply C2..C7). `PeakPickConfig` has no `Default`/`new()`; use
  `for_onsets(sample_rate, hop_length)` (the old default hard-coded 22050 Hz
  and hop 512). `PcenConfig` has no `Default` (`new(hop_length)`; it must equal
  the spectrogram's hop). `SilenceConfig` has no `Default` (`new(top_db)`; the
  threshold decides how much `trim_db` removes). `ClicksConfig.hop_length` moved
  into `ClickPositions::Frames { frames, hop_length }`.
- Every other default equals librosa's. The defaults, with the choices a user
  may want to revisit (frame sizes in samples rather than seconds, `n_mels`,
  the mel scale, chroma and tempogram normalisation, tempo priors, CQT range),
  are summarised in `documentation/LIBROSA_MIGRATION.md` under *Defaults that
  differ from librosa*.

### Added

- `AudioFloat`, a sealed trait implemented by `f32` and `f64` that bundles what
  generic analysis code needs (`num_traits::Float` and `FloatConst` through
  `ndarray::NdFloat`, `Sum`, `Product`, `rustfft::FftNum` with `transforms`),
  with `F::of(f64)`, `F::of_usize(usize)` and `x.as_f64()` for conversions.
  `AudioSample` gains the associated type `Float` (the analysis float type of
  the sample type) and `to_float` / `from_float`. Implementations of
  `AudioSample` outside this crate must add them.
- `AudioProcessing::apply_window_f64` / `apply_window_f64_in_place` and
  `apply_filter_f64` / `apply_filter_f64_in_place` take the window or FIR taps
  as `f64` for every sample type, compute in `f64` and return the input's
  sample type (integer results rounded and saturated). For integer audio this
  allows fractional windows and taps outside [-1, 1] (`apply_filter` with `i16`
  taps clamps `[1.5, -0.5]` to `[32767, -16384]`). For `f32` / `f64` audio
  they give the same results as `apply_window` / `apply_filter`.

- `educational::explain` (`educational` feature): explanations computed from
  your settings, before anything runs. `ExplainDoc` holds a summary, the
  formulas the code evaluates, derived numbers, tables, trade-offs and
  warnings, and renders to text (`term-maths`), Markdown (`$$` maths for
  Jupyter) or an HTML fragment. The `Explain` trait is implemented for
  `StftParams`, `WindowType`, `SpectrogramParams`, `MelParams`, `MfccParams`,
  `IirFilterDesign`, `EqBand`, `CompressorConfig`, `LimiterConfig`,
  `VadConfig` and `OnsetDetectionConfig`; `audio.explain(&config)`
  (`ExplainFor`) uses the signal's sample rate and length; `explain::topics`
  covers sampling, aliasing, quantisation, the DFT, windows, YIN,
  autocorrelation pitch, LPC, the cepstrum, resampling and FIR filters.
- Learning guide (`guide` module, `educational` + `full_no_plotting`): a
  14-chapter course mapped to a speech and audio processing syllabus, with
  doctested chapters, a runnable lab per chapter
  (`examples/tutorial_NN_*.rs`) and a page for instructors. The chapter
  sources are plain Markdown with standard LaTeX maths, so they render in
  Markdown viewers and on GitHub; `build.rs` escapes the maths for rustdoc
  (checked by `tests/guide_math_roundtrip.rs` and a pre-commit hook that
  compares the maths in the `cargo doc` HTML with the source).
- [Illustrated book](https://jmg049.github.io/audio_samples/) (`book/`, not published with the crate):
  the guide as an mdBook with KaTeX maths and figures generated by a small crate
  (`book/figures/`) from the same library calls the chapters assert.
  `book/build.sh` builds it.

- `AudioSpectrum` trait (feature `transforms`, `operations::spectrum`): librosa-compatible
  `stft_matrix`, `istft_matrix`, `spectrogram_matrix`, `melspectrogram` and `mfcc_frames` for
  mono and multichannel audio, returning `(channels, features, frames)` arrays. Config structs
  `StftConfig` (with `win_length`, `pad_mode`), `MelSpectrogramConfig`, `MfccConfig` default to
  librosa 1.0's defaults.
- Free functions in `operations::spectrum`: `stft`, `istft` (with `length`), `frame`,
  `power_to_db` / `amplitude_to_db` (`DbConfig`: `ref` value or max, `amin`, `top_db`, per-channel
  axes), `db_to_power`, `db_to_amplitude`, `melspectrogram_from_spectrogram`, `mfcc_from_mel_db`
  (DCT types I-III, ortho/unnormalised, lifter), `delta` (Savitzky-Golay, all edge modes) and
  `stack_memory`.
- `operations::filterbanks` (feature `transforms`): `Window` / `get_window` (the standard
  window families, periodic or symmetric), `window_sumsquare`, `window_bandwidth`, and `mel_filterbank` with
  `MelFilterbankConfig` (Slaney or HTK scale, Slaney / none / Lp normalisation).
- `utils::audio_math`: `MelScale` with `hz_to_mel_with_scale`, `mel_to_hz_with_scale`,
  `mel_frequencies_with_scale`; librosa-compatible `time_to_samples`, `samples_to_frames`,
  `frames_to_samples`, `time_to_frames_floor`, `frames_to_time_with_offset` (floor semantics,
  negative values, optional `n_fft` offset), their `_slice` forms, `times_like`, `samples_like`.
- `utils::audio_math`: `hz_to_octs`, `octs_to_hz`, `a4_to_tuning`, `tuning_to_a4`,
  `cqt_frequencies`, `key_to_notes` and `key_to_degrees` (librosa semantics, Unicode/ASCII
  accidentals, modes, natural signs).
- `AudioFeatures` trait (feature `feature-extraction`, module `operations::features`): librosa 1.0-compatible
  frame-wise features returning `(channels, n, frames)` `f64` arrays, with configs whose `Default` is librosa's:
  `spectral_centroid_frames`, `spectral_bandwidth_frames`, `spectral_rolloff_frames`, `spectral_flatness_frames`,
  `spectral_contrast_frames`, `poly_features`, `rms_frames`, `zero_crossing_rate_frames`, `reassigned_spectrogram`.
- `*_from_spectrogram` free functions (librosa's `S=` path) for the spectral descriptors, and `rms_from_spectrogram`.
- `pcen` / `pcen_with_state` (librosa `pcen`, including `max_size`, `ref`, `zi`/`zf` streaming).
- Frequency weightings `a_weighting`, `b_weighting`, `c_weighting`, `d_weighting`, `z_weighting`,
  `frequency_weighting`, `multi_frequency_weighting` (`FrequencyWeighting`, `min_db` clipping) and
  `perceptual_weighting`.
- `operations::tonal` (feature `feature-extraction`): trait `AudioTonal` with librosa-compatible
  `chroma_stft` (`librosa.feature.chroma_stft`), `piptrack` (`librosa.piptrack`) and
  `estimate_tuning` (`librosa.estimate_tuning`); outputs are `(channels, n, frames)`, tuning
  estimates pool channels. Configs `ChromaStftConfig`, `PiptrackConfig` (+ `PiptrackReference`),
  `TuningConfig`, `ChromaFilterbankConfig`, `NormalizeConfig` default to librosa 1.0 defaults.
- Free functions `chroma_filterbank` (`librosa.filters.chroma`), `chroma_stft_from_spectrogram`,
  `piptrack_from_spectrogram`, `estimate_tuning_from_signal`, `estimate_tuning_from_spectrogram`,
  `pitch_tuning` and `normalize_array` (`librosa.util.normalize`: inf/-inf/0/p norms, axis,
  threshold, fill).
- `operations::constant_q` with trait `AudioConstantQ` (features `transforms` + `resampling`; chroma/tonnetz also need `feature-extraction`): librosa 1.0-compatible `cqt`, `vqt` (ERB-based `gamma` by default), `pseudo_cqt`, `hybrid_cqt`, `icqt`, `griffinlim_cqt` (deterministic `init=None`), `chroma_cqt`, `chroma_cens`, `chroma_vqt`, `tonnetz`, with configs `CqtConfig`, `VqtConfig`, `ChromaCqtConfig`, `ChromaCensConfig`, `ChromaVqtConfig`, `TonnetzConfig`, `CqtMode` (defaults = librosa defaults; `tuning = None` estimates the tuning as librosa does).
- Free functions `cq_to_chroma`, `wavelet`, `wavelet_lengths` (`WaveletConfig`), `chroma_cens_from_chroma`, `tonnetz_from_chroma` (librosa `filters.cq_to_chroma`, `filters.wavelet`, `filters.wavelet_lengths`, and the CENS / tonnetz post-processing).
- `operations::rhythm` (feature `beat-tracking`): trait `AudioRhythm`, a librosa 1.0-compatible
  rhythm pipeline. It provides `onset_strength`, `onset_strength_multi`, `onset_detect`,
  `tempogram`, `fourier_tempogram`, `tempo`, `beat_track` (Ellis dynamic programming, as in
  librosa 1.0), `plp`, `tempogram_ratio` and `hybrid_tempogram`.
  - Free functions: `peak_pick` (librosa `util.peak_pick`, with greedy, `dp_count` and
    `dp_value` methods), `onset_backtrack`, `tempo_frequencies`, `fourier_tempo_frequencies`
    and `metrogram`.
  - Precomputed-input forms: `*_from_db`, `*_from_envelope`, `*_from_tempogram` and
    `beat_track_with_bpm`, which also accepts time-varying tempo.
  - Config structs whose `Default` is librosa's default: `OnsetStrengthConfig`,
    `OnsetDetectConfig`, `PeakPickConfig`, `TempogramConfig`, `FourierTempogramConfig`,
    `TempoConfig`, `BeatTrackConfig`, `PlpConfig`, `TempogramRatioConfig` and
    `HybridTempogramConfig`.
  - Supporting types: `Aggregate`, `TempoLogPrior`, `FrameEvents` and `BeatTrack`.
- `operations::effects` (feature `effects`, now also enabling `sequence`) with the
  `AudioEffects` trait, librosa 1.0-compatible:
  `time_stretch` / `pitch_shift` / `preemphasis` / `deemphasis` / `trim_db` / `remix` /
  `harmonic` / `percussive` (each with an `_in_place` variant), `harmonic_percussive`,
  `split_db`, `lpc` (Burg), and `griffinlim_audio`.
- Free functions in `operations::effects`: `phase_vocoder` / `phase_vocoder_at`
  (librosa 1.0 algorithm), `preemphasis_with_state` / `deemphasis_with_state` (explicit
  `zi` / `zf`), `nonsilent_frames`, `softmask`, `hpss_masks` / `hpss_magnitude` /
  `hpss_spectrogram` (`librosa.decompose.hpss`: kernel sizes, power, margins,
  `reflect`-mode medians), `griffinlim` (fast Griffin-Lim with momentum; deterministic
  `ZeroPhase` or seeded random init), `nn_filter` / `nn_filter_recurrence`, `lpc`, `clicks`.
- Config types `PitchShiftConfig`, `SilenceConfig`, `ChannelAggregate`, `HpssMaskConfig`,
  `HarmonicPercussiveConfig`, `GriffinLimConfig`, `GriffinLimInit`, `NnAggregate`,
  `ClicksConfig`, `ClickPositions` (defaults = librosa defaults), re-exported at the crate root.
- `operations::pitch_tracking` (feature `pitch-analysis`): trait `AudioPitchTracking` with
  librosa-compatible frame-wise `yin(&YinConfig)` (`librosa.yin`) and `pyin(&PyinConfig) -> PyinResult`
  (`librosa.pyin`: f0, voiced flag, voicing probability), outputs `(channels, n_frames)`; array-level
  free functions `yin` / `pyin`; `UnvoicedFill` (librosa's `fill_na`). Config defaults are librosa
  1.0's, with `fmin`/`fmax` defaulting to librosa's recommended C2..C7.
- Free functions `interp_harmonics`, `salience` (`SalienceConfig`, `SalienceAggregate`) and
  `f0_harmonics` (`librosa.interp_harmonics` / `salience` / `f0_harmonics`) on
  `(channels, bins, frames)` spectrograms, with fixed or time-varying `FrequencyGrid`.
- `sequence` feature: `operations::sequence` module with librosa-compatible (1.0.0) sequence tools on
  `ndarray` feature matrices:
  - `dtw`, `dtw_with_cost`, `dtw_backtracking` with `DtwConfig` (metrics euclidean / sqeuclidean /
    cosine / cityblock / chebyshev, custom steps and weights, subsequence alignment, Sakoe-Chiba band)
    and `DtwResult` (accumulated cost, step matrix, warping path in librosa order).
  - `viterbi`, `viterbi_discriminative`, `viterbi_binary` (`bool` states; log-domain HMM decoding, librosa
    tie-breaking, optional `transition_min_prob` pruning).
  - Transition matrix builders `transition_uniform`, `transition_loop`, `transition_cycle`,
    `transition_local` (`TransitionWindow`: triangle, hann, hamming, blackman, boxcar).
  - `rqa` (recurrence quantification analysis) with `RqaConfig`.
  - `recurrence_matrix`, `cross_similarity` (dense `bool` connectivity links, as librosa) and
    `recurrence_matrix_weighted`, `cross_similarity_weighted` (distance / affinity weights with all
    librosa bandwidth heuristics), `recurrence_to_lag`, `lag_to_recurrence`.
  - `sync` / `sync_with` (beat-synchronous aggregation over the last axis; mean, median, max, min,
    sum or a custom reduction).
- `mu_law_encode(&[f64], mu) -> Vec<i64>` and `mu_law_decode(&[i64], mu) -> Vec<f64>` (`processing` feature, crate root): librosa's default quantised mu-law (`mu_compress`/`mu_expand` with `quantize=True`), bit-exact codes (`[-128, 127]` for mu = 255).
- librosa 1.0.0 golden-reference suite: generator `tests/reference/analysis/` (a `uv` project
  pinning librosa, NumPy, SciPy and soxr), fixtures `tests/fixtures/analysis/*.json`, tests
  `tests/analysis_reference/` (spectrum, features, tonal, constant_q, rhythm, effects, pitch,
  sequence, resample / mu-law, autocorrelation, YIN and note names), and `pre-commit` hooks that
  run them.
  - Constant-Q (`constant_q.json`): the non-resampled top octave matches librosa to round-off;
    decimated octaves agree to 1.25e-4 of the peak for the default CQT and <= 3.5e-4 away from
    the signal edges in every configuration (librosa resamples with soxr, the crate with its own
    resampler); edge-dominated
    configurations with deep decimation differ more at the edges (up to 0.28 of the peak for
    `early_downsample`, where librosa itself moves by 0.33 when switched to `res_type="polyphase"`).
  - Rhythm (`rhythm.json`): peak, onset and beat frames and tempi match exactly; envelopes and
    tempograms match to about 1e-14.
- `documentation/LIBROSA_MIGRATION.md`, rendered on docs.rs as the doc-only `librosa_migration`
  module: a librosa 1.0 to audio_samples equivalence table, every documented difference from
  librosa, and how agreement is verified.

- `IirFilterDesign::sos_coefficients`, `IirFilterDesign::frequency_response`,
  `SosFilter::from_sos_coefficients`, `SosFilter::sos_coefficients` and
  `SosFilter::filtfilt_in_place` (the last two return an error for
  non-biquad sections): SOS interchange as `[b0, b1, b2, a0, a1, a2]` rows,
  the common second-order-section layout.
- `BesselNorm` and `IirFilterDesign::with_bessel_norm`: Bessel filters
  normalised for magnitude (-3 dB at the cutoff, the default), phase or group
  delay.
- `IirFilterDesign::butterworth_bandstop`, `IirFilterDesign::chebyshev_i_band`,
  `EqBand::band_pass`, `EqBand::band_stop`.
- Golden-reference filter test suite (`tests/filter_reference.rs`): 594 IIR
  designs checked coefficient by coefficient, time-domain checks of causal and
  zero-phase filtering, and 512 RBJ biquads checked against the Audio EQ
  Cookbook formulas. Fixtures are regenerated by
  `tests/reference/generate_filter_fixtures.py`.

- `StreamingResampler` (`resampling` feature): a stateful, chunk-by-chunk resampler for continuous sources (e.g. audio being decoded live and fed to a playback device at a different sample rate). Uses the same delay-free windowed-sinc engine as `resample`/`resample_by_ratio` (no delay, exact total length, output equal to `resample` of the whole input), but keeps its filter state and any leftover input alive across calls instead of requiring the whole clip up front.

- `examples/librosa_bench/`: wall-clock benchmark of the librosa-compatible operations (JSON
  output), driven by the comparison harness in `benches/librosa_compare/`.

- `PeakPickConfig::new()` (same as `Default`).

### Fixed

- **Signal generators never return empty audio.** `sine_wave`, `cosine_wave`, the square,
  sawtooth and triangle waves (plain and band-limited), `chirp`, `exponential_chirp`,
  `fm_signal`, `am_signal`, `impulse`, `compound_tone`, `silence`, the noise generators,
  `exponential_bursts` and the stereo and multi-channel wrappers produced an empty, invalid
  `AudioSamples` for `Duration::ZERO` or any duration shorter than one sample: debug builds
  panicked on first use and release builds had undefined behaviour. A duration shorter than
  one sample now gives one sample. The sample count is `floor(duration * sample_rate)`
  computed exactly; it was computed in `f64`, which gave one sample fewer when the product
  rounded just below a whole number (1.001 s at 8 kHz gave 8007 samples, now 8008).
  `exponential_chirp` no longer returns NaN for a short, wide sweep (20 Hz to 20 kHz over
  1 ms overflowed its per-second growth factor), and `chirp` no longer returns NaN for a
  zero duration.
- **`BandLayout::erb` spaces its bands evenly on the ERB-number scale.** It spaced them evenly
  in the ERB *bandwidth* (`hz_to_erb`), which is affine in Hz, so every band had the same
  width in Hz. The band edges are now equal steps of E(f) = 21.4·log10(1 + 0.00437 f) Cam
  (Glasberg & Moore 1990): narrow bands at low frequencies, wide ones at high frequencies.
  The bands tile the bins `0..n_bins` without gaps or overlaps (the top band ends at
  `n_bins`), and when `n_bins` is too small to give every band a bin, an empty band is merged
  into the band above it, so the layout can have fewer than `n_bands` bands (it used to give
  overlapping bands). The bin ranges, centre frequencies and perceptual positions of the
  bands change, and with them the output of a codec or analysis configured with an ERB
  layout. Encoded audio is an in-memory structure with no serialised format, so no stored
  data is affected. New `hz_to_erb_number` and
  `erb_number_to_hz` in `codecs::perceptual::bands` convert between Hz and the ERB number.
- **`BandLayout::bark`, `BandLayout::mel` and `BandLayout::celt` tile the bins `0..n_bins`.**
  Each band's edges were rounded to bins on their own, so the layouts could leave bins out
  and, when `n_bins` was small, give overlapping bands. `bark` and `mel` left out the top
  bin (their last band ended at `n_bins - 1`), and `bark` also left out the bins below
  0 Bark (about 39.5 Hz, bins 0 to 6 of 4096 at 44.1 kHz). `celt` left out the bins above
  the table's last edge, 20 kHz, when Nyquist was above it (161 of 960 bins at 48 kHz), and
  gave overlapping bands at small `n_bins`. All three now build their bands as
  `BandLayout::erb` does: the first band starts at bin 0, the last ends at `n_bins`, the
  bands do not overlap, and a band that would hold no bin is merged into the band above
  it, so `bark` and `mel` can have fewer than `n_bands` bands and `celt` fewer than its
  table gives. Each scale's spacing is unchanged: the interior edges, centre frequencies and
  perceptual positions of bands that are not merged are the same as before. The outer
  bands of a layout gain the bins that were left out, which changes the output of a codec
  or analysis using these layouts (including `OpusCodec`, whose default layout is `celt`).
- **The links between the two librosa migration documents work on docs.rs.** The
  `librosa_migration` and `moving_from_librosa_rust` pages linked to each other by file name,
  which only works on GitHub; the rendered pages now link to each other's module.
- **`LimiterConfig::isp_limiting` detects true peaks.** The flag was accepted but ignored. When
  set, the limiter's peak detector reads the true (inter-sample) peak of its detector signal,
  interpolated at 4× (12-tap Kaiser-windowed sinc phases, as in ITU-R BS.1770), instead of the
  sample peaks: a full-scale sine at `f_s/4` sampled 45° off its peaks now reads 0 dBTP, not
  −3 dBFS. `LimiterConfig::default()` and the `transparent`, `mastering` and `broadcast` presets
  set it, so their output changes for material whose true peak exceeds its sample peak (high
  frequencies, sharp edges); set `isp_limiting = false` for sample-peak detection.
- **The `SideChainConfig` filters, pre-emphasis and mix are applied.** They were validated but
  ignored. When `side_chain.enabled`, the compressor and limiter detector input is
  `(1 − external_mix)·x + external_mix·s` in the `*_sidechain` methods (the main signal `x`
  alone in the others), then a 2nd-order Butterworth high-pass at `high_pass_freq`, a
  2nd-order Butterworth low-pass at `low_pass_freq` and a first-order high shelf of
  `pre_emphasis_db` (unity at DC, half the gain at 2 kHz). Only the detector is filtered. Plain
  `apply_compressor`, `apply_limiter` and `get_gain_reduction` now apply the filters when the
  side chain is enabled. `SideChainConfig::disabled()` (the default) now sets
  `external_mix = 1.0`, so `config.side_chain.enable()` still drives the detector from the
  side-chain signal alone. `validate` rejects NaN filter frequencies and mixes, and a
  pre-emphasis that is not finite or outside ±40 dB. `get_gain_reduction` validates its
  configuration. The `dynamic-range` feature now enables `iir-filtering`.
- **Side-chain compression and limiting accept multi-channel audio.** A mono side-chain signal
  drives every channel of the main signal; a multi-channel one with the same channel count
  drives them channel by channel. Other combinations are an `AudioSampleError::Parameter`
  (multi-channel input always was).
- **`VadMethod::Spectral` works.** It returned `AudioSampleError::Unsupported`. A frame is now
  speech when its RMS level reaches `energy_threshold_db` and at least `spectral_ratio_threshold`
  of its energy (Hann window, real FFT of length `frame_size`) lies between `speech_band_low_hz`
  and `speech_band_high_hz` (defaults: 0.6 of the energy in 300-3400 Hz). It rejects loud
  broadband noise, hum and hiss that the energy method accepts. A band above the Nyquist
  frequency, or one with no FFT bin at the frame size, is an `AudioSampleError::Parameter`. The
  `vad` feature now depends on `realfft`.
- **No dead-code warnings on partial feature sets.** Building with `iir-filtering` but not
  `pitch-filterbank` warned that `bandpass_order` was never used, and building with `sequence`
  but not `effects` warned about the recurrence-link helpers. Each is now compiled only with the
  feature that uses it. `pitch-analysis` with `feature-extraction` or `feature-inversion` warned
  about vectorised helpers that only the `beat-tracking` and `effects` modules use.

- **IIR high-pass filters of order ≠ 2 were mirrored around fs/4.** The
  Butterworth and Chebyshev I high-pass designs were derived from the
  low-pass with `z → -z`, which maps the cutoff `fc` to `fs/2 - fc`: a
  "4th-order 100 Hz high-pass" at 48 kHz attenuated everything by > 120 dB.
  All families and responses now use one analog-prototype pipeline: prototype
  zeros, poles and gain, the low-pass to low/high/band transformation, the
  bilinear transform, then pairing into second-order sections.
- **Odd-order Butterworth / Chebyshev I filters had a doubled real pole**,
  i.e. an order-`N` request produced a wrong order-`N+1` filter (-6 dB instead
  of -3 dB at the cutoff).
- Chebyshev I filters were renormalised to 0 dB at DC (even orders) or the
  band centre, shifting the passband up by the ripple; the passband now
  ripples between 0 and -`rp` dB, as the Chebyshev I definition requires. Butterworth /
  Chebyshev II / Bessel band-pass filters were normalised at the un-warped
  geometric centre, leaving a small gain error.
- `filtfilt` uses steady-state initial conditions for each pass and pads by
  `3 · (2·n_sections + 1)` samples (less for first-order sections);
  previously the edges were off by up to ~6e-3.
- Bessel prototypes are accurate to f64 precision up to order 24 (the
  Durand-Kerner root finder lost accuracy beyond order ~12).
- `low_pass_filter`, `high_pass_filter` and `band_pass_filter` were not
  real first-order filters: the low-pass used `α = 2π·fc/fs` and became
  unstable (output → ∞) for cutoffs above ~fs/π (e.g. 20 kHz at 48 kHz); the
  high-pass computed in the sample type, so for integer audio (e.g. 16-bit WAV)
  its coefficient truncated to zero and it output silence. They are now
  first-order Butterworth filters, and `band_pass_filter` is a first-order
  Butterworth band-pass between its two edges.
- RBJ low/high shelf EQ bands used `sqrt(2A)·α` instead of the cookbook's
  `2·sqrt(A)·α`, effectively scaling Q by √2 (up to ~0.8 dB error).
- `apply_filter` (FIR) computed a correlation rather than a convolution, so
  asymmetric kernels were applied time-reversed. It now computes the
  convolution over the positions where the kernel lies wholly inside the
  signal ("valid" mode), accumulates in `f64`, and no longer overflows for
  integer samples.
- EQ band validation rejects NaN frequency / Q / gain.
- Numerically degenerate IIR specifications (e.g. a ripple so small that
  `10^(rp/10) - 1` underflows) return a `Parameter` error instead of
  panicking or producing NaN / all-zero output, and edges within ~1e-5 of
  Nyquist no longer overflow the gain computation.
- **Float → `i16`/`i32` sample conversion was not the inverse of
  `i16`/`i32` → float**: it scaled negatives by `MAX` instead of `-MIN` and
  truncated instead of rounding, so every negative sample moved one LSB
  towards zero on an int → float → int round trip and any processing of
  16-bit audio (filters, EQ, gain) added a half-LSB bias. Conversion now
  scales asymmetrically and rounds half away from zero (as `I24` and `u8`
  already did): `-1.0 → i16::MIN`, and int → float → int is the identity for
  every value. The `simd` conversion paths match bit-for-bit.
- YIN (`detect_pitch_yin`, `track_pitch` with `PitchDetectionMethod::Yin`, `yin_pitch_detection`): the cumulative-mean normalised difference now includes every lag from 1 (lags below the `max_frequency` limit were zero, inflating the CMND); the first sub-threshold dip is followed to its local minimum (a ±5-lag window stopped on the flank of low-pitch dips, up to +53 cents at 82 Hz); and the period is refined by parabolic interpolation (it was an integer: 440 Hz read as 441 Hz). Errors on a 110-880 Hz glide drop from 8-17 cents median / 32-72 max to 0.8-2.7 / 2.4-4.8 cents.
- `estimate_key` rotated the key profiles the wrong way, reporting every non-C key as its mirror image (D major as A# major).
- `frequency_to_note` labelled every frequency below ~7.9 Hz as "C-1" (saturating cast); it now returns `ParameterError::OutOfRange` outside MIDI `0..=127`, as above G9.
- `AudioStatistics::autocorrelation` divided by the FFT size twice, so values were too small by the zero-padded FFT length; it now returns the documented unbiased estimate (`r[k] * (n - k)` is the raw lag sum `Σ x[j] x[j+k]`).
- `complex_onset_detection` / `onset_detection_function_complex` panicked (`unreachable!`) for every preset on any input long enough for two CQT frames.
- `spectral_centroid`, `spectral_rolloff`, `spectral_bandwidth` and `spectral_slope` used a wrong frequency axis for odd-length signals (bin spacing sr/(n±1) instead of sr/n).
- `zero_crossing_rate` on multichannel audio summed the crossings of all channels but divided by one channel's duration (two identical channels gave twice the mono rate); it is now the mean of the per-channel rates.
- Opus codec: `levinson_durbin` returned the order p-1 LPC solution padded with a stale coefficient instead of the order-p solution.
- `mu_compress` used `ln(mu|x| + ln(1+mu))` instead of `ln(1 + mu|x|)` (0 mapped to 0.309, ±1 to ±1.003); it now computes `sign(x) ln(1 + mu|x|) / ln(1 + mu)`. `mu_compress`/`mu_expand` on integer sample types rescaled `mu` like a sample (255 became 255/32768); the raw numeric value is now used. Both reject non-finite or non-positive `mu`.
- `trim_all_silence` discarded the audio before every silent gap shorter than the minimum (a 1 s tone came back as 24 samples); it now removes exactly the silent runs at least `min_silence_duration_seconds` long.
- Resampling (`resample`, `resample_by_ratio`, `AudioProcessing::resample*`): Medium/High output was delayed by the filter delay (64/128 input samples) and lost the tail; `Fast` downsampling was plain decimation with no anti-aliasing. All sinc paths now use a delay-free Kaiser-windowed sinc interpolator at exact rational positions (f64), with exact output length `ceil(n * out / in)`; `High` has a passband to 0.913 of the lower Nyquist frequency and 125 dB stopband attenuation. `Fast` downsampling is anti-aliased; `Fast` upsampling is unchanged (linear interpolation).
- `to_mono(Average)` averaged stereo f64/i32 in f32 (precision loss) and summed >2 integer channels in the sample type (overflow); `to_stereo(Left/Right)` on **mono** input returned mono / errored; it now gives `[m, 0]` / `[0, m]`. On multi-channel input `Left`/`Right` still extract channel 0 / 1 as a mono signal, exactly as in 2.0 (unchanged; use `extract_channel` for clarity).
- Pitch-shift perturbation (`PerturbationMethod::PitchShift`): wrong instantaneous-frequency estimate (no bin de-trending, sign-preserving `%` wrap), incoherent phases for colliding bins, output 68 samples short, and multichannel input failed with a shape error. A 440 Hz tone shifted +2 st now peaks at 494.0 Hz (was 505.7 Hz).
- `pad_samples_right` could return one sample fewer than requested (samples -> seconds -> samples truncation).

- Resampling: the per-thread filter-table cache is now a bounded LRU (at most 8 tables / 64 MiB per
  thread). It previously grew without limit, by up to tens of MB per distinct rate pair (e.g. pitch
  shifting by arbitrary steps).

- **Resampling: excessive memory use for steep decimation.** Strongly decimating ratios built a very large
  interpolated filter table (48000 -> 101 Hz at `High`: 2.8 GB and 12 s, kept in the per-thread cache;
  192000 -> 101 Hz aborted the process). The interpolated table now uses `ceil(4096 * L/M)` rows per input
  sample when downsampling (same interpolation accuracy), kernels larger than the 64 MiB cache budget are
  not retained, and ratios that would need more than 2^25 coefficients return a `ParameterError` from
  `resample`, `resample_by_ratio` and `StreamingResampler::new` instead of aborting.
- **Non-finite audio is rejected by the librosa-compatible operations** (`AudioSpectrum`, `AudioFeatures`,
  `AudioTonal`, `AudioConstantQ`, `AudioRhythm`, `AudioEffects`) with a `ParameterError`; previously a
  single NaN produced meaningless output without an error.
- **Extreme parameters no longer abort the process**: `mu_law_encode` (very large `mu`; `mu > 2^53` is an error),
  `pyin` (very small `resolution`), `tempo`/tempograms (very large `ac_size`/`win_length`), `estimate_tuning`/
  `pitch_tuning` (very small `resolution`), `clicks` and `time_stretch` (very small `rate`) validate derived buffer sizes.
- `peak_pick` no longer overflows with very large window/`wait` parameters.
- `PeakPickingConfig::set_min_peak_separation_ms` no longer panics when the separation rounds to zero
  frames (or is NaN / negative); it clamps to one frame.
- `resample_by_ratio` rejects ratios whose target rate exceeds `u32::MAX` Hz, and non-finite ratios.
- **`resample` and `resample_by_ratio` with `ResamplingQuality::Fast` upsampling
  interpolate `i32` and `f64` audio in `f64`**, as every other resampling path
  does; they converted to `f32` first, so output was only accurate to about
  1.2e-7 of full scale. `i32` and `f64` output changes by up to that amount;
  `u8`, `i16`, `I24` and `f32` output is unchanged. Fast upsampling now reads
  the input in place and writes the output directly, which makes it several
  times faster.

- Size-driven building blocks return `ParameterError` instead of aborting on a failed allocation (or
  panicking with "capacity overflow"): `get_window`, `window_bandwidth`, `window_sumsquare`,
  `mel_filterbank`, `stft`, `istft`, `frame`, `stack_memory`, `transition_*` (`n_states^2 > 2^28`),
  `chroma_filterbank`, `cq_to_chroma`, `wavelet`, `beat_track_with_bpm`.
- The maximum filters behind `onset_strength(max_size=)` and `pcen(max_size=)` scan at most one padding
  period, so a very large `max_size` no longer runs for hours (results unchanged).
- `clicks` uses saturating arithmetic when placing clicks.


### Fixed (correctness for teaching use)

Each fix below has a regression test (`tests/*_regressions.rs`). Several
change numerical output so that it follows the documented definition. Related
fixes are listed under *Fixed* above: YIN, `estimate_key`, `autocorrelation`
scaling, `levinson_durbin`, the resampler, `complex_onset_detection`, the
odd-length spectral bin spacing, `frequency_to_note` and
`mu_compress`/`mu_expand`.

- **Dynamics:** the envelope follower used the release time almost
  everywhere (a 1 ms attack reached 3 % instead of 63 % after 1 ms), so every
  compressor, limiter, gate, expander and `attack_decay_envelope` was too slow
  to react. Lookahead had no effect. The soft knee was non-monotone (now the
  Giannoulis/Massberg/Reiss quadratic knee); the soft limiter overshot its
  ceiling statically; gate ratio now means a 1:R downward expander;
  `set_detection_method` resizes the RMS window. `LimiterConfig::isp_limiting`
  and the `SideChainConfig` filters are applied (see *Fixed* above).
- **Statistics:** `mean`/`variance`/`cross_correlation` wrapped or panicked
  on integer audio (also breaking `remove_dc_offset`); multi-channel
  `variance` now pools all samples; u8 zero crossings are counted about 128;
  `align_signals` never searched any lag; `detect_fundamental_frequency`
  returned sub-harmonics; `detect_sample_rate` tested the wrong bins and now
  returns `Ok(None)` when no cutoff is found.
- **Processing:** gains, peak/min-max normalisation, fades and `mix` on
  integer audio truncated the gain to an integer (silence on i16); median
  normalisation subtracted the middle sample, not the median; `GaussianNoise`
  perturbation added uniform noise at the wrong SNR (and pink was white);
  `am_signal` depth now follows the standard AM definition.
- **Spectral:** `power_spectral_density` now has Welch density scaling
  (power per Hz; it was off by N·Σw²/2); spectrograms, mel, MFCC, chroma, gammatone
  and CQT of integer audio used a raw cast (i16 power 2³⁰ too large);
  `HpssConfig::num_freq_bins` for odd FFT sizes; spectrum/phase plot axes and
  spectrogram plot sample rate.
- **Rhythm:** the beat grid drifted; onset envelope smoothing used a sample
  count as frames; `pick_peaks` ignored the adjusted threshold window.
- **VAD:** a signal shorter than one frame with `pad_end = false` returns an
  error (was undefined behaviour); `VadMethod::Spectral` is implemented (see
  *Fixed* above).
- **Documentation:** about 150 formulas and claims corrected so that the docs
  state what the code computes (conventions, normalisation, units, dB
  references), with the conventions that vary between references stated
  explicitly (symmetric Hann, Slaney mel on power, unnormalised DCT-II with
  lifter 22, absolute dB floor, HTK `audio_math` mel helpers, ZCR in crossings
  per second). The perceptual
  codec docs were scientifically corrected and the Opus module is described
  as an Opus-inspired teaching codec, not bitstream compatible.

### Changed

- **`OnsetDetectionConfig` no longer has `threshold`, `min_onset_interval_secs` or
  `pre_emphasis`**, and `OnsetDetectionConfig::new` no longer takes them. No detector read
  them. Each duplicated a `PeakPickingConfig` setting that the detectors do read: the threshold
  floor (`adaptive_threshold.min_threshold`), the minimum spacing between onsets
  (`min_peak_separation`, which the presets set from seconds) and the pre-emphasis of the
  detection function (`pre_emphasis`, `pre_emphasis_coeff`). The explanation of an
  `OnsetDetectionConfig` no longer lists them as ignored.
- **`NdResult::into_array1_unchecked` and `into_array2_unchecked` are removed.** They were
  `unsafe` but could not cause undefined behaviour (they panicked on the other variant).
  Use `into_array1` / `into_array2`, which return `None` for the other variant, or match on
  the enum.
- **`FixedSizeAudioSamples` and `FixedSizeMultiChannelAudioSamples` keep their size.** They
  no longer implement `DerefMut` or `AsMut` and have no `samples_mut`, through which an
  in-place operation (trimming, padding, resampling, channel conversion) could leave a buffer
  whose length or channel count no longer matched `N` or `C`. They still dereference to
  `AudioSamples` for reading. Samples are written by indexing (`block[i]`,
  `block[(channel, i)]`), `view_mut`, `as_slice_mut`, `apply`, `apply_with_index` (mono) and
  `copy_from`; `modify` runs any in-place `AudioSamples` operation and returns an
  `AudioSampleError::Layout` error, with the buffer reset to zeros, if it changed the size.
  `into_inner` returns the `AudioSamples`. `FixedSizeAudioSamples::from_1d` returns an
  error unless the slice holds exactly `N` samples (it accepted any length).
- **`StereoAudioSamples` always has two channels.** Its field is private and it no longer
  implements `DerefMut` or `AsMut`, through which an in-place operation (`to_mono_in_place`,
  or assigning other audio) could leave a `StereoAudioSamples` with one channel or more than
  two. It still dereferences to `AudioSamples` for reading. Samples are written by indexing
  (`stereo[(channel, i)]`), `view_mut`, `as_slice_mut`, `apply` and `copy_from`; `modify`
  runs any in-place `AudioSamples` operation and returns an `AudioSampleError::Layout`
  error, with the buffer reset to two channels of zeros, if it left anything other than
  stereo audio (a length change is allowed). `samples` borrows and `into_inner` returns the
  `AudioSamples`, replacing `stereo.0`.
- **`multichannel_compound_tone` takes `n_channels: NonZeroUsize`** (was `usize`, and 0
  panicked).
- **Onset peak-picking presets are specified in seconds and take the sample rate.**
  `PeakPickingConfig::music`, `speech` and `drums` used lengths sized as audio samples (a
  2048-frame threshold window and a 1024-frame separation for `music`), which on an onset
  strength function span many seconds, so they found almost nothing. They now take
  `(sample_rate, hop_size)` and convert fixed durations to frames: threshold windows of 0.2 s
  (`music`, `speech`) and 0.1 s (`drums`), minimum separations of 0.1 s, 80 ms and 30 ms. Like
  the default, each floors the threshold at 0.1 of the normalised strength and uses no median
  filter. The onset presets that use them take the sample rate and build the peak picker for
  their own hop: `OnsetDetectionConfig::{percussive, musical, speech}(sample_rate)`,
  `SpectralFluxConfig::{percussive, musical}(sample_rate)` and
  `ComplexOnsetConfig::{percussive, musical, speech}(sample_rate)`. Pass the rate of the audio
  the configuration is used on, e.g. `OnsetDetectionConfig::percussive(audio.sample_rate())`.
- **`AudioSamples`' `Display` output is one line, and `{:#}` previews the channels.** `{}`
  prints `AudioSamples<f32>: 2 ch × 48000 samples @ 48000 Hz (1.000 s)` (sample type, channels,
  samples per channel, sample rate, duration) with no trailing newline and no samples. `{:#}`
  adds one line per channel, up to eight, with its first and last three samples (all of them
  when there are at most six). It used to print `x` instead of `×`, end the header with a
  newline, add a sample preview to `{}`, and lay `{:#}` out differently for mono and
  multi-channel audio. The sample type is the crate's label (`I24`, not `i24::I24`).
- **Setters and lookups that panicked on bad arguments return errors.**
  `HpssConfig::set_stft_params` returns `AudioSampleResult<()>` and rejects a
  `hop_size` larger than `n_fft` with `AudioSampleError::Parameter`, leaving the
  configuration unchanged. `PitchClass::from_index` returns
  `AudioSampleResult<PitchClass>` (an index above 11 is an error);
  `PitchClass::ALL` lists the twelve classes in order.
  `DistanceMetric::distance` returns `AudioSampleResult<F>` (vectors of
  different lengths are an error). `SampleType::from_bits` returns
  `Option<SampleType>` (`None` for a width no sample type has).
- **`replace_with_vec` and `replace_with_vec_channels` accept one-channel multi-channel
  audio** (from `zeros_multi` with one channel) and keep its layout; they returned an error
  because they treated every one-channel buffer as mono. The `replace_with_vec` docs now say
  that multi-channel samples are planar (they described them as interleaved).
- **`AudioSamples::apply_to_channel_data` accepts any memory layout.** Channels
  of non-contiguous multi-channel storage are copied into a buffer, passed to
  the callback and written back; `try_apply_to_channel_data` still reports
  such storage as an error.
- **Waveform and spectrogram plots with `ChannelManagementStrategy::Separate`
  (the default) reject audio with more than `MAX_SEPARATE_CHANNELS` (8)
  channels** with `AudioSampleError::Parameter`; they panicked.

- **`f64` decimal logarithms are correctly rounded.** `power_to_db`,
  `amplitude_to_db`, `perceptual_weighting`, the `A`/`B`/`C`/`D` frequency
  weightings (`frequency_weighting`, `multi_frequency_weighting`) and the
  features built on them (`mfcc`, `spectral_contrast`) take `log10` of `f64`
  values with a vectorised kernel instead of the C library's `log10`. Each
  logarithm is the correctly rounded value except within about 2^-70 of a
  rounding boundary, and differs from glibc's (which is not correctly rounded)
  by at most 1 ulp, toward the exact result. Output values change by at most
  2 ulp for the dB conversions and at most 8e-14 dB for the weightings. Results are the same on machines
  with and without FMA.

- Filter parameter validation accepts any edge in `(0, Nyquist)` (the previous Chebyshev/elliptic `0.95·Nyquist` limit is gone), any
  positive ripple is accepted (was ≤ 5 dB), and the maximum order is 24
  (was 12).
- `processing` now enables `iir-filtering` (the simple filters are built on it).
- A multi-band `ParametricEq` is applied as one SOS cascade in a single pass,
  with the output gain folded in.
- `PeakPickingConfig::default()` (used by `OnsetDetectionConfig::default()`, `ComplexOnsetConfig::default()` and `SpectralFluxConfig::complex()`) now uses a 9-frame delta threshold (delta 0.07) with an absolute floor of 0.1, a 3-frame minimum separation and no median filter. The old defaults (1024-frame threshold window, 3-point median filter, 512-frame separation) found about 10% of onsets; `detect_onsets` with the default config now finds all 10 notes of a test sequence (was 1).
- **The energy onset detectors use a constant-Q CQT.** `OnsetDetectionConfig::default()`,
  `OnsetDetectionConfig::speech()` and `SpectralFluxConfig::musical()` use the new
  `onset::onset_cqt_params()`: `CqtParams::onset_detection()` with the constant Q of its bin
  spacing, `1/(2^(1/24) − 1) ≈ 34.1`, instead of 0.5. `OnsetDetectionConfig::musical()` uses
  `CqtParams::musical()` with Q 16.8 instead of 1.0. At Q 0.5 a kernel was half a period of its
  centre frequency long, so its magnitude depended on the phase of the signal: a decaying tone
  gave a fluctuating detection function with extra peaks, and the detection-function peaks of
  similar clicks differed by a factor of 100 or more (now about 3). With the kernels centred in
  the frame (`spectrograms` 2.2) the default configuration reports clean onsets within one hop
  (11.6 ms at 44.1 kHz), mostly in the frame just before the onset; they were reported about
  30 ms early.
- **The peak picker no longer pre-emphasises by default.** `PeakPickingConfig::default()` and
  the `music`, `speech` and `drums` presets set `pre_emphasis` to `false` (their coefficients
  are kept for when it is switched on). Pre-emphasis `o[i] − α·o[i−1]` on a detection function,
  itself a difference of spectra, moves every peak to the frame where it rises fastest: after
  log compression the first frame above the floor. `SpectralFluxConfig::musical` reported clicks
  29 to 32 ms early and `OnsetDetectionConfig::musical` found 5 of 8 clicks; both now find all 8
  within one hop.
- **The onset presets do not log-compress.** `SpectralFluxConfig::{percussive, musical,
  complex}` and every `ComplexOnsetConfig` preset set `log_compression` to 0 (was 10, 100,
  100 and 1000, 100, 50, 100). The detection function is in the units of the spectrogram, so
  `ln(1 + C·x)` depends on the signal level, and it lifted the ripple between onsets past the
  peak picker's floor: on a melody the complex default reported 11 onsets for 6 notes.
- `OnsetDetectionConfig::{percussive, musical, speech}` set the running median of their
  adaptive threshold in seconds (0.1 s, 80 ms and 50 ms) and convert it to frames at the
  sample rate and hop, as the peak-picking lengths are. The percussive preset's fixed 5 frames
  spanned 29 ms at 44.1 kHz, shorter than an onset's peak in the detection function, so the
  twice-the-median threshold removed sharp tonal notes (0 of 8 found); it finds all 8 at
  22.05, 44.1 and 48 kHz. The musical and speech lengths are unchanged at 44.1 kHz.
- `SpectralFluxConfig::musical` uses `SpectralFluxMethod::Energy`, the rectified flux (was
  `Magnitude`, which counts decays and delayed onsets at 22.05 kHz by 25 to 31 ms).
  `SpectralFluxConfig::complex` uses `SpectralFluxMethod::RectifiedComplex` (was `Complex`).
- **The complex-domain onset detectors work.** On a four-click track
  `complex_onset_detection` found one click; every `ComplexOnsetConfig` preset and
  `SpectralFluxConfig::complex` now find all clicks of a click track within one hop and all
  notes of a melody within 30 ms, at 22.05, 44.1 and 48 kHz. The changes:
  - They compute the CQT on centred frames of `window_size` samples
    (new `onset::complex::cqt_frames`, whose moduli equal `cqt_magnitude_spectrogram`), like
    the energy detectors, instead of `constant_q_transform`'s uncentred frames of
    `min(signal_len, 16384)` samples. `window_size` is honoured, frame `t` is reported at
    `t·H/f_s`, and onsets in the first and last 0.19 s of a signal are no longer lost.
  - The presets use `onset_cqt_params()` (Q 34.1) instead of `CqtParams::onset_detection()`
    (Q 0.5, half-period kernels with which every detection function found 3 to 5 of 8 clicks).
  - The phase term of `onset_detection_function_complex` is the magnitude-weighted
    second-difference phase deviation of Dixon (2006), new
    `onset::complex::weighted_phase_deviation`, and `phase_deviation_matrix` returns it. The
    unweighted deviation from each bin's centre frequency (`complex::phase_deviation`, still
    available) is non-zero for every steady tone off a bin centre and in every silent bin, so
    on sparse material it swamped the onsets.
  - `flux::complex_flux` (`SpectralFluxMethod::Complex`) computes the complex-domain function
    of Duxbury et al. (2003) and Bello et al. (2004), `Σ|X[t] − X̂[t]|` with the prediction
    `X̂` keeping the previous magnitude and phase advance, and `flux::rectified_complex_flux`
    (`RectifiedComplex`) its rectified form (Dixon, 2006). They computed `Σ|X[t] − X[t−1]|`,
    which is non-zero for any steady tone, and a copy of the energy flux. Both are zero for
    the first two frames.
- `note_to_midi` (and so `note_to_frequency`) accepts a wider note grammar: lowercase letters, any run of `#` `♯` `b` `!` `♭` `𝄪` `𝄫` `♮` accidentals (B#3 = 60, Cb4 = 59, double accidentals), signed octaves (`C-1` = 0) and a cents suffix rounded half to even (`A4+50` = 70). The octave remains required and the result remains a `u8` in `0..=127`.
- `BeatTrackingData::beat_times` / `track_beats_core` are now sorted chronologically and de-duplicated (they were in detection order). `BeatTrackingData::tempo_bpm` is documented as the requested tempo (it is not estimated); its `Display` prints "Tempo:".
- `resampling` feature: Medium/High/Fast downsampling take 2-3x longer than before for the same ratio, because their anti-aliasing filters are longer and now correct.
- The `pitch-analysis` feature now also enables `sequence` (pYIN's Viterbi decoding).
- `realfft` is now a direct optional dependency of the `transforms` feature (it was already a
  transitive dependency via `spectrograms`).
- Documentation: `hz_to_mel`, `mel_to_hz`, `mel_scale` and `mel_frequencies` state that they use
  the HTK scale; `time_to_frames` documents its rounding; the two `seconds_to_samples` functions
  document their different rounding.

- Performance (results unchanged up to floating-point round-off):
  - `stft`: blocked output transpose, no whole-signal scratch buffer (~2x faster).
  - Spectrogram magnitudes use `re² + im²` instead of `hypot`; mel products visit only each
    filter's non-zero bins (melspectrogram ~2.8x, mfcc ~2.4x faster).
  - Whole-buffer resampling with small rate ratios (2:1, 1:2, 3:1, 3:2, ...) evaluates the same
    polyphase filter with FFTs (44100 -> 22050 Hz ~4x faster; `cqt` ~3x faster).
  - `spectral_contrast` uses partial selection for the band quantiles (~2.4x faster, bit-identical).
  - Phase vocoder (`time_stretch`, `pitch_shift`) computes each frame's phase and magnitude once
    (~1.45x / ~1.5x faster, bit-identical).
  - Fewer whole-signal copies in `AudioEffects` methods returning audio.
- The `resampling` feature depends on `realfft` directly.

- **Resampling / `pitch_shift`: filter tables are shared and cheap to build.** Interpolated (awkward-ratio)
  tables depend only on quality and relative bandwidth, so all upsampling ratios of one quality share one
  table, sampled from a per-quality prototype, so `pitch_shift` with a new `n_steps` no longer builds a
  table of its own and a sweep over many distinct shifts runs about five times faster. Common (small-L) ratios are
  bit-identical; awkward ratios change below the table-interpolation error (< -120 dB).

## 2.0.0

A breaking release that unifies the public API.

### Added

- IIR filters: Chebyshev II, Elliptic (Cauer), and Bessel designs, plus
  band-stop responses and a corrected band-pass transform, applied through
  `apply_iir_filter`, checked against reference designs.
- Zero-phase `filtfilt` and a design-once streaming `SosFilter`
  (`from_design` / `process_block`).
- Spectral feature suite on `AudioStatistics`: bandwidth, flatness, contrast,
  slope, and crest, alongside the existing centroid and rolloff.
- Tempo estimation (`estimate_tempo`) on `AudioBeatTracking`.
- Generators: `exponential_chirp`, band-limited square/sawtooth/triangle
  oscillators, and `fm_signal`.
- Comparison metrics: `psnr`, `segmental_snr`, `log_spectral_distance`, and
  per-channel `correlation`/`mse`/`snr`.
- Plots: phase spectrum and Lissajous (stereo X-Y).
- `windows_ref()`: a borrowing, zero-copy window iterator.
- Educational explanations for the dynamics, EQ, and resampling operations.
- Benchmarks for conversions, transforms, generation, and dynamics.

### Changed

- `AudioSamples` fields are private; use `data()`, `data_mut()`,
  `into_data()`, `into_data_borrowed()`, and `sample_rate()`.
- Every transforming operation now has a borrowing `op(&self) -> Result<Self>`
  (the unsuffixed name) and an `op_in_place(&mut self) -> Result<()>`. Methods
  that previously consumed `self` now borrow; methods that previously mutated
  `&mut self` are renamed with the `_in_place` suffix.
- Channel indices are `usize` (were `u32`); counts remain `ChannelCount`.
- `power_spectral_density` returns `Psd`; `track_pitch` returns `PitchContour`;
  `estimate_key` returns `Key { tonic, mode, confidence }`.
- `apply_gate`, `apply_expander`, and `apply_three_band_eq` take config structs
  (`GateConfig`, `ExpanderConfig`, `ThreeBandEqConfig`).
- `spectral_centroid` and `spectral_rolloff` take a `ChannelReduction` argument.
- `median` renamed to `midpoint_sample`; `AudioTypeConversion::as_float`
  removed (use `as_f64`).
- `SampleType: TryFrom<&str>` errors with `EnumParseError` (was `()`), and gains
  `FromStr`.
- `EnvelopeFollower::process` no longer takes a per-call detection method; it
  uses the one set at construction.
- Minimum supported Rust version is 1.87. Requires `spectrograms` 1.4.4.

### Fixed

- Peak/notch EQ gain used base `10.04` instead of `10.0`.
- The non-rectified complex onset detection function read the phase buffer as
  magnitude.
- `compound_tone` applied `sin` to the raw time value rather than the full
  phase argument.
- Seeded `brown_noise` returned a single sample regardless of duration.
- `detect_dynamic_range` computed RMS from the sample mean instead of the mean
  of squares.
- `from_interleaved_slice` did not deinterleave multi-channel input.
- `swap_channels` transposed the array instead of swapping the two rows.
- `apply_eq_band` corrupted multi-channel input.
- YIN's backward neighbourhood search was disabled by a shadowed variable.
- Multi-channel `trim_silence` compared signed values rather than magnitude.

### Performance

- Thread-local FFT planner reuse across the transforms and statistics paths,
  and in FFT convolution.
- Hoisted per-frame and per-window allocations in the iterators, pitch
  tracking, and HPSS median filtering.
- Vectorized sample conversions (bit-identical to the scalar path) where the
  `simd` feature is enabled, with a scalar fallback elsewhere.
- Compressor and limiter use a lookahead-sized ring buffer; the complex onset
  detection function computes its CQT once.
