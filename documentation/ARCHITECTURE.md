# AudioSamples Architecture

This document describes how the audio_samples crate is structured, from its building blocks up to the highest-level API.
The architecture follows core principles of **type safety**, **zero-allocation efficiency**, **trait-based composition**, and **modular feature design**.

## Core Design Principles

### 1. Type Safety Through Strong Typing

All audio data is strongly typed with the sample format (`i16`, `I24`, `i32`, `f32`, `f64`), ensuring mathematical operations are performed with appropriate precision and range.
The type system prevents common audio processing errors like mixing incompatible sample formats.

### 2. Zero-Allocation Efficiency

The library uses `ndarray`'s view system to enable zero-allocation access patterns wherever possible.
Operations prefer in-place modifications and views over copying data.
The library adds several wrappers, ``MonoRepr/MultiRepr`` and ``MonoData/MultiData``, around `ndarray` arrays to facilitate owned and borrowed data automatically.
The end user should never have to deal with these wrappers.
The top layer of the wrappers is the ``AudioSamples<'_, T: AudioSample>`` struct.
This is the entry point for a user and the impl blocks for ``AudioSamples`` connect to the right backend wrapper.

### 3. Trait-Based Composition

Functionality is organized into focused, composable traits rather than monolithic implementations.
Each trait handles a specific aspect of audio processing with clear separation of concerns.
Each trait can be gated behind its own cargo feature.

### 4. Metadata Integration

Audio samples are always paired with essential metadata (sample rate) to prevent common audio processing errors and enable automatic format conversions.

### 5. Feature-Gated Modularity

The library uses cargo features extensively to keep dependencies minimal, allowing users to enable only the functionality they need.

### 6. Dual-Variant Operations

Every transforming operation is exposed as a matched pair. The canonical, unsuffixed name **borrows** and returns a new owned copy:

```rust,ignore
fn op(&self, ..) -> AudioSampleResult<Self>;        // returns a NEW modified value
fn op_in_place(&mut self, ..) -> AudioSampleResult<()>; // mutates the receiver
```

The `*_in_place` variant is the primitive; the borrowing variant clones the receiver and delegates to it. Because the borrowing form does not consume `self`, results compose into pipelines (`audio.normalize(cfg)?.scale(0.5).remove_dc_offset()?`) while leaving the original binding usable. Operations that cannot fail (e.g. `scale`) return `Self` directly rather than `AudioSampleResult<Self>`, so no `?` is needed.

## Building Blocks

### AudioSample/StandardSample (./traits.rs)

The `AudioSample` and `StandardSample` traits are the base of the type system.
It defines the interface for all supported audio sample formats:

**Supported Types:**

- `u8`: 8-bit unsigned samples, offset binary with 128 as silence
- `i16`: 16-bit signed integer samples (most common for audio files)
- `I24`: 24-bit signed integer samples (professional audio) -- **Always use the re-export of ``I24`` from the crate.**
- `i32`: 32-bit signed integer samples (high precision)
- `f32`: 32-bit floating-point samples (normalized -1.0 to 1.0)
- `f64`: 64-bit floating-point samples (highest precision)

**Key Requirements:**

- Standard arithmetic operations (`Add`, `Sub`, `Mul`, `Div`)
- Memory safety guarantees (`NoUninit` for safe byte serialization)
- Numeric operations (`Num`, `Zero`, `One`, `Signed`)
- Optional serde support via the `MaybeSerdeAudioSample` bound (adds `Serialize`/`Deserialize` only when the `serde` feature is enabled)
- Constants for range information (`MAX`, `MIN`, `BITS`)

The `StandardSample` trait extends the `AudioSample` trait with conversion functionality provided via the `ConvertTo` and `ConvertFrom` traits.

**API Contracts:**

- All sample types must provide consistent arithmetic behavior
- Byte serialization must be safe and deterministic
- Range constants must accurately represent the format's dynamic range

### ConvertTo/ConvertFrom (./traits.rs)

The `ConvertTo<T>` and `ConvertFrom<T>` trait provides audio-aware conversions between different sample formats with proper scaling:

**Conversion Behavior:**

- Integer to integer: bit-shift scaling to preserve the full dynamic range
- Integer to/from float: normalized scaling (-1.0 to 1.0 for floats)
- Float to float: direct cast with a precision change
- I24: custom handling for the 24-bit type

**Design Patterns:**

- Returns `T`, designed not to fail.
- Uses macro-generated implementations for consistency and to cut down on manual code.
- Maintains mathematical precision across format boundaries
- Clamps out-of-range values instead of overflowing
- The two traits provide functionality like `Into` and `From` in the standard library.

**API Contracts:**

- Conversions must preserve audio dynamic range proportionally
- Round-trip conversions should minimize precision loss
- Error cases must be clearly documented and handled

### CastInto, CastFrom and Castable (./traits.rs)

The casting trait family provides raw numeric conversions without audio-specific scaling:

**Purpose:**

- Raw numeric casting for non-audio operations
- Direct type conversions without range normalization
- Performance-critical paths where scaling is not needed

**Design Patterns:**

Use these to cast between numeric types, for example an integer to a float and back.
These traits **DO NOT** perform any audio-specific scaling/conversions.

- `CastFrom<S>`: Cast from source type to Self
- `CastInto<T>`: Cast self into target type
- `Castable`: Marker trait for types that can cast to all audio formats

**API Contracts:**

- Casting preserves numeric values without audio scaling
- Out-of-range values are clamped to target type's limits
- No error handling - assumes well-formed input.

A failure here indicates a bug, not a recoverable error.

### AudioSamples<'_, T: StandardSample> (repr.rs)

The main data container that combines audio samples with essential metadata:

```rust,ignore
pub struct AudioSamples<'a, T: StandardSample> {
    data: AudioData<'a, T>,        // private
    sample_rate: SampleRate,       // private; guaranteed non-zero
}
```

**Sealed fields and accessors:** the fields are **private**. Callers reach the underlying data and metadata through accessors:

- `data(&self) -> &AudioData<'a, T>` and `data_mut(&mut self) -> &mut AudioData<'a, T>`
- `into_data(self) -> AudioData<'static, T>` (owned) and `into_data_borrowed(self) -> AudioData<'a, T>` (preserves the borrow)
- `sample_rate(&self) -> SampleRate` (plus the convenience `sample_rate_hz() -> f64`)

Channel **indices** are plain `usize`; channel **counts** use the dedicated `ChannelCount` type, keeping the two concepts from being confused at call sites.

**Key Features:**

- Generic over any `StandardSample` type
- Lifetime parameter `'a` enables zero-copy views
- Always includes a non-zero sample rate (`SampleRate`)
- Provides uniform interface for mono and multi-channel audio

**Memory Layout:**

- Mono audio: 1D arrays via `MonoData<'a, T>`
- Multi-channel audio: 2D arrays via `MultiData<'a, T>` with channels as rows
- Both support borrowed and owned data

**API Contracts:**

- Sample rate must be positive
- Lifetime safety ensured through Rust's borrow checker.
Callers who do not need to manage borrowing and buffer reuse can ignore the lifetime parameter.
- Metadata consistency maintained across operations

### AudioSamples Iteration (iterators.rs)

Provides multiple iteration patterns for efficient audio processing:

**Iterator Types:**

- `frames()`: Iterate by frames (one sample from each channel)
- `channels()`: Iterate by complete channels
- `windows(size, hop)`: Windowed iteration with configurable overlap (owning `WindowIterator`)
- `windows_ref(size, hop)`: Zero-copy windowed iteration that borrows each window (`WindowRefIterator`) instead of allocating
- Support for different padding modes: `Zero`, `None`, `Skip`

**Design Patterns:**

- Zero-allocation views where possible
- Configurable windowing for FFT and analysis operations
- Type-safe iterator adaptors
- Memory-efficient streaming for large audio files

**API Contracts:**

- Iterator stability guaranteed for immutable operations
- Window boundaries handled consistently
- Padding modes clearly defined and documented

### AudioSamples Conversion (conversions.rs)

Implements the `AudioTypeConversion` trait for safe type transformations on ``AudioSamples``:

**In-Domain Conversions:**

- `to_format<O>()`: Borrows original, returns new type
- `to_type<O>()`: Consumes original, returns new type
- Convenience methods: `as_f32()`, `as_i16()`, `as_i24()`, etc.
- Uses `ConvertTo` and `ConvertFrom` traits for audio-aware scaling

**Out-of-Domain Conversions:**

- `cast_as<O>()`: Borrows original, raw numeric casting
- `cast_to<O>()`: Consumes original, raw numeric casting
- Uses `CastFrom` trait for direct numeric conversion

**API Contracts:**

- Clear distinction between audio-aware and raw conversions
- Lifetime management ensures memory safety
- Type bounds enforce conversion compatibility

### NdResult (lib.rs)

Some operations (for example envelope followers) produce an array whose dimensionality mirrors the input: a mono input yields a 1-D array, a multi-channel input yields a 2-D `channels x samples` array. `NdResult<T>` is the tagged return type that expresses this 1-D / 2-D by layout distinction in a single value: it is either `Mono(Array1<T>)` or `MultiChannel(Array2<T>)`. Callers pattern-match, or use the `into_array1()` / `into_array2()` helpers when the expected shape is known. Both variants are guaranteed non-empty.

### Utilities (./utils)

Provides supporting functionality organized by purpose:

- `generation.rs`: Signal generation. Beyond the classic oscillators (`sine_wave`, `cosine_wave`, `square_wave`, `triangle_wave`, `sawtooth_wave`, `chirp`, `impulse`, `silence`, `compound_tone`, `am_signal`), this includes exponential/log chirps (`exponential_chirp`), band-limited oscillators (`square_wave_bandlimited`, `sawtooth_wave_bandlimited`, `triangle_wave_bandlimited`), FM signals (`fm_signal`), and the noise sources `white_noise`/`pink_noise`/`brown_noise` (under `random-generation`).
- `detection.rs`: Feature detection algorithms
- `comparison.rs`: Audio comparison and similarity metrics - `correlation`, `mse`, `snr`, `psnr`, `segmental_snr`, `log_spectral_distance`, plus per-channel variants of the first three (`correlation_per_channel`, `mse_per_channel`, `snr_per_channel`).
- `array_ops.rs`, `notation.rs`, `example_clips.rs`: array helpers (`localmax`, `match_events`, `interp1d`, `pad_center`, ...), tuning systems and note names, and deterministic example clips (`example_clip`).
- `audio_math.rs`: Audio-domain mathematical utilities and canonical unit conversions, including the Slaney and HTK mel scales, frame/sample/time conversions and tuning helpers.

**Design Patterns:**

- Pure functions where possible
- Consistent error handling patterns
- Performance-optimized implementations
- Feature-gated advanced functionality

### Errors (./error.rs)

Hierarchical error handling. `AudioSampleError` is the `#[non_exhaustive]` root, and each variant wraps a specialised sub-enum that covers one failure domain:

```rust,ignore
pub enum AudioSampleError {
    Conversion(ConversionError),   // type conversion and casting failures
    Parameter(ParameterError),     // invalid parameters and configuration values
    Layout(LayoutError),           // memory layout / array-structure issues
    Processing(ProcessingError),   // DSP algorithm and arithmetic failures
    Feature(FeatureError),         // missing/misconfigured optional cargo features
}
```

Grouping by domain lets callers match a broad category in a single arm while still drilling into the specific cause when needed.

**Error Handling Strategy:**

- Built on `thiserror`; every error also implements [`miette::Diagnostic`].
- Each variant carries a stable, namespaced **code** (`audio_samples::<domain>::<variant>`) for programmatic matching and an actionable **help** hint.
- Text-parsing failures (note names, enum `FromStr`) carry a `SourceSpan` pointing a caret at the offending character.
- The coloured caret-underline rendering is gated behind the `fancy` feature, so library consumers do not compile graphical dependencies unless they opt in.
- `AudioSampleResult<T>` (= `Result<T, AudioSampleError>`) is the consistent return alias for fallible operations.

## Trait Extensions

Available:

- AudioStatistics (descriptive stats + spectral feature suite)
- AudioVoiceActivityDetection
- AudioProcessing
- AudioTransforms
- AudioPitchAnalysis (`track_pitch`, `estimate_key`)
- AudioBeatTracking (`estimate_tempo`)
- AudioOnsetDetection
- AudioIirFiltering (filter design, `filtfilt`, streaming)
- AudioParametricEq
- AudioDynamicRange
- AudioEditing
- AudioChannelOps
- AudioEnvelopes
- AudioPerceptualAnalysis (psychoacoustic; defined in `codecs::perceptual`)
- AudioPlotting
- AudioDecomposition
- AudioPitchFilterbank (`iirt`; `pitch-filterbank`)
- AudioTypeConversion

Frame-wise analysis (each defined in its own module together with its implementation; see [Frame-wise analysis](#frame-wise-analysis)):

- AudioSpectrum (STFT/ISTFT, mel spectrogram, MFCC; `transforms`)
- AudioFeatures (frame-wise spectral features, RMS, ZCR, reassigned spectrogram; `feature-extraction`)
- AudioTonal (`chroma_stft`, `piptrack`, `estimate_tuning`; `feature-extraction`)
- AudioConstantQ (CQT/VQT/iCQT, CQT chroma, tonnetz; `transforms` + `resampling`)
- AudioRhythm (onset strength and detection, tempograms, tempo, beat tracking, PLP; `beat-tracking`)
- AudioEffects (time stretch, pitch shift, emphasis, dB trim/split, remix, HPSS; `effects`)
- AudioPitchTracking (frame-wise YIN and pYIN; `pitch-analysis`)

Each transforming trait method follows the dual-variant convention (`op` / `op_in_place`) described in the Core Design Principles.

### The `operations` Module (./operations)

The operations module organizes audio processing functionality into focused, composable traits.
Each trait addresses a specific domain of audio processing:

#### Core Organization

- **`traits.rs`**: Trait definitions and type bounds
- **Implementation files**: Named after traits (e.g., `AudioChannelOps` -> `channels.rs`)
- **Supporting types**: Enums and structs in `types.rs`
- **Feature gating**: Advanced functionality behind cargo features

#### `AudioStatistics` (statistics.rs)

**Purpose**: Statistical analysis operations for audio data.

**Why use it?**: Audio analysis, level monitoring, and processing decisions.

**How to use it?**:

```rust,ignore
let peak = audio.peak();                  // Returns T directly
let rms: f64 = audio.rms();               // Returns f64 directly (infallible)
let crossings = audio.zero_crossings();   // Signal analysis

// Spectral features fold multi-channel input via a ChannelReduction policy.
let centroid = audio.spectral_centroid(ChannelReduction::Average)?;
let flatness = audio.spectral_flatness(ChannelReduction::First)?;
```

**Key Operations**:

- `peak()`, `min_sample()`, `max_sample()`: Level measurements
- `mean()`, `variance()`, `std_dev()`: Statistical measures
- `rms()`: Perceptually relevant loudness measure
- `zero_crossings()`, `zero_crossing_rate()`: Periodicity analysis
- `autocorrelation()`, `cross_correlation()`: Correlation analysis (requires `transforms`)
- Spectral feature suite (requires `transforms`): `spectral_centroid()`, `spectral_rolloff()`, `spectral_bandwidth()`, `spectral_flatness()`, `spectral_contrast()`, `spectral_slope()`, `spectral_crest()` - each takes a `ChannelReduction` argument

**ChannelReduction policy**: spectral analysis on multi-channel audio must decide how to collapse channels to a single value. `ChannelReduction` is the parameter that chooses: `Error` (default - refuse multi-channel input), `First`, `Average`, or `Channel(usize)`.

**API Contracts**:

- Simple statistics (`peak`, `rms`, `mean`, `variance`, `zero_crossings`, ...) return values **directly** - no `Result` - leveraging the non-empty invariant of `AudioSamples`.
- Generic over float types for numerical operations
- Consistent behavior across mono and multi-channel audio

#### `AudioProcessing` (processing.rs)

**Purpose**: Core signal processing operations following the dual-variant convention.

**Why use it?**: Basic audio modifications such as normalization, scaling, DC removal.

**How to use it?**:

```rust,ignore
// Borrowing variants return a NEW value and compose into a pipeline. `scale` is
// infallible (returns Self, no `?`); the others are fallible.
let processed = audio
    .normalize(NormalizationConfig::peak(1.0))?
    .scale(0.8)
    .remove_dc_offset()?;

// In-place variants mutate the receiver instead of allocating a copy.
let mut buf = audio.clone();
buf.normalize_in_place(NormalizationConfig::peak(1.0))?;
buf.scale_in_place(0.8);
```

**Key Operations**:

- `normalize()`: normalization strategies, configured via `NormalizationConfig` (e.g. `NormalizationConfig::peak(target)`)
- `scale()`: amplitude scaling (infallible)
- `clip()`: hard limiting to prevent overflows
- `remove_dc_offset()`: DC bias removal
- `apply_window_f64()` (`apply_window()` is deprecated), `apply_filter()` / `apply_filter_f64()`, `mu_compress()`/`mu_expand()`, `low_pass_filter()`/`high_pass_filter()`/`band_pass_filter()`

(Fades are on `AudioEditing`, not here.)

**Convention**: each operation above has both the borrowing form shown here and an `*_in_place` counterpart, as described under *Dual-Variant Operations*. Multi-parameter behaviour is captured in dedicated config structs rather than long positional argument lists.

#### `AudioTransforms` (transforms.rs)

**Purpose**: Frequency-domain analysis and transformations (requires `transforms`).

**Why use it?**: Spectral analysis, filtering, and frequency-domain processing. The time-frequency computations are implemented in the companion `spectrograms` crate.

**How to use it?**:

```rust,ignore
let spectrum = audio.fft(nzu!(8192))?;
let stft = audio.stft(&stft_params)?;
let mfcc = audio.mfcc(&stft_params, nzu!(40), &MfccParams::speech_standard())?;
let psd = audio.power_spectral_density(nzu!(1024), 0.5)?; // -> Psd
```

**Key Operations**:

- `fft()`: forward Fast Fourier Transform (per channel)
- `stft()`, `istft()`: Short-Time Fourier Transform and its inverse (parameterised by `StftParams`)
- `mfcc()`, `chromagram()`, `constant_q_transform()`: higher-level spectral representations
- `power_spectral_density()`: returns a structured `Psd { frequencies, density }` rather than a bare tuple (access via `frequencies()` / `density()` / `into_parts()`)
- `convolve()`, `deconvolve()`: FFT-based linear convolution and regularised deconvolution

**Structured returns**: operations that produce several related values return a named type rather than a tuple - for example `power_spectral_density` yields `Psd`, and (in the pitch-analysis trait) `track_pitch` yields `PitchContour` and `estimate_key` yields `Key { tonic, mode, confidence }`.

**Performance Considerations**:

- Uses `rustfft` by default
- Real-valued FFT optimization for audio signals
- Memory-efficient windowing operations (`windows()` / zero-copy `windows_ref()`)

#### `AudioEditing` (editing.rs)

**Purpose**: Time-domain editing and manipulation operations.

**Why use it?**: Audio arrangement, timing modifications, and content editing.

**How to use it?**:

```rust,ignore
let kept     = audio.trim(1.0, 2.0)?;      // keep the region from 1.0s to 2.0s
let padded   = audio.pad(0.0, 0.5, 0.0)?;  // append 0.5s padded with value 0.0
let reversed = audio.reverse();            // infallible; returns a new value
// `concatenate` is an associated function over a non-empty slice of segments:
let joined = AudioSamples::concatenate(segments)?;
```

**Key Operations**:

- `trim()`, `trim_silence()`, `trim_all_silence()`: remove a region or leading/trailing silence
- `pad()`, `pad_to_duration()`, `pad_samples_right()`: add padding
- `reverse()`: reverse the timeline (infallible)
- `concatenate()` (associated fn), `stack()`, `mix()`: combine multiple clips
- `repeat()`: loop content
- `fade_in()`, `fade_out()`, `perturb()`, `split()`

**API Contracts**:

- Time-based operations accept seconds or samples
- Sample rate consistency enforced across operations
- Memory-efficient implementation using views where possible

#### `AudioChannelOps` (channels.rs)

**Purpose**: Channel manipulation and spatial audio operations.

**Why use it?**: Mono/stereo conversion, channel mixing, spatial processing.

**How to use it?**:

```rust
let mono = stereo_audio.to_mono(MonoConversionMethod::Average)?;
let stereo = mono_audio.to_stereo(StereoConversionMethod::Duplicate)?;
let extracted = multi_audio.extract_channel(0)?;
```

**Key Operations**:

- `to_mono()`: Multiple mono conversion strategies
- `to_stereo()`: Stereo expansion from mono
- `extract_channel()`: Extract a specific channel.
allocates a new ``AudioSamples`` for the extracted channel
- `borrow_channel()`: Borrows a specific channel.
Does not allocate a new ``AudioSamples`` for the extracted channel; it borrows the data.
- `swap_channels()`: Channel reordering
- `duplicate_to_channels(N)` - Duplicates mono audio to N channels
- `pan(x)` - Applies pan control to stereo audio
- `balance(x)` - Adjusts balance between left and right channels
- `apply_to_channel(i, f)` - Apply a function to a specific channel
- `interleave_channels(c)` - Interleave multiple channels into one audio sample
- `deinterleave_channels()` - Deinterleave audio into separate channel samples
**Conversion Methods**:

- **Mono** (`MonoConversionMethod`): `Average`, `Left`, `Right`, `Weighted(weights)`, `Center`
- **Stereo** (`StereoConversionMethod`): `Duplicate`, `Pan(value)`, `Left`, `Right`

#### `AudioIirFiltering` (iir_filtering.rs)

**Purpose**: Infinite Impulse Response filter design and application.

**Why use it?**: Real-time filtering, tone shaping, frequency response control.

**How to use it?**:

```rust,ignore
// Convenience constructors per family + response, in borrowing or in-place form.
let filtered = audio.butterworth_lowpass(nzu!(4), 1_000.0)?;
audio.butterworth_lowpass_in_place(nzu!(4), 1_000.0)?;

// Full control via an IirFilterDesign struct.
let design = IirFilterDesign::chebyshev_i(FilterResponse::HighPass, nzu!(6), 2_000.0, 1.0);
let shaped = audio.apply_iir_filter(&design)?;

// Zero-phase (forward-backward) filtering: no group delay.
let flat_phase = audio.filtfilt(&design)?;

// Design once, stream many blocks (real-time / chunked input).
let mut sos = SosFilter::from_design(&design, 44_100.0)?;
sos.process_block(&mut block);
```

**Filter families** (`IirFilterType`): `Butterworth` (default), `ChebyshevI`, `ChebyshevII`, `Elliptic` (Cauer), and `Bessel`.

**Responses** (`FilterResponse`): `LowPass`, `HighPass`, `BandPass`, `BandStop`.

**Key capabilities**:

- `IirFilterDesign`: a single struct describing family + response + order + cut-off(s) + ripple/attenuation (+ Bessel normalisation), built with constructors such as `butterworth_lowpass`, `chebyshev_i`, `chebyshev_i_band`, `chebyshev_ii`, `bessel`, `elliptic`.
- `apply_iir_filter()` / `apply_iir_filter_in_place()`: apply a design as a cascade of second-order sections.
- `filtfilt()` / `filtfilt_in_place()`: zero-phase forward-backward filtering (odd-extension padding, steady-state initial conditions), squaring the magnitude response while cancelling group delay.
- `SosFilter::from_design(..)` + `process_block(&mut [f64])`: a design-once, second-order-sections filter that carries state across calls for streaming use; `SosFilter::from_sos_coefficients` / `sos_coefficients` exchange coefficients as `sos` rows, one `[b0, b1, b2, a0, a1, a2]` per section.
- `IirFilterDesign::frequency_response()` / `SosFilter::frequency_response()`: magnitude/phase at probe frequencies.

**Design pipeline and verification**: designs are produced in `iir_design.rs` by the classical route: analog prototype → frequency transform (`lp2*_zpk`) → bilinear transform (`bilinear_zpk`) → second-order sections (`zpk2sos`, pairing each pole with its nearest zero), with the analog design normalised to `fs = 2`. `tests/filter_reference.rs` checks the section coefficients to about 1e-12 against golden fixtures generated by `tests/reference/generate_filter_fixtures.py` (sources in `tests/reference/README.md`); the `pre-commit` hooks run it whenever filter code changes.

#### `AudioParametricEq` (parametric_eq.rs)

**Purpose**: Multi-band parametric equalization.

**Why use it?**: Tone shaping, frequency response correction, creative EQ.

**How to use it?**:

```rust,ignore
let mut eq = ParametricEq::new();
eq.add_band(EqBand::peak(1000.0, 3.0, 2.0));  // +3 dB at 1 kHz, Q = 2.0
eq.add_band(EqBand::peak(5000.0, -6.0, 1.0)); // -6 dB at 5 kHz, Q = 1.0

let equalized = audio.apply_parametric_eq(&eq)?;          // borrowing variant
// audio.apply_parametric_eq_in_place(&eq)?;              // in-place variant

// Or the fixed three-band shelf/peak EQ via a config struct:
let config = ThreeBandEqConfig::new(200.0, 2.0, 1000.0, -1.0, 1.0, 5000.0, 3.0);
let shaped = audio.apply_three_band_eq(&config)?;
```

**Key Features**:

- Multiple simultaneous frequency bands (`ParametricEq` / `EqBand`)
- A convenience `ThreeBandEqConfig` for the common low/mid/high case
- Independent gain, frequency, and Q controls
- Both borrowing and `*_in_place` application variants
- Efficient cascaded biquad implementation

#### `AudioDynamicRange` (dynamic_range.rs)

**Purpose**: Dynamic range processing (compression, limiting, expansion).

**Why use it?**: Level control, dynamics processing, mastering operations.

**How to use it?**: each processor is driven by a dedicated config struct.

```rust,ignore
// CompressorConfig::new() yields a sensible default; presets and field setters
// tailor it further.
let compressed = audio.apply_compressor(&CompressorConfig::vocal())?;

// GateConfig / ExpanderConfig expose with_params(threshold, ratio, attack, release)
// and presets such as noise_gate().
let gated = audio.apply_gate(&GateConfig::noise_gate())?;

let limited = audio.apply_limiter(&LimiterConfig::default())?;
```

**Configuration structs**: `CompressorConfig`, `LimiterConfig`, `GateConfig`, and `ExpanderConfig` replace long positional argument lists. Each exposes a `new()`/`default()` baseline plus either presets or a `with_params(..)` helper, and side-chain behaviour is described by `SideChainConfig`.

**Processor Types** (each with a borrowing and an `*_in_place` variant):

- `apply_compressor()`: reduce dynamic range above the threshold
- `apply_limiter()`: hard limiting to prevent peaks
- `apply_expander()`: increase dynamic range below the threshold
- `apply_gate()`: remove low-level noise
- `apply_compressor_sidechain()` / `apply_limiter_sidechain()`: side-chained variants

#### Audio Resampling (resampling.rs)

**Purpose**: High-quality sample rate conversion (requires `resampling`).

**Why use it?**: Sample rate conversion, format compatibility, anti-aliasing.

**How to use it?**:

```rust,ignore
let resampled = audio.resample(sample_rate!(48000), ResamplingQuality::High)?;
```

**Quality Levels** (all delay-free; the output length is exactly `ceil(n * out / in)`):

- `Fast`: anti-aliased downsampling; linear-interpolation upsampling
- `Medium`: Kaiser-windowed sinc, balanced quality and performance
- `High`: Kaiser-windowed sinc with its pass band to 0.913 of the lower Nyquist frequency and 125 dB of stop-band attenuation

### Frame-wise analysis

A second family of traits covers frame-wise spectral analysis, rhythm, tonal features, pitch tracking and audio effects, with configs that expose every parameter. They follow their own conventions, which differ from the general-purpose traits above (for example `AudioTransforms::mfcc` and the scalar `AudioStatistics::spectral_centroid` give different values from `AudioSpectrum::mfcc_frames` and `AudioFeatures::spectral_centroid_frames`). The configs have `librosa()` presets, and [LIBROSA_MIGRATION.md](LIBROSA_MIGRATION.md) maps each librosa function to its counterpart and lists every difference; it is also rendered on docs.rs as the `librosa_migration` module.

**Shared conventions**:

- Every operation takes a config struct with chainable `with_<field>` builders and a `validate()` that the operation calls; invalid input is a typed error, never a panic. `X::librosa()` is the librosa preset. `Default` is the crate's default, which differs from the preset only where the preset would change the data without being asked (dB floor, tuning estimation, beat trimming, unseeded Griffin-Lim); configs whose value must come from the caller (`YinConfig`, `PyinConfig`, `PcenConfig`, `SilenceConfig`, `PeakPickConfig`) have no `Default`.
- Analysis runs in, and returns, `T::Float` (`AudioSample::Float`): `f32` for `u8`, `i16`, `I24` and `f32` audio, `f64` for `i32` and `f64` audio. Generic code uses the single bound `F: AudioFloat` (`src/audio_float.rs`), a sealed trait for `f32` and `f64` that includes `num_traits::Float`, `ndarray` scalar support, `Sum` and `rustfft::FftNum`, with `F::of(x)` for constants. Filter tables are computed in `f64` and rounded once. Audio-to-audio operations return the input's sample type.
- Frame-wise outputs are `Array3` shaped `(channels, n_features, n_frames)` (mono gives one channel; per-frame scalars have `n_features == 1`). Envelopes and pitch tracks are `(channels, n_frames)`. Event detectors (`onset_detect`, `beat_track`) require mono audio and return frame indices (`FrameEvents`).
- Audio-to-audio operations (`time_stretch`, `pitch_shift`, `preemphasis`, `trim_db`, `harmonic`, ...) have the `op` / `op_in_place` pair; analysis methods do not.
- Pure helpers (filterbanks, windows, dB conversion on arrays, `delta`, `pcen`, `dtw`, ...) are free functions in the module that owns them, and most trait methods have a `*_from_spectrogram` / `*_from_envelope` form that takes a precomputed input.
- A new trait is defined in its own module file with its implementation and is re-exported from `operations/traits.rs`, `operations/mod.rs` and the crate root.

**Modules**:

- `spectrum.rs` (`AudioSpectrum`, `transforms`): periodic-window STFT/ISTFT with every padding mode and `win_length`, `power_to_db` / `amplitude_to_db` with `ref` / `amin` / `top_db`, mel spectrogram, MFCC (DCT types I-III, ortho, lifter), `delta`, `stack_memory`, `frame`. It uses `realfft` directly with a thread-local planner, not the `spectrograms` crate (whose windows are symmetric).
- `filterbanks.rs` (`transforms`): window functions (`Window`, `get_window`, periodic or symmetric), `window_sumsquare`, `window_bandwidth`, and the Slaney/HTK mel filterbank (`mel_filterbank`).
- `features.rs` (`AudioFeatures`, `feature-extraction`): spectral centroid, bandwidth, contrast, flatness, rolloff, polynomial features, RMS, zero-crossing rate (all `*_frames`), the reassigned spectrogram, PCEN, and the A/B/C/D/Z frequency weightings and perceptual weighting.
- `tonal.rs` (`AudioTonal`, `feature-extraction`): `chroma_stft`, the chroma filterbank, `piptrack`, tuning estimation (`estimate_tuning`, `pitch_tuning`) and `normalize_array`.
- `constant_q.rs` (`AudioConstantQ`, `transforms` + `resampling`): the recursive per-octave CQT and VQT, pseudo- and hybrid CQT, iCQT, `griffinlim_cqt`, CQT/VQT chroma, CENS and tonnetz, plus `wavelet` / `wavelet_lengths` / `cq_to_chroma`. The octave decimation uses the crate's resampler.
- `rhythm.rs` (`AudioRhythm`, `beat-tracking`): onset strength (single and multi-band), `peak_pick`, `onset_detect` / `onset_backtrack`, autocorrelation and Fourier tempograms, `tempo`, Ellis dynamic-programming `beat_track`, `plp`, `tempogram_ratio`, `hybrid_tempogram`, `metrogram`.
- `effects.rs` (`AudioEffects`, `effects`): phase vocoder, `time_stretch`, `pitch_shift`, pre-/de-emphasis with filter state, dB-based `trim_db` / `split_db`, `remix`, median-filter HPSS (`hpss_spectrogram`, `softmask`), Griffin-Lim, `nn_filter`, Burg LPC and `clicks`.
- `pitch_tracking.rs` (`AudioPitchTracking`, `pitch-analysis`): frame-wise `yin` and `pyin` (HMM decoding through `sequence`), `salience`, `interp_harmonics`, `f0_harmonics`.
- `sequence.rs` (`sequence`, free functions on `(n_features, n_frames)` matrices): DTW, Viterbi (plain, discriminative, binary) and transition-matrix builders, RQA, recurrence and cross-similarity matrices, lag conversions and `sync`.
- `linalg.rs` (`linalg`, free functions): symmetric eigenproblem (`eigh`), `svd`, `randomized_svd`, `pinv`, `nnls` and `nnls_matrix`.
- `inverse.rs` (`feature-inversion`, free functions): `mel_to_stft`, `mel_to_audio`, `mfcc_to_mel` and `mfcc_to_audio`. The results are estimates, because a mel spectrogram discards phase.
- `factorization.rs` (`factorization`, free functions): `nmf`, `nmf_transform` and `decompose`.
- `pitch_filterbank.rs` (`AudioPitchFilterbank`, `pitch-filterbank`): `mr_frequencies`, the multirate `semitone_filterbank` and the IIR time-frequency representation `iirt`.
- `mellin.rs` (`mellin`): `mellin_transform`.
- `segment.rs` (`segmentation`, free functions): `diagonal_filter`, `path_enhance`, `timelag_filter`, `agglomerative` and `subsegment`.
- `codecs/` (`psychoacoustic`, `silk-celt-codec`): `perceptual` holds the psychoacoustic analysis and two MDCT teaching codecs; `silk_celt` adds a teaching codec with the SILK, CELT and hybrid structure of Opus. Neither produces a standard file format.
- `utils/audio_math.rs` (always on): Slaney and HTK mel scales (`MelScale`, `*_with_scale`), frame/sample/time conversions with the `n_fft` offset (`frames_to_time_with_offset`, `time_to_frames_floor`, `times_like`, ...), octave and tuning helpers, `cqt_frequencies`, `key_to_notes` / `key_to_degrees`.

### Reference test suites

Two golden-fixture suites pin the numerical behaviour to reference values:

- `tests/filter_reference.rs`: IIR designs and filtering (fixtures from `tests/reference/generate_filter_fixtures.py`; `tests/reference/README.md` lists the reference implementations).
- `tests/analysis_reference/` (one module per area): the frame-wise analysis API. The generator `tests/reference/analysis/generate_analysis_fixtures.py` is a `uv` project with pinned dependencies (see its README); it builds deterministic signals (`tests/fixtures/analysis/signals.json`) and writes one fixture per area to `tests/fixtures/analysis/<area>.json`. Every tolerance in the Rust tests carries a comment naming its error source (FFT butterfly order, summation order, single-precision reference bases, or a different resampler, which is compared by SNR). Discrete outputs (onsets, beats, paths, tempi) must match exactly.

Run with `cargo test --release --features full_no_plotting --test analysis_reference` (`-- --nocapture` prints the measured errors). `pre-commit` runs the suite when the covered code or fixtures change, and checks the fixtures against the generator when either changes.

### Plotting (./operations/plotting)

**Purpose**: audio visualisation (requires `plotting`). Plots render to interactive HTML via plotly; PNG/SVG export is available behind `static-plots`.

**How to use it**: the `AudioPlotting` trait adds plot constructors to `AudioSamples`:

- `plot_waveform()`, `plot_magnitude_spectrum()`, `plot_phase_spectrum()`, `plot_spectrogram()`, `plot_lissajous()`

Each returns a plot value (`WaveformPlot`, `MagnitudeSpectrumPlot`, `PhaseSpectrumPlot`, `SpectrogramPlot`, `LissajousPlot`) that renders to an HTML string.

**Module layout**:

- `waveform.rs`, `spectrum.rs`, `spectrograms.rs`, `phase_spectrum.rs`, `lissajous.rs`: the individual plot types and their parameter structs (`WaveformPlotParams`, `MagnitudeSpectrumParams`, `SpectrogramPlotParams`, `PhaseSpectrumParams`, `LissajousParams`).
- `composite.rs`: `CompositePlot` / `CompositeLayout` for arranging several plots together.
- `dsp_overlays.rs`: overlays (onset and beat markers, event lines) drawn on top of a base plot.
- `mod.rs`: shared styling types (`PlotParams`, `FontSizes`, `Layout`) and the `AudioPlotting` trait wiring.

**Styling**: each plot has a `*Params` struct (with builders such as `WaveformPlotParamsBuilder`) for its own appearance; `PlotParams`, `FontSizes`, and `Layout` cover the shared title, axis, and size options.

**API Contracts**:

- Time and frequency axes are derived from the sample rate and the transform parameters.
- Plots render to an in-memory HTML string; nothing is written to disk unless the caller asks for it.
- Plotting is feature-gated and is not compiled when disabled.

## API Design Contracts

### Error Handling Strategy

1. **Simple operations never fail**: Basic getters return values directly
2. **Complex operations return Results**: Type conversions, processing operations
3. **Error context**: Specific error types with detailed messages
4. **Feature gating**: Optional features are compiled out when disabled

### Memory Management

1. **Zero-allocation views**: Borrow AudioSamples when possible
2. **In-place operations**: Prefer modification over copying
3. **Owned data when needed**: Automatic conversion from borrowed to owned
4. **Memory safety**: Rust's ownership system prevents data races

### Type System Guarantees

1 .**Sample format safety**: Strong typing prevents format mix-ups
2. **Lifetime correctness**: Borrowed data cannot outlive its source
3. **Feature consistency**: Trait bounds enforce feature requirements
4. **Conversion validity**: Type-safe conversions with error handling

### Performance Characteristics

1. **Predictable allocation**: Clearly documented allocation behavior
2. **SIMD optimization**: Automatic vectorization where beneficial
3. **Cache efficiency**: ndarray layouts optimized for memory access
4. **Scalable algorithms**: Linear complexity for core operations
