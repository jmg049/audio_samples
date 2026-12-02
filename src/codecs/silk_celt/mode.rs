//! Operating mode, audio bandwidth, and codec configuration types.
//!
//! ## Modes
//!
//! Opus defines three operating modes (RFC 6716 §2); this crate's teaching
//! codec mirrors them (it is not bitstream compatible with Opus):
//!
//! | Mode   | Description |
//! |--------|-------------|
//! | `SILK` | LP codec for narrowband/wideband speech (Skype SILK; LPC order 10 for NB/MB and 16 for WB in RFC 6716, always 16 here). |
//! | `CELT` | MDCT codec for fullband music and generic audio (CELT/Xiph). |
//! | `Hybrid` | SILK for 0-8 kHz, CELT extension for 8-20 kHz. |
//!
//! [`SilkCeltConfig::mode`] forces a mode; `None` selects one per frame with
//! [`detect_mode`].

// ── SilkCeltMode ──────────────────────────────────────────────────────────────────

/// Guard added to each sub-band energy before taking `ln()`, preventing `ln(0)`
/// for silent sub-bands. The value is negligible compared to any audible signal.
const LOG_GUARD_EPSILON: f64 = 1e-10;

/// Operating mode of the codec for a given audio frame.
///
/// See the [module documentation](self) for a comparison of modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SilkCeltMode {
    /// SILK speech codec: linear prediction coding.
    ///
    /// Best suited for narrowband and wideband speech signals. Uses an
    /// order-16 LPC predictor and 16-bit residual quantisation.
    Silk,

    /// CELT wideband audio codec: MDCT with psychoacoustic bit allocation.
    ///
    /// Best suited for fullband music, mixed content, and signals that resist
    /// LP prediction (e.g. white noise). Uses the
    /// [`crate::codecs::perceptual`] pipeline.
    Celt,

    /// Hybrid mode: SILK for the baseband (0-8 kHz), CELT extension (8-20 kHz).
    ///
    /// Used in super-wideband and fullband speech encoding.
    ///
    /// > **Sketch note**: hybrid encoding is not yet fully implemented.
    /// > Frames detected as `Hybrid` are currently encoded with CELT.
    Hybrid,
}

// ── SilkCeltBandwidth ─────────────────────────────────────────────────────────────

/// Audio bandwidth of an encoded stream.
///
/// Limits the highest reproduced frequency and constrains which modes are
/// applicable (RFC 6716 §2.1.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SilkCeltBandwidth {
    /// Narrowband: 0-4 kHz. Applicable mode: SILK only.
    NarrowBand,
    /// Mediumband: 0-6 kHz. Applicable mode: SILK only.
    MediumBand,
    /// Wideband: 0-8 kHz. Applicable modes: SILK or CELT.
    WideBand,
    /// Super-wideband: 0-12 kHz. Applicable modes: Hybrid or CELT.
    SuperWideBand,
    /// Fullband: 0-20 kHz. Applicable modes: Hybrid or CELT.
    FullBand,
}

impl SilkCeltBandwidth {
    /// Returns the upper frequency limit in Hz for this bandwidth.
    #[inline]
    #[must_use]
    pub const fn max_frequency_hz(self) -> f32 {
        match self {
            Self::NarrowBand => 4_000.0,
            Self::MediumBand => 6_000.0,
            Self::WideBand => 8_000.0,
            Self::SuperWideBand => 12_000.0,
            Self::FullBand => 20_000.0,
        }
    }

    /// Returns `true` if SILK is a valid mode for this bandwidth.
    ///
    /// SILK is only applicable up to and including [`SilkCeltBandwidth::WideBand`].
    #[inline]
    #[must_use]
    pub const fn supports_silk(self) -> bool {
        matches!(self, Self::NarrowBand | Self::MediumBand | Self::WideBand)
    }

    /// Returns `true` if CELT is a valid mode for this bandwidth.
    ///
    /// CELT requires at least [`SilkCeltBandwidth::WideBand`] to be useful.
    #[inline]
    #[must_use]
    pub const fn supports_celt(self) -> bool {
        !matches!(self, Self::NarrowBand | Self::MediumBand)
    }
}

// ── SilkCeltConfig ────────────────────────────────────────────────────────────────

/// Configuration parameters for the SILK/CELT codec.
///
/// Passed to [`crate::codecs::silk_celt::SilkCeltCodec::new`] to control the operating
/// mode, bandwidth, bit budget, and frame length.
#[derive(Debug, Clone, PartialEq)]
pub struct SilkCeltConfig {
    /// Forced operating mode for all frames.
    ///
    /// When `None`, the mode is detected automatically per frame via
    /// [`detect_mode`].
    pub mode: Option<SilkCeltMode>,

    /// Audio bandwidth constraint.
    ///
    /// Determines the maximum reproduced frequency and restricts applicable
    /// modes. Use [`SilkCeltBandwidth::FullBand`] for generic audio.
    pub bandwidth: SilkCeltBandwidth,

    /// Total bit budget per CELT frame, or the overall coding budget for SILK
    /// residual quantisation.
    pub bit_budget: u32,

    /// Duration of one audio frame in milliseconds.
    ///
    /// Valid values are 2.5, 5, 10, 20, 40, and 60 ms. Other positive
    /// values are accepted but may produce sub-optimal performance. Default: 20 ms.
    pub frame_size_ms: f32,

    /// Minimum bits guaranteed to every CELT band.
    ///
    /// Passed directly to [`crate::codecs::perceptual::quantization::allocate_bits`].
    /// Typical value: `1`.
    pub min_bits_per_band: u8,
}

impl SilkCeltConfig {
    /// Creates an `SilkCeltConfig` with automatic mode detection and fullband audio.
    ///
    /// Uses [`SilkCeltBandwidth::FullBand`], a 20 ms frame, and `min_bits_per_band = 1`.
    ///
    /// # Arguments
    /// - `bit_budget` - Bit budget per frame.
    #[inline]
    #[must_use]
    pub fn new(bit_budget: u32) -> Self {
        Self {
            mode: None,
            bandwidth: SilkCeltBandwidth::FullBand,
            bit_budget,
            frame_size_ms: 20.0,
            min_bits_per_band: 1,
        }
    }

    /// Creates an `SilkCeltConfig` with a fixed operating mode.
    ///
    /// # Arguments
    /// - `mode` - Operating mode forced for every frame.
    /// - `bit_budget` - Bit budget per frame.
    #[inline]
    #[must_use]
    pub fn with_mode(mode: SilkCeltMode, bit_budget: u32) -> Self {
        Self {
            mode: Some(mode),
            bandwidth: SilkCeltBandwidth::FullBand,
            bit_budget,
            frame_size_ms: 20.0,
            min_bits_per_band: 1,
        }
    }
}

// ── Mode detection ────────────────────────────────────────────────────────────

/// Chooses a mode for an audio frame with a temporal flatness heuristic.
///
/// This is a teaching heuristic, **not** the libopus mode decision (libopus chooses
/// the mode from the target bitrate, bandwidth and a speech/music estimate).
///
/// ## Algorithm
///
/// 1. Check bandwidth constraint: NarrowBand/MediumBand always → SILK; any
///    bandwidth that does not support SILK always → CELT.
/// 2. Split the frame into 8 equal **time** sub-windows, compute their energies
///    E_b = Σ x\[n\]² (+10⁻¹⁰), and form the temporal flatness measure
///    `F = geometric_mean(E_b) / arithmetic_mean(E_b)` (called "SFM" in the code).
///    F ≈ 1 for stationary signals (steady tones, noise); F ≈ 0 for bursty signals
///    (speech with pauses, isolated transients).
/// 3. Apply thresholds:
///    - F > 0.8 → [`SilkCeltMode::Celt`]
///    - F < 0.4 → [`SilkCeltMode::Silk`]
///    - Otherwise → [`SilkCeltMode::Hybrid`]
///
/// > **Note on interpretation**: F is computed from time-domain sub-window
/// > energies, so it measures temporal stationarity, not spectral flatness
/// > (a pure tone gives F ≈ 1 here although its spectral flatness is ≈ 0).
///
/// # Arguments
/// - `samples` - One audio frame (typically 20 ms of PCM, f32).
/// - `_sample_rate` - Sample rate in Hz (reserved for future use).
/// - `bandwidth` - Bandwidth constraint from [`SilkCeltConfig`].
#[must_use]
pub fn detect_mode(
    samples: &[f32],
    _sample_rate: u32,
    bandwidth: SilkCeltBandwidth,
) -> SilkCeltMode {
    // Bandwidth hard-constraints.
    if !bandwidth.supports_celt() {
        return SilkCeltMode::Silk;
    }
    if !bandwidth.supports_silk() {
        return SilkCeltMode::Celt;
    }

    let n = samples.len();
    if n < 4 {
        return SilkCeltMode::Celt;
    }

    // Split frame into 8 sub-bands and compute SFM over band energies.
    const N_SUB_BANDS: usize = 8;
    let band_size = n / N_SUB_BANDS;
    if band_size == 0 {
        return SilkCeltMode::Celt;
    }

    let mut band_energies = [0.0f64; N_SUB_BANDS];
    for (b, energy) in band_energies.iter_mut().enumerate() {
        let start = b * band_size;
        let end = ((b + 1) * band_size).min(n);
        *energy = samples[start..end]
            .iter()
            .map(|&x| (x as f64).powi(2))
            .sum::<f64>()
            + LOG_GUARD_EPSILON; // guard against log(0)
    }

    let arith_mean = band_energies.iter().sum::<f64>() / N_SUB_BANDS as f64;
    let log_sum: f64 = band_energies.iter().map(|&e| e.ln()).sum::<f64>();
    let geom_mean = (log_sum / N_SUB_BANDS as f64).exp();

    let sfm = (geom_mean / arith_mean) as f32;

    if sfm > 0.8 {
        SilkCeltMode::Celt
    } else if sfm < 0.4 {
        SilkCeltMode::Silk
    } else {
        SilkCeltMode::Hybrid
    }
}
