#[cfg(not(feature = "editing"))]
fn main() {
    eprintln!("This example requires the 'editing' feature.");
}

#[cfg(feature = "editing")]
#[inline]
pub fn main() -> Result<(), Box<dyn std::error::Error>> {
    use audio_samples::operations::types::{FadeCurve, PadSide};
    use audio_samples::{AudioEditing, AudioSamples, AudioStatistics, sine_wave};
    use std::time::Duration;

    let sample_rate_hz = audio_samples::sample_rate!(44_100);

    // Base signal: 1 second sine.
    let audio: AudioSamples<'static, f64> =
        sine_wave::<f64>(440.0, Duration::from_secs(1), sample_rate_hz, 0.8)?;
    println!(
        "Original:  dur={:.3}s  peak={:.4}",
        audio.duration_seconds(),
        audio.peak()
    );

    // Trim a segment.
    let segment = audio.trim(0.2f64, 0.6f64)?;
    println!("Trim 0.2..0.6s: dur={:.3}s", segment.duration_seconds());

    // Pad and trim silence.
    let padded = audio.pad(0.25f64, 0.25f64, 0.0)?;
    println!("Padded: dur={:.3}s", padded.duration_seconds());
    let trimmed = padded.trim_silence(-60.0f64)?;
    println!("Trim silence: dur={:.3}s", trimmed.duration_seconds());

    // Fade in/out in-place.
    let mut faded = audio.clone();
    faded.fade_in_in_place(0.05f64, FadeCurve::SmoothStep)?;
    faded.fade_out_in_place(0.05f64, FadeCurve::SmoothStep)?;
    println!("Faded: peak={:.4}  rms={:.4}", faded.peak(), faded.rms());

    // Split + concatenate.
    let segments = audio.split(0.25f64)?;
    println!("Split into {} segments", segments.len());
    let reconstructed =
        AudioSamples::concatenate_owned(non_empty_slice::NonEmptyVec::new(segments)?)?;
    println!("Concatenated: dur={:.3}s", reconstructed.duration_seconds());

    // Repeat.
    let repeated = audio.repeat(3)?;
    println!("Repeated x3: dur={:.3}s", repeated.duration_seconds());

    // Reverse.
    let reversed = audio.reverse();
    println!(
        "Reverse: first_sample={:.4}",
        reversed.as_mono().ok_or("expected mono audio")?[0]
    );

    // Pad to an exact duration.
    let to_2s = audio.pad_to_duration(2.0f64, 0.0, PadSide::Right)?;
    println!("Pad to 2s: dur={:.3}s", to_2s.duration_seconds());

    // Mix (static method on the trait).
    let detuned = sine_wave::<f64>(445.0, Duration::from_secs(1), sample_rate_hz, 0.8)?;
    let sources = [audio, detuned];
    let weights = [0.7f64, 0.3f64];
    let mixed = AudioSamples::mix(
        non_empty_slice::NonEmptySlice::from_slice(&sources).ok_or("empty slice")?,
        Some(non_empty_slice::NonEmptySlice::from_slice(&weights).ok_or("empty slice")?),
    )?;
    println!("Mixed: peak={:.4}  rms={:.4}", mixed.peak(), mixed.rms());

    // --- Self-verification -------------------------------------------------
    // Trimming 0.2..0.6s of a 1s signal yields ~0.4s.
    assert!(
        (segment.duration_seconds() - 0.4).abs() < 1e-3,
        "trim 0.2..0.6 should be ~0.4s, got {}",
        segment.duration_seconds()
    );
    // Padding 0.25 on each side of a 1s signal -> ~1.5s.
    assert!(
        (padded.duration_seconds() - 1.5).abs() < 1e-3,
        "pad should yield ~1.5s, got {}",
        padded.duration_seconds()
    );
    // Split into 0.25s chunks then concatenate reconstructs the full duration.
    assert!(
        (reconstructed.duration_seconds() - 1.0).abs() < 1e-3,
        "split+concatenate should reconstruct ~1.0s, got {}",
        reconstructed.duration_seconds()
    );
    // repeat(3) triples the duration.
    assert!(
        (repeated.duration_seconds() - 3.0).abs() < 1e-3,
        "repeat x3 should be ~3.0s, got {}",
        repeated.duration_seconds()
    );
    // pad_to_duration(2.0) gives exactly 2 seconds.
    assert!(
        (to_2s.duration_seconds() - 2.0).abs() < 1e-3,
        "pad_to_duration should be ~2.0s, got {}",
        to_2s.duration_seconds()
    );

    Ok(())
}
