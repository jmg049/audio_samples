//! The alternate `Display` form of multi-channel audio iterates over the
//! channels and does not panic for buffers with more samples than channels.

// Test code: unwrap, expect and panic report a failed check.
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::unreachable
)]

use audio_samples::{AudioSamples, sample_rate};
use ndarray::array;

#[test]
fn multichannel_display_lists_each_channel_once() {
    let audio: AudioSamples<'static, f32> = AudioSamples::new_multi_channel(
        array![[0.1f32, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]],
        sample_rate!(16000),
    )
    .unwrap();
    let text = format!("{audio:#}");
    assert!(text.contains("ch 0:"), "{text}");
    assert!(text.contains("ch 1:"), "{text}");
    assert!(!text.contains("ch 2:"), "{text}");
    let short = format!("{audio}");
    assert!(
        short.starts_with("AudioSamples<f32>: 2 ch × 4 samples"),
        "{short}"
    );
    assert!(!short.contains('\n'), "{short}");
}

#[test]
fn integer_means_do_not_overflow() {
    use audio_samples::AudioData;
    // 4 x 30000 in i16 sums to 120000, beyond i16::MAX.
    let mono: AudioSamples<'static, i16> =
        AudioSamples::new_mono(array![30000i16, 30000, 30000, 30000], sample_rate!(8000)).unwrap();
    let data: &AudioData<'_, i16> = mono.data();
    assert_eq!(data.mean(), 30000);
    let multi: AudioSamples<'static, i16> = AudioSamples::new_multi_channel(
        array![[30000i16, 30000], [30000, 30000]],
        sample_rate!(8000),
    )
    .unwrap();
    assert_eq!(multi.data().mean(), 30000);
}

#[test]
fn multichannel_variance_axis_follows_ndarray() {
    use audio_samples::AudioData;
    // Channel 0 = [1, 3] (variance 1), channel 1 = [2, 2] (variance 0).
    let audio: AudioSamples<'static, f64> =
        AudioSamples::new_multi_channel(array![[1.0f64, 3.0], [2.0, 2.0]], sample_rate!(8000))
            .unwrap();
    let AudioData::Multi(m) = audio.data() else {
        panic!("expected multi-channel data")
    };
    // Per channel (over samples): [1, 0].
    let per_channel = m.variance_axis_ddof(ndarray::Axis(1), 0);
    assert_eq!(per_channel.to_vec(), vec![1.0, 0.0]);
    // Per sample position (across channels): [(1-1.5)^2, (3-2.5)^2] = [0.25, 0.25].
    let per_sample = m.variance_axis_ddof(ndarray::Axis(0), 0);
    assert_eq!(per_sample.to_vec(), vec![0.25, 0.25]);
}

fn mono<T: audio_samples::StandardSample + 'static>(samples: Vec<T>) -> AudioSamples<'static, T> {
    AudioSamples::new_mono(ndarray::Array1::from_vec(samples), sample_rate!(8000)).unwrap()
}

/// Integer arithmetic saturates in both build profiles instead of overflowing the sample
/// type (which would panic in a debug build and wrap in a release build).
#[test]
fn integer_arithmetic_saturates() {
    let a = mono(vec![30000i16, -30000, 100]);
    assert_eq!(
        (a.clone() + a.clone()).unwrap().as_slice().unwrap(),
        &[32767, -32768, 200]
    );
    assert_eq!(
        (a.clone() + 10000).as_slice().unwrap(),
        &[32767, -20000, 10100]
    );
    assert_eq!(
        (a.clone() - 10000).as_slice().unwrap(),
        &[20000, -32768, -9900]
    );
    assert_eq!(
        (a.clone() * a.clone()).unwrap().as_slice().unwrap(),
        &[32767, 32767, 10000]
    );

    let wide = mono(vec![i32::MAX, i32::MIN]);
    assert_eq!(
        (wide.clone() + wide.clone()).unwrap().as_slice().unwrap(),
        &[i32::MAX, i32::MIN]
    );
    assert_eq!((-wide).as_slice().unwrap(), &[-i32::MAX, i32::MAX]);

    let top = audio_samples::I24::saturating_from_i32(8_388_607);
    let sum = (mono(vec![top]) + mono(vec![top])).unwrap();
    assert_eq!(sum.as_slice().unwrap()[0].to_i32(), 8_388_607);

    let mut in_place = mono(vec![30000i16]);
    in_place.add_in_place(&mono(vec![30000i16])).unwrap();
    assert_eq!(in_place.as_slice().unwrap(), &[32767]);
}

#[test]
fn integer_division_by_zero_gives_the_limit() {
    let a = mono(vec![100i16, -100, 0, 9]);
    let b = mono(vec![0i16, 0, 0, 2]);
    assert_eq!((a / b).unwrap().as_slice().unwrap(), &[32767, -32768, 0, 4]);
}

/// `u8` samples are offset binary: 128 is silence.
#[test]
fn u8_arithmetic_respects_the_offset() {
    let a = mono(vec![128u8, 138, 255, 0]);
    let silence = mono(vec![128u8; 4]);
    assert_eq!(
        (a.clone() + silence).unwrap().as_slice().unwrap(),
        a.as_slice().unwrap()
    );
    assert_eq!(
        (a.clone() - a.clone()).unwrap().as_slice().unwrap(),
        &[128; 4]
    );
    assert_eq!(
        (a.clone() + a).unwrap().as_slice().unwrap(),
        &[128, 148, 255, 0]
    );
}

#[test]
fn float_arithmetic_is_plain() {
    let a = mono(vec![0.5f32, -0.25]);
    assert_eq!(
        (a.clone() + a.clone()).unwrap().as_slice().unwrap(),
        &[1.0, -0.5]
    );
    assert_eq!(
        (a.clone() * a.clone()).unwrap().as_slice().unwrap(),
        &[0.25, 0.0625]
    );
    assert_eq!(
        (a.clone() / a.clone()).unwrap().as_slice().unwrap(),
        &[1.0, 1.0]
    );
    assert_eq!((-a).as_slice().unwrap(), &[-0.5, 0.25]);
}

/// Mono and multi-channel audio whose samples are spaced apart or reversed in memory.
#[cfg(feature = "editing")]
mod strided {
    use audio_samples::operations::types::FadeCurve;
    use audio_samples::{AudioEditing, AudioSamples, sample_rate};
    use ndarray::{Array1, Array2, s};

    fn layouts() -> Vec<AudioSamples<'static, f32>> {
        let mono = || Array1::from_iter((0..10u8).map(f32::from));
        let multi = Array2::from_shape_fn((2, 10), |(c, i)| (c * 10 + i) as f32);
        let rate = sample_rate!(44100);
        vec![
            AudioSamples::new_mono(mono().slice_move(s![..;2]), rate).unwrap(),
            AudioSamples::new_mono(mono().slice_move(s![..;-1]), rate).unwrap(),
            AudioSamples::new_multi_channel(multi.slice_move(s![.., ..;2]), rate).unwrap(),
        ]
    }

    /// The same audio in one contiguous block.
    fn compact(audio: &AudioSamples<'static, f32>) -> AudioSamples<'static, f32> {
        match audio.as_mono() {
            Some(m) => {
                AudioSamples::new_mono(Array1::from_iter(m.iter().copied()), audio.sample_rate())
            }
            None => {
                let m = audio.as_multi_channel().unwrap();
                let (channels, frames) = m.dim();
                let data = Array2::from_shape_fn((channels.get(), frames.get()), |i| m[[i.0, i.1]]);
                AudioSamples::new_multi_channel(data, audio.sample_rate())
            }
        }
        .unwrap()
    }

    fn same(op: impl Fn(&mut AudioSamples<'static, f32>)) {
        for mut audio in layouts() {
            let mut expected = compact(&audio);
            op(&mut audio);
            op(&mut expected);
            assert_eq!(audio.to_interleaved_vec(), expected.to_interleaved_vec());
        }
    }

    #[test]
    fn as_slice_mut_is_none() {
        for mut audio in layouts() {
            assert!(audio.as_slice_mut().is_none());
        }
    }

    #[test]
    fn in_place_operations_match_contiguous_audio() {
        same(|a| a.reverse_in_place().unwrap());
        same(|a| a.fade_in_in_place(1e-4, FadeCurve::Linear).unwrap());
        same(|a| a.fade_out_in_place(1e-4, FadeCurve::Exponential).unwrap());
        same(|a| a.apply_to_channel_data(|ch, x| x[0] = ch as f32 + 7.0));
        same(|a| a.apply_to_windows(3, 2, |w, x| x[0] = w as f32));
    }

    #[test]
    fn try_apply_to_channel_data_does_not_panic() {
        let mut audio = layouts().swap_remove(0);
        audio.try_apply_to_channel_data(|_, x| x[0] = 7.0).unwrap();
        assert_eq!(audio.as_mono().unwrap()[0], 7.0);
    }
}

/// `as_mono_mut().as_slice_mut()` returns `None` for mono samples spaced apart in memory.
#[test]
fn mono_data_as_slice_mut_is_none_when_not_contiguous() {
    use ndarray::{Array1, s};

    let mut audio = AudioSamples::new_mono(
        Array1::from_iter((0..10u8).map(f32::from)).slice_move(s![..;2]),
        sample_rate!(44100),
    )
    .unwrap();
    assert!(audio.as_mono_mut().unwrap().as_slice_mut().is_none());
}

/// `truncate_frames` and `resize_frames` keep the allocation for mono, planar
/// multi-channel and interleaved multi-channel audio, and keep the samples that remain.
mod resize_frames {
    use std::num::NonZeroUsize;

    use audio_samples::{AudioSampleError, AudioSamples, sample_rate};
    use ndarray::{Array1, Array2, ShapeBuilder, array, s};

    fn nz(n: usize) -> NonZeroUsize {
        NonZeroUsize::new(n).unwrap()
    }

    fn ptr(a: &AudioSamples<'_, f32>) -> *const f32 {
        match a.as_mono() {
            Some(m) => m.as_view().as_ptr(),
            None => a.as_multi_channel().unwrap().as_view().as_ptr(),
        }
    }

    fn channels(a: &AudioSamples<'_, f32>) -> Vec<Vec<f32>> {
        match a.as_mono() {
            Some(m) => vec![m.iter().copied().collect()],
            None => a
                .as_multi_channel()
                .unwrap()
                .as_view()
                .outer_iter()
                .map(|r| r.to_vec())
                .collect(),
        }
    }

    fn layouts() -> Vec<AudioSamples<'static, f32>> {
        let rate = sample_rate!(8000);
        let planar = Array2::from_shape_fn((3, 8), |(c, i)| (c * 100 + i) as f32);
        let mut interleaved = Array2::zeros((3, 8).f());
        interleaved.assign(&planar);
        vec![
            AudioSamples::new_mono(Array1::from_iter((0..8u8).map(f32::from)), rate).unwrap(),
            AudioSamples::new_multi_channel(planar, rate).unwrap(),
            AudioSamples::new_multi_channel(interleaved, rate).unwrap(),
        ]
    }

    #[test]
    fn shrink_then_grow_keeps_the_allocation_and_the_samples() {
        for mut audio in layouts() {
            let before = channels(&audio);
            let p = ptr(&audio);

            audio.truncate_frames(nz(5)).unwrap();
            assert_eq!(audio.samples_per_channel().get(), 5);
            assert_eq!(ptr(&audio), p);
            let short: Vec<Vec<f32>> = before.iter().map(|c| c[..5].to_vec()).collect();
            assert_eq!(channels(&audio), short);

            audio.resize_frames(nz(8), -1.0).unwrap();
            assert_eq!(audio.samples_per_channel().get(), 8);
            assert_eq!(ptr(&audio), p);
            let grown: Vec<Vec<f32>> = short
                .iter()
                .map(|c| [c.as_slice(), &[-1.0; 3]].concat())
                .collect();
            assert_eq!(channels(&audio), grown);
            assert_eq!(audio.num_channels().get() as usize, before.len());
        }
    }

    /// After a resize the samples are one contiguous block in the same order as before,
    /// so slices of the buffer still work.
    #[test]
    fn layout_is_kept() {
        let mut layouts = layouts();
        let mut interleaved = layouts.pop().unwrap();
        let mut planar = layouts.pop().unwrap();
        planar.truncate_frames(nz(2)).unwrap();
        assert_eq!(
            planar.as_slice().unwrap(),
            &[0.0, 1.0, 100.0, 101.0, 200.0, 201.0]
        );
        interleaved.truncate_frames(nz(2)).unwrap();
        let v = interleaved.as_multi_channel().unwrap().as_view();
        assert_eq!(
            v.as_slice_memory_order().unwrap(),
            &[0.0, 100.0, 200.0, 1.0, 101.0, 201.0]
        );
    }

    #[test]
    fn truncate_past_the_end_is_an_error() {
        for mut audio in layouts() {
            let err = audio.truncate_frames(nz(9)).unwrap_err();
            assert!(matches!(err, AudioSampleError::Parameter(_)), "{err}");
            assert_eq!(audio.samples_per_channel().get(), 8);
        }
    }

    /// Borrowed audio shrinks by narrowing its view. Mutably borrowed audio cannot grow
    /// past its samples; immutably borrowed audio is copied to grow.
    #[test]
    fn borrowed_audio() {
        use audio_samples::AudioData;
        let rate = sample_rate!(8000);
        let mut backing = array![1.0f32, 2.0, 3.0, 4.0];
        {
            let data = AudioData::from_borrowed_array1_mut(backing.view_mut()).unwrap();
            let mut audio = AudioSamples::new(data, rate);
            audio.truncate_frames(nz(2)).unwrap();
            assert_eq!(audio.as_slice().unwrap(), &[1.0, 2.0]);
            assert!(audio.resize_frames(nz(5), 0.0).is_err());
            audio.as_slice_mut().unwrap()[0] = 7.0;
        }
        assert_eq!(backing[0], 7.0);

        let data = AudioData::from_borrowed_array1(backing.view()).unwrap();
        let mut audio = AudioSamples::new(data, rate);
        audio.resize_frames(nz(5), 0.0).unwrap();
        assert_eq!(audio.as_slice().unwrap(), &[7.0, 2.0, 3.0, 4.0, 0.0]);
    }

    /// Samples that are spaced apart in memory are copied into one block.
    #[test]
    fn strided_audio_is_compacted() {
        let rate = sample_rate!(8000);
        let mut mono = AudioSamples::new_mono(
            Array1::from_iter((0..10u8).map(f32::from)).slice_move(s![..;2]),
            rate,
        )
        .unwrap();
        mono.resize_frames(nz(6), 9.0).unwrap();
        assert_eq!(mono.as_slice().unwrap(), &[0.0, 2.0, 4.0, 6.0, 8.0, 9.0]);

        let mut multi = AudioSamples::new_multi_channel(
            array![[1.0f32, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
            rate,
        )
        .unwrap();
        multi.truncate_frames(nz(3)).unwrap();
        let mut strided = AudioSamples::new_multi_channel(
            array![[1.0f32, 0.0, 2.0, 0.0], [3.0, 0.0, 4.0, 0.0]].slice_move(s![.., ..;2]),
            rate,
        )
        .unwrap();
        strided.resize_frames(nz(3), 0.5).unwrap();
        assert_eq!(strided.as_slice().unwrap(), &[1.0, 2.0, 0.5, 3.0, 4.0, 0.5]);
    }
}

fn stereo(rows: [[f32; 3]; 2], rate: u32) -> AudioSamples<'static, f32> {
    AudioSamples::new_multi_channel(
        ndarray::array![rows[0], rows[1]],
        std::num::NonZeroU32::new(rate).unwrap(),
    )
    .unwrap()
}

#[test]
fn audio_operators_return_errors_on_mismatch() {
    use audio_samples::{AudioSampleError, LayoutError, ParameterError};
    let a = stereo([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 8000);

    let other_rate = stereo([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], 16000);
    let err = (a.clone() + other_rate.clone()).unwrap_err();
    assert!(matches!(
        err,
        AudioSampleError::Parameter(ParameterError::InvalidValue { .. })
    ));
    assert!(err.to_string().contains("16000") && err.to_string().contains("8000"));

    let mono_one = mono(vec![1.0f32, 2.0, 3.0]);
    let err = (a.clone() - mono_one.clone()).unwrap_err();
    assert!(matches!(
        err,
        AudioSampleError::Layout(LayoutError::ChannelCountUnsupported { .. })
    ));

    let longer = AudioSamples::new_multi_channel(
        ndarray::array![[1.0f32, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]],
        sample_rate!(8000),
    )
    .unwrap();
    let err = (a.clone() * longer.clone()).unwrap_err();
    assert!(matches!(
        err,
        AudioSampleError::Parameter(ParameterError::InvalidValue { .. })
    ));
    assert!(err.to_string().contains('4') && err.to_string().contains('3'));

    let mut in_place = a.clone();
    assert!(in_place.div_in_place(&longer).is_err());
    assert!(in_place.add_in_place(&other_rate).is_err());
    assert_eq!(
        in_place, a,
        "a failed in-place operation leaves the audio unchanged"
    );
}

#[test]
fn unchecked_and_in_place_operators_match_the_checked_ones() {
    let a = stereo([[1.0, -2.0, 3.5], [4.0, 0.5, -6.0]], 8000);
    let b = stereo([[0.5, 2.0, -1.0], [2.0, 0.25, 3.0]], 8000);
    // Borrowed left-hand sides take the copying path, owned ones the in-place path.
    let data: &'static ndarray::Array2<f32> = Box::leak(Box::new(ndarray::array![
        [1.0f32, -2.0, 3.5],
        [4.0, 0.5, -6.0]
    ]));
    let borrowed = AudioSamples::new_multi_channel_from_slice(
        non_empty_slice::NonEmptySlice::new(data.as_slice().unwrap()).unwrap(),
        audio_samples::channels!(2),
        sample_rate!(8000),
    )
    .unwrap();
    for (checked, unchecked, in_place) in [
        (
            (a.clone() + b.clone()).unwrap(),
            // SAFETY: `a`, `b` and `borrowed` have the same rate, channels and length.
            unsafe { a.clone().add_unchecked(&b) },
            {
                let mut x = a.clone();
                x.add_in_place(&b).unwrap();
                x
            },
        ),
        (
            (a.clone() - b.clone()).unwrap(),
            // SAFETY: `a`, `b` and `borrowed` have the same rate, channels and length.
            unsafe { borrowed.clone().sub_unchecked(&b) },
            {
                let mut x = a.clone();
                // SAFETY: `a`, `b` and `borrowed` have the same rate, channels and length.
                unsafe { x.sub_in_place_unchecked(&b) };
                x
            },
        ),
        (
            (a.clone() * b.clone()).unwrap(),
            // SAFETY: `a`, `b` and `borrowed` have the same rate, channels and length.
            unsafe { a.clone().mul_unchecked(&b) },
            {
                let mut x = borrowed.clone();
                x.mul_in_place(&b).unwrap();
                x.into_owned()
            },
        ),
        (
            (a.clone() / b.clone()).unwrap(),
            // SAFETY: `a`, `b` and `borrowed` have the same rate, channels and length.
            unsafe { borrowed.clone().div_unchecked(&b) },
            {
                let mut x = a.clone();
                // SAFETY: `a`, `b` and `borrowed` have the same rate, channels and length.
                unsafe { x.div_in_place_unchecked(&b) };
                x
            },
        ),
    ] {
        assert_eq!(checked, unchecked);
        assert_eq!(checked, in_place);
    }
    let sum = (a + b).unwrap();
    assert_eq!(
        sum.as_multi_channel().unwrap().view(),
        ndarray::array![[1.5f32, 0.0, 2.5], [6.0, 0.75, -3.0]]
    );
}
