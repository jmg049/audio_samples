//! Sums of harmonics `Σ w_h · sin(2π · h · q · i)` for band-limited waves with many
//! harmonics, with work that grows like `n · log(harmonics)` instead of
//! `n · harmonics`.
//!
//! The samples of a block are a chirp-z transform of the harmonic weights, computed
//! with Bluestein's method: `h · m = (h² + m² − (m − h)²) / 2` turns the sum into a
//! convolution, which three power-of-two FFTs evaluate. The result matches the
//! term-by-term sum to within rounding (the tests check 1e-9 of the amplitude).

use num_complex::Complex64 as C;
use std::f64::consts::PI;

/// Smallest block of output samples per transform when the signal is long.
const MIN_BLOCK: usize = 4096;

/// Highest harmonic number that band-limited waves sum term by term. Above it they use
/// [`harmonic_sum`].
pub(crate) const DIRECT_MAX_HARMONIC: f64 = 2048.0;

/// Highest harmonic number a band-limited wave includes. It bounds the memory and the
/// work for very low fundamentals.
pub(crate) const MAX_HARMONIC: f64 = 262_144.0;

/// Block length and FFT length for `n` samples and harmonic numbers below `k`.
pub(crate) fn plan(n: usize, k: usize) -> (usize, usize) {
    let want = n.min(k.max(MIN_BLOCK)).max(1);
    let l = (k + want - 1).next_power_of_two().max(2);
    // Use every output the FFT length allows.
    let block = (l + 1 - k).min(n).max(1);
    (block, l)
}

/// In-place radix-2 FFT of `buf` (length a power of two, at least 2) with
/// `tw[j] = exp(-2πi j / len)`.
fn fft(buf: &mut [C], tw: &[C]) {
    let l = buf.len();
    let bits = l.trailing_zeros();
    for i in 0..l {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if j > i {
            buf.swap(i, j);
        }
    }
    let mut len = 2;
    while len <= l {
        let half = len / 2;
        let step = l / len;
        for start in (0..l).step_by(len) {
            for k in 0..half {
                let w = tw[k * step];
                let a = buf[start + k];
                let b = buf[start + k + half] * w;
                buf[start + k] = a + b;
                buf[start + k + half] = a - b;
            }
        }
        len <<= 1;
    }
}

/// `exp(2πi · r)`, with `r` reduced to `[-0.5, 0.5]` first so large arguments keep
/// their precision.
#[inline]
fn turn(r: f64) -> C {
    let r = r - r.round();
    let (s, c) = (2.0 * PI * r).sin_cos();
    C::new(c, s)
}

/// Calls `emit` with `Σ w · sin(2π · h · q · i)` over `terms = (h, w)` for each
/// `i < n` in order. The harmonic numbers `h` are increasing.
pub(crate) fn harmonic_sum(n: usize, q: f64, terms: &[(usize, f64)], mut emit: impl FnMut(f64)) {
    let Some(&(h_max, _)) = terms.last() else {
        (0..n).for_each(|_| emit(0.0));
        return;
    };
    let k = h_max + 1;
    let (block, l) = plan(n, k);

    // chirp[j] = W^(j²/2) = exp(iπ q j²), with W = exp(2πi q).
    let chirp: Vec<C> = (0..k.max(block))
        .map(|j| {
            let jj = (j as u64 * j as u64) as f64;
            turn(0.5 * q * jj)
        })
        .collect();
    let tw: Vec<C> = (0..l / 2).map(|j| turn(-(j as f64) / l as f64)).collect();

    // FFT of b[j] = W^(-j²/2) for j in -(k-1)..block, stored circularly.
    let mut fb = vec![C::new(0.0, 0.0); l];
    for j in 0..block {
        fb[j] = chirp[j].conj();
    }
    for j in 1..k {
        fb[l - j] = chirp[j].conj();
    }
    fft(&mut fb, &tw);
    // The inverse FFT is the conjugate of the forward FFT of the conjugate; fold the
    // 1/l scale and the conjugation into the kernel once.
    let scale = 1.0 / l as f64;

    let mut a = vec![C::new(0.0, 0.0); l];
    let mut n0 = 0;
    while n0 < n {
        let m_len = block.min(n - n0);
        a.iter_mut().for_each(|z| *z = C::new(0.0, 0.0));
        for &(h, w) in terms {
            // Phase of harmonic h at sample n0, in turns: h · n0 · q.
            let hn0 = (h as u128 * n0 as u128) as f64;
            a[h] = chirp[h] * turn(hn0 * q) * w;
        }
        fft(&mut a, &tw);
        for (z, f) in a.iter_mut().zip(&fb) {
            *z = (*z * f).conj();
        }
        fft(&mut a, &tw);
        for m in 0..m_len {
            // a[m] is the conjugate of the convolution, times l.
            let y = chirp[m] * a[m].conj() * scale;
            emit(y.im);
        }
        n0 += m_len;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn direct(n: usize, q: f64, terms: &[(usize, f64)]) -> Vec<f64> {
        (0..n)
            .map(|i| {
                terms
                    .iter()
                    .map(|&(h, w)| w * (2.0 * PI * h as f64 * q * i as f64).sin())
                    .sum()
            })
            .collect()
    }

    #[test]
    fn matches_the_term_by_term_sum_across_blocks() {
        // Every harmonic below Nyquist, as in the generators: q · 2700 < 0.5.
        for q in [1.5 / 8000.0, -0.37 / 8000.0, 1.5e-4] {
            let terms: Vec<(usize, f64)> = (1..2700).map(|h| (h, 1.0 / h as f64)).collect();
            let n = 12_000;
            let (block, _) = plan(n, 2700);
            assert!(block < n, "the test covers several blocks");
            let mut fast = Vec::with_capacity(n);
            harmonic_sum(n, q, &terms, |v| fast.push(v));
            let slow = direct(n, q, &terms);
            let err = fast
                .iter()
                .zip(&slow)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f64::max);
            assert!(err < 1e-10, "q = {q}: max error {err}");
        }
    }

    #[test]
    fn work_is_bounded_by_samples_and_harmonics() {
        // Butterflies: 2 FFTs per block, each l/2 · log2(l), plus the kernel FFT.
        for (n, k) in [
            (48_000, 240_000),
            (10_000_000, 3_000),
            (1, 262_144),
            (100, 5),
        ] {
            let (block, l) = plan(n, k);
            assert!(block >= 1 && block + k - 1 <= l);
            let blocks = n.div_ceil(block);
            let butterflies = (2 * blocks + 1) * (l / 2) * l.trailing_zeros() as usize;
            let bound = 8 * (n + k) * l.trailing_zeros() as usize + 8 * MIN_BLOCK * 32;
            assert!(
                butterflies <= bound,
                "n {n}, k {k}: {butterflies} > {bound}"
            );
        }
    }
}
