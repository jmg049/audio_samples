//! Memory-order traversal of 2-D `(bins, frames)` arrays.
//!
//! Spectrogram kernels reduce over the bin axis independently for every
//! frame. They are written against tiles of consecutive frames whose rows (or
//! columns) are contiguous slices, so that the inner loops are unit-stride for
//! either memory order: a C-order input is passed through unchanged, and any
//! other layout (for example a Fortran-order array) is copied one tile at a
//! time into a small buffer. The tiles keep
//! the logical element order, so a kernel computes the same values, in the
//! same order of operations, for every layout.

use ndarray::{ArrayView2, ShapeBuilder, Slice};

/// Target size in bytes of one copied tile (inside L2).
const TILE_BYTES: usize = 256 * 1024;

/// Number of frames per copied tile for `rows` rows of `T`.
fn tile_width<T>(rows: usize, cols: usize) -> usize {
    let w = TILE_BYTES / (rows.max(1) * size_of::<T>().max(1));
    // A multiple of 8 frames (a full vector of f32 lanes), at least 32 so
    // that the row-wise loops of the kernels are long enough to vectorise.
    (w / 8 * 8).max(32).min(cols)
}

/// Calls `f(t0, tile)` for consecutive tiles of columns of `x`, where `tile`
/// is the `(rows, w)` block of columns `t0..t0 + w` and each of its rows is a
/// contiguous slice (see [`row`]).
///
/// When the rows of `x` are already contiguous, `f` is called once with `x`
/// itself; otherwise the tiles are copied.
pub(crate) fn for_each_row_tile<T: Copy>(
    x: ArrayView2<'_, T>,
    mut f: impl FnMut(usize, ArrayView2<'_, T>),
) {
    let (rows, cols) = x.dim();
    if rows == 0 || cols == 0 {
        return;
    }
    if cols == 1 || x.strides()[1] == 1 {
        f(0, x);
        return;
    }
    let w = tile_width::<T>(rows, cols);
    let mut buf: Vec<T> = Vec::with_capacity(rows * w);
    let mut t0 = 0;
    while t0 < cols {
        let wt = w.min(cols - t0);
        buf.clear();
        buf.resize(rows * wt, x[[0, 0]]);
        transpose_into(
            &x.slice(ndarray::s![.., t0..t0 + wt]).reversed_axes(),
            &mut buf,
            wt,
        );
        // SAFETY: `buf` holds exactly `rows * wt` values in row-major order (resized
        // and filled above), and the view borrows it only for this call.
        let tile = unsafe { ArrayView2::from_shape_ptr((rows, wt), buf.as_ptr()) };
        f(t0, tile);
        t0 += wt;
    }
}

/// Calls `f(t0, tile)` for consecutive tiles of columns of `x`, where `tile`
/// is the `(rows, w)` block of columns `t0..t0 + w` and each of its columns
/// is a contiguous slice (see [`col`]).
///
/// When the columns of `x` are already contiguous, `f` is called once with
/// `x` itself; otherwise the tiles are copied.
pub(crate) fn for_each_col_tile<T: Copy>(
    x: ArrayView2<'_, T>,
    mut f: impl FnMut(usize, ArrayView2<'_, T>),
) {
    let (rows, cols) = x.dim();
    if rows == 0 || cols == 0 {
        return;
    }
    if rows == 1 || x.strides()[0] == 1 {
        f(0, x);
        return;
    }
    let w = tile_width::<T>(rows, cols);
    let mut buf: Vec<T> = Vec::with_capacity(rows * w);
    let mut t0 = 0;
    while t0 < cols {
        let wt = w.min(cols - t0);
        buf.clear();
        buf.resize(rows * wt, x[[0, 0]]);
        transpose_into(&x.slice(ndarray::s![.., t0..t0 + wt]), &mut buf, rows);
        // SAFETY: `buf` holds exactly `rows * wt` values in column-major order
        // (resized and filled above), and the view borrows it only for this call.
        let tile = unsafe { ArrayView2::from_shape_ptr((rows, wt).f(), buf.as_ptr()) };
        f(t0, tile);
        t0 += wt;
    }
}

/// Writes `src[[i, j]]` to `dst[j * stride + i]` (`dst` holds `src.ncols()`
/// rows of `stride >= src.nrows()` values), reading `src` along its rows when
/// they are contiguous. Works in blocks of 8 source rows so that the writes
/// are runs of 8 consecutive values.
fn transpose_into<T: Copy>(src: &ArrayView2<'_, T>, dst: &mut [T], stride: usize) {
    const B: usize = 8;
    let (n_i, n_j) = src.dim();
    let mut i0 = 0;
    while i0 < n_i {
        let bi = B.min(n_i - i0);
        // The B rows of the block as slices, when there are B of them and all are
        // contiguous.
        let mut r: [&[T]; B] = [&[]; B];
        let mut contiguous = bi == B;
        for (q, slot) in r.iter_mut().enumerate().take(bi) {
            match src.row(i0 + q).to_slice() {
                Some(row) => *slot = row,
                None => contiguous = false,
            }
        }
        if contiguous {
            for j in 0..n_j {
                let d = &mut dst[j * stride + i0..j * stride + i0 + B];
                for q in 0..B {
                    d[q] = r[q][j];
                }
            }
        } else {
            for (q, i) in (i0..i0 + bi).enumerate() {
                for (j, &v) in src.row(i).iter().enumerate() {
                    dst[j * stride + i0 + q] = v;
                }
            }
        }
        i0 += bi;
    }
}

/// Row `k` of a tile from [`for_each_row_tile`] as a slice.
pub(crate) fn row<'a, T>(tile: &ArrayView2<'a, T>, k: usize) -> &'a [T] {
    let (rows, cols) = tile.dim();
    assert!(k < rows);
    if cols == 0 {
        return &[];
    }
    // SAFETY: the rows of a tile are contiguous (unit column stride, or a
    // single column), so row `k` is `cols` consecutive elements starting at
    // the address of element `[k, 0]`, which lives as long as the view.
    unsafe { std::slice::from_raw_parts(tile.uget((k, 0)) as *const T, cols) }
}

/// Column `t` of a tile from [`for_each_col_tile`] as a slice.
pub(crate) fn col<'a, T>(tile: &ArrayView2<'a, T>, t: usize) -> &'a [T] {
    let (rows, cols) = tile.dim();
    assert!(t < cols);
    if rows == 0 {
        return &[];
    }
    // SAFETY: as for `row`, with unit row stride (or a single row).
    unsafe { std::slice::from_raw_parts(tile.uget((0, t)) as *const T, rows) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::{Array2, ShapeBuilder};

    fn check_row_tiles(x: ArrayView2<'_, f64>) {
        let mut seen = Array2::<f64>::zeros(x.dim());
        for_each_row_tile(x, |t0, tile| {
            for k in 0..tile.nrows() {
                for (j, &v) in row(&tile, k).iter().enumerate() {
                    seen[[k, t0 + j]] = v;
                }
            }
        });
        assert_eq!(seen, x);
    }

    fn check_col_tiles(x: ArrayView2<'_, f64>) {
        let mut seen = Array2::<f64>::zeros(x.dim());
        for_each_col_tile(x, |t0, tile| {
            for j in 0..tile.ncols() {
                for (k, &v) in col(&tile, j).iter().enumerate() {
                    seen[[k, t0 + j]] = v;
                }
            }
        });
        assert_eq!(seen, x);
    }

    #[test]
    fn tiles_cover_every_element_in_any_layout() {
        for &(r, c) in &[(1, 1), (1, 50), (50, 1), (3, 7), (1025, 431), (20, 9000)] {
            let c_order = Array2::from_shape_fn((r, c), |(i, j)| (i * 10_000 + j) as f64);
            let f_order = Array2::from_shape_fn((r, c).f(), |(i, j)| (i * 10_000 + j) as f64);
            check_row_tiles(c_order.view());
            check_row_tiles(f_order.view());
            check_col_tiles(c_order.view());
            check_col_tiles(f_order.view());
            let big = Array2::from_shape_fn((2 * r, 2 * c), |(i, j)| (i * 10_000 + j) as f64);
            let strided = big.slice(ndarray::s![..;2, ..;2]);
            check_row_tiles(strided);
            check_col_tiles(strided);
            let rev = c_order.slice(ndarray::s![..;-1, ..;-1]);
            check_row_tiles(rev);
            check_col_tiles(rev);
        }
    }
}

/// The elements an [`ndarray::Slice`] selects on an axis of length `n`, with
/// negative bounds counted from the end and out-of-range bounds clipped to
/// `0..=n` (ndarray itself panics).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(
    not(any(feature = "beat-tracking", feature = "sequence")),
    allow(dead_code)
)]
pub(crate) struct SliceBins {
    /// The first element selected.
    pub(crate) first: usize,
    /// The number of elements selected.
    pub(crate) count: usize,
    /// The distance between consecutive elements (never zero).
    pub(crate) step: isize,
}

#[cfg_attr(
    not(any(feature = "beat-tracking", feature = "sequence")),
    allow(dead_code)
)]
impl SliceBins {
    /// `None` if the step is zero.
    pub(crate) fn new(slice: Slice, n: usize) -> Option<Self> {
        if slice.step == 0 {
            return None;
        }
        let len = n as isize;
        let resolve = |i: isize| (if i < 0 { i + len } else { i }).clamp(0, len) as usize;
        let lo = resolve(slice.start);
        let hi = resolve(slice.end.unwrap_or(len));
        let step = slice.step;
        if hi <= lo {
            return Some(Self {
                first: 0,
                count: 0,
                step,
            });
        }
        Some(Self {
            first: if step > 0 { lo } else { hi - 1 },
            count: (hi - lo - 1) / step.unsigned_abs() + 1,
            step,
        })
    }

    /// The range `lo..hi`, for bins next to each other in ascending order.
    pub(crate) fn range(first: usize, end: usize) -> Self {
        Self {
            first,
            count: end - first,
            step: 1,
        }
    }

    /// The selected elements, in order.
    pub(crate) fn iter(self) -> impl Iterator<Item = usize> {
        (0..self.count as isize).map(move |i| (self.first as isize + i * self.step) as usize)
    }

    /// The equivalent in-range [`Slice`].
    pub(crate) fn as_slice(self) -> Slice {
        if self.count == 0 {
            return Slice::new(0, Some(0), 1);
        }
        let last = self.first as isize + (self.count as isize - 1) * self.step;
        Slice::new(
            last.min(self.first as isize),
            Some(last.max(self.first as isize) + 1),
            self.step,
        )
    }
}
