//! # 02 — Ownership, borrowing, slices, iterators, `Result`, lifetimes
//!
//! The rule that matters most: **functions take slices, not `Vec`s**. Accepting
//! `&[f64]` lets the caller pass a `Vec`, an array, or a sub-slice without
//! cloning. Ownership rules (one writer or many readers) are enforced by the
//! compiler; the lessons in this file are the patterns that keep the compiler
//! quiet.
//!
//! # Examples
//!
//! ```
//! use nsfs::ownership::{dot, sum_slice};
//! assert!((sum_slice(&[1.0, 2.0, 3.0]) - 6.0).abs() < 1e-15);
//! assert!((dot(&[1.0, 2.0], &[3.0, 4.0]) - 11.0).abs() < 1e-15);
//! ```

/// Takes the `Vec` by value: ownership moves into the function, and the
/// caller can no longer use it afterwards.
pub fn consume(xs: Vec<f64>) -> f64 {
    xs.into_iter().sum()
}

/// Takes a shared reference to a `Vec`: the caller keeps ownership. Prefer the
/// slice form below in new code. Clippy warns about `&Vec`; this function is
/// here precisely to show the difference, so the lint is allowed.
#[allow(clippy::ptr_arg)]
pub fn sum_borrowed(xs: &Vec<f64>) -> f64 {
    xs.iter().sum()
}

/// The idiomatic signature: a slice. Works for `Vec`, arrays and sub-slices.
pub fn sum_slice(xs: &[f64]) -> f64 {
    xs.iter().sum()
}

/// Mutates through a unique reference. The caller must have a `mut` binding.
pub fn scale_in_place(xs: &mut [f64], factor: f64) {
    for x in xs.iter_mut() {
        *x *= factor;
    }
}

/// Split one mutable slice into two disjoint mutable halves with
/// `split_at_mut`; chained iterators then borrow both halves at once.
pub fn scale_halves(xs: &mut [f64], factor: f64) {
    let mid = xs.len() / 2;
    let (left, right) = xs.split_at_mut(mid);
    for x in left.iter_mut().chain(right.iter_mut()) {
        *x *= factor;
    }
}

/// Returns a reference tied to the input lifetime. The lifetime is explicit
/// here as documentation; Rust would elide it (`fn first_word(s: &str) -> &str`).
#[allow(clippy::needless_lifetimes)]
pub fn first_word<'a>(s: &'a str) -> &'a str {
    match s.find(char::is_whitespace) {
        Some(i) => &s[..i],
        None => s,
    }
}

/// Safe access: `get` returns `Option` instead of panicking like `xs[i]`.
pub fn safe_get(xs: &[f64], i: usize) -> Option<f64> {
    xs.get(i).copied()
}

/// Sum of squares of the values at or above `threshold`: iterator chain.
pub fn sum_of_squares_above(xs: &[f64], threshold: f64) -> f64 {
    xs.iter().filter(|&&x| x >= threshold).map(|&x| x * x).sum()
}

/// Dot product with `zip`; lengths must match, else the zip stops at the
/// shorter one (a real check belongs in the caller or here).
pub fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Indices of strict local minima, using `enumerate`.
pub fn local_minima(xs: &[f64]) -> Vec<usize> {
    xs.iter()
        .enumerate()
        .filter(|&(i, v)| i > 0 && i + 1 < xs.len() && *v < xs[i - 1] && *v < xs[i + 1])
        .map(|(i, _)| i)
        .collect()
}

/// Sort a copy of the slice. `f64` is not `Ord`, so sort by
/// `partial_cmp` and decide what to do with NaN in the caller.
pub fn sorted_copy(xs: &[f64]) -> Result<Vec<f64>, &'static str> {
    if xs.iter().any(|x| x.is_nan()) {
        return Err("cannot sort NaN");
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.partial_cmp(b).expect("NaN checked above"));
    Ok(v)
}

/// A 2D grid stored flat, row-major. Flat `Vec` plus manual indexing is the
/// usual performance choice; `Vec<Vec<f64>>` costs one pointer chase per row.
#[derive(Debug, Clone, PartialEq)]
pub struct FlatGrid {
    data: Vec<f64>,
    nx: usize,
    ny: usize,
}

impl FlatGrid {
    /// All-zero grid. `nx` columns, `ny` rows.
    pub fn zeros(nx: usize, ny: usize) -> Self {
        Self {
            data: vec![0.0; nx * ny],
            nx,
            ny,
        }
    }

    /// Row-major linear index; kept private so callers never do the arithmetic.
    fn idx(&self, i: usize, j: usize) -> usize {
        j * self.nx + i
    }

    /// Bounds-checked read returning `Option`; never panics.
    pub fn get(&self, i: usize, j: usize) -> Option<f64> {
        if i < self.nx && j < self.ny {
            Some(self.data[self.idx(i, j)])
        } else {
            None
        }
    }

    /// Bounds-checked mutable access.
    pub fn get_mut(&mut self, i: usize, j: usize) -> Option<&mut f64> {
        if i < self.nx && j < self.ny {
            let k = self.idx(i, j);
            Some(&mut self.data[k])
        } else {
            None
        }
    }

    /// Total number of cells.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True if the grid has no cells.
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Sum via an iterator over the flat storage; order is the storage order,
    /// which is deterministic.
    pub fn sum(&self) -> f64 {
        self.data.iter().sum()
    }

    /// All values at row `j`, cloned: a slice-style accessor.
    pub fn row(&self, j: usize) -> Option<&[f64]> {
        if j < self.ny {
            Some(&self.data[j * self.nx..(j + 1) * self.nx])
        } else {
            None
        }
    }
}

/// Functional update on a grid: apply the map to every cell.
pub fn map_grid(g: &FlatGrid, f: impl Fn(f64) -> f64) -> FlatGrid {
    let mut out = g.clone();
    for v in out.data.iter_mut() {
        *v = f(*v);
    }
    out
}

/// Small helper so tests can use the slice form directly.
#[cfg(test)]
trait VecExt {
    fn sum_slice(&self) -> f64;
}

#[cfg(test)]
impl VecExt for Vec<f64> {
    fn sum_slice(&self) -> f64 {
        sum_slice(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_versus_move() {
        // f64 is Copy: both bindings stay usable.
        let a = 1.5_f64;
        let b = a;
        assert_eq!(a + b, 3.0);

        // Vec is not Copy: `into_iter` consumes it, so `sum` would not compile
        // afterwards. Cloning keeps the original.
        let v = vec![1.0, 2.0, 3.0];
        let w = v.clone();
        assert_eq!(consume(v), 6.0);
        assert_eq!(w.sum_slice(), 6.0);
    }

    #[test]
    fn slices_accept_vectors_arrays_and_sub_slices() {
        let v = vec![1.0, 2.0, 3.0];
        let arr = [4.0_f64, 5.0];
        assert_eq!(sum_slice(&v), 6.0);
        assert_eq!(sum_slice(&arr), 9.0);
        assert_eq!(sum_slice(&v[1..]), 5.0);
        assert_eq!(sum_borrowed(&v), 6.0);
    }

    #[test]
    fn in_place_scaling_and_split_borrows() {
        let mut xs = vec![1.0, 2.0, 3.0, 4.0];
        scale_in_place(&mut xs, 2.0);
        assert_eq!(xs, vec![2.0, 4.0, 6.0, 8.0]);
        scale_halves(&mut xs, 0.5);
        assert_eq!(xs, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn lifetime_borrows_from_input() {
        let s = String::from("hello world");
        assert_eq!(first_word(&s), "hello");
        assert_eq!(first_word("solo"), "solo");
    }

    #[test]
    fn get_is_safe_and_indexing_is_not() {
        let xs = [10.0, 20.0];
        assert_eq!(safe_get(&xs, 1), Some(20.0));
        assert_eq!(safe_get(&xs, 2), None);
        // xs[2] would panic; test that with #[should_panic] if needed.
    }

    #[test]
    fn iterator_chains() {
        let xs = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(sum_of_squares_above(&xs, 2.5), 9.0 + 16.0);
        assert_eq!(dot(&[1.0, 2.0], &[3.0, 4.0]), 11.0);
        assert_eq!(local_minima(&[3.0, 1.0, 2.0, 0.5, 4.0]), vec![1, 3]);
        assert_eq!(sorted_copy(&[3.0, 1.0, 2.0]).unwrap(), vec![1.0, 2.0, 3.0]);
        assert!(sorted_copy(&[f64::NAN]).is_err());
    }

    #[test]
    fn flat_grid_indexing() {
        let mut g = FlatGrid::zeros(3, 2);
        for j in 0..2 {
            for i in 0..3 {
                *g.get_mut(i, j).unwrap() = (j * 3 + i) as f64;
            }
        }
        assert_eq!(g.get(0, 0), Some(0.0));
        assert_eq!(g.get(2, 1), Some(5.0));
        assert_eq!(g.get(3, 0), None);
        assert_eq!(g.get(0, 2), None);
        assert_eq!(g.row(1), Some(&[3.0, 4.0, 5.0][..]));
        assert_eq!(g.len(), 6);
        assert_eq!(g.sum(), 15.0);
        // row-major layout check
        assert_eq!(g.get(1, 0), Some(1.0));
    }

    #[test]
    fn grid_map_uses_closures() {
        let g = FlatGrid::zeros(2, 2);
        let h = map_grid(&g, |x| x + 1.0);
        assert_eq!(h.sum(), 4.0);
    }
}
