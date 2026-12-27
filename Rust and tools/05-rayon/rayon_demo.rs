//! # 05 — rayon
//!
//! Only enable this feature when something is actually slow:
//!
//! ```text
//! cargo test --features rayon-demo
//! ```
//!
//! The point of the module is the determinism trap. `par_iter().sum()` is
//! fast, but floating-point addition is not associative
//! (`Numerics/01`), so the combine order can change the last bits. The fix is
//! a fixed decomposition plus a fixed combine order, which is what
//! [`deterministic_sum`] does.
//!
//! Hydrogen matrices with a few dozen splines are too small for threads to
//! pay for themselves; rayon starts to matter for parameter scans, many time
//! steps, or a large 3D field.

use rayon::prelude::*;

/// Parallel sum: idiomatic, fast, and **not** guaranteed bit-reproducible.
///
/// The combine tree (and therefore the rounding of every intermediate sum)
/// depends on how the work was split.
pub fn parallel_sum(xs: &[f64]) -> f64 {
    xs.par_iter().sum()
}

/// Deterministic parallel sum: fixed chunking, each chunk summed serially, and
/// the chunk sums combined in chunk order.
///
/// The result is bit-identical across runs and across thread counts because
/// neither the split nor the combine order depends on scheduling.
pub fn deterministic_sum(xs: &[f64], chunk_len: usize) -> f64 {
    assert!(chunk_len > 0, "chunk_len must be positive");
    let partials: Vec<f64> = xs
        .par_chunks(chunk_len)
        .map(|chunk| {
            let mut s = 0.0;
            for x in chunk {
                s += *x;
            }
            s
        })
        .collect(); // indexed collect preserves chunk order
    let mut total = 0.0;
    for p in partials {
        total += p; // fixed combine order
    }
    total
}

/// Scale a slice in place, one element per task.
pub fn scale_parallel(xs: &mut [f64], factor: f64) {
    xs.par_iter_mut().for_each(|x| *x *= factor);
}

/// Run a closure on a pool with an explicit thread count.
pub fn with_threads<R, F>(threads: usize, f: F) -> R
where
    R: Send,
    F: FnOnce() -> R + Send,
{
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("thread pool")
        .install(f)
}

/// Deterministic map: apply a function to every element, preserving order.
pub fn map_parallel(xs: &[f64], f: impl Fn(f64) -> f64 + Sync) -> Vec<f64> {
    xs.par_iter().map(|&x| f(x)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_sum_agrees_with_serial_on_exact_values() {
        // Small integers are exactly representable: any order gives the same
        // answer, so here parallel == serial is guaranteed.
        let xs: Vec<f64> = (1..=1000).map(|i| i as f64).collect();
        let serial: f64 = xs.iter().sum();
        let par = parallel_sum(&xs);
        assert_eq!(serial, par);
        assert_eq!(serial, 500500.0);
    }

    #[test]
    fn deterministic_sum_is_bit_identical_across_thread_counts() {
        let xs: Vec<f64> = (0..10_000).map(|i| (i as f64 * 0.1).sin()).collect();
        let reference = deterministic_sum(&xs, 64);
        let one = with_threads(1, || deterministic_sum(&xs, 64));
        let four = with_threads(8, || deterministic_sum(&xs, 64));
        assert_eq!(reference.to_bits(), one.to_bits());
        assert_eq!(reference.to_bits(), four.to_bits());
    }

    #[test]
    fn deterministic_sum_still_depends_on_chunk_length() {
        // 1e16 plus sixteen ones. Sequential (chunk 1) loses every one because
        // 1e16 + 1 rounds back to 1e16; chunking the ones into pairs makes
        // them add up before they meet 1e16.
        let mut xs = vec![1e16];
        xs.extend(std::iter::repeat_n(1.0, 16));
        let one_by_one = deterministic_sum(&xs, 1);
        let paired = deterministic_sum(&xs, 2);
        assert_eq!(one_by_one, 1e16);
        assert_eq!(paired, 1e16 + 16.0);
        // Determinism means "same chunk length, same bits".
        assert_eq!(deterministic_sum(&xs, 2).to_bits(), paired.to_bits());
    }

    #[test]
    fn par_iter_mut_scales_in_place() {
        let mut xs = vec![1.0, 2.0, 3.0];
        scale_parallel(&mut xs, 2.0);
        assert_eq!(xs, vec![2.0, 4.0, 6.0]);
    }

    #[test]
    fn map_parallel_preserves_order() {
        let xs = [1.0, 2.0, 3.0, 4.0];
        assert_eq!(map_parallel(&xs, |x| x * x), vec![1.0, 4.0, 9.0, 16.0]);
    }

    #[test]
    fn threads_really_differ_but_the_result_does_not() {
        // Different parallelism, same deterministic result.
        let xs: Vec<f64> = (0..50_000).map(|i| i as f64).collect();
        let a = with_threads(1, || deterministic_sum(&xs, 128));
        let b = with_threads(8, || deterministic_sum(&xs, 128));
        assert_eq!(a.to_bits(), b.to_bits());
    }
}
