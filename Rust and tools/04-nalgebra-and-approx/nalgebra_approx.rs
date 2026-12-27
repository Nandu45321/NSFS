//! # 04 — nalgebra and approx
//!
//! The parts of `nalgebra` that NSFS actually uses: dynamic matrices and
//! vectors, construction and indexing, element-wise versus matrix operations,
//! transposes and block views, `SymmetricEigen` (sort it yourself),
//! `Cholesky` (returns `None` for a non-positive-definite matrix), and
//! `Complex<f64>` for the stages that need it.
//!
//! `approx` is used only in tests, because floating-point equality is a
//! question of tolerance, not bits. The tolerances come from
//! `Numerics/03`.
//!
//! The hand-rolled Cholesky reduction below deliberately duplicates the library
//! path: writing it once and checking it against `nalgebra` is the test that
//! proves the mathematics of `Math/02`, not just the call.
//!
//! # Examples
//!
//! ```
//! use nsfs::nalgebra_approx::generalized_eigen;
//! use nalgebra::DMatrix;
//! let h = DMatrix::from_row_slice(2, 2, &[3.0, 1.0, 1.0, 3.0]);
//! let s = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
//! let (vals, _c) = generalized_eigen(&h, &s).unwrap();
//! assert!((vals[0] - 4.0 / 3.0).abs() < 1e-12);
//! assert!((vals[1] - 2.0).abs() < 1e-12);
//! ```

use nalgebra::{DMatrix, SymmetricEigen};

/// Eigenvalues and eigenvectors of a symmetric matrix, sorted by eigenvalue
/// ascending. `nalgebra` returns eigenvalues in an **unsorted** order, and the
/// eigenvectors in the matching columns, so sorting means permuting both.
///
/// Returns `(eigenvalues, eigenvectors)` with eigenvectors as columns.
pub fn sorted_symmetric_eigen(m: &DMatrix<f64>) -> (Vec<f64>, DMatrix<f64>) {
    let se = SymmetricEigen::new(m.clone());
    let n = se.eigenvalues.len();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| {
        se.eigenvalues[a]
            .partial_cmp(&se.eigenvalues[b])
            .expect("symmetric eigenvalues are real and finite")
    });
    let vals: Vec<f64> = order.iter().map(|&i| se.eigenvalues[i]).collect();
    let vecs = DMatrix::from_fn(se.eigenvectors.nrows(), n, |r, c| {
        se.eigenvectors[(r, order[c])]
    });
    (vals, vecs)
}

/// Solve the generalized symmetric eigenproblem `H c = E S c` by the Cholesky
/// reduction `S = L L^T`, `H' = L^{-1} H L^{-T}`, `c = L^{-T} c'`.
///
/// Returns `None` if `S` is not positive definite, or not invertible.
/// `nalgebra`'s `cholesky()` is exactly the `None` test.
pub fn generalized_eigen(h: &DMatrix<f64>, s: &DMatrix<f64>) -> Option<(Vec<f64>, DMatrix<f64>)> {
    let chol = s.clone().cholesky()?;
    let l = chol.l();
    let l_inv = l.try_inverse()?;
    let h_prime = &l_inv * h * l_inv.transpose();
    let (vals, vecs_prime) = sorted_symmetric_eigen(&h_prime);
    let c = l_inv.transpose() * vecs_prime;
    Some((vals, c))
}

/// Eigenvalues of a generalized problem without forming eigenvectors.
pub fn generalized_eigenvalues(h: &DMatrix<f64>, s: &DMatrix<f64>) -> Option<Vec<f64>> {
    generalized_eigen(h, s).map(|(vals, _)| vals)
}

/// Print the worked two-level example from `Math/02`.
pub fn demo() {
    let h = DMatrix::from_row_slice(2, 2, &[3.0, 1.0, 1.0, 3.0]);
    let s = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    match generalized_eigen(&h, &s) {
        Some((vals, c)) => {
            println!("H = [[3,1],[1,3]], S = [[2,1],[1,2]]");
            println!("eigenvalues: {:?}", vals);
            println!("(expected: 4/3 and 2)");
            println!("eigenvectors (columns):\n{}", c);
        }
        None => println!("S is not positive definite"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};
    use nalgebra::Complex;

    #[test]
    fn construction_indexing_and_elementwise_vs_matrix() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = DMatrix::from_row_slice(2, 2, &[5.0, 6.0, 7.0, 8.0]);
        assert_eq!(a[(0, 0)], 1.0);
        assert_eq!(a[(1, 1)], 4.0);

        // `*` is matrix multiplication.
        let mm = &a * &b;
        assert_eq!(mm[(0, 0)], 19.0);
        assert_eq!(mm[(0, 1)], 22.0);

        // element-wise product is called component_mul.
        let ew = a.component_mul(&b);
        assert_eq!(ew[(0, 0)], 5.0);
        assert_eq!(ew[(1, 1)], 32.0);

        // transpose and a block view
        assert_eq!(a.transpose()[(0, 1)], 3.0);
        let corner = a.view((0, 0), (2, 1)).into_owned();
        assert_eq!(corner, DMatrix::from_row_slice(2, 1, &[1.0, 3.0]));

        // identity and zeros
        assert_eq!(DMatrix::<f64>::identity(2, 2)[(1, 1)], 1.0);
        assert_eq!(DMatrix::<f64>::zeros(3, 1).len(), 3);
    }

    #[test]
    fn vectors_and_dot_products() {
        let v = nalgebra::DVector::from_vec(vec![1.0, 2.0, 3.0]);
        let w = nalgebra::DVector::from_vec(vec![4.0, 5.0, 6.0]);
        assert_eq!(v.dot(&w), 32.0);
        assert_eq!(v.norm_squared(), 14.0);
        assert_eq!(v.len(), 3);
        assert_eq!(v[1], 2.0);
    }

    #[test]
    fn symmetric_eigenvalues_are_unsorted_and_must_be_sorted() {
        let m = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
        let se = SymmetricEigen::new(m.clone());
        // The raw order is whatever the algorithm produced; we do not assume it.
        assert_eq!(se.eigenvalues.len(), 2);
        let (vals, vecs) = sorted_symmetric_eigen(&m);
        assert_relative_eq!(vals[0], 1.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 3.0, epsilon = 1e-12);
        // Eigenvector columns match their eigenvalues: M v = lambda v.
        for (k, &lam) in vals.iter().enumerate() {
            let v = vecs.column(k);
            let mv = &m * v;
            for i in 0..2 {
                assert_relative_eq!(mv[i], lam * v[i], epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn cholesky_factor_solve_and_failure() {
        let s = DMatrix::from_row_slice(2, 2, &[4.0, 2.0, 2.0, 3.0]);
        let chol = s.clone().cholesky().expect("S is positive definite");
        let l = chol.l();
        // L L^T = S
        let rebuilt = &l * l.transpose();
        assert_relative_eq!(rebuilt, s, epsilon = 1e-12);

        // solve S x = b
        let b = nalgebra::DVector::from_vec(vec![1.0, 1.0]);
        let x = chol.solve(&b);
        // the worked solution in Math/02 is (1/8, 1/4)
        assert_relative_eq!(x[0], 0.125, epsilon = 1e-12);
        assert_relative_eq!(x[1], 0.25, epsilon = 1e-12);

        // Not positive definite: cholesky() returns None.
        let bad = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0]);
        assert!(bad.cholesky().is_none());
    }

    #[test]
    fn generalized_problem_matches_the_worked_example() {
        let h = DMatrix::from_row_slice(2, 2, &[3.0, 1.0, 1.0, 3.0]);
        let s = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
        let (vals, c) = generalized_eigen(&h, &s).unwrap();
        assert_relative_eq!(vals[0], 4.0 / 3.0, epsilon = 1e-12);
        assert_relative_eq!(vals[1], 2.0, epsilon = 1e-12);

        // H c = E S c for every eigenvector column.
        for (k, &e) in vals.iter().enumerate() {
            let ck = c.column(k);
            let hc = &h * ck;
            let sc = &s * ck;
            for i in 0..2 {
                assert_relative_eq!(hc[i], e * sc[i], epsilon = 1e-12);
            }
        }
    }

    #[test]
    fn generalized_fails_when_s_is_not_positive_definite() {
        let h = DMatrix::identity(2, 2);
        let s = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 2.0, 1.0]);
        assert!(generalized_eigen(&h, &s).is_none());
    }

    #[test]
    fn complex_matrices_for_the_dirac_stage() {
        // A 2x2 Hermitian matrix H = I + sigma_y = [[1, -i],[i, 1]].
        // Its eigenvalues are 0 and 2 (real, because H is Hermitian).
        let i = Complex::new(0.0, 1.0);
        let h = DMatrix::from_row_slice(
            2,
            2,
            &[Complex::new(1.0, 0.0), -i, i, Complex::new(1.0, 0.0)],
        );
        // Hermitian: H = H^dagger, checked element by element.
        let hd = h.conjugate().transpose();
        for r in 0..2 {
            for c in 0..2 {
                assert_abs_diff_eq!(h[(r, c)].re, hd[(r, c)].re, epsilon = 1e-12);
                assert_abs_diff_eq!(h[(r, c)].im, hd[(r, c)].im, epsilon = 1e-12);
            }
        }
        // The Hermitian eigendecomposition keeps real eigenvalues.
        let se = SymmetricEigen::new(h.clone());
        let mut vals: Vec<f64> = se.eigenvalues.iter().cloned().collect();
        vals.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_abs_diff_eq!(vals[0], 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(vals[1], 2.0, epsilon = 1e-12);
    }

    #[test]
    fn approx_on_whole_matrices() {
        let a = DMatrix::from_row_slice(2, 2, &[1.0, 2.0, 3.0, 4.0]);
        let b = a.clone();
        // whole-matrix comparison, with a tolerance chosen from Numerics/03
        assert_relative_eq!(a, b, epsilon = 1e-12);
        let c = a.map(|x| x + 1e-9);
        // absolute comparison is what catches a small uniform offset
        assert_abs_diff_eq!(c, a, epsilon = 1e-8);
        // and this would fail, demonstrating that the tolerance matters:
        // assert_abs_diff_eq!(c, a, epsilon = 1e-12);
    }
}
