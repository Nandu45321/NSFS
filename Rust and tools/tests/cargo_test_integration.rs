//! Integration test: uses the crate exactly as an external user would.
//! Anything used here must be `pub` in the library.
//!
//! Run only this file with: `cargo test --test cargo_test_integration`

use nalgebra::DMatrix;
use nsfs::cargo_test::{ValueError, mean, safe_divide, sqrt_positive};
use nsfs::nalgebra_approx::generalized_eigen;

#[test]
fn mean_through_the_public_api() {
    let m = mean(&[10.0, 20.0, 30.0]).unwrap();
    assert!((m - 20.0).abs() < 1e-12);
}

#[test]
fn errors_are_public_and_matchable() {
    assert_eq!(mean(&[]), Err(ValueError::Empty));
    assert_eq!(sqrt_positive(-4.0), Err(ValueError::Negative));
    assert_eq!(safe_divide(1.0, 0.0), Err(ValueError::Empty));
}

#[test]
fn generalized_eigen_works_from_outside() {
    let h = DMatrix::from_row_slice(2, 2, &[3.0, 1.0, 1.0, 3.0]);
    let s = DMatrix::from_row_slice(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    let (vals, _c) = generalized_eigen(&h, &s).unwrap();
    assert!((vals[0] - 4.0 / 3.0).abs() < 1e-12);
    assert!((vals[1] - 2.0).abs() < 1e-12);
}
