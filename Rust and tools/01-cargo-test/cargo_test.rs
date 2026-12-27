//! # 01 — Cargo workspaces, modules, and `cargo test`
//!
//! This module is a live demonstration of the first-stage tooling:
//!
//! * a **library crate** (`src/lib.rs`) with a tiny **binary** (`src/main.rs`)
//!   that only calls it;
//! * a **workspace** at the repository root, one member crate here, a shared
//!   `Cargo.lock` and a shared `target/`;
//! * **modules** and visibility (`pub`, private helpers, `#[cfg(test)]`);
//! * the test idioms: `#[test]`, `assert!`, `assert_eq!`, `#[should_panic]`,
//!   tests returning `Result`, `#[ignore]`, and doc tests.
//!
//! Commands used while working through this file:
//!
//! ```text
//! cargo check                 # type check only, fastest loop
//! cargo test                  # unit + integration + doc tests
//! cargo test cargo_test       # filter by name
//! cargo test -- --nocapture   # show stdout
//! cargo test --release        # optimised; use for numerics
//! cargo fmt --check
//! cargo clippy --all-targets
//! ```
//!
//! # Example (this is a doc test)
//!
//! ```
//! use nsfs::cargo_test::{mean, ValueError};
//! assert_eq!(mean(&[1.0, 2.0, 3.0]), Ok(2.0));
//! assert_eq!(mean(&[]), Err(ValueError::Empty));
//! ```

/// Errors returned by the helpers in this module.
///
/// A dedicated enum is the point: callers can match on the failure instead of
/// parsing a message string, and `?` works once `Display` and `Error` are
/// implemented.
#[derive(Debug, Clone, PartialEq)]
pub enum ValueError {
    /// The input slice was empty.
    Empty,
    /// The input contained a NaN or an infinity.
    NotFinite,
    /// A negative value was passed where only non-negative values are allowed.
    Negative,
}

impl std::fmt::Display for ValueError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ValueError::Empty => write!(f, "empty input"),
            ValueError::NotFinite => write!(f, "input contains a non-finite value"),
            ValueError::Negative => write!(f, "input contains a negative value"),
        }
    }
}

impl std::error::Error for ValueError {}

/// Arithmetic mean of a slice, with the errors you would actually hit.
///
/// `Result` instead of `NaN`: an empty slice or a NaN in the data is a bug in
/// the caller, and it should be reported, not propagated as a silent NaN.
///
/// # Example
///
/// ```
/// use nsfs::cargo_test::mean;
/// assert!((mean(&[2.0, 4.0]).unwrap() - 3.0).abs() < 1e-15);
/// ```
pub fn mean(xs: &[f64]) -> Result<f64, ValueError> {
    if xs.is_empty() {
        return Err(ValueError::Empty);
    }
    if xs.iter().any(|x| !x.is_finite()) {
        return Err(ValueError::NotFinite);
    }
    // A fixed left-to-right sum: deterministic, and the correct place to use
    // Kahan summation later (see Numerics/01).
    let mut sum = 0.0_f64;
    for x in xs {
        sum += *x;
    }
    Ok(sum / xs.len() as f64)
}

/// Non-negative square root. Rejects negative input instead of returning NaN.
pub fn sqrt_positive(x: f64) -> Result<f64, ValueError> {
    if !x.is_finite() {
        return Err(ValueError::NotFinite);
    }
    if x < 0.0 {
        return Err(ValueError::Negative);
    }
    Ok(x.sqrt())
}

/// Divide two numbers, panicking on a zero denominator.
///
/// This function exists to demonstrate `#[should_panic]`: a test that asserts
/// a panic happens, and checks the message.
pub fn divide(a: f64, b: f64) -> f64 {
    assert!(b != 0.0, "division by zero");
    a / b
}

/// A private helper, visible only inside this module. It demonstrates that not
/// everything needs to be `pub`.
fn validate_pair(a: f64, b: f64) -> bool {
    a.is_finite() && b.is_finite()
}

/// Public wrapper around the private helper.
pub fn safe_divide(a: f64, b: f64) -> Result<f64, ValueError> {
    if !validate_pair(a, b) {
        return Err(ValueError::NotFinite);
    }
    if b == 0.0 {
        return Err(ValueError::Empty);
    }
    Ok(a / b)
}

/// Unit tests live next to the code and are compiled only under `cfg(test)`.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mean_is_arithmetic() {
        assert_eq!(mean(&[1.0, 2.0, 3.0]), Ok(2.0));
    }

    #[test]
    fn mean_reports_empty_input() {
        assert_eq!(mean(&[]), Err(ValueError::Empty));
    }

    #[test]
    fn mean_reports_nan_input() {
        assert_eq!(mean(&[1.0, f64::NAN]), Err(ValueError::NotFinite));
    }

    #[test]
    fn mean_of_floats_uses_a_tolerance() {
        // Computed floats are never compared with ==.
        let m = mean(&[0.1, 0.2, 0.3]).unwrap();
        assert!((m - 0.2).abs() < 1e-12);
    }

    #[test]
    fn sqrt_positive_rejects_negative() {
        let err = sqrt_positive(-1.0).unwrap_err();
        assert!(matches!(err, ValueError::Negative));
        assert_eq!(err.to_string(), "input contains a negative value");
    }

    #[test]
    #[should_panic(expected = "division by zero")]
    fn divide_by_zero_panics() {
        let _ = divide(1.0, 0.0);
    }

    #[test]
    fn test_returning_result() -> Result<(), ValueError> {
        // `?` early-returns Err from a test that returns Result.
        let m = mean(&[2.0, 4.0])?;
        assert!((m - 3.0).abs() < 1e-15);
        let s = sqrt_positive(9.0)?;
        assert!((s - 3.0).abs() < 1e-15);
        Ok(())
    }

    #[test]
    #[ignore = "demonstration of #[ignore]; run with: cargo test -- --ignored"]
    fn ignored_by_default() {
        assert_eq!(safe_divide(6.0, 2.0), Ok(3.0));
    }

    #[test]
    fn safe_divide_rejects_zero() {
        assert!(matches!(safe_divide(1.0, 0.0), Err(ValueError::Empty)));
        assert!(matches!(
            safe_divide(f64::INFINITY, 1.0),
            Err(ValueError::NotFinite)
        ));
    }
}
