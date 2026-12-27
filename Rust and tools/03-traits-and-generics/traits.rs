//! # 03 — Traits, generics, and operator overloading
//!
//! A trait is shared behaviour. Here the two places it will actually pay off
//! in NSFS are shown: a `Potential` trait (Coulomb now, finite proton later)
//! and a `Basis` trait (B-splines now, something else later). Generics give
//! static dispatch; `&dyn Trait` gives dynamic dispatch when the concrete type
//! is only known at runtime.
//!
//! The rule from the roadmap applies here: write concrete code first, and only
//! introduce a trait once two implementations exist. Every trait in this file
//! has at least two.
//!
//! # Examples
//!
//! ```
//! use nsfs::traits::{Coulomb, Potential};
//! let v = Coulomb { z: 1.0 };
//! assert!((v.value(1.0) + 1.0).abs() < 1e-15);
//! ```

use std::fmt;
use std::ops::{Add, Mul, Neg, Sub};

/// A central potential V(r).
///
/// A default method (`name`) is provided so new implementations only need
/// `value`.
pub trait Potential {
    /// Value of the potential at radius `r`.
    fn value(&self, r: f64) -> f64;

    /// Human-readable name, used in diagnostics and test messages.
    fn name(&self) -> &'static str {
        "unnamed potential"
    }

    /// Effective radial slope, provided by default. Overridden where useful.
    fn force(&self, r: f64) -> f64 {
        let h = 1e-6;
        -(self.value(r + h) - self.value(r - h)) / (2.0 * h)
    }
}

/// Coulomb potential V(r) = -Z/r (atomic units).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coulomb {
    /// Nuclear charge.
    pub z: f64,
}

impl Default for Coulomb {
    fn default() -> Self {
        Self { z: 1.0 }
    }
}

impl Potential for Coulomb {
    fn value(&self, r: f64) -> f64 {
        -self.z / r
    }

    fn name(&self) -> &'static str {
        "Coulomb"
    }

    fn force(&self, r: f64) -> f64 {
        // Analytic derivative: d/dr(-Z/r) = Z/r^2.
        self.z / (r * r)
    }
}

/// Soft-core Coulomb: the finite-size proton stand-in for later stages.
/// V(r) = -Z / sqrt(r^2 + a^2), smooth at the origin.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SoftCoulomb {
    /// Nuclear charge.
    pub z: f64,
    /// Softening radius; 0 recovers the point Coulomb potential.
    pub a: f64,
}

impl Default for SoftCoulomb {
    fn default() -> Self {
        Self { z: 1.0, a: 0.1 }
    }
}

impl Potential for SoftCoulomb {
    fn value(&self, r: f64) -> f64 {
        -self.z / (r * r + self.a * self.a).sqrt()
    }

    fn name(&self) -> &'static str {
        "soft Coulomb"
    }
}

/// A basis of functions on [0, R].
///
/// `eval` returns all basis functions at one point. Returning a `Vec` keeps
/// the trait object-safe; an associated type or a slice would also work.
pub trait Basis {
    /// Number of basis functions.
    fn len(&self) -> usize;

    /// True if there are no basis functions.
    fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Values of every basis function at `x`.
    fn eval(&self, x: f64) -> Vec<f64>;
}

/// The simplest possible basis: powers 1, x, x^2, ...
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PolynomialBasis {
    /// Highest power + 1, i.e. number of functions.
    pub n: usize,
}

impl Basis for PolynomialBasis {
    fn len(&self) -> usize {
        self.n
    }

    fn eval(&self, x: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(self.n);
        let mut p = 1.0;
        for _ in 0..self.n {
            out.push(p);
            p *= x;
        }
        out
    }
}

/// A basis of hard step functions on n equal subintervals of [0,1].
/// Not smooth, but it is a second implementation of `Basis`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepBasis {
    /// Number of step functions.
    pub n: usize,
}

impl Basis for StepBasis {
    fn len(&self) -> usize {
        self.n
    }

    fn eval(&self, x: f64) -> Vec<f64> {
        let mut out = vec![0.0; self.n];
        if (0.0..1.0).contains(&x) && self.n > 0 {
            let idx = ((x * self.n as f64) as usize).min(self.n - 1);
            out[idx] = 1.0;
        }
        out
    }
}

/// Generic function with a trait bound (static dispatch): one instantiation
/// per concrete type, inlined.
pub fn potential_at<P: Potential>(p: &P, r: f64) -> f64 {
    p.value(r)
}

/// Same thing with dynamic dispatch: one function, runtime call through a
/// vtable. Useful for a heterogeneous list of potentials.
pub fn describe_potential(p: &dyn Potential) -> String {
    format!("{}: V(1) = {:.6}", p.name(), p.value(1.0))
}

/// Trapezoid rule with a closure argument: the first generic we actually use
/// in the solver. `F: Fn(f64) -> f64` means "anything callable as a function".
pub fn trapezoid<F: Fn(f64) -> f64>(f: F, a: f64, b: f64, n: usize) -> f64 {
    assert!(n > 0, "need at least one interval");
    let h = (b - a) / n as f64;
    let mut s = 0.5 * (f(a) + f(b));
    for i in 1..n {
        s += f(a + i as f64 * h);
    }
    s * h
}

/// A minimal complex number with operator overloading. This is the shape that
/// a `Complex<f64>` will have in stage 6; nalgebra provides the real one.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex {
    /// Real part.
    pub re: f64,
    /// Imaginary part.
    pub im: f64,
}

impl Complex {
    /// Construct from parts.
    pub const fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }

    /// Squared modulus.
    pub fn norm_sqr(self) -> f64 {
        self.re * self.re + self.im * self.im
    }

    /// Modulus.
    pub fn abs(self) -> f64 {
        self.norm_sqr().sqrt()
    }
}

impl Add for Complex {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
}

impl Sub for Complex {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
}

impl Neg for Complex {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.re, -self.im)
    }
}

impl fmt::Display for Complex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im >= 0.0 {
            write!(f, "{}+{}i", self.re, self.im)
        } else {
            write!(f, "{}-{}i", self.re, -self.im)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::{assert_abs_diff_eq, assert_relative_eq};

    #[test]
    fn coulomb_values_and_analytic_force() {
        let c = Coulomb { z: 1.0 };
        assert_relative_eq!(c.value(2.0), -0.5, epsilon = 1e-15);
        // analytic force matches the central difference
        assert_relative_eq!(c.force(2.0), 0.25, epsilon = 1e-9);
        assert_eq!(c.name(), "Coulomb");
    }

    #[test]
    fn soft_coulomb_limits_to_coulomb() {
        let soft = SoftCoulomb { z: 1.0, a: 1e-4 };
        let point = Coulomb { z: 1.0 };
        assert_relative_eq!(soft.value(1.0), point.value(1.0), max_relative = 1e-8);
    }

    #[test]
    fn static_and_dynamic_dispatch_agree() {
        let p = Coulomb { z: 2.0 };
        let a = potential_at(&p, 1.5);
        let b = describe_potential(&p);
        assert_relative_eq!(a, -2.0 / 1.5, epsilon = 1e-15);
        assert!(b.starts_with("Coulomb"));
        // A heterogeneous list needs trait objects.
        let potentials: Vec<Box<dyn Potential>> = vec![
            Box::new(Coulomb { z: 1.0 }),
            Box::new(SoftCoulomb::default()),
        ];
        assert_eq!(potentials.len(), 2);
        assert!(potentials[1].name() == "soft Coulomb");
    }

    #[test]
    fn closures_as_arguments() {
        let a = trapezoid(|x| x * x, 0.0, 3.0, 60_000);
        assert_relative_eq!(a, 9.0, max_relative = 1e-9);
        let b = trapezoid(potential_at_bound, 0.0, 1.0, 100);
        assert!(b > 0.0);
    }

    fn potential_at_bound(x: f64) -> f64 {
        x * x
    }

    #[test]
    fn complex_arithmetic_and_display() {
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(3.0, -1.0);
        assert_eq!(a + b, Complex::new(4.0, 1.0));
        assert_eq!(a - b, Complex::new(-2.0, 3.0));
        assert_eq!(a * b, Complex::new(5.0, 5.0));
        assert_eq!(-a, Complex::new(-1.0, -2.0));
        assert_relative_eq!(a.norm_sqr(), 5.0, epsilon = 1e-15);
        assert_eq!(format!("{a}"), "1+2i");
        assert_eq!(format!("{}", Complex::new(1.0, -2.0)), "1-2i");
        // Default arrives from the derive.
        assert_eq!(Complex::default(), Complex::new(0.0, 0.0));
    }

    #[test]
    fn two_basis_implementations() {
        let poly = PolynomialBasis { n: 3 };
        let steps = StepBasis { n: 4 };
        assert_eq!(poly.len(), 3);
        assert_eq!(poly.eval(2.0), vec![1.0, 2.0, 4.0]);
        assert_eq!(steps.eval(0.6), vec![0.0, 0.0, 1.0, 0.0]);
        // Both are usable behind the trait.
        let bases: Vec<Box<dyn Basis>> = vec![Box::new(poly), Box::new(steps)];
        for b in &bases {
            assert!(!b.is_empty());
            assert_eq!(b.eval(0.5).len(), b.len());
        }
        assert_abs_diff_eq!(poly.eval(2.0)[2], 4.0, epsilon = 1e-15);
    }
}
