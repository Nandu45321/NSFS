# NSFS — Nuclear Simulation From Scratch

A ground-up nuclear/atomic physics solver in Rust, built from the math up.

* `Physics/` — the equations: radial Schrödinger, atomic units, angular momentum, Dirac, kinetic balance, TDSE/Magnus
* `Math/` — the linear algebra: generalized eigenproblems, Cholesky, B-splines, Gauss–Legendre, matrix exponential
* `Numerics/` — floating point, convergence testing, golden-value testing
* `Rust and tools/` — the crate itself: cargo, ownership, traits, nalgebra/approx, rayon, wgpu/WGSL

## Build
```sh
cargo test
```
Run from the repository root; the workspace manifest points at the crate in `Rust and tools/`.
