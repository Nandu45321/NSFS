//! # NSFS — library root
//!
//! The physics goes in the library and the binaries only call it. Every topic
//! file lives in its numbered folder next to `src/` and is wired into the
//! module tree with `#[path]`, so the code and its LaTeX documentation sit
//! side by side.
//!
//! Feature flags keep the heavy dependencies out of the default build:
//! `rayon-demo` and `wgpu-demo`.

#[path = "../01-cargo-test/cargo_test.rs"]
pub mod cargo_test;

#[path = "../02-ownership-and-iterators/ownership.rs"]
pub mod ownership;

#[path = "../03-traits-and-generics/traits.rs"]
pub mod traits;

#[path = "../04-nalgebra-and-approx/nalgebra_approx.rs"]
pub mod nalgebra_approx;

#[cfg(feature = "rayon-demo")]
#[path = "../05-rayon/rayon_demo.rs"]
pub mod rayon_demo;

#[cfg(feature = "wgpu-demo")]
#[path = "../06-wgpu-wgsl/wgpu_demo.rs"]
pub mod wgpu_demo;
