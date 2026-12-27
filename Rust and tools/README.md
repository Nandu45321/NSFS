# Rust and tools

The `nsfs` crate: library root (`src/lib.rs`) that wires in the six topic
modules by `#[path]`, plus a tiny binary (`src/main.rs`) and a window example.

| Module | Rust | Documentation |
|---|---|---|
| 01 cargo, modules, tests | `01-cargo-test/cargo_test.rs` | `01-cargo-test/cargo_test.tex` |
| 02 ownership and iterators | `02-ownership-and-iterators/ownership.rs` | `02-ownership-and-iterators/ownership.tex` |
| 03 traits and generics | `03-traits-and-generics/traits.rs` | `03-traits-and-generics/traits.tex` |
| 04 nalgebra and approx | `04-nalgebra-and-approx/nalgebra_approx.rs` | `04-nalgebra-and-approx/nalgebra_approx.tex` |
| 05 rayon (feature) | `05-rayon/rayon_demo.rs` | `05-rayon/rayon_demo.tex` |
| 06 wgpu + WGSL (feature) | `06-wgpu-wgsl/wgpu_demo.rs` | `06-wgpu-wgsl/wgpu_demo.tex` |

## Commands

```sh
cargo check                          # fast type check
cargo test                           # 30 unit + 3 integration + 5 doc tests
cargo test --features rayon-demo     # +6 rayon tests
cargo test --features wgpu-demo      # +2 GPU tests (skipped if no adapter)
cargo run --features wgpu-demo --example window_demo
cargo clippy --all-targets
cargo fmt
```

Run from the repository root or from this directory; the workspace manifest at
the root points here.

## Pins

`nalgebra 0.35.0` (dynamic matrices, `SymmetricEigen`, `Cholesky`, `Complex`),
`approx 0.5` (dev), `rayon 1.12`, `wgpu 31.0.1`, `pollster 1`, `winit 0.30`,
`bytemuck 1` — the last four only under the `wgpu-demo` feature. The APIs of
`nalgebra` and `wgpu` change between releases; the pinned versions are the ones
this code was compiled against.
