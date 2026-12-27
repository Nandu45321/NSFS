# Numerics

Three notes on trusting numbers. Each has motivation, definitions, theorems
with short proofs, worked numeric examples, and five exercises; the last
exercise is a code test.

* `01-floating-point` — f64 layout, rounding, cancellation, conditioning vs stability, Kahan, eigenvalue accuracy
* `03-golden-value-testing` — reference values, tolerances, property tests, golden files, determinism
* `02-convergence-testing` — truncation vs round-off, order of accuracy, box size, monotonicity, Richardson

**Reading order:** 01 → 03 → 02 (golden values are needed from stage 1;
convergence studies start at stage 4).

Build one with `pdflatex <file>.tex` (run twice for references).
