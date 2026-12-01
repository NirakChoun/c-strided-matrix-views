# Design notes

## Scope

I2: flat float storage, row-major and column-major interpretations, pointer
arithmetic, row/column slices, read-only sum/min/max, transpose, naive matrix
multiplication, and measurement of two loop orders at `-O2`.

## Initial contract

- Nonempty shapes, positive element strides, and a base element offset.
- The caller owns a live backing array of initialized float elements and
  provides its actual capacity in elements. The view is borrowed and read-only
  through its API. Other aliases may still modify non-const storage.
- Read-only overlapping logical elements are allowed. Negative strides and
  empty views are not supported in this increment.
- All offset multiplications and additions are checked before evaluation.
- The maximum reachable offset must be smaller than the capacity. The view
  metadata is validated again at access time. Pointer validity and lifetime
  remain caller obligations; the API cannot establish them from metadata.
- A non-null output parameter must designate valid writable storage of the
  appropriate type. An error leaves the output unchanged.
- The public struct is initialized through constructors; do not modify fields
  directly. No heap allocation is necessary for the current demonstration.

## Planned increments

1. Checked matrix-view foundation (current).
2. Row and column slices.
3. Const-correct numerical reductions and materialized transpose.
4. Reference matrix multiplication and numerical comparison policy.
5. Alternate loop order and a repeatable optimized benchmark.
6. Integration, portability checks, CI, and final measured documentation.

Numerical input restrictions, output aliasing, tolerances, and benchmark
methodology will be finalized before their respective implementations. No
performance results are claimed before actual measurement.
