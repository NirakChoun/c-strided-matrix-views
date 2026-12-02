# Design notes

## Scope

I2: flat float storage, row-major and column-major interpretations, pointer
arithmetic, row/column slices, read-only sum/min/max, transpose, naive matrix
multiplication, and measurement of two loop orders at `-O2`.

## View contract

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

## Slice contract

- A slice is another borrowed `matrix_view`, not a new allocation.
- Row `i`: base becomes `base + i * row_stride`; shape becomes `1 x cols`.
- Column `j`: base becomes `base + j * col_stride`; shape becomes `rows x 1`.
- Both retain the original array pointer, capacity and strides. Singleton axes
  retain their strides even though those strides are unused.
- Validate the entire source view and selected index before constructing the
  slice. Reuse checked offset arithmetic and the existing constructor.
- The output is unchanged on error. Slicing into the same writable view object
  is supported. Slices may outlive the parent metadata, but not the backing array.
- Slices are read-only through this API; writes through another valid alias are
  visible to subsequent accesses. No concurrent unsynchronized writes are allowed.

## Reduction contract

- `matrix_view_reduce` computes sum, min, and max in one logical row-first pass.
  Repeated logical offsets count once per coordinate, not once per address.
- Validate the full view before reading. Positive strides and the validated
  maximum offset prove all inner-loop offset arithmetic is representable and
  inside the backing array. No unused one-past-stride pointer is formed.
- All selected inputs must be finite. NaN and either infinity return
  `MATRIX_NONFINITE`; nonfinite values outside the view are ignored.
- Sum uses `double` accumulation starting at positive zero. Min and max use
  `float`, initialized from the first logical value; equal values retain the
  first occurrence (including the sign of zero). Addition is not exact in
  general and the logical traversal order can affect the sum.
- Supported numerical environment: IEEE-style binary32 float and binary64
  double, default round-to-nearest, nontrapping arithmetic, and no fast-math.
  This is a platform/project assumption, not a universal C guarantee. A
  range check and a finite-result check report `MATRIX_OVERFLOW` if needed.
- Empty shapes remain invalid. Output storage must be writable and disjoint
  from the input data and view metadata. Publish the local result only after
  success; any reported error leaves the caller's result unchanged.
- Tests cover exact small values, a cancellation example benefiting from
  double precision, fractional tolerance, extrema ties, slices, overlapping
  logical elements, invalid metadata, and nonfinite inputs.

## Planned increments

1. Checked matrix-view foundation (complete).
2. Row and column slices (complete).
3. Const-correct numerical reductions (complete).
4. Materialized transpose.
5. Reference matrix multiplication and numerical comparison policy.
6. Alternate loop order.
7. Repeatable optimized benchmark.
8. Integration, portability checks, CI, and final measured documentation.

Matrix multiplication output aliasing, tolerances, and benchmark
methodology will be finalized before their respective implementations. No
performance results are claimed before actual measurement.
