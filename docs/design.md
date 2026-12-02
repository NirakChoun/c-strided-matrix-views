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
  empty views are not supported.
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

## Transpose contract

- `matrix_view_transpose` materializes the logical transpose in a contiguous
  row-major output array of shape `cols x rows`. Source coordinate `(i, j)`
  is copied to destination element offset `j * rows + i`.
- The source is read-only and may use any supported strides, including slices
  and repeated offsets. The caller owns the output array and supplies its
  writable capacity in elements. Output storage must be disjoint from the
  source backing array and metadata. This is a caller precondition, not a
  runtime alias check; no in-place transpose is supported.
- Validate the source, check the output capacity and logical element/byte
  count for overflow, then copy. The validated counts bound all destination
  offsets. Any reported error leaves the output unchanged, and surplus output
  capacity is untouched. Pointer validity and truthful capacities remain
  caller obligations.
- Transpose copies values without arithmetic. Unlike reductions, it accepts
  nonfinite values; NaN payload bit preservation is not promised. Signed zero
  and infinity signs are preserved under the supported numerical assumptions.
- Time is proportional to the number of logical elements; auxiliary space
  beyond the caller's destination is constant. No allocation is performed.
- Tests cover row/column-major rectangular inputs, transpose twice, strided
  inputs, slices, repeated offsets, singleton shapes, special values, invalid
  metadata, insufficient capacity, and error output preservation.

## Matrix multiplication contract

- For A of shape M x K and B of shape K x N, compute C of shape M x N.
  The inner dimensions must match. Output is contiguous row-major `double`
  storage, at index `i * N + j`. The reference loop order is i-j-k, with
  each dot product initialized to positive zero and k increasing.
- Both inputs are borrowed read-only float views, including arbitrary positive
  strides, slices, and repeated offsets. Inputs may share backing storage.
  The caller owns the output, which must be writable and disjoint from both
  input backing arrays and metadata. Overlap is not checked at runtime.
- Check metadata, dimensions, output element and byte counts, capacity, and
  all logical input values before writing. NaN or infinity returns
  `MATRIX_NONFINITE`; incompatible dimensions return `MATRIX_INVALID_ARGUMENT`.
  On reported errors, output is unchanged; surplus capacity is untouched.
  Actual pointer validity and truthful capacities remain caller obligations.
- Both loop orders use double products and double accumulation, with no
  narrowing to float and no fast-math. This keeps arithmetic precision and
  output representation consistent when comparing memory access patterns.
  Binary32 finite products have magnitude less than 2^256 and fit exactly in
  binary64 (including subnormal float inputs). Under the supported default
  round-to-nearest binary64 environment, the running sum cannot exceed
  magnitude 2^310: at that boundary, a same-sign product is smaller than
  half the spacing to the next larger magnitude. Monotonic rounding bounds
  all intermediate sums, so no double overflow is possible. Compile-time
  checks enforce the relevant radix, precision, exponent and evaluation
  parameters; nontrapping IEEE-style arithmetic and rounding remain project
  assumptions. Rounding and cancellation can still affect the answer.
- Small integer/dyadic known-answer fixtures are compared exactly only when
  all intermediate results are representable. A decimal fixture is checked
  within 1e-7 of its decimal mathematical value (allowing input float rounding)
  and 1e-12 of a separately evaluated long-double expression over the actual
  float inputs. For bounded, well-scaled nonexact comparison fixtures,
  use abs(actual - reference) <= 1e-12 + 1e-12 * abs(reference), rejecting
  nonfinite results. These are test-specific tolerances, not a universal
  error bound; cancellation or much larger K requires a scale-aware bound.
  Long double need not provide extra precision on all platforms (e.g. ARM64
  macOS). Exact independently specified integer fixtures anchor correctness.
- Work is O(M*K*N), plus O(M*K + K*N) validation. Auxiliary space is O(1)
  beyond caller output; there is no allocation. Both loop orders reuse
  validation and the same numerical contract.

## Alternative loop order

- `matrix_view_matmul_ikj` uses the same validated metadata and output
  contract as the reference. Initialize each output row to positive zero
  before accumulating. Never read old output values or write surplus capacity.
- Fix i and k, load A(i,k) once in the source algorithm, then traverse j
  across B(k,:) and C(i,:). For row-major B, its inner-loop element stride
  is 1 instead of N in i-j-k; C is also contiguous. For arbitrary B strides,
  the corresponding inner-loop strides are col_stride versus row_stride.
- Each C element still receives terms in increasing k, using the same
  double products and accumulation. Do not assume that equivalent floating-
  point algorithms in general have bitwise identical results.
- i-k-j adds O(M*N) initialization and repeatedly updates output elements,
  while i-j-k keeps one scalar sum and stores it once. The total asymptotic
  work remains O(M*K*N) and extra space remains O(1). Locality, vectorization
  and repeated output accesses may affect measured performance. No speedup
  is guaranteed; the benchmark measures both on identical inputs at -O2.
- Both algorithms run all previous multiplication fixtures. Additional
  tests compare finite outputs for four shapes and all four input layout
  combinations with the documented bounded-fixture tolerance. NaN-filled
  destinations and repeat calls verify initialization and untouched surplus
  capacity. Independent known-answer fixtures remain the correctness anchor.

## Benchmark methodology

- The `bench M K N trials` CLI measures row-major A (M x K) and B (K x N)
  with identical inputs and two separate caller-owned row-major double output
  arrays (M x N). Dimensions are decimal integers 1..1024, trials 2..30.
  These are workload limits, not general library limits. Check element and
  byte counts before allocation, check every allocation, and free all four
  buffers on every exit path after allocation. No allocation is timed.
- A fixed 32-bit unsigned LCG seed (12345) generates A then B. Each float
  is an integer in [-128,127] divided by 128. Products are integer multiples
  of 2^-14 and partial sums have integer numerators of magnitude at most
  K*16384 <= 2^24. Thus every product and partial sum is exactly representable
  in binary64. Equality checks are exact for this workload, not a general
  floating-point equivalence policy. The checksum sums all reference outputs
  over timed trials; its numerator is bounded by 30*1024^2*2^24 < 2^49 and
  is also exactly representable. The CLI smoke test independently checks a
  known checksum from integer arithmetic. Existing known-answer library tests
  are still needed because agreement alone cannot rule out a shared bug.
- Two untimed warmups of each implementation initialize output storage and
  exercise the code. Timed pairs alternate which algorithm runs first.
  Both call the existing public checked APIs, with their input validation
  and algorithm-specific initialization included. Input allocation, setup,
  output comparison and printing are excluded. No extra output clearing is
  imposed on either algorithm. Timing one call per sample measures elapsed
  wall time using POSIX CLOCK_MONOTONIC, not CPU time. A failed clock call
  or nonpositive elapsed interval is an error. No clock-overhead subtraction
  is attempted; choose larger dimensions when elapsed times approach timer
  overhead/resolution. Printed precision does not imply timer accuracy.
- Compare all output elements after every warmup and timed pair; reject
  nonfinite/mismatching outputs. Consume results in a printed checksum.
  Calls use a separately compiled matrix-view translation unit; the standard
  build has no LTO. This makes the computation observable without volatile
  accesses in the kernels. Re-evaluate observability if adding LTO or other
  build changes.
- Report each sample in milliseconds, median (average of the two middle
  values for even counts), minimum, maximum, conventional GFLOP/s computed
  as 2*M*K*N divided by median seconds and 10^9, and speedup as the ratio
  of i-j-k median to i-k-j median. This operation count describes the
  mathematical workload, not measured hardware instructions or peak FLOPS.
- Use only the -O2 unsanitized build for performance interpretation. Small
  debug/release CLI runs test correctness and format, not speed. Use several
  larger shapes, repeat experiments, record compiler version, flags, hardware,
  OS, trial counts, system load and power/thermal conditions. Alternation and
  warmups reduce some biases but do not establish identical cache state,
  CPU frequency, core scheduling or thermal conditions. Locality and compiler
  vectorization are hypotheses, not measured counters; the speedup may vary
  or reverse. No timing threshold is a test pass/fail requirement.

## Implementation history

1. Checked matrix-view foundation (complete).
2. Row and column slices (complete).
3. Const-correct numerical reductions (complete).
4. Materialized transpose (complete).
5. Reference matrix multiplication and numerical comparison policy (complete).
6. Alternate loop order (complete).
7. Repeatable optimized benchmark (complete; measurements recorded).
8. Integration, portability checks, CI configuration, and final measured documentation.

See [benchmark results](benchmark-results.md) for the measured macOS session.
The hosted CI result must be checked separately after the workflow runs.
