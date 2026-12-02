# Strided Matrix Views in C

A small systems-programming project exploring multidimensional data layout,
borrowed views, and the performance consequences of matrix traversal order.

## Current functionality

- Read-only matrix views over flat `float` arrays.
- Row-major, column-major, and general positive-stride layouts.
- Checked offset arithmetic and logical and physical bounds.
- Zero-copy row and column slices with checked indexing.
- One-pass, const-correct sum, minimum, and maximum over logical views.
- Checked materialized transpose into caller-owned row-major storage.
- Reference i-j-k and alternative i-k-j matrix multiplication with
  double-precision results.
- A repeatable benchmark with raw samples, median, range, GFLOP/s and speedup.
- A deterministic CLI demonstration and debug/release tests.

The demo deliberately interprets one unchanged buffer in two different ways.
The transpose demonstration separately writes the transposed values into a
new buffer, leaving the source unchanged.

See [the design notes](docs/design.md) for the API contracts and methodology.

## Build and test

On macOS with Homebrew LLVM 22:

```sh
make clean && make -j4 CC="$(brew --prefix llvm@22)/bin/clang" CFLAGS=-Werror test
./build/release/matrix_demo demo
```

For compilers accepting the draft spelling rather than `c23`, set `CSTD=c2x`.
Use a clean build when switching compilers or flags. Debug builds use ASan and
UBSan; release builds use `-O2`. Unit-test assertions remain enabled in both.

## Layout and safety

The offset is `base + row * row_stride + col * col_stride`, in elements.
The API checks the largest reachable offset before accepting a view. Positive
strides make this a valid upper bound for all logical coordinates. Views borrow
storage and do not allocate or free it. Callers must supply the actual length
of a live array and keep it alive for all accesses. The API cannot detect a
forged pointer, an incorrect capacity claim, or a dangling pointer.

## Slices

A row slice has shape `1 x cols` and base `base + row * row_stride`.
A column slice has shape `rows x 1` and base `base + col * col_stride`.
Both preserve the backing pointer, capacity, and strides, so the same checked
accessor works for contiguous and noncontiguous slices. No elements are copied.
The backing array must remain alive for every slice.

## Reductions

`matrix_view_reduce` returns a `matrix_stats` result in one traversal, using
`double` for the sum and `float` for the extrema. It works on slices and
noncontiguous views, rejects NaN and infinity, and leaves the result unchanged
on error. Floating-point addition still rounds. See the design notes for the
numerical assumptions and tie policy.

## Transpose

`matrix_view_transpose` writes a contiguous row-major result of shape
`cols x rows` into a caller-provided, nonoverlapping `float` array. It supports
rectangular matrices, slices, and general positive strides. Dimensions,
offsets, and output capacity are validated before any writes. No allocation
is performed. The caller must ensure that source and destination do not
alias; in-place transpose is not supported. See the design notes.

## Matrix multiplication

`matrix_view_matmul_ijk` and `matrix_view_matmul_ikj` multiply compatible
read-only float views into a
caller-owned, contiguous row-major `double` array. The output shape is
`a.rows x b.cols`. Dimensions, capacity, and finite input values are checked
before writing. The input arrays and metadata must not overlap the output.
Both loop orders use double accumulation and the same validation. The i-k-j
version initializes each output row and updates it while traversing a row of B.
For row-major B, this gives unit-stride access to B and C in the inner loop.
The expected locality improvement is a hypothesis to test with the benchmark.
Both algorithms run
through the same known-answer and error tests plus agreement checks; see the
design notes for numerical assumptions and test tolerances.

## Benchmark

Build and test as above, then use the unsanitized release executable:

```sh
./build/release/matrix_demo bench 128 128 128 6
./build/release/matrix_demo bench 256 256 256 6
./build/release/matrix_demo bench 512 512 512 6
```

Arguments are `M K N trials`: dimensions 1..1024, trials 2..30. Use even
trial counts for equal numbers of first/second runs. The benchmark compares
row-major inputs with deterministic dyadic values, two warmups per algorithm,
and alternating timed order. Every pair is checked element by element. All
reported times include public API validation and output initialization where
applicable; allocation, input generation, checks and reporting are outside
the timed intervals. `GFLOP/s` uses the conventional `2*M*K*N` operation count.
Timing values depend on hardware, compiler, workload and system conditions.
The small debug benchmark in the CLI tests checks functionality only.

Capture the actual environment and output before interpreting results:

```sh
uname -sm
sw_vers
sysctl -n hw.model hw.memsize
"$(brew --prefix llvm@22)/bin/clang" --version
```

Record power/thermal conditions, background load and compiler flags along
with results. Run with no competing heavy jobs, preferably on AC power.
No Apple Silicon timing results have been recorded yet.

## License

No license has been selected yet.
