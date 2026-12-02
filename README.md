# Strided Matrix Views in C

A C23 systems-programming project exploring multidimensional data layout,
borrowed views, and the performance consequences of matrix traversal order.
Flat-buffer views model the shape/stride metadata used in numerical libraries
and compiler runtimes without requiring copies or a tensor framework.

## Functionality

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

For the same flat buffer `[1, 2, 3, 4, 5, 6]` and shape 2 x 3:

```text
Physical offsets:   0  1  2  3  4  5
Physical values:    1  2  3  4  5  6

Row-major (strides 3,1)  Column-major (strides 1,2)
1 2 3                   1 3 5
4 5 6                   2 4 6
```

For row-major coordinate (0,1), `offset = 0 + 0*3 + 1*1 = 1`.
For column-major coordinate (0,1), `offset = 0 + 0*1 + 1*2 = 2`.
The values are 2 and 3, respectively. Neither constructor moves data.

## Slices

A row slice has shape `1 x cols` and base `base + row * row_stride`.
A column slice has shape `rows x 1` and base `base + col * col_stride`.
Both preserve the backing pointer, capacity, and strides, so the same checked
accessor works for contiguous and noncontiguous slices. No elements are copied.
The backing array must remain alive for every slice. For the row-major
example, row 1 is `[4,5,6]` (base 3, traversal stride 1), and column 1
is `[2,5]` (base 1, traversal stride 3). Const-qualified access prevents
writes through the view, not through other valid writable aliases.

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

For A of shape M x K and B of shape K x N, the result has shape M x N;
`C[i,j] = sum(A[i,k] * B[k,j], k=0..K-1)`. Both algorithms have
`O(M*K*N)` arithmetic work and `O(1)` auxiliary space beyond the output.
The reference traverses columns of row-major B in the inner loop; the
alternative traverses its rows. For a 3 x 3 B, the offsets accessed while
computing the first row of C are:

```text
i-j-k: 0 3 6 | 1 4 7 | 2 5 8
i-k-j: 0 1 2 | 3 4 5 | 6 7 8
```

`matrix_view_matmul_ijk` and `matrix_view_matmul_ikj` multiply compatible
read-only float views into a caller-owned, contiguous row-major `double`
array. The output shape is `a.rows x b.cols`. Dimensions, capacity, and finite input values are checked
before writing. The input arrays and metadata must not overlap the output.
Both loop orders use double accumulation and the same validation. The i-k-j
version initializes each output row and updates it while traversing a row of B.
For row-major B, this gives unit-stride access to B and C in the inner loop.
The observed speedup is documented below; its causes remain hypotheses.
Both algorithms run through the same known-answer and error tests plus
agreement checks; see the design notes for numerical assumptions and test tolerances.

## Benchmark

Build and test as above, then use the unsanitized release executable:

```sh
./build/release/matrix_demo bench 128 128 128 6
./build/release/matrix_demo bench 256 256 256 6
./build/release/matrix_demo bench 512 512 512 6
./build/release/matrix_demo bench 1024 1024 1024 6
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

### Measured results

Apple Silicon (Mac14,9, 16 GiB, macOS 26.5.2), Homebrew Clang 22.1.8,
C23, `-O2`, six timed trials and two warmups per algorithm:

| Square size | i-j-k median (ms) | i-k-j median (ms) | Speedup |
|---:|---:|---:|---:|
| 128 | 1.6125 | 0.2520 | 6.40x |
| 256 | 15.7500 | 1.9815 | 7.95x |
| 512 | 144.7150 | 15.8855 | 9.11x |
| 1024 | 1222.9460 | 127.5685 | 9.59x |

All four runs reported exact numerical agreement. The largest tested size
showed a 9.59x median speedup. The full [benchmark record](docs/benchmark-results.md)
includes raw samples, throughput, environment, variability and limitations.
These results are specific to this session, implementation and workload.

## Verification and portability

Unit tests cover bounds/overflow, layouts, slices, reductions, transpose,
known-answer multiplication, special values, and loop-order agreement.
CLI tests check exact deterministic output, invalid argument errors, and a
small benchmark with an independently calculated checksum. Both debug
(ASan/UBSan) and optimized builds passed on the recorded macOS toolchain.
GitHub Actions is configured to run both configurations on Ubuntu 24.04
with Clang 18 in C2x mode; consult the [Actions tab](https://github.com/NirakChoun/c-strided-matrix-views/actions) for actual
run status. Equivalent Linux command:

```sh
make -j2 CC=clang-18 CSTD=c2x CFLAGS=-Werror test
```

The numerical code assumes binary32 float and binary64 double, default
round-to-nearest, nontrapping arithmetic, and no fast-math. The benchmark
uses POSIX `CLOCK_MONOTONIC` (macOS/Linux), not a pure ISO C timing API.
A sanitizer-clean run does not prove absence of undefined behavior.
Allocation and clock failure paths are handled but not fault-injection tested.

## Repository layout

```text
.github/workflows/ci.yml    continuous integration
include/matrix_view.h      public API and ownership contracts
src/matrix_view.c          view and numerical operations
src/main.c                 CLI demonstration and dispatch
src/benchmark.c            benchmark implementation
src/benchmark.h            internal benchmark interface
tests/test_matrix_view.c   unit and numerical regression tests
tests/test_cli.sh          CLI integration tests
docs/design.md             design, invariants and numerical policy
docs/benchmark-results.md  measured data and interpretation
Makefile                   debug/release build and test rules
compile_flags.txt          clangd configuration
```

This is an educational, single-threaded implementation, not a replacement
for optimized BLAS libraries.

## License

No license has been selected yet.
