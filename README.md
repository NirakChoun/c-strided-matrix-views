# Strided Matrix Views in C

[![CI](https://github.com/NirakChoun/c-strided-matrix-views/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/NirakChoun/c-strided-matrix-views/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A small C23 library for looking at a flat `float` array as a 2-D matrix through **shape and stride metadata**, without copying data. It's the same idea numerical libraries and compiler runtimes use for tensors, built from scratch to understand it.

I built it to practice C memory reasoning (offsets, bounds, overflow, ownership) and to measure how loop order changes matrix-multiply performance. On my Mac, changing only the loop order made it **6.4x to 9.6x faster**.

```console
$ ./build/release/matrix_demo demo
Row-major view (2 x 3):
1.0 2.0 3.0
4.0 5.0 6.0
Sum: 21.0, min: 1.0, max: 6.0
...
Column-major view (2 x 3):
1.0 3.0 5.0
2.0 4.0 6.0
...
```

## Features

- Read-only views over a flat `float` array: row-major, column-major, or any positive strides
- Checked indexing: every offset is checked for overflow and bounds before access
- Zero-copy row and column slices
- One-pass sum, min and max, with NaN/infinity rejected
- Transpose into caller-provided storage
- Matrix multiply in two loop orders (i-j-k and i-k-j) with `double` accumulation
- A reproducible benchmark that reports raw samples, median, GFLOP/s and speedup
- No allocation in the library: views borrow memory and never own it

## Getting started

### Requirements

- Clang with C23 support (or GCC 13+, using `CSTD=c2x`)
- GNU Make and a POSIX shell (macOS or Linux; the benchmark uses `CLOCK_MONOTONIC`)
- Sanitizer runtime libraries for debug builds

### Build and test

```sh
git clone https://github.com/NirakChoun/c-strided-matrix-views.git
cd c-strided-matrix-views
make test
```

`make test` builds a debug version (AddressSanitizer + UBSan) and a release version (`-O2`), and runs all tests against both.

```sh
# macOS (Homebrew LLVM)
make CC="$(brew --prefix llvm)/bin/clang" CFLAGS=-Werror test

# Ubuntu 24.04
make CC=clang-18 CSTD=c2x CFLAGS=-Werror test
```

Run `make clean` after changing the compiler or flags.

## Usage

```text
matrix_demo demo                    # walk through views, slices, stats, transpose, multiply
matrix_demo bench M K N trials      # benchmark both loop orders (dims 1..1024, trials 2..30)
```

## How views work

A view is a pointer plus metadata: `base`, `rows`, `cols`, `row_stride`, `col_stride`. Element `(row, col)` lives at:

```text
offset = base + row * row_stride + col * col_stride     (in elements)
```

The same six numbers read two different ways, with no data moved:

```text
Buffer:   [1, 2, 3, 4, 5, 6]

Row-major (strides 3,1)    Column-major (strides 1,2)
1 2 3                      1 3 5
4 5 6                      2 4 6
```

For `(0,1)`, row-major gives offset `0*3 + 1*1 = 1` (value 2); column-major gives `0*1 + 1*2 = 2` (value 3).

A **slice** just moves `base` and shrinks the shape. Row 1 of the row-major view is `[4, 5, 6]` (base 3, stride 1); column 1 is `[2, 5]` (base 1, stride 3). Slices of slices work the same way.

**Safety.** When a view is created, the library checks that its largest reachable offset fits inside the array, with overflow-checked arithmetic. With positive strides, that one check covers every element. What it can't catch: a wrong capacity, a dangling pointer, or a buffer freed while a view still uses it. Those stay the caller's responsibility.

## Matrix multiplication and the benchmark

Both versions compute `C = A x B` with `double` accumulation in the same order of `k`, and the benchmark checks that their results match exactly. The only difference is loop order:

```text
Offsets read from a 3x3 row-major B while computing the first row of C:
i-j-k:  0 3 6 | 1 4 7 | 2 5 8      (inner loop walks down a column: stride N)
i-k-j:  0 1 2 | 3 4 5 | 6 7 8      (inner loop walks along a row: stride 1)
```

Run the benchmark on the release build:

```sh
./build/release/matrix_demo bench 512 512 512 6
```

It uses fixed-seed inputs chosen so every result is exact in `double`, two warmups per version, alternating timed runs, and an element-by-element check of every result pair.

### Results

Apple Silicon (Mac14,9, 16 GB), macOS 26.5.2, Homebrew Clang 22.1.8, `-O2`, six timed runs per size, one session:

| Size (M=K=N) | i-j-k median (ms) | i-k-j median (ms) | Speedup |
|---:|---:|---:|---:|
| 128 | 1.61 | 0.25 | 6.40x |
| 256 | 15.75 | 1.98 | 7.95x |
| 512 | 144.72 | 15.89 | 9.11x |
| 1024 | 1222.95 | 127.57 | 9.59x |

The i-k-j version held about 16.6–16.9 GFLOP/s at every size, while i-j-k dropped from 2.6 to 1.8 GFLOP/s as the matrices grew. My working explanation is better spatial locality and compiler vectorization in the unit-stride inner loop, but I haven't confirmed it with cache counters or assembly, so treat it as a hypothesis. These numbers apply to this machine and session only.

Full raw samples, environment details and analysis are in [docs/benchmark-results.md](docs/benchmark-results.md).

## Project structure

```text
include/matrix_view.h   Public API with ownership and error contracts
src/matrix_view.c       Views, slices, reductions, transpose, multiply
src/benchmark.c         Benchmark (internal)
src/main.c              Demo CLI
tests/                  Unit tests and CLI tests
docs/                   Design notes and benchmark record
```

## Testing

- **Unit tests** cover bounds and overflow, layouts, nested slices, reductions, transpose, multiply known answers, special values and loop-order agreement
- **CLI tests** compare the full demo output exactly, check argument errors, and run a small benchmark against independently computed checksums
- **CI** runs debug and release on Ubuntu 24.04 with Clang 18 and `-Werror`

Measured with gcov (GCC 13), the unit and CLI tests cover 100% of lines in `src/matrix_view.c`. The untested paths elsewhere are error handlers in the benchmark and demo (allocation, clock and internal failures).

## Limitations

- Read-only `float` views with positive strides; no negative strides or in-place transpose
- Single-threaded and unblocked; not a replacement for BLAS
- Assumes IEEE binary32/binary64 arithmetic (checked at compile time) and no fast-math
- One benchmark session on one machine; causes of the speedup not yet isolated

## Design details

See [docs/design.md](docs/design.md) for API contracts, invariants, numerical policy and benchmark methodology.

## License

[MIT](LICENSE)
