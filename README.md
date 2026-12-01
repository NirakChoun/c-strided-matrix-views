# Strided Matrix Views in C

A small systems-programming project exploring multidimensional data layout,
borrowed views, and the performance consequences of matrix traversal order.

## Current functionality

- Read-only matrix views over flat `float` arrays.
- Row-major, column-major, and general positive-stride layouts.
- Checked offset arithmetic and logical and physical bounds.
- A deterministic CLI demonstration and debug/release tests.

The demo deliberately interprets one unchanged buffer in two different ways.
It does not rearrange the data.

Planned: row and column slices, reductions, transpose, reference matrix
multiplication, alternate loop order, and an optimized benchmark. These are
not implemented yet. See [the design notes](docs/design.md).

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

## License

No license has been selected yet.
