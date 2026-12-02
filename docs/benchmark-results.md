# Measured loop-order comparison

## Environment and provenance

Measurements supplied from the local macOS terminal for commit
`4441680e267ddf2dd94ab1cc0e3b7d0da1542434` (the benchmark implementation).
The final documentation and CI commit does not change either algorithm or the
benchmark. Machine: Apple Silicon, model identifier Mac14,9, 16 GiB memory.
The exact CPU core configuration was not recorded. The environment output was:

```text
Darwin arm64
ProductName:            macOS
ProductVersion:         26.5.2
BuildVersion:           25F84
Mac14,9
17179869184
Homebrew clang version 22.1.8
Target: arm64-apple-darwin25.5.0
Thread model: posix
```

Release build: Homebrew Clang 22.1.8, C23, `-O2`, `-Wall -Wextra -Wpedantic
-Wconversion -Werror`, no sanitizer flags or explicit fast-math/LTO flags.
The debug and release unit/CLI tests passed before the measurements.
Power mode, thermal state, frequency, core assignment and background load
were not recorded. This is one benchmark session, not a multi-session study.

## Reproduction

```sh
make clean && make -j4 CC="$(brew --prefix llvm@22)/bin/clang" CFLAGS=-Werror test
for n in 128 256 512 1024; do
    ./build/release/matrix_demo bench "$n" "$n" "$n" 6 || break
done
```

Both inputs are row-major float arrays and both output arrays are row-major
doubles (separate allocations). Each size uses seed 12345, two untimed
warmups per implementation and six timed calls per implementation in
alternating order. Timing covers the checked API, including validation and
output initialization, but not allocation, input generation or result checks.
Each pair agrees element by element exactly for these dyadic inputs. See
[design notes](design.md#benchmark-methodology) for the representability proof.

## Summary

| M=K=N | i-j-k median (ms) | i-k-j median (ms) | i-j-k GFLOP/s | i-k-j GFLOP/s | Speedup |
|---:|---:|---:|---:|---:|---:|
| 128 | 1.612500 | 0.252000 | 2.601119 | 16.644063 | 6.398810x |
| 256 | 15.750000 | 1.981500 | 2.130440 | 16.933854 | 7.948524x |
| 512 | 144.715000 | 15.885500 | 1.854925 | 16.898143 | 9.109880x |
| 1024 | 1222.946000 | 127.568500 | 1.755992 | 16.833965 | 9.586583x |

`GFLOP/s = 2*M*K*N / (median seconds * 1e9)`, a conventional mathematical
operation count, not measured hardware instruction throughput. Speedup is
reference median divided by alternative median, not a mean of per-trial ratios.

## Interpretation

The alternative was 6.40x to 9.59x faster by median across the tested sizes.
At 1024, the median decreased from 1222.946 ms to 127.5685 ms (89.57% less
elapsed time). Alternative throughput remained near 16.6-16.9 GFLOP/s;
reference throughput fell from 2.60 to 1.76 GFLOP/s. Total matrix storage for
these square shapes is 384 KiB, 1.5 MiB, 6 MiB and 24 MiB, respectively
(2 float inputs plus 2 double outputs; not total process memory).

The i-k-j inner loop traverses B and C with unit stride and reuses A(i,k).
The i-j-k inner loop walks B with stride N. Better spatial locality and
compiler vectorization are plausible contributors; no cache counters,
assembly analysis or isolated kernel timings establish their relative roles.
The i-k-j implementation also writes/updates output differently. No claim
about theoretical peak throughput or general superiority follows from this test.
The 512 reference samples include a 229.275 ms observation versus median
144.715 ms. It is retained rather than discarded. At 1024 the alternative
also has a high sample (147.316 ms versus median 127.5685 ms). The cause of
variability is unknown. Six samples at each size in one session do not
establish confidence intervals or performance on other hardware/layouts.
Repeat runs under documented conditions and inspect assembly or counters to
investigate causality; CI is for correctness, not benchmarking.

## Recorded output (all samples)

### 128 x 128

```text
Benchmark: M=128 K=128 N=128 trials=6 warmups=2
Layout: row-major; inputs=float; output=double; seed=12345
Timing: CLOCK_MONOTONIC; checked API; alternating order
i-j-k samples (ms): 1.912000 1.682000 1.589000 1.636000 1.549000 1.548000
i-j-k median=1.612500 ms min=1.548000 ms max=1.912000 ms GFLOP/s=2.601119
i-k-j samples (ms): 0.283000 0.263000 0.239000 0.241000 0.271000 0.231000
i-k-j median=0.252000 ms min=0.231000 ms max=0.283000 ms GFLOP/s=16.644063
Speedup (i-j-k / i-k-j): 6.398810x
Checksum (sum across trials): -5330.0855712890625
PASS: benchmark results agree exactly
```

### 256 x 256

```text
Benchmark: M=256 K=256 N=256 trials=6 warmups=2
Layout: row-major; inputs=float; output=double; seed=12345
Timing: CLOCK_MONOTONIC; checked API; alternating order
i-j-k samples (ms): 15.939000 15.805000 15.795000 15.705000 15.668000 15.641000
i-j-k median=15.750000 ms min=15.641000 ms max=15.939000 ms GFLOP/s=2.130440
i-k-j samples (ms): 2.033000 2.029000 1.989000 1.973000 1.974000 1.965000
i-k-j median=1.981500 ms min=1.965000 ms max=2.033000 ms GFLOP/s=16.933854
Speedup (i-j-k / i-k-j): 7.948524x
Checksum (sum across trials): -5723.205322265625
PASS: benchmark results agree exactly
```

### 512 x 512

```text
Benchmark: M=512 K=512 N=512 trials=6 warmups=2
Layout: row-major; inputs=float; output=double; seed=12345
Timing: CLOCK_MONOTONIC; checked API; alternating order
i-j-k samples (ms): 138.994000 143.967000 146.036000 144.727000 229.275000 144.703000
i-j-k median=144.715000 ms min=138.994000 ms max=229.275000 ms GFLOP/s=1.854925
i-k-j samples (ms): 15.795000 16.132000 15.851000 15.845000 16.358000 15.920000
i-k-j median=15.885500 ms min=15.795000 ms max=16.358000 ms GFLOP/s=16.898143
Speedup (i-j-k / i-k-j): 9.109880x
Checksum (sum across trials): 20904.670166015625
PASS: benchmark results agree exactly
```

### 1024 x 1024

```text
Benchmark: M=1024 K=1024 N=1024 trials=6 warmups=2
Layout: row-major; inputs=float; output=double; seed=12345
Timing: CLOCK_MONOTONIC; checked API; alternating order
i-j-k samples (ms): 1220.139000 1212.170000 1225.753000 1271.973000 1263.165000 1216.261000
i-j-k median=1222.946000 ms min=1212.170000 ms max=1271.973000 ms GFLOP/s=1.755992
i-k-j samples (ms): 125.705000 127.284000 129.616000 127.853000 127.056000 147.316000
i-k-j median=127.568500 ms min=125.705000 ms max=147.316000 ms GFLOP/s=16.833965
Speedup (i-j-k / i-k-j): 9.586583x
Checksum (sum across trials): 122125.8955078125
PASS: benchmark results agree exactly
```
