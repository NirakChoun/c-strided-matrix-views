#!/bin/sh
set -eu

exe=$1
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT HUP INT TERM

cat > "$tmp/expected" <<'OUTPUT'
Row-major view (2 x 3):
1.0 2.0 3.0
4.0 5.0 6.0
Sum: 21.0, min: 1.0, max: 6.0
Row 1 (1 x 3):
4.0 5.0 6.0
Sum: 15.0, min: 4.0, max: 6.0
Column 1 (2 x 1):
2.0
5.0
Sum: 7.0, min: 2.0, max: 5.0
Transpose (3 x 2):
1.0 4.0
2.0 5.0
3.0 6.0
Column-major view (2 x 3):
1.0 3.0 5.0
2.0 4.0 6.0
Sum: 21.0, min: 1.0, max: 6.0
Row 1 (1 x 3):
2.0 4.0 6.0
Sum: 12.0, min: 2.0, max: 6.0
Column 1 (2 x 1):
3.0
4.0
Sum: 7.0, min: 3.0, max: 4.0
Transpose (3 x 2):
1.0 2.0
3.0 4.0
5.0 6.0
Matrix multiplication i-j-k (2 x 2):
4.0 5.0
10.0 11.0
Matrix multiplication i-k-j (2 x 2):
4.0 5.0
10.0 11.0
OUTPUT
"$exe" demo > "$tmp/out" 2> "$tmp/err"
cmp "$tmp/expected" "$tmp/out"
test ! -s "$tmp/err"

printf 'Usage: matrix_demo demo | bench M K N trials\n' > "$tmp/expected"
for arg in none invalid extra bench_missing bench_extra; do
    status=0
    case "$arg" in
        none) "$exe" > "$tmp/out" 2> "$tmp/err" || status=$? ;;
        invalid) "$exe" unknown > "$tmp/out" 2> "$tmp/err" || status=$? ;;
        extra) "$exe" demo extra > "$tmp/out" 2> "$tmp/err" || status=$? ;;
        bench_missing) "$exe" bench 16 17 19 > "$tmp/out" 2> "$tmp/err" || status=$? ;;
        bench_extra) "$exe" bench 16 17 19 2 extra > "$tmp/out" 2> "$tmp/err" || status=$? ;;
    esac
    test "$status" -eq 1
    test ! -s "$tmp/out"
    cmp "$tmp/expected" "$tmp/err"
done
# The small benchmark is a functional smoke test, not a performance test.
# Exact checksum is independently calculated for seed 12345, M=16,K=17,N=19.
"$exe" bench 16 17 19 2 > "$tmp/out" 2> "$tmp/err"
test ! -s "$tmp/err"
grep -Fx 'Benchmark: M=16 K=17 N=19 trials=2 warmups=2' "$tmp/out" > /dev/null
grep -Fx 'Layout: row-major; inputs=float; output=double; seed=12345' "$tmp/out" > /dev/null
grep -Fx 'Timing: CLOCK_MONOTONIC; checked API; alternating order' "$tmp/out" > /dev/null
grep -Fx 'PASS: benchmark results agree exactly' "$tmp/out" > /dev/null
for label in i-j-k i-k-j; do
    grep -E "^$label samples \(ms\): [0-9]+\.[0-9]{6} [0-9]+\.[0-9]{6}$" "$tmp/out" > /dev/null
    grep -E "^$label median=[0-9]+\.[0-9]{6} ms min=[0-9]+\.[0-9]{6} ms max=[0-9]+\.[0-9]{6} ms GFLOP/s=[0-9]+\.[0-9]{6}$" "$tmp/out" > /dev/null
done
grep -E '^Speedup \(i-j-k / i-k-j\): [0-9]+\.[0-9]{6}x$' "$tmp/out" > /dev/null
grep -Fx 'Checksum (sum across trials): 27.884765625' "$tmp/out" > /dev/null

"$exe" bench 16 17 19 3 > "$tmp/out" 2> "$tmp/err"
test ! -s "$tmp/err"
grep -Fx 'Checksum (sum across trials): 41.8271484375' "$tmp/out" > /dev/null
grep -Fx 'PASS: benchmark results agree exactly' "$tmp/out" > /dev/null

printf 'Error: dimensions must be decimal integers 1..1024; trials 2..30\n' > "$tmp/expected"
for bad in 0 1025 -1 +1 ' 16' 1x '' 999999999999999999999999999; do
    status=0
    "$exe" bench "$bad" 17 19 2 > "$tmp/out" 2> "$tmp/err" || status=$?
    test "$status" -eq 1
    test ! -s "$tmp/out"
    cmp "$tmp/expected" "$tmp/err"
done
for bad in 0 1 31 -2 2x; do
    status=0
    "$exe" bench 16 17 19 "$bad" > "$tmp/out" 2> "$tmp/err" || status=$?
    test "$status" -eq 1
    test ! -s "$tmp/out"
    cmp "$tmp/expected" "$tmp/err"
done
printf 'PASS: CLI tests\n'
