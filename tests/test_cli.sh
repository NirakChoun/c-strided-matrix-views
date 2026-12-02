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

printf 'Usage: matrix_demo demo\n' > "$tmp/expected"
for arg in none invalid extra; do
    status=0
    case "$arg" in
        none) "$exe" > "$tmp/out" 2> "$tmp/err" || status=$? ;;
        invalid) "$exe" unknown > "$tmp/out" 2> "$tmp/err" || status=$? ;;
        extra) "$exe" demo extra > "$tmp/out" 2> "$tmp/err" || status=$? ;;
    esac
    test "$status" -eq 1
    test ! -s "$tmp/out"
    cmp "$tmp/expected" "$tmp/err"
done
printf 'PASS: CLI tests\n'
