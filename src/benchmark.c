#define _POSIX_C_SOURCE 200809L

#include "benchmark.h"
#include "matrix_view.h"

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>

enum { MAX_DIM = 1024, MAX_TRIALS = 30, WARMUPS = 2 };

typedef matrix_status (*matmul_fn)(const matrix_view *, const matrix_view *,
                                   double *, size_t);

/* Strict decimal syntax; check the bound before multiplying by ten. */
static bool parse_positive(const char *text, size_t limit, size_t *out)
{
    size_t value = 0;
    if (*text == '\0') {
        return false;
    }
    for (; *text != '\0'; ++text) {
        if (*text < '0' || *text > '9') {
            return false;
        }
        const size_t digit = (size_t)(*text - '0');
        if (digit > limit || value > (limit - digit) / 10) {
            return false;
        }
        value = value * 10 + digit;
    }
    if (value == 0) {
        return false;
    }
    *out = value;
    return true;
}

static bool checked_count(size_t rows, size_t cols, size_t element_size,
                          size_t *count)
{
    if (rows > SIZE_MAX / cols) {
        return false;
    }
    const size_t n = rows * cols;
    if (n > SIZE_MAX / element_size) {
        return false;
    }
    *count = n;
    return true;
}

/* Fixed-seed generator; unsigned wraparound is intentional. Dyadic values
 * make every product and partial sum exactly representable in binary64
 * for K <= MAX_DIM, so comparisons can require exact equality.
 */
static void fill_input(float *data, size_t count, uint32_t *state)
{
    for (size_t i = 0; i < count; ++i) {
        *state = *state * UINT32_C(1664525) + UINT32_C(1013904223);
        const int numerator = (int)(*state >> 24) - 128;
        data[i] = (float)numerator / 128.0f;
    }
}

static bool measure(matmul_fn fn, const matrix_view *a, const matrix_view *b,
                    double *out, size_t count, double *seconds)
{
    struct timespec start;
    struct timespec end;
    if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
        fputs("Error: benchmark clock failed\n", stderr);
        return false;
    }
    const matrix_status status = fn(a, b, out, count);
    if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
        fputs("Error: benchmark clock failed\n", stderr);
        return false;
    }
    if (status != MATRIX_OK) {
        fputs("Error: benchmark multiplication failed\n", stderr);
        return false;
    }
    const double elapsed = (double)end.tv_sec - (double)start.tv_sec +
        ((double)end.tv_nsec - (double)start.tv_nsec) * 1e-9;
    if (!isfinite(elapsed) || elapsed <= 0.0) {
        fputs("Error: benchmark interval too short; increase dimensions\n", stderr);
        return false;
    }
    *seconds = elapsed;
    return true;
}

static bool compare_outputs(const double *reference, const double *candidate,
                            size_t count, double *checksum)
{
    double sum = 0.0;
    for (size_t i = 0; i < count; ++i) {
        if (!isfinite(reference[i]) || reference[i] != candidate[i]) {
            fputs("Error: benchmark results disagree\n", stderr);
            return false;
        }
        sum += reference[i];
    }
    *checksum = sum;
    return true;
}

static int compare_seconds(const void *lhs, const void *rhs)
{
    const double a = *(const double *)lhs;
    const double b = *(const double *)rhs;
    return (a > b) - (a < b);
}

static double report(const char *label, double *samples, size_t trials,
                     double operations)
{
    printf("%s samples (ms):", label);
    for (size_t i = 0; i < trials; ++i) {
        printf(" %.6f", samples[i] * 1e3);
    }
    putchar('\n');
    qsort(samples, trials, sizeof *samples, compare_seconds);
    const double median = trials % 2 == 0
        ? (samples[trials / 2 - 1] + samples[trials / 2]) / 2.0
        : samples[trials / 2];
    printf("%s median=%.6f ms min=%.6f ms max=%.6f ms GFLOP/s=%.6f\n",
           label, median * 1e3, samples[0] * 1e3,
           samples[trials - 1] * 1e3, operations / median / 1e9);
    return median;
}

int benchmark_run(char *const args[4])
{
    size_t m, k, n, trials;
    if (!parse_positive(args[0], MAX_DIM, &m) ||
        !parse_positive(args[1], MAX_DIM, &k) ||
        !parse_positive(args[2], MAX_DIM, &n) ||
        !parse_positive(args[3], MAX_TRIALS, &trials) || trials < 2) {
        fputs("Error: dimensions must be decimal integers 1..1024; trials 2..30\n",
              stderr);
        return EXIT_FAILURE;
    }

    size_t a_count, b_count, c_count;
    if (!checked_count(m, k, sizeof(float), &a_count) ||
        !checked_count(k, n, sizeof(float), &b_count) ||
        !checked_count(m, n, sizeof(double), &c_count)) {
        fputs("Error: benchmark size overflow\n", stderr);
        return EXIT_FAILURE;
    }

    float *a_data = malloc(a_count * sizeof *a_data);
    float *b_data = malloc(b_count * sizeof *b_data);
    double *reference = malloc(c_count * sizeof *reference);
    double *candidate = malloc(c_count * sizeof *candidate);
    int result = EXIT_FAILURE;
    if (a_data == NULL || b_data == NULL || reference == NULL || candidate == NULL) {
        fputs("Error: benchmark allocation failed\n", stderr);
        goto cleanup;
    }

    uint32_t state = UINT32_C(12345);
    fill_input(a_data, a_count, &state);
    fill_input(b_data, b_count, &state);
    matrix_view a;
    matrix_view b;
    if (matrix_view_row_major(&a, a_data, a_count, m, k) != MATRIX_OK ||
        matrix_view_row_major(&b, b_data, b_count, k, n) != MATRIX_OK) {
        fputs("Error: benchmark initialization failed\n", stderr);
        goto cleanup;
    }

    double checksum = 0.0;
    for (size_t i = 0; i < WARMUPS; ++i) {
        if (matrix_view_matmul_ijk(&a, &b, reference, c_count) != MATRIX_OK ||
            matrix_view_matmul_ikj(&a, &b, candidate, c_count) != MATRIX_OK) {
            fputs("Error: benchmark multiplication failed\n", stderr);
            goto cleanup;
        }
        if (!compare_outputs(reference, candidate, c_count, &checksum)) {
            goto cleanup;
        }
    }

    double ijk[MAX_TRIALS];
    double ikj[MAX_TRIALS];
    double all_checksums = 0.0;
    for (size_t i = 0; i < trials; ++i) {
        bool ok;
        if (i % 2 == 0) {
            ok = measure(matrix_view_matmul_ijk, &a, &b, reference, c_count, &ijk[i]) &&
                 measure(matrix_view_matmul_ikj, &a, &b, candidate, c_count, &ikj[i]);
        } else {
            ok = measure(matrix_view_matmul_ikj, &a, &b, candidate, c_count, &ikj[i]) &&
                 measure(matrix_view_matmul_ijk, &a, &b, reference, c_count, &ijk[i]);
        }
        if (!ok || !compare_outputs(reference, candidate, c_count, &checksum)) {
            goto cleanup;
        }
        all_checksums += checksum;
    }

    const double operations = 2.0 * (double)m * (double)k * (double)n;
    printf("Benchmark: M=%zu K=%zu N=%zu trials=%zu warmups=%d\n",
           m, k, n, trials, WARMUPS);
    puts("Layout: row-major; inputs=float; output=double; seed=12345");
    puts("Timing: CLOCK_MONOTONIC; checked API; alternating order");
    const double ijk_median = report("i-j-k", ijk, trials, operations);
    const double ikj_median = report("i-k-j", ikj, trials, operations);
    printf("Speedup (i-j-k / i-k-j): %.6fx\n", ijk_median / ikj_median);
    printf("Checksum (sum across trials): %.17g\n", all_checksums);
    puts("PASS: benchmark results agree exactly");
    result = EXIT_SUCCESS;

cleanup:
    free(candidate);
    free(reference);
    free(b_data);
    free(a_data);
    return result;
}
