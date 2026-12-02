#include "matrix_view.h"
#include "benchmark.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static matrix_status print_matrix(const matrix_view *view)
{
    for (size_t i = 0; i < view->rows; ++i) {
        for (size_t j = 0; j < view->cols; ++j) {
            float value;
            const matrix_status status = matrix_view_get(view, i, j, &value);
            if (status != MATRIX_OK) {
                return status;
            }
            printf("%s%.1f", j == 0 ? "" : " ", (double)value);
        }
        putchar('\n');
    }
    return MATRIX_OK;
}

static matrix_status print_stats(const matrix_view *view)
{
    matrix_stats stats;
    const matrix_status status = matrix_view_reduce(view, &stats);
    if (status != MATRIX_OK) {
        return status;
    }
    printf("Sum: %.1f, min: %.1f, max: %.1f\n",
           stats.sum, (double)stats.min, (double)stats.max);
    return MATRIX_OK;
}

static matrix_status print_slices(const matrix_view *view)
{
    matrix_view row;
    matrix_view col;
    matrix_status status = matrix_view_row_slice(view, 1, &row);
    if (status != MATRIX_OK) {
        return status;
    }
    status = matrix_view_col_slice(view, 1, &col);
    if (status != MATRIX_OK) {
        return status;
    }

    printf("Row 1 (%zu x %zu):\n", row.rows, row.cols);
    status = print_matrix(&row);
    if (status != MATRIX_OK) {
        return status;
    }
    status = print_stats(&row);
    if (status != MATRIX_OK) {
        return status;
    }
    printf("Column 1 (%zu x %zu):\n", col.rows, col.cols);
    status = print_matrix(&col);
    if (status != MATRIX_OK) {
        return status;
    }
    return print_stats(&col);
}

/* Both demonstration matrices have six logical elements. */
static matrix_status print_transpose(const matrix_view *view)
{
    float data[6];
    const size_t count = sizeof data / sizeof data[0];
    matrix_status status = matrix_view_transpose(view, data, count);
    if (status != MATRIX_OK) {
        return status;
    }
    matrix_view transposed;
    status = matrix_view_row_major(&transposed, data, count,
                                   view->cols, view->rows);
    if (status != MATRIX_OK) {
        return status;
    }
    printf("Transpose (%zu x %zu):\n", transposed.rows, transposed.cols);
    return print_matrix(&transposed);
}

static void print_product(const char *order, const double *result,
                          size_t rows, size_t cols)
{
    printf("Matrix multiplication %s (%zu x %zu):\n", order, rows, cols);
    for (size_t i = 0; i < rows; ++i) {
        for (size_t j = 0; j < cols; ++j) {
            printf("%s%.1f", j == 0 ? "" : " ", result[i * cols + j]);
        }
        putchar('\n');
    }
}

/* Demonstrate both loop orders on the same known-answer product. */
static matrix_status print_matmul(const matrix_view *a)
{
    const float data[] = {1, 0, 0, 1, 1, 1};
    matrix_view b;
    matrix_status status = matrix_view_row_major(&b, data, 6, 3, 2);
    if (status != MATRIX_OK) {
        return status;
    }
    double result[4];
    status = matrix_view_matmul_ijk(a, &b, result, 4);
    if (status != MATRIX_OK) {
        return status;
    }
    print_product("i-j-k", result, a->rows, b.cols);
    status = matrix_view_matmul_ikj(a, &b, result, 4);
    if (status != MATRIX_OK) {
        return status;
    }
    print_product("i-k-j", result, a->rows, b.cols);
    return MATRIX_OK;
}

int main(int argc, char *argv[])
{
    if (argc == 6 && strcmp(argv[1], "bench") == 0) {
        return benchmark_run(&argv[2]);
    }
    if (argc != 2 || strcmp(argv[1], "demo") != 0) {
        fputs("Usage: matrix_demo demo | bench M K N trials\n", stderr);
        return EXIT_FAILURE;
    }

    const float data[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    const size_t count = sizeof data / sizeof data[0];
    matrix_view row_major;
    matrix_view col_major;

    if (matrix_view_row_major(&row_major, data, count, 2, 3) != MATRIX_OK ||
        matrix_view_col_major(&col_major, data, count, 2, 3) != MATRIX_OK) {
        fputs("Error: matrix initialization failed\n", stderr);
        return EXIT_FAILURE;
    }

    puts("Row-major view (2 x 3):");
    if (print_matrix(&row_major) != MATRIX_OK) {
        fputs("Error: matrix access failed\n", stderr);
        return EXIT_FAILURE;
    }
    if (print_stats(&row_major) != MATRIX_OK) {
        fputs("Error: matrix reduction failed\n", stderr);
        return EXIT_FAILURE;
    }
    if (print_slices(&row_major) != MATRIX_OK) {
        fputs("Error: slice demonstration failed\n", stderr);
        return EXIT_FAILURE;
    }
    if (print_transpose(&row_major) != MATRIX_OK) {
        fputs("Error: matrix transpose failed\n", stderr);
        return EXIT_FAILURE;
    }
    puts("Column-major view (2 x 3):");
    if (print_matrix(&col_major) != MATRIX_OK) {
        fputs("Error: matrix access failed\n", stderr);
        return EXIT_FAILURE;
    }
    if (print_stats(&col_major) != MATRIX_OK) {
        fputs("Error: matrix reduction failed\n", stderr);
        return EXIT_FAILURE;
    }
    if (print_slices(&col_major) != MATRIX_OK) {
        fputs("Error: slice demonstration failed\n", stderr);
        return EXIT_FAILURE;
    }
    if (print_transpose(&col_major) != MATRIX_OK) {
        fputs("Error: matrix transpose failed\n", stderr);
        return EXIT_FAILURE;
    }
    if (print_matmul(&row_major) != MATRIX_OK) {
        fputs("Error: matrix multiplication failed\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
