#include "matrix_view.h"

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

int main(int argc, char *argv[])
{
    if (argc != 2 || strcmp(argv[1], "demo") != 0) {
        fputs("Usage: matrix_demo demo\n", stderr);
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
    puts("Column-major view (2 x 3):");
    if (print_matrix(&col_major) != MATRIX_OK) {
        fputs("Error: matrix access failed\n", stderr);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
