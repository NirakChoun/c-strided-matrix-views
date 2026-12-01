#include "matrix_view.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>

static void expect_value(const matrix_view *view, size_t row, size_t col,
                         float expected)
{
    float actual = -1.0f;
    assert(matrix_view_get(view, row, col, &actual) == MATRIX_OK);
    /* These small integers are exactly representable as float. */
    assert(actual == expected);
}

static void test_layouts(void)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    const float row_expected[2][3] = {{1, 2, 3}, {4, 5, 6}};
    const float col_expected[2][3] = {{1, 3, 5}, {2, 4, 6}};
    matrix_view row_view;
    matrix_view col_view;
    assert(matrix_view_row_major(&row_view, data, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_col_major(&col_view, data, 6, 2, 3) == MATRIX_OK);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 3; ++j) {
            expect_value(&row_view, i, j, row_expected[i][j]);
            expect_value(&col_view, i, j, col_expected[i][j]);
        }
    }
}

static void test_general_view(void)
{
    const float data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    matrix_view view;
    assert(matrix_view_init(&view, data, 10, 2, 2, 2, 5, 2) == MATRIX_OK);
    expect_value(&view, 0, 0, 2);
    expect_value(&view, 0, 1, 4);
    expect_value(&view, 1, 0, 7);
    expect_value(&view, 1, 1, 9);
    assert(matrix_view_init(&view, data, 10, 9, 1, 1, SIZE_MAX, SIZE_MAX) == MATRIX_OK);
    expect_value(&view, 0, 0, 9);
    assert(matrix_view_init(&view, data, 10, 0, 2, 2, 1, 1) == MATRIX_OK);
    expect_value(&view, 0, 1, 1);
    expect_value(&view, 1, 0, 1);
}

static void test_errors(void)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    matrix_view view;
    assert(matrix_view_row_major(&view, data, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_row_major(NULL, data, 6, 2, 3) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_row_major(&view, NULL, 6, 2, 3) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_row_major(&view, data, 0, 2, 3) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_row_major(&view, data, 6, 0, 3) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_col_major(&view, data, 6, 2, 0) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_init(&view, data, 6, 0, 2, 3, 0, 1) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_init(&view, data, 6, 0, 2, 3, 3, 0) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_row_major(&view, data, 6, 3, 3) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_init(&view, data, 6, 6, 1, 1, 1, 1) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_init(&view, data, 6, 0, 3, 1, SIZE_MAX, 1) == MATRIX_OVERFLOW);
    assert(matrix_view_init(&view, data, 6, 0, 1, 3, 1, SIZE_MAX) == MATRIX_OVERFLOW);
    assert(matrix_view_init(&view, data, 6, 1, 2, 1, SIZE_MAX, 1) == MATRIX_OVERFLOW);
    assert(matrix_view_init(&view, data, 6, 0, 2, 2, SIZE_MAX, 1) == MATRIX_OVERFLOW);
    /* Failed constructors preserve the previous valid view. */
    expect_value(&view, 1, 2, 6);
    float value = -1.0f;
    assert(matrix_view_get(&view, 2, 0, &value) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_get(&view, 0, 3, &value) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_get(NULL, 0, 0, &value) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_get(&view, 0, 0, NULL) == MATRIX_INVALID_ARGUMENT);
    assert(value == -1.0f);
    matrix_view invalid = view;
    invalid.row_stride = 0;
    assert(matrix_view_get(&invalid, 0, 0, &value) == MATRIX_INVALID_ARGUMENT);
    invalid = view;
    invalid.capacity = 1;
    assert(matrix_view_get(&invalid, 0, 0, &value) == MATRIX_OUT_OF_BOUNDS);
    assert(value == -1.0f);
}

int main(void)
{
    test_layouts();
    test_general_view();
    test_errors();
    puts("PASS: matrix view tests");
    return 0;
}
