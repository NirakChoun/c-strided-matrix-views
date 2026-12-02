#include "matrix_view.h"

#include <assert.h>
#include <float.h>
#include <math.h>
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

static void expect_metadata(const matrix_view *actual, const matrix_view *expected)
{
    assert(actual->data == expected->data);
    assert(actual->capacity == expected->capacity);
    assert(actual->base == expected->base);
    assert(actual->rows == expected->rows);
    assert(actual->cols == expected->cols);
    assert(actual->row_stride == expected->row_stride);
    assert(actual->col_stride == expected->col_stride);
}

static void test_slices(void)
{
    float data[] = {1, 2, 3, 4, 5, 6};
    const float expected[2][2][3] = {
        {{1, 2, 3}, {4, 5, 6}},
        {{1, 3, 5}, {2, 4, 6}}
    };
    matrix_view parents[2];
    assert(matrix_view_row_major(&parents[0], data, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_col_major(&parents[1], data, 6, 2, 3) == MATRIX_OK);
    for (size_t layout = 0; layout < 2; ++layout) {
        const matrix_view *parent = &parents[layout];
        const matrix_view original = *parent;
        for (size_t i = 0; i < 2; ++i) {
            matrix_view row;
            assert(matrix_view_row_slice(parent, i, &row) == MATRIX_OK);
            matrix_view wanted = original;
            wanted.base = i * original.row_stride;
            wanted.rows = 1;
            expect_metadata(&row, &wanted);
            for (size_t j = 0; j < 3; ++j) {
                expect_value(&row, 0, j, expected[layout][i][j]);
            }
        }
        for (size_t j = 0; j < 3; ++j) {
            matrix_view col;
            assert(matrix_view_col_slice(parent, j, &col) == MATRIX_OK);
            matrix_view wanted = original;
            wanted.base = j * original.col_stride;
            wanted.cols = 1;
            expect_metadata(&col, &wanted);
            for (size_t i = 0; i < 2; ++i) {
                expect_value(&col, i, 0, expected[layout][i][j]);
            }
        }
        expect_metadata(parent, &original);
    }

    /* A borrowed slice observes changes made through the owning array. */
    matrix_view col;
    assert(matrix_view_col_slice(&parents[0], 1, &col) == MATRIX_OK);
    data[4] = 42.0f;
    expect_value(&col, 1, 0, 42.0f);
}

static void test_nested_slices(void)
{
    const float data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    matrix_view parent;
    matrix_view slice;
    assert(matrix_view_init(&parent, data, 10, 2, 2, 2, 5, 2) == MATRIX_OK);
    assert(matrix_view_row_slice(&parent, 1, &slice) == MATRIX_OK);
    assert(slice.base == 7);
    expect_value(&slice, 0, 0, 7);
    expect_value(&slice, 0, 1, 9);
    assert(matrix_view_col_slice(&slice, 1, &slice) == MATRIX_OK);
    assert(slice.base == 9 && slice.rows == 1 && slice.cols == 1);
    expect_value(&slice, 0, 0, 9);
    assert(matrix_view_col_slice(&parent, 1, &slice) == MATRIX_OK);
    assert(slice.base == 4);
    expect_value(&slice, 0, 0, 4);
    expect_value(&slice, 1, 0, 9);
    assert(matrix_view_row_slice(&slice, 1, &slice) == MATRIX_OK);
    expect_value(&slice, 0, 0, 9);

    /* Unused strides may be large without causing an overflow. */
    assert(matrix_view_init(&parent, data, 10, 9, 1, 1, SIZE_MAX, SIZE_MAX) == MATRIX_OK);
    assert(matrix_view_row_slice(&parent, 0, &slice) == MATRIX_OK);
    assert(matrix_view_col_slice(&slice, 0, &slice) == MATRIX_OK);
    expect_value(&slice, 0, 0, 9);
}

static void test_slice_errors(void)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    matrix_view parent;
    assert(matrix_view_row_major(&parent, data, 6, 2, 3) == MATRIX_OK);
    matrix_view out = parent;
    const matrix_view original = out;
    assert(matrix_view_row_slice(&parent, 2, &out) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_col_slice(&parent, 3, &out) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_row_slice(&parent, SIZE_MAX, &out) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_col_slice(&parent, SIZE_MAX, &out) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_row_slice(NULL, 0, &out) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_col_slice(NULL, 0, &out) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_row_slice(&parent, 0, NULL) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_col_slice(&parent, 0, NULL) == MATRIX_INVALID_ARGUMENT);
    matrix_view invalid = parent;
    invalid.row_stride = 0;
    assert(matrix_view_row_slice(&invalid, 0, &out) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_col_slice(&invalid, 0, &out) == MATRIX_INVALID_ARGUMENT);
    invalid = parent;
    invalid.capacity = 1;
    assert(matrix_view_row_slice(&invalid, 0, &out) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_col_slice(&invalid, 0, &out) == MATRIX_OUT_OF_BOUNDS);
    invalid = parent;
    invalid.row_stride = SIZE_MAX;
    assert(matrix_view_row_slice(&invalid, 0, &out) == MATRIX_OVERFLOW);
    assert(matrix_view_col_slice(&invalid, 0, &out) == MATRIX_OVERFLOW);
    expect_metadata(&out, &original);
    assert(matrix_view_row_slice(&out, 2, &out) == MATRIX_OUT_OF_BOUNDS);
    expect_metadata(&out, &original);
}

static void expect_stats(const matrix_view *view, double sum, float min, float max)
{
    matrix_stats actual;
    assert(matrix_view_reduce(view, &actual) == MATRIX_OK);
    assert(actual.sum == sum);
    assert(actual.min == min);
    assert(actual.max == max);
}

static void test_reductions(void)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    matrix_view view;
    matrix_view slice;
    assert(matrix_view_row_major(&view, data, 6, 2, 3) == MATRIX_OK);
    expect_stats(&view, 21, 1, 6);
    assert(matrix_view_row_slice(&view, 1, &slice) == MATRIX_OK);
    expect_stats(&slice, 15, 4, 6);
    assert(matrix_view_col_slice(&view, 1, &slice) == MATRIX_OK);
    expect_stats(&slice, 7, 2, 5);
    assert(matrix_view_col_major(&view, data, 6, 2, 3) == MATRIX_OK);
    expect_stats(&view, 21, 1, 6);
    assert(matrix_view_row_slice(&view, 1, &slice) == MATRIX_OK);
    expect_stats(&slice, 12, 2, 6);
    assert(matrix_view_col_slice(&view, 1, &slice) == MATRIX_OK);
    expect_stats(&slice, 7, 3, 4);

    const float strided[] = {99, -8, 99, -2, 99, -4, 99, -6};
    assert(matrix_view_init(&view, strided, 8, 1, 2, 2, 4, 2) == MATRIX_OK);
    expect_stats(&view, -20, -8, -2);
    assert(matrix_view_init(&view, data, 6, 0, 2, 2, 1, 1) == MATRIX_OK);
    expect_stats(&view, 8, 1, 3); /* Logical offset 1 occurs twice. */
    assert(matrix_view_init(&view, data, 6, 5, 1, 1, SIZE_MAX, SIZE_MAX) == MATRIX_OK);
    expect_stats(&view, 6, 6, 6);
}

static void test_reduction_numerics(void)
{
    matrix_view view;
    const float mixed[] = {16777216.0f, 1.0f, -16777216.0f};
    assert(matrix_view_row_major(&view, mixed, 3, 1, 3) == MATRIX_OK);
    expect_stats(&view, 1.0, -16777216.0f, 16777216.0f);
    const float large[] = {FLT_MAX, FLT_MAX};
    assert(matrix_view_row_major(&view, large, 2, 1, 2) == MATRIX_OK);
    expect_stats(&view, 2.0 * (double)FLT_MAX, FLT_MAX, FLT_MAX);
    const float fraction[] = {0.1f, 0.2f, -0.3f};
    assert(matrix_view_row_major(&view, fraction, 3, 1, 3) == MATRIX_OK);
    matrix_stats stats;
    assert(matrix_view_reduce(&view, &stats) == MATRIX_OK);
    assert(fabs(stats.sum) < 1e-7);
    assert(stats.min == -0.3f && stats.max == 0.2f);
    const float zero[] = {-0.0f, 0.0f};
    assert(matrix_view_row_major(&view, zero, 2, 1, 2) == MATRIX_OK);
    assert(matrix_view_reduce(&view, &stats) == MATRIX_OK);
    assert(stats.sum == 0.0 && stats.min == 0.0f && stats.max == 0.0f);
    assert(signbit(stats.min) && signbit(stats.max));
}

static void test_reduction_errors(void)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    matrix_view view;
    assert(matrix_view_row_major(&view, data, 6, 2, 3) == MATRIX_OK);
    matrix_stats out = {.sum = 42, .min = -7, .max = 9};
    assert(matrix_view_reduce(NULL, &out) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_reduce(&view, NULL) == MATRIX_INVALID_ARGUMENT);
    matrix_view invalid = view;
    invalid.rows = 0;
    assert(matrix_view_reduce(&invalid, &out) == MATRIX_INVALID_ARGUMENT);
    invalid = view;
    invalid.capacity = 1;
    assert(matrix_view_reduce(&invalid, &out) == MATRIX_OUT_OF_BOUNDS);
    invalid = view;
    invalid.row_stride = SIZE_MAX;
    assert(matrix_view_reduce(&invalid, &out) == MATRIX_OVERFLOW);

    const float nonfinite[][3] = {
        {NAN, 1, 2}, {1, NAN, 2}, {1, 2, INFINITY}, {1, -INFINITY, 2}
    };
    for (size_t i = 0; i < sizeof nonfinite / sizeof nonfinite[0]; ++i) {
        assert(matrix_view_row_major(&view, nonfinite[i], 3, 1, 3) == MATRIX_OK);
        assert(matrix_view_reduce(&view, &out) == MATRIX_NONFINITE);
        assert(out.sum == 42 && out.min == -7 && out.max == 9);
    }
    /* A nonfinite value outside the logical view must not be visited. */
    assert(matrix_view_init(&view, nonfinite[1], 3, 0, 1, 2, 1, 2) == MATRIX_OK);
    expect_stats(&view, 3, 1, 2);
}

static void expect_buffer(const float *actual, const float *expected, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        assert(actual[i] == expected[i]);
    }
}

static void test_transpose_layouts(void)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    const float expected_row[] = {1, 4, 2, 5, 3, 6};
    const float expected_col[] = {1, 2, 3, 4, 5, 6};
    matrix_view source;
    matrix_view transposed;
    float out[] = {-1, -1, -1, -1, -1, -1, 99};
    float restored[6];
    assert(matrix_view_row_major(&source, data, 6, 2, 3) == MATRIX_OK);
    const matrix_view original = source;
    assert(matrix_view_transpose(&source, out, 7) == MATRIX_OK);
    expect_buffer(out, expected_row, 6);
    assert(out[6] == 99);
    expect_metadata(&source, &original);
    assert(matrix_view_row_major(&transposed, out, 7, 3, 2) == MATRIX_OK);
    assert(matrix_view_transpose(&transposed, restored, 6) == MATRIX_OK);
    expect_buffer(restored, data, 6);
    assert(matrix_view_col_major(&source, data, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_transpose(&source, out, 7) == MATRIX_OK);
    expect_buffer(out, expected_col, 6);
    assert(out[6] == 99);
    assert(matrix_view_row_major(&transposed, out, 7, 3, 2) == MATRIX_OK);
    assert(matrix_view_transpose(&transposed, restored, 6) == MATRIX_OK);
    const float logical_col[] = {1, 3, 5, 2, 4, 6};
    expect_buffer(restored, logical_col, 6);
}

static void test_transpose_strides(void)
{
    const float data[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9};
    const float expected[] = {2, 7, 4, 9};
    matrix_view view;
    matrix_view slice;
    float out[4];
    assert(matrix_view_init(&view, data, 10, 2, 2, 2, 5, 2) == MATRIX_OK);
    assert(matrix_view_transpose(&view, out, 4) == MATRIX_OK);
    expect_buffer(out, expected, 4);
    assert(matrix_view_row_slice(&view, 1, &slice) == MATRIX_OK);
    assert(matrix_view_transpose(&slice, out, 4) == MATRIX_OK);
    const float row[] = {7, 9};
    expect_buffer(out, row, 2);
    assert(matrix_view_col_slice(&view, 0, &slice) == MATRIX_OK);
    assert(matrix_view_transpose(&slice, out, 4) == MATRIX_OK);
    const float col[] = {2, 7};
    expect_buffer(out, col, 2);
    assert(matrix_view_init(&view, data, 10, 0, 2, 2, 1, 1) == MATRIX_OK);
    assert(matrix_view_transpose(&view, out, 4) == MATRIX_OK);
    const float repeated[] = {0, 1, 1, 2};
    expect_buffer(out, repeated, 4);
    assert(matrix_view_init(&view, data, 10, 9, 1, 1, SIZE_MAX, SIZE_MAX) == MATRIX_OK);
    assert(matrix_view_transpose(&view, out, 4) == MATRIX_OK);
    assert(out[0] == 9);
}

static void test_transpose_special_values(void)
{
    const float data[] = {-0.0f, NAN, INFINITY, -INFINITY};
    matrix_view view;
    float out[4];
    assert(matrix_view_row_major(&view, data, 4, 2, 2) == MATRIX_OK);
    assert(matrix_view_transpose(&view, out, 4) == MATRIX_OK);
    assert(out[0] == 0.0f && signbit(out[0]));
    assert(isinf(out[1]) && !signbit(out[1]));
    assert(isnan(out[2]));
    assert(isinf(out[3]) && signbit(out[3]));
}

static void test_transpose_errors(void)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    const float sentinel[] = {-1, -2, -3, -4, -5, -6};
    float out[] = {-1, -2, -3, -4, -5, -6};
    matrix_view view;
    assert(matrix_view_row_major(&view, data, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_transpose(NULL, out, 6) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_transpose(&view, NULL, 6) == MATRIX_INVALID_ARGUMENT);
    assert(matrix_view_transpose(&view, out, 0) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_transpose(&view, out, 5) == MATRIX_OUT_OF_BOUNDS);
    assert(matrix_view_transpose(&view, out, SIZE_MAX) == MATRIX_OVERFLOW);
    matrix_view invalid = view;
    invalid.rows = 0;
    assert(matrix_view_transpose(&invalid, out, 6) == MATRIX_INVALID_ARGUMENT);
    invalid = view;
    invalid.capacity = 1;
    assert(matrix_view_transpose(&invalid, out, 6) == MATRIX_OUT_OF_BOUNDS);
    invalid = view;
    invalid.row_stride = SIZE_MAX;
    assert(matrix_view_transpose(&invalid, out, 6) == MATRIX_OVERFLOW);
    expect_buffer(out, sentinel, 6);
}

int main(void)
{
    test_layouts();
    test_general_view();
    test_errors();
    test_slices();
    test_nested_slices();
    test_slice_errors();
    test_reductions();
    test_reduction_numerics();
    test_reduction_errors();
    test_transpose_layouts();
    test_transpose_strides();
    test_transpose_special_values();
    test_transpose_errors();
    puts("PASS: matrix view tests");
    return 0;
}
