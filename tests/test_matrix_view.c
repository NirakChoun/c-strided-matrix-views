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

static void expect_product(const double *actual, const double *expected, size_t count)
{
    for (size_t i = 0; i < count; ++i) {
        assert(actual[i] == expected[i]);
    }
}

typedef matrix_status (*matmul_fn)(const matrix_view *, const matrix_view *,
                                   double *, size_t);

static void test_matmul_layouts(matmul_fn multiply)
{
    const float a_row[] = {1, 2, 3, 4, 5, 6};
    const float a_col[] = {1, 4, 2, 5, 3, 6};
    const float b_row[] = {1, 0, 0, 1, 1, 1};
    const float b_col[] = {1, 0, 1, 0, 1, 1};
    const double expected[] = {4, 5, 10, 11};
    matrix_view a[2];
    matrix_view b[2];
    assert(matrix_view_row_major(&a[0], a_row, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_col_major(&a[1], a_col, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_row_major(&b[0], b_row, 6, 3, 2) == MATRIX_OK);
    assert(matrix_view_col_major(&b[1], b_col, 6, 3, 2) == MATRIX_OK);
    for (size_t i = 0; i < 2; ++i) {
        for (size_t j = 0; j < 2; ++j) {
            double out[] = {-1, -2, -3, -4, 99};
            const matrix_view original_a = a[i];
            const matrix_view original_b = b[j];
            assert(multiply(&a[i], &b[j], out, 5) == MATRIX_OK);
            expect_product(out, expected, 4);
            assert(out[4] == 99);
            expect_metadata(&a[i], &original_a);
            expect_metadata(&b[j], &original_b);
        }
    }
}

static void test_matmul_strides(matmul_fn multiply)
{
    /* Nonfinite padding must not be visited, even during validation. */
    const float a_data[] = {NAN, 1, NAN, -2, NAN, 3, NAN, 4};
    const float b_data[] = {NAN, 2, NAN, 1, NAN, -1, NAN, 3};
    matrix_view a;
    matrix_view b;
    double out[4];
    assert(matrix_view_init(&a, a_data, 8, 1, 2, 2, 4, 2) == MATRIX_OK);
    assert(matrix_view_init(&b, b_data, 8, 1, 2, 2, 4, 2) == MATRIX_OK);
    const double expected[] = {4, -5, 2, 15};
    assert(multiply(&a, &b, out, 4) == MATRIX_OK);
    expect_product(out, expected, 4);

    matrix_view row;
    matrix_view col;
    assert(matrix_view_row_slice(&a, 1, &row) == MATRIX_OK);
    assert(matrix_view_col_slice(&b, 0, &col) == MATRIX_OK);
    assert(multiply(&row, &col, out, 4) == MATRIX_OK);
    assert(out[0] == 2);

    /* Inputs can share storage and have repeated logical elements. */
    const float shared[] = {1, 2, 3};
    assert(matrix_view_init(&a, shared, 3, 0, 2, 2, 1, 1) == MATRIX_OK);
    const double squared[] = {5, 8, 8, 13};
    assert(multiply(&a, &a, out, 4) == MATRIX_OK);
    expect_product(out, squared, 4);

    assert(matrix_view_init(&a, shared, 3, 2, 1, 1, SIZE_MAX, SIZE_MAX) == MATRIX_OK);
    assert(multiply(&a, &a, out, 4) == MATRIX_OK);
    assert(out[0] == 9);
}

static void test_matmul_degenerate_shapes(matmul_fn multiply)
{
    const float col_data[] = {2, -3};
    const float row_data[] = {4, 0, -1};
    const float zero_data[] = {0, 0, 0};
    matrix_view a;
    matrix_view b;
    double out[6];
    assert(matrix_view_row_major(&a, col_data, 2, 2, 1) == MATRIX_OK);
    assert(matrix_view_row_major(&b, row_data, 3, 1, 3) == MATRIX_OK);
    const double expected[] = {8, 0, -2, -12, 0, 3};
    assert(multiply(&a, &b, out, 6) == MATRIX_OK);
    expect_product(out, expected, 6);
    assert(matrix_view_row_major(&b, zero_data, 3, 1, 3) == MATRIX_OK);
    const double zeros[6] = {0};
    assert(multiply(&a, &b, out, 6) == MATRIX_OK);
    expect_product(out, zeros, 6);
}

static void test_matmul_numerics(matmul_fn multiply)
{
    matrix_view a;
    matrix_view b;
    double out[1];
    const float large[] = {FLT_MAX, FLT_MAX};
    assert(matrix_view_row_major(&a, large, 2, 1, 2) == MATRIX_OK);
    assert(matrix_view_row_major(&b, large, 2, 2, 1) == MATRIX_OK);
    assert(multiply(&a, &b, out, 1) == MATRIX_OK);
    assert(out[0] == 2.0 * (double)FLT_MAX * (double)FLT_MAX);

    const float cancellation[] = {16777216.0f, 1.0f, -16777216.0f};
    const float ones[] = {1, 1, 1};
    assert(matrix_view_row_major(&a, cancellation, 3, 1, 3) == MATRIX_OK);
    assert(matrix_view_row_major(&b, ones, 3, 3, 1) == MATRIX_OK);
    assert(multiply(&a, &b, out, 1) == MATRIX_OK);
    assert(out[0] == 1.0);

    const float fraction_a[] = {0.1f, 0.2f, 0.3f};
    const float fraction_b[] = {0.4f, 0.5f, 0.6f};
    assert(matrix_view_row_major(&a, fraction_a, 3, 1, 3) == MATRIX_OK);
    assert(matrix_view_row_major(&b, fraction_b, 3, 3, 1) == MATRIX_OK);
    assert(multiply(&a, &b, out, 1) == MATRIX_OK);
    /* Decimal inputs are rounded to float before multiplication. */
    assert(fabs(out[0] - 0.32) <= 1e-7);
    const long double reference = (long double)fraction_a[0] * fraction_b[0] +
                                  (long double)fraction_a[1] * fraction_b[1] +
                                  (long double)fraction_a[2] * fraction_b[2];
    assert(fabs(out[0] - (double)reference) <= 1e-12);
}

static void test_matmul_errors(matmul_fn multiply)
{
    const float data[] = {1, 2, 3, 4, 5, 6};
    matrix_view a;
    matrix_view b;
    assert(matrix_view_row_major(&a, data, 6, 2, 3) == MATRIX_OK);
    assert(matrix_view_row_major(&b, data, 6, 3, 2) == MATRIX_OK);
    const double sentinel[] = {-1, -2, -3, -4};
    double out[] = {-1, -2, -3, -4};
    assert(multiply(NULL, &b, out, 4) == MATRIX_INVALID_ARGUMENT);
    assert(multiply(&a, NULL, out, 4) == MATRIX_INVALID_ARGUMENT);
    assert(multiply(&a, &b, NULL, 4) == MATRIX_INVALID_ARGUMENT);
    assert(multiply(&a, &a, out, 4) == MATRIX_INVALID_ARGUMENT);
    assert(multiply(&a, &b, out, 0) == MATRIX_OUT_OF_BOUNDS);
    assert(multiply(&a, &b, out, 3) == MATRIX_OUT_OF_BOUNDS);
    assert(multiply(&a, &b, out, SIZE_MAX) == MATRIX_OVERFLOW);
    matrix_view invalid = a;
    invalid.row_stride = 0;
    assert(multiply(&invalid, &b, out, 4) == MATRIX_INVALID_ARGUMENT);
    invalid = b;
    invalid.capacity = 1;
    assert(multiply(&a, &invalid, out, 4) == MATRIX_OUT_OF_BOUNDS);
    invalid = a;
    invalid.row_stride = SIZE_MAX;
    assert(multiply(&invalid, &b, out, 4) == MATRIX_OVERFLOW);
    expect_product(out, sentinel, 4);

    const float bad[][6] = {
        {1, 2, 3, 4, 5, NAN},
        {INFINITY, 2, 3, 4, 5, 6},
        {1, 2, 3, -INFINITY, 5, 6}
    };
    for (size_t i = 0; i < sizeof bad / sizeof bad[0]; ++i) {
        matrix_view bad_a;
        matrix_view bad_b;
        assert(matrix_view_row_major(&bad_a, bad[i], 6, 2, 3) == MATRIX_OK);
        assert(matrix_view_row_major(&bad_b, bad[i], 6, 3, 2) == MATRIX_OK);
        assert(multiply(&bad_a, &b, out, 4) == MATRIX_NONFINITE);
        expect_product(out, sentinel, 4);
        assert(multiply(&a, &bad_b, out, 4) == MATRIX_NONFINITE);
        expect_product(out, sentinel, 4);
    }
}

/* Nonexact, bounded fixtures exercise different dimensions and layouts.
 * Known-answer tests above independently anchor both algorithms.
 */
static void test_matmul_agreement(void)
{
    enum { MAX_DIM = 9, MAX_COUNT = MAX_DIM * MAX_DIM };
    float a_data[MAX_COUNT];
    float b_data[MAX_COUNT];
    double reference[MAX_COUNT];
    double actual[MAX_COUNT + 1];
    const size_t shapes[][3] = {{1, 7, 9}, {9, 1, 7}, {7, 9, 5}, {8, 8, 8}};
    for (size_t i = 0; i < MAX_COUNT; ++i) {
        a_data[i] = (float)((int)(i % 17) - 8) / 13.0f;
        b_data[i] = (float)((int)(i % 11) - 5) / 7.0f;
    }
    for (size_t s = 0; s < sizeof shapes / sizeof shapes[0]; ++s) {
        const size_t m = shapes[s][0];
        const size_t k = shapes[s][1];
        const size_t n = shapes[s][2];
        const size_t count = m * n;
        matrix_view a[2];
        matrix_view b[2];
        assert(matrix_view_row_major(&a[0], a_data, MAX_COUNT, m, k) == MATRIX_OK);
        assert(matrix_view_col_major(&a[1], a_data, MAX_COUNT, m, k) == MATRIX_OK);
        assert(matrix_view_row_major(&b[0], b_data, MAX_COUNT, k, n) == MATRIX_OK);
        assert(matrix_view_col_major(&b[1], b_data, MAX_COUNT, k, n) == MATRIX_OK);
        for (size_t x = 0; x < 2; ++x) {
            for (size_t y = 0; y < 2; ++y) {
                assert(matrix_view_matmul_ijk(&a[x], &b[y], reference, MAX_COUNT) == MATRIX_OK);
                for (size_t t = 0; t < MAX_COUNT + 1; ++t) {
                    actual[t] = NAN;
                }
                /* Repeated calls must overwrite, not accumulate old results. */
                for (size_t repeat = 0; repeat < 2; ++repeat) {
                    assert(matrix_view_matmul_ikj(&a[x], &b[y], actual, MAX_COUNT + 1) == MATRIX_OK);
                    for (size_t t = 0; t < count; ++t) {
                        assert(isfinite(reference[t]) && isfinite(actual[t]));
                        assert(fabs(actual[t] - reference[t]) <=
                               1e-12 + 1e-12 * fabs(reference[t]));
                    }
                    for (size_t t = count; t < MAX_COUNT + 1; ++t) {
                        assert(isnan(actual[t]));
                    }
                }
            }
        }
    }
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
    const matmul_fn algorithms[] = {matrix_view_matmul_ijk, matrix_view_matmul_ikj};
    for (size_t i = 0; i < sizeof algorithms / sizeof algorithms[0]; ++i) {
        test_matmul_layouts(algorithms[i]);
        test_matmul_strides(algorithms[i]);
        test_matmul_degenerate_shapes(algorithms[i]);
        test_matmul_numerics(algorithms[i]);
        test_matmul_errors(algorithms[i]);
    }
    test_matmul_agreement();
    puts("PASS: matrix view tests");
    return 0;
}
