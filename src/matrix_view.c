#include "matrix_view.h"

#include <float.h>
#include <math.h>
#include <stdint.h>

static matrix_status checked_offset(const matrix_view *view, size_t row,
                                    size_t col, size_t *out)
{
    if (row > SIZE_MAX / view->row_stride ||
        col > SIZE_MAX / view->col_stride) {
        return MATRIX_OVERFLOW;
    }

    const size_t row_offset = row * view->row_stride;
    const size_t col_offset = col * view->col_stride;

    if (row_offset > SIZE_MAX - view->base) {
        return MATRIX_OVERFLOW;
    }
    const size_t partial = view->base + row_offset;
    if (col_offset > SIZE_MAX - partial) {
        return MATRIX_OVERFLOW;
    }
    const size_t offset = partial + col_offset;
    if (offset >= view->capacity) {
        return MATRIX_OUT_OF_BOUNDS;
    }
    *out = offset;
    return MATRIX_OK;
}

static matrix_status validate_view(const matrix_view *view)
{
    if (view == NULL || view->data == NULL || view->capacity == 0 ||
        view->rows == 0 || view->cols == 0 ||
        view->row_stride == 0 || view->col_stride == 0) {
        return MATRIX_INVALID_ARGUMENT;
    }
    if (view->capacity > SIZE_MAX / sizeof *view->data) {
        return MATRIX_OVERFLOW;
    }
    size_t last;
    return checked_offset(view, view->rows - 1, view->cols - 1, &last);
}

matrix_status matrix_view_init(matrix_view *out, const float *data,
                               size_t capacity, size_t base,
                               size_t rows, size_t cols,
                               size_t row_stride, size_t col_stride)
{
    if (out == NULL) {
        return MATRIX_INVALID_ARGUMENT;
    }
    const matrix_view candidate = {
        .data = data,
        .capacity = capacity,
        .base = base,
        .rows = rows,
        .cols = cols,
        .row_stride = row_stride,
        .col_stride = col_stride
    };
    const matrix_status status = validate_view(&candidate);
    if (status == MATRIX_OK) {
        *out = candidate;
    }
    return status;
}

matrix_status matrix_view_row_major(matrix_view *out, const float *data,
                                    size_t capacity, size_t rows, size_t cols)
{
    return matrix_view_init(out, data, capacity, 0, rows, cols, cols, 1);
}

matrix_status matrix_view_col_major(matrix_view *out, const float *data,
                                    size_t capacity, size_t rows, size_t cols)
{
    return matrix_view_init(out, data, capacity, 0, rows, cols, 1, rows);
}

matrix_status matrix_view_get(const matrix_view *view, size_t row, size_t col,
                              float *out)
{
    if (out == NULL) {
        return MATRIX_INVALID_ARGUMENT;
    }
    const matrix_status status = validate_view(view);
    if (status != MATRIX_OK) {
        return status;
    }
    if (row >= view->rows || col >= view->cols) {
        return MATRIX_OUT_OF_BOUNDS;
    }
    size_t offset;
    const matrix_status access_status = checked_offset(view, row, col, &offset);
    if (access_status != MATRIX_OK) {
        return access_status;
    }
    *out = *(view->data + offset);
    return MATRIX_OK;
}

/* Validate the parent before computing the origin of a smaller view. */
static matrix_status slice_origin(const matrix_view *view, size_t row,
                                  size_t col, matrix_view *out, size_t *base)
{
    if (out == NULL) {
        return MATRIX_INVALID_ARGUMENT;
    }
    const matrix_status status = validate_view(view);
    if (status != MATRIX_OK) {
        return status;
    }
    if (row >= view->rows || col >= view->cols) {
        return MATRIX_OUT_OF_BOUNDS;
    }
    return checked_offset(view, row, col, base);
}

matrix_status matrix_view_row_slice(const matrix_view *view, size_t row,
                                    matrix_view *out)
{
    size_t base;
    const matrix_status status = slice_origin(view, row, 0, out, &base);
    if (status != MATRIX_OK) {
        return status;
    }
    return matrix_view_init(out, view->data, view->capacity, base,
                            1, view->cols, view->row_stride, view->col_stride);
}

matrix_status matrix_view_col_slice(const matrix_view *view, size_t col,
                                    matrix_view *out)
{
    size_t base;
    const matrix_status status = slice_origin(view, 0, col, out, &base);
    if (status != MATRIX_OK) {
        return status;
    }
    return matrix_view_init(out, view->data, view->capacity, base,
                            view->rows, 1, view->row_stride, view->col_stride);
}

matrix_status matrix_view_reduce(const matrix_view *view, matrix_stats *out)
{
    if (out == NULL) {
        return MATRIX_INVALID_ARGUMENT;
    }
    const matrix_status status = validate_view(view);
    if (status != MATRIX_OK) {
        return status;
    }

    const float first = view->data[view->base];
    if (!isfinite(first)) {
        return MATRIX_NONFINITE;
    }
    matrix_stats result = {.sum = 0.0, .min = first, .max = first};

    /* Validation bounds the maximum offset, so all smaller logical
     * coordinates are safe without repeating overflow checks per element.
     */
    for (size_t i = 0; i < view->rows; ++i) {
        const size_t row_base = view->base + i * view->row_stride;
        for (size_t j = 0; j < view->cols; ++j) {
            const float value = view->data[row_base + j * view->col_stride];
            if (!isfinite(value)) {
                return MATRIX_NONFINITE;
            }
            const double term = (double)value;
            if ((term > 0.0 && result.sum > DBL_MAX - term) ||
                (term < 0.0 && result.sum < -DBL_MAX - term)) {
                return MATRIX_OVERFLOW;
            }
            result.sum += term;
            if (!isfinite(result.sum)) {
                return MATRIX_OVERFLOW;
            }
            if (value < result.min) {
                result.min = value;
            }
            if (value > result.max) {
                result.max = value;
            }
        }
    }
    *out = result;
    return MATRIX_OK;
}

matrix_status matrix_view_transpose(const matrix_view *view, float *out,
                                    size_t out_capacity)
{
    if (out == NULL) {
        return MATRIX_INVALID_ARGUMENT;
    }
    const matrix_status status = validate_view(view);
    if (status != MATRIX_OK) {
        return status;
    }
    if (out_capacity > SIZE_MAX / sizeof *out ||
        view->rows > SIZE_MAX / view->cols) {
        return MATRIX_OVERFLOW;
    }
    const size_t count = view->rows * view->cols;
    if (count > SIZE_MAX / sizeof *out) {
        return MATRIX_OVERFLOW;
    }
    if (count > out_capacity) {
        return MATRIX_OUT_OF_BOUNDS;
    }

    /* Source offsets were bounded by validate_view. The checked count
     * bounds every destination offset j * rows + i below count.
     */
    for (size_t i = 0; i < view->rows; ++i) {
        const size_t row_base = view->base + i * view->row_stride;
        for (size_t j = 0; j < view->cols; ++j) {
            out[j * view->rows + i] =
                view->data[row_base + j * view->col_stride];
        }
    }
    return MATRIX_OK;
}

/* The numerical contract uses binary32 inputs and binary64 accumulation. */
static_assert(FLT_RADIX == 2 && FLT_MANT_DIG == 24 && FLT_MAX_EXP == 128 &&
              FLT_MIN_EXP == -125 && DBL_MANT_DIG == 53 && DBL_MAX_EXP == 1024 &&
              DBL_MIN_EXP == -1021 && FLT_EVAL_METHOD == 0,
              "matrix multiplication requires binary32/binary64 arithmetic");

/* Caller has already validated the full view. */
static bool view_is_finite(const matrix_view *view)
{
    for (size_t i = 0; i < view->rows; ++i) {
        const size_t row_base = view->base + i * view->row_stride;
        for (size_t j = 0; j < view->cols; ++j) {
            if (!isfinite(view->data[row_base + j * view->col_stride])) {
                return false;
            }
        }
    }
    return true;
}

static matrix_status validate_matmul(const matrix_view *a, const matrix_view *b,
                                     const double *out, size_t out_capacity)
{
    if (out == NULL) {
        return MATRIX_INVALID_ARGUMENT;
    }
    matrix_status status = validate_view(a);
    if (status != MATRIX_OK) {
        return status;
    }
    status = validate_view(b);
    if (status != MATRIX_OK) {
        return status;
    }
    if (a->cols != b->rows) {
        return MATRIX_INVALID_ARGUMENT;
    }
    if (out_capacity > SIZE_MAX / sizeof *out ||
        a->rows > SIZE_MAX / b->cols) {
        return MATRIX_OVERFLOW;
    }
    const size_t count = a->rows * b->cols;
    if (count > SIZE_MAX / sizeof *out) {
        return MATRIX_OVERFLOW;
    }
    if (count > out_capacity) {
        return MATRIX_OUT_OF_BOUNDS;
    }
    if (!view_is_finite(a) || !view_is_finite(b)) {
        return MATRIX_NONFINITE;
    }
    return MATRIX_OK;
}

matrix_status matrix_view_matmul_ijk(const matrix_view *a, const matrix_view *b,
                                     double *out, size_t out_capacity)
{
    const matrix_status status = validate_matmul(a, b, out, out_capacity);
    if (status != MATRIX_OK) {
        return status;
    }

    /* All offsets are bounded by the validated metadata. Each binary32
     * product fits in binary64; accumulation uses the same precision.
     */
    for (size_t i = 0; i < a->rows; ++i) {
        const size_t a_row = a->base + i * a->row_stride;
        for (size_t j = 0; j < b->cols; ++j) {
            const size_t b_col = b->base + j * b->col_stride;
            double sum = 0.0;
            for (size_t k = 0; k < a->cols; ++k) {
                const double lhs = (double)a->data[a_row + k * a->col_stride];
                const double rhs = (double)b->data[b_col + k * b->row_stride];
                sum += lhs * rhs;
            }
            out[i * b->cols + j] = sum;
        }
    }
    return MATRIX_OK;
}

matrix_status matrix_view_matmul_ikj(const matrix_view *a, const matrix_view *b,
                                     double *out, size_t out_capacity)
{
    const matrix_status status = validate_matmul(a, b, out, out_capacity);
    if (status != MATRIX_OK) {
        return status;
    }

    for (size_t i = 0; i < a->rows; ++i) {
        const size_t a_row = a->base + i * a->row_stride;
        const size_t c_row = i * b->cols;
        /* Each output row starts at positive zero, regardless of its
         * previous contents. Only the logical output is initialized.
         */
        for (size_t j = 0; j < b->cols; ++j) {
            out[c_row + j] = 0.0;
        }
        for (size_t k = 0; k < a->cols; ++k) {
            const double lhs = (double)a->data[a_row + k * a->col_stride];
            const size_t b_row = b->base + k * b->row_stride;
            /* For row-major B, both B and C advance by one element.
             * Each C element still receives its terms in increasing k.
             */
            for (size_t j = 0; j < b->cols; ++j) {
                const double rhs = (double)b->data[b_row + j * b->col_stride];
                out[c_row + j] += lhs * rhs;
            }
        }
    }
    return MATRIX_OK;
}
