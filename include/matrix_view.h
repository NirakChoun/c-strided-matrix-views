#ifndef MATRIX_VIEW_H
#define MATRIX_VIEW_H

#include <stddef.h>

typedef enum {
    MATRIX_OK = 0,
    MATRIX_INVALID_ARGUMENT,
    MATRIX_OVERFLOW,
    MATRIX_OUT_OF_BOUNDS,
    MATRIX_NONFINITE
} matrix_status;

/* Borrowed, read-only view. The backing array must outlive the view.
 * Callers must supply its actual element count and a valid array pointer.
 * All strides and offsets are measured in float elements.
 */
typedef struct {
    const float *data;
    size_t capacity;
    size_t base;
    size_t rows;
    size_t cols;
    size_t row_stride;
    size_t col_stride;
} matrix_view;

/* Nonempty shapes and positive strides only. On error, *out is unchanged.
 * Overlapping logical elements are permitted for read-only views.
 */
matrix_status matrix_view_init(matrix_view *out, const float *data,
                               size_t capacity, size_t base,
                               size_t rows, size_t cols,
                               size_t row_stride, size_t col_stride);

matrix_status matrix_view_row_major(matrix_view *out, const float *data,
                                    size_t capacity, size_t rows, size_t cols);
matrix_status matrix_view_col_major(matrix_view *out, const float *data,
                                    size_t capacity, size_t rows, size_t cols);

/* On error, *out is unchanged. Caller must provide valid output storage. */
matrix_status matrix_view_get(const matrix_view *view, size_t row, size_t col,
                              float *out);

/* Return borrowed 1 x cols or rows x 1 views, retaining both strides.
 * The source must be a valid initialized view. On error, *out is unchanged.
 * In-place slicing (out == view) is supported for a writable source object.
 */
matrix_status matrix_view_row_slice(const matrix_view *view, size_t row,
                                    matrix_view *out);
matrix_status matrix_view_col_slice(const matrix_view *view, size_t col,
                                    matrix_view *out);

/* One-pass reductions over logical elements, including repeated offsets. */
typedef struct {
    double sum;
    float min;
    float max;
} matrix_stats;

/* Finite inputs only; double accumulation in logical row-first order.
 * On error, *out is unchanged. Output must not overlap the input storage
 * or view metadata. Equal extrema retain the first encountered value.
 */
matrix_status matrix_view_reduce(const matrix_view *view, matrix_stats *out);

/* Materialize the transpose in a contiguous row-major output array with
 * shape cols x rows. Capacity is measured in float elements. The caller
 * must supply valid writable storage disjoint from the source backing array
 * and view metadata; overlap is not checked and in-place transpose is not
 * supported. On a reported error, the output is unchanged. Extra capacity
 * is left untouched. This copies values without numerical arithmetic.
 */
matrix_status matrix_view_transpose(const matrix_view *view, float *out,
                                    size_t out_capacity);

/* Compute A x B into a row-major double array of shape
 * a->rows x b->cols. Inputs must be finite; a->cols must equal b->rows.
 * Capacity is in double elements. Output must be writable and disjoint
 * from both backing arrays and view metadata (caller precondition).
 * On a reported error, output is unchanged; surplus capacity is untouched.
 * Input views may share storage. No allocation is performed.
 */
matrix_status matrix_view_matmul_ijk(const matrix_view *a, const matrix_view *b,
                                     double *out, size_t out_capacity);

/* Same contract as i-j-k, with i-k-j traversal and output row initialization. */
matrix_status matrix_view_matmul_ikj(const matrix_view *a, const matrix_view *b,
                                     double *out, size_t out_capacity);

#endif
