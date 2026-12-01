/*
 * vecio.h - Read/write vectors in the TEXMEX .fvecs / .ivecs formats.
 *
 * Format (used by SIFT1M, GIST1M, etc.):
 *   each vector is stored as  [int32 d][d x element]
 *   .fvecs -> elements are float32, .ivecs -> elements are int32
 *
 * Vectors are loaded into one contiguous row-major array (n x d), which is
 * what every kernel in this project expects.
 */
#ifndef KNN_VECIO_H
#define KNN_VECIO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C"
{
#endif

    /* Count vectors and read dimension without loading the data. Returns 0 on success. */
    int fvecs_info(const char *path, size_t *n, int *d);

    /*
     * Load rows [start, start+count) of an .fvecs file.
     * Pass count = 0 to load everything from start to the end of the file.
     * On success returns a malloc'd n x d array and sets *n_out, *d_out.
     */
    float *fvecs_read_range(const char *path, size_t start, size_t count,
                            size_t *n_out, int *d_out);

    static inline float *fvecs_read(const char *path, size_t *n, int *d)
    {
        return fvecs_read_range(path, 0, 0, n, d);
    }

    int fvecs_write(const char *path, const float *data, size_t n, int d);

    /* .ivecs: used for ground truth and for our search results (k ids per query). */
    int32_t *ivecs_read(const char *path, size_t *n, int *d);
    int ivecs_write(const char *path, const int32_t *data, size_t n, int d);

#endif

#ifdef __cplusplus
}
#endif