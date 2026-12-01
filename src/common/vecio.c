#include "vecio.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>

static int file_size(const char *path, size_t *sz) {
    struct stat st;
    if (stat(path, &st) != 0) return -1;
    *sz = (size_t)st.st_size;
    return 0;
}

/* Shared by fvecs/ivecs: both use 4-byte elements. */
static int vecs_info(const char *path, size_t *n, int *d) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    int32_t dim;
    if (fread(&dim, sizeof dim, 1, f) != 1 || dim <= 0) {
        fprintf(stderr, "%s: bad header\n", path);
        fclose(f);
        return -1;
    }
    fclose(f);
    size_t sz;
    if (file_size(path, &sz) != 0) return -1;
    size_t row = sizeof(int32_t) * (size_t)(dim + 1);
    if (sz % row != 0) {
        fprintf(stderr, "%s: size %zu is not a multiple of row size %zu\n", path, sz, row);
        return -1;
    }
    *n = sz / row;
    *d = dim;
    return 0;
}

int fvecs_info(const char *path, size_t *n, int *d) { return vecs_info(path, n, d); }

static void *vecs_read_range(const char *path, size_t start, size_t count,
                             size_t *n_out, int *d_out) {
    size_t n;
    int d;
    if (vecs_info(path, &n, &d) != 0) return NULL;
    if (start > n) { fprintf(stderr, "%s: start %zu > n %zu\n", path, start, n); return NULL; }
    if (count == 0 || start + count > n) count = n - start;

    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return NULL; }
    size_t row = sizeof(int32_t) * (size_t)(d + 1);
    if (fseeko(f, (off_t)(start * row), SEEK_SET) != 0) { perror("fseeko"); fclose(f); return NULL; }

    /* Read raw rows in chunks, then strip the per-row dimension header. */
    size_t vec_bytes = (size_t)d * 4;
    unsigned char *out = malloc(count * vec_bytes);
    size_t chunk_rows = 4096;
    unsigned char *buf = malloc(chunk_rows * row);
    if (!out || !buf) { fprintf(stderr, "out of memory\n"); free(out); free(buf); fclose(f); return NULL; }

    for (size_t done = 0; done < count;) {
        size_t r = count - done < chunk_rows ? count - done : chunk_rows;
        if (fread(buf, row, r, f) != r) {
            fprintf(stderr, "%s: short read\n", path);
            free(out); free(buf); fclose(f);
            return NULL;
        }
        for (size_t i = 0; i < r; i++)
            memcpy(out + (done + i) * vec_bytes, buf + i * row + 4, vec_bytes);
        done += r;
    }
    free(buf);
    fclose(f);
    *n_out = count;
    *d_out = d;
    return out;
}

float *fvecs_read_range(const char *path, size_t start, size_t count,
                        size_t *n_out, int *d_out) {
    return (float *)vecs_read_range(path, start, count, n_out, d_out);
}

int32_t *ivecs_read(const char *path, size_t *n, int *d) {
    return (int32_t *)vecs_read_range(path, 0, 0, n, d);
}

static int vecs_write(const char *path, const void *data, size_t n, int d) {
    FILE *f = fopen(path, "wb");
    if (!f) { perror(path); return -1; }
    const unsigned char *p = data;
    int32_t dim = d;
    for (size_t i = 0; i < n; i++) {
        if (fwrite(&dim, 4, 1, f) != 1 || fwrite(p + i * (size_t)d * 4, 4, (size_t)d, f) != (size_t)d) {
            perror("fwrite");
            fclose(f);
            return -1;
        }
    }
    return fclose(f);
}

int fvecs_write(const char *path, const float *data, size_t n, int d) { return vecs_write(path, data, n, d); }
int ivecs_write(const char *path, const int32_t *data, size_t n, int d) { return vecs_write(path, data, n, d); }
