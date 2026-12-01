#ifndef KNN_KERNELS_H
#define KNN_KERNELS_H

#include <stddef.h>
#include <stdint.h>

#include "topk.h"

#ifdef __cplusplus
extern "C"
{
#endif

    typedef enum
    {
        KNN_NAIVE = 0,
        KNN_BLOCKED = 1,
        KNN_GEMM = 2
    } knn_method_t;

    // force BLAS to run single-threaded (we control parallelism ourselves)
    void knn_blas_single_thread(void);

    int knn_method_parse(const char *s); // -1 if unknown
    const char *knn_method_name(knn_method_t m);

    // candidates kept before exact refinement: k + max(16, k)
    static inline int knn_candidates(int k, size_t n)
    {
        size_t kc = (size_t)k + (k < 16 ? 16 : (size_t)k);
        return (int)(kc < n ? kc : n);
    }

    // norms[i] = ||x_i||^2
    void knn_norms(const float *x, size_t n, int d, float *norms);

    // scratch buffer size (floats) needed by knn_scan
    size_t knn_work_size(knn_method_t m);

    // scan nq queries against n base vectors, push candidates into heaps.
    // id_base = global id of base[0] (used later by MPI shards).
    void knn_scan(knn_method_t m, const float *base, const float *bnorm, size_t n, int64_t id_base,
                  const float *query, const float *qnorm, size_t nq, int d,
                  topk_t *heaps, float *work);

    // recompute candidate distances exactly (double) and sort ascending
    void knn_refine(const float *base, int64_t id_base, const float *query, size_t nq, int d,
                    topk_t *heaps);

#endif

#ifdef __cplusplus
}
#endif