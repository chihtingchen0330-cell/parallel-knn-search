#include "kernels.h"

#include <stdio.h>
#include <string.h>
#ifdef KNN_USE_BLAS
#ifdef KNN_ACCELERATE

typedef enum
{
    CblasRowMajor = 101,
    CblasColMajor = 102
} CBLAS_ORDER;
typedef enum
{
    CblasNoTrans = 111,
    CblasTrans = 112
} CBLAS_TRANSPOSE;
void cblas_sgemm(CBLAS_ORDER order, CBLAS_TRANSPOSE ta, CBLAS_TRANSPOSE tb, int m, int n, int k,
                 float alpha, const float *a, int lda, const float *b, int ldb,
                 float beta, float *c, int ldc);
#else
#include <cblas.h>
#endif
#endif

#define BLK_QB 64
#define BLK_NB 512
// larger tiles for GEMM to reduce BLAS call overhead
#define GEMM_QB 256
#define GEMM_NB 2048

void knn_blas_single_thread(void)
{
#if defined(KNN_USE_BLAS) && !defined(KNN_ACCELERATE)
    openblas_set_num_threads(1);
#endif
}

int knn_method_parse(const char *s)
{
    if (!strcmp(s, "naive"))
        return KNN_NAIVE;
    if (!strcmp(s, "blocked"))
        return KNN_BLOCKED;
    if (!strcmp(s, "gemm"))
    {
#ifdef KNN_USE_BLAS
        return KNN_GEMM;
#else
        fprintf(stderr, "gemm not built: rebuild with BLAS=1\n");
        return -1;
#endif
    }
    return -1;
}

const char *knn_method_name(knn_method_t m)
{
    switch (m)
    {
    case KNN_NAIVE:
        return "naive";
    case KNN_BLOCKED:
        return "blocked";
    case KNN_GEMM:
        return "gemm";
    }
    return "?";
}

void knn_norms(const float *x, size_t n, int d, float *norms)
{
    for (size_t i = 0; i < n; i++)
    {
        const float *r = x + i * (size_t)d;
        float s = 0.0f;
#pragma omp simd reduction(+ : s)
        for (int j = 0; j < d; j++)
            s += r[j] * r[j];
        norms[i] = s;
    }
}

size_t knn_work_size(knn_method_t m)
{
    if (m == KNN_BLOCKED)
        return (size_t)BLK_QB * BLK_NB;
    if (m == KNN_GEMM)
        return (size_t)GEMM_QB * GEMM_NB;
    return 1;
}

static void scan_naive(const float *base, size_t n, int64_t id_base, const float *query,
                       size_t nq, int d, topk_t *heaps)
{
    for (size_t q = 0; q < nq; q++)
    {
        const float *x = query + q * (size_t)d;
        topk_t *h = &heaps[q];
        for (size_t i = 0; i < n; i++)
        {
            const float *y = base + i * (size_t)d;
            float s = 0.0f;
            for (int j = 0; j < d; j++)
            {
                float t = x[j] - y[j];
                s += t * t;
            }
            if (s <= topk_threshold(h))
                topk_push(h, s, (int32_t)(id_base + (int64_t)i));
        }
    }
}

static void push_tile(const float *ip, int ld, size_t qn, size_t nb,
                      const float *qnorm, const float *bnorm, int64_t id0, topk_t *heaps)
{
    for (size_t q = 0; q < qn; q++)
    {
        topk_t *h = &heaps[q];
        const float *row = ip + q * (size_t)ld;
        float thr = topk_threshold(h);
        for (size_t i = 0; i < nb; i++)
        {
            float dist = qnorm[q] + bnorm[i] - 2.0f * row[i];
            if (dist <= thr)
            {
                topk_push(h, dist, (int32_t)(id0 + (int64_t)i));
                thr = topk_threshold(h);
            }
        }
    }
}

static void tile_dots(const float *Q, size_t qn, const float *B, size_t nb, int d,
                      float *ip, int ld)
{
    size_t q = 0;
    for (; q + 4 <= qn; q += 4)
    {
        const float *x0 = Q + q * d, *x1 = x0 + d, *x2 = x1 + d, *x3 = x2 + d;
        for (size_t i = 0; i < nb; i++)
        {
            const float *y = B + i * (size_t)d;
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#pragma omp simd reduction(+ : s0, s1, s2, s3)
            for (int j = 0; j < d; j++)
            {
                float yj = y[j]; // load once, use 4 times
                s0 += x0[j] * yj;
                s1 += x1[j] * yj;
                s2 += x2[j] * yj;
                s3 += x3[j] * yj;
            }
            ip[(q + 0) * ld + i] = s0;
            ip[(q + 1) * ld + i] = s1;
            ip[(q + 2) * ld + i] = s2;
            ip[(q + 3) * ld + i] = s3;
        }
    }
    for (; q < qn; q++)
    { // leftover queries
        const float *x = Q + q * d;
        for (size_t i = 0; i < nb; i++)
        {
            const float *y = B + i * (size_t)d;
            float s = 0;
#pragma omp simd reduction(+ : s)
            for (int j = 0; j < d; j++)
                s += x[j] * y[j];
            ip[q * ld + i] = s;
        }
    }
}

static void scan_blocked(const float *base, const float *bnorm, size_t n, int64_t id_base,
                         const float *query, const float *qnorm, size_t nq, int d,
                         topk_t *heaps, float *ip)
{
    for (size_t q0 = 0; q0 < nq; q0 += BLK_QB)
    {
        size_t qn = nq - q0 < BLK_QB ? nq - q0 : BLK_QB;
        for (size_t i0 = 0; i0 < n; i0 += BLK_NB)
        {
            size_t nb = n - i0 < BLK_NB ? n - i0 : BLK_NB;
            tile_dots(query + q0 * d, qn, base + i0 * d, nb, d, ip, BLK_NB);
            push_tile(ip, BLK_NB, qn, nb, qnorm + q0, bnorm + i0, id_base + (int64_t)i0, heaps + q0);
        }
    }
}

#ifdef KNN_USE_BLAS
static void scan_gemm(const float *base, const float *bnorm, size_t n, int64_t id_base,
                      const float *query, const float *qnorm, size_t nq, int d,
                      topk_t *heaps, float *ip)
{
    for (size_t q0 = 0; q0 < nq; q0 += GEMM_QB)
    {
        size_t qn = nq - q0 < GEMM_QB ? nq - q0 : GEMM_QB;
        for (size_t i0 = 0; i0 < n; i0 += GEMM_NB)
        {
            size_t nb = n - i0 < GEMM_NB ? n - i0 : GEMM_NB;
            // ip (qn x nb) = Q (qn x d) * B^T (d x nb)
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)qn, (int)nb, d, 1.0f,
                        query + q0 * d, d, base + i0 * d, d, 0.0f, ip, GEMM_NB);
            push_tile(ip, GEMM_NB, qn, nb, qnorm + q0, bnorm + i0, id_base + (int64_t)i0, heaps + q0);
        }
    }
}
#endif

void knn_scan(knn_method_t m, const float *base, const float *bnorm, size_t n, int64_t id_base,
              const float *query, const float *qnorm, size_t nq, int d,
              topk_t *heaps, float *work)
{
    switch (m)
    {
    case KNN_NAIVE:
        scan_naive(base, n, id_base, query, nq, d, heaps);
        break;
    case KNN_BLOCKED:
        scan_blocked(base, bnorm, n, id_base, query, qnorm, nq, d, heaps, work);
        break;
    case KNN_GEMM:
#ifdef KNN_USE_BLAS
        scan_gemm(base, bnorm, n, id_base, query, qnorm, nq, d, heaps, work);
#endif
        break;
    }
}

// ---- exact refinement ----

void knn_refine(const float *base, int64_t id_base, const float *query, size_t nq, int d,
                topk_t *heaps)
{
    for (size_t q = 0; q < nq; q++)
    {
        const float *x = query + q * (size_t)d;
        topk_t *h = &heaps[q];
        for (int c = 0; c < h->size; c++)
        {
            const float *y = base + (size_t)(h->a[c].id - id_base) * d;
            double s = 0.0;
            for (int j = 0; j < d; j++)
            {
                double t = (double)x[j] - (double)y[j];
                s += t * t;
            }
            h->a[c].dist = (float)s;
        }
        // distances changed: rebuild heap, then sort
        for (int i = h->size / 2 - 1; i >= 0; i--)
            topk_sift_down(h->a, h->size, i);
        topk_sort(h);
    }
}