#include <stdio.h>
#include <stdlib.h>

#include "common/cli.h"
#include "common/kernels.h"
#include "common/timer.h"
#include "common/topk.h"
#include "common/vecio.h"

int main(int argc, char **argv)
{
    knn_args_t args;
    knn_parse_args(argc, argv, &args);
    knn_blas_single_thread();
    int m = knn_method_parse(args.method);
    if (m < 0)
    {
        fprintf(stderr, "unknown method '%s'\n", args.method);
        return 1;
    }

    // load data
    double t0 = wall_time();
    size_t n, nq;
    int d, dq;
    float *base = fvecs_read(args.base_path, &n, &d);
    float *query = fvecs_read_range(args.query_path, 0, args.nq_limit, &nq, &dq);
    if (!base || !query)
        return 1;
    if (d != dq)
    {
        fprintf(stderr, "dimension mismatch: %d vs %d\n", d, dq);
        return 1;
    }
    if ((size_t)args.k > n)
    {
        fprintf(stderr, "k is larger than database\n");
        return 1;
    }
    double t_load = wall_time() - t0;

    const int k = args.k;
    // naive computes exact distances, so no extra candidates needed
    const int kc = (m == KNN_NAIVE) ? k : knn_candidates(k, n);

    knn_pair_t *pairs = malloc(nq * (size_t)kc * sizeof *pairs);
    topk_t *heaps = malloc(nq * sizeof *heaps);
    float *work = malloc(knn_work_size(m) * sizeof *work);
    float *bnorm = malloc(n * sizeof *bnorm);
    float *qnorm = malloc(nq * sizeof *qnorm);
    int32_t *ids = malloc(nq * (size_t)k * sizeof *ids);
    if (!pairs || !heaps || !work || !bnorm || !qnorm || !ids)
    {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    for (size_t q = 0; q < nq; q++)
        topk_init(&heaps[q], pairs + q * kc, kc);

    // index build: database norms, computed once
    t0 = wall_time();
    if (m != KNN_NAIVE)
        knn_norms(base, n, d, bnorm);
    double t_index = wall_time() - t0;

    // search
    t0 = wall_time();
    if (m != KNN_NAIVE)
        knn_norms(query, nq, d, qnorm);
    knn_scan(m, base, bnorm, n, 0, query, qnorm, nq, d, heaps, work);
    knn_refine(base, 0, query, nq, d, heaps);
    for (size_t q = 0; q < nq; q++)
        for (int j = 0; j < k; j++)
            ids[q * k + j] = heaps[q].a[j].id;
    double t_search = wall_time() - t0;

    if (args.out_path && ivecs_write(args.out_path, ids, nq, k) != 0)
        return 1;

    knn_report_t r = {"serial", knn_method_name(m), n, nq, d, k, 1, 1, t_load, t_search, 0.0, t_index};

    knn_print_report(&r);

    free(base);
    free(query);
    free(pairs);
    free(heaps);
    free(work);
    free(bnorm);
    free(qnorm);
    free(ids);
    return 0;
}