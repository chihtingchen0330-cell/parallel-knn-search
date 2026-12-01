// knn_omp.c - shared-memory parallel exact k-NN (OpenMP)
//   -s query : threads split the queries, each scans the whole database
//   -s db    : threads split the database, each searches all queries, then merge
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "common/cli.h"
#include "common/kernels.h"
#include "common/timer.h"
#include "common/topk.h"
#include "common/vecio.h"

#define QCHUNK 64   // queries per task in query-parallel mode
#define NCHUNK 4096 // rows per task when computing norms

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
    int by_db;
    if (!strcmp(args.strategy, "query"))
        by_db = 0;
    else if (!strcmp(args.strategy, "db"))
        by_db = 1;
    else
    {
        fprintf(stderr, "unknown strategy '%s'\n", args.strategy);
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
    const int kc = (m == KNN_NAIVE) ? k : knn_candidates(k, n);
    const int T = omp_get_max_threads();

    knn_pair_t *pairs = malloc(nq * (size_t)kc * sizeof *pairs);
    topk_t *heaps = malloc(nq * sizeof *heaps);
    float *bnorm = malloc(n * sizeof *bnorm);
    float *qnorm = malloc(nq * sizeof *qnorm);
    int32_t *ids = malloc(nq * (size_t)k * sizeof *ids);
    if (!pairs || !heaps || !bnorm || !qnorm || !ids)
    {
        fprintf(stderr, "out of memory\n");
        return 1;
    }
    for (size_t q = 0; q < nq; q++)
        topk_init(&heaps[q], pairs + q * kc, kc);

    // index build: database norms in parallel, computed once
    t0 = wall_time();
    if (m != KNN_NAIVE)
    {
#pragma omp parallel for schedule(static)
        for (size_t s = 0; s < n; s += NCHUNK)
            knn_norms(base + s * d, n - s < NCHUNK ? n - s : NCHUNK, d, bnorm + s);
    }
    double t_index = wall_time() - t0;

    // search
    t0 = wall_time();
    if (m != KNN_NAIVE)
        knn_norms(query, nq, d, qnorm);

    if (!by_db)
    {
        // strategy A: each task = a chunk of queries vs the whole database
        size_t nchunks = (nq + QCHUNK - 1) / QCHUNK;
#pragma omp parallel
        {
            float *work = malloc(knn_work_size(m) * sizeof *work); // private per thread
#pragma omp for schedule(dynamic, 1)
            for (size_t c = 0; c < nchunks; c++)
            {
                size_t q0 = c * QCHUNK;
                size_t qn = nq - q0 < QCHUNK ? nq - q0 : QCHUNK;
                knn_scan(m, base, bnorm, n, 0, query + q0 * d, qnorm + q0, qn, d, heaps + q0, work);
            }
            free(work);
        }
    }
    else
    {
        // strategy B: each thread = one database slice vs all queries
        knn_pair_t *tpairs = malloc((size_t)T * nq * kc * sizeof *tpairs);
        topk_t *theaps = malloc((size_t)T * nq * sizeof *theaps);
        if (!tpairs || !theaps)
        {
            fprintf(stderr, "out of memory\n");
            return 1;
        }
        int used = T;

#pragma omp parallel
        {
            int t = omp_get_thread_num(), nt = omp_get_num_threads();
#pragma omp single
            used = nt;
            size_t lo = n * t / nt, hi = n * (t + 1) / nt;
            topk_t *my = theaps + (size_t)t * nq;
            for (size_t q = 0; q < nq; q++)
                topk_init(&my[q], tpairs + ((size_t)t * nq + q) * kc, kc);
            float *work = malloc(knn_work_size(m) * sizeof *work);
            knn_scan(m, base + lo * d, bnorm + lo, hi - lo, (int64_t)lo, query, qnorm, nq, d, my, work);
            free(work);
        }

        // merge: per query, combine the local top-kc of every thread
#pragma omp parallel for schedule(static)
        for (size_t q = 0; q < nq; q++)
        {
            for (int t = 0; t < used; t++)
            {
                topk_t *src = &theaps[(size_t)t * nq + q];
                for (int c = 0; c < src->size; c++)
                    if (src->a[c].dist <= topk_threshold(&heaps[q]))
                        topk_push(&heaps[q], src->a[c].dist, src->a[c].id);
            }
        }
        free(tpairs);
        free(theaps);
    }

    // exact refinement, in parallel over queries
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < nq; q++)
        knn_refine(base, 0, query + q * d, 1, d, &heaps[q]);

    for (size_t q = 0; q < nq; q++)
        for (int j = 0; j < k; j++)
            ids[q * k + j] = heaps[q].a[j].id;
    double t_search = wall_time() - t0;

    if (args.out_path && ivecs_write(args.out_path, ids, nq, k) != 0)
        return 1;

    knn_report_t r = {by_db ? "omp_db" : "omp_query", knn_method_name(m), n, nq, d, k,
                      1, T, t_load, t_search, 0.0, t_index};

    knn_print_report(&r);

    free(base);
    free(query);
    free(pairs);
    free(heaps);
    free(bnorm);
    free(qnorm);
    free(ids);
    return 0;
}