// knn_mpi.c - distributed exact k-NN (MPI, optional OpenMP inside each rank)
//   the database is split into P shards (one per rank), queries are broadcast,
//   each rank finds its local top-k, then results are merged on rank 0:
//   -r gather : rank 0 gathers P*k candidates per query and merges them
//   -r reduce : MPI_Reduce with a custom top-k merge operator (tree, log P steps)
// Built without -fopenmp -> knn_mpi, with -fopenmp -> knn_hybrid.
#include <float.h>
#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "common/cli.h"
#include "common/kernels.h"
#include "common/topk.h"
#include "common/vecio.h"

#define QCHUNK 64
#define NCHUNK 4096
#define PAD_ID INT32_MAX // filler when a shard has fewer than k vectors

static int g_k; // list length for the merge operator

// MPI_Op: merge two sorted top-k lists per query, keep the k best in inout
static void merge_topk(void *in, void *inout, int *len, MPI_Datatype *dt)
{
    (void)dt;
    knn_pair_t *a = in, *b = inout;
    knn_pair_t *tmp = malloc((size_t)g_k * sizeof *tmp);
    for (int q = 0; q < *len; q++)
    {
        knn_pair_t *x = a + (size_t)q * g_k, *y = b + (size_t)q * g_k;
        int i = 0, j = 0;
        for (int c = 0; c < g_k; c++)
            tmp[c] = pair_greater(y[j], x[i]) ? x[i++] : y[j++];
        memcpy(y, tmp, (size_t)g_k * sizeof *tmp);
    }
    free(tmp);
}

int main(int argc, char **argv)
{
    MPI_Init(&argc, &argv);
    int rank, P;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &P);

    knn_args_t args;
    knn_parse_args(argc, argv, &args);
    knn_blas_single_thread();
    int m = knn_method_parse(args.method);
    int use_reduce = !strcmp(args.merge, "reduce");
    if (m < 0 || (!use_reduce && strcmp(args.merge, "gather")))
    {
        if (rank == 0)
            fprintf(stderr, "bad -m or -r option\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
#ifdef _OPENMP
    const int T = omp_get_max_threads();
#else
    const int T = 1;
#endif

    // ---- load: each rank reads only its own database shard ----
    MPI_Barrier(MPI_COMM_WORLD);
    double t0 = MPI_Wtime();
    size_t n, nloc;
    int d;
    if (fvecs_info(args.base_path, &n, &d) != 0 || n < (size_t)P)
        MPI_Abort(MPI_COMM_WORLD, 1);
    size_t lo = n * rank / P, hi = n * (rank + 1) / P;
    float *base = fvecs_read_range(args.base_path, lo, hi - lo, &nloc, &d);
    if (!base)
        MPI_Abort(MPI_COMM_WORLD, 1);

    // queries: rank 0 reads, then broadcasts
    size_t nq = 0;
    int dq = 0;
    float *query = NULL;
    if (rank == 0)
    {
        query = fvecs_read_range(args.query_path, 0, args.nq_limit, &nq, &dq);
        if (!query || dq != d)
            MPI_Abort(MPI_COMM_WORLD, 1);
    }
    unsigned long long nq_bc = nq;
    MPI_Bcast(&nq_bc, 1, MPI_UNSIGNED_LONG_LONG, 0, MPI_COMM_WORLD);
    nq = nq_bc;
    if (rank != 0)
        query = malloc(nq * (size_t)d * sizeof *query);
    MPI_Bcast(query, (int)(nq * d), MPI_FLOAT, 0, MPI_COMM_WORLD);
    double t_load = MPI_Wtime() - t0;

    const int k = args.k;
    if ((size_t)k > n)
        MPI_Abort(MPI_COMM_WORLD, 1);
    const int kc = (m == KNN_NAIVE) ? k : knn_candidates(k, nloc);

    knn_pair_t *pairs = malloc(nq * (size_t)kc * sizeof *pairs);
    topk_t *heaps = malloc(nq * sizeof *heaps);
    float *bnorm = malloc(nloc * sizeof *bnorm);
    float *qnorm = malloc(nq * sizeof *qnorm);
    knn_pair_t *local = malloc(nq * (size_t)k * sizeof *local);
    for (size_t q = 0; q < nq; q++)
        topk_init(&heaps[q], pairs + q * kc, kc);

    // ---- index build: norms of the local shard ----
    MPI_Barrier(MPI_COMM_WORLD);
    t0 = MPI_Wtime();
    if (m != KNN_NAIVE)
    {
#pragma omp parallel for schedule(static)
        for (size_t s = 0; s < nloc; s += NCHUNK)
            knn_norms(base + s * d, nloc - s < NCHUNK ? nloc - s : NCHUNK, d, bnorm + s);
    }
    double t_index = MPI_Wtime() - t0;

    // ---- local search on this shard ----
    MPI_Barrier(MPI_COMM_WORLD);
    t0 = MPI_Wtime();
    if (m != KNN_NAIVE)
        knn_norms(query, nq, d, qnorm);
    size_t nchunks = (nq + QCHUNK - 1) / QCHUNK;
#pragma omp parallel
    {
        float *work = malloc(knn_work_size(m) * sizeof *work);
#pragma omp for schedule(dynamic, 1)
        for (size_t c = 0; c < nchunks; c++)
        {
            size_t q0 = c * QCHUNK;
            size_t qn = nq - q0 < QCHUNK ? nq - q0 : QCHUNK;
            knn_scan(m, base, bnorm, nloc, (int64_t)lo, query + q0 * d, qnorm + q0, qn, d, heaps + q0, work);
        }
        free(work);
    }
#pragma omp parallel for schedule(static)
    for (size_t q = 0; q < nq; q++)
        knn_refine(base, (int64_t)lo, query + q * d, 1, d, &heaps[q]);

    // local sorted top-k per query (padded if the shard is tiny)
    for (size_t q = 0; q < nq; q++)
        for (int j = 0; j < k; j++)
            local[q * k + j] = j < heaps[q].size ? heaps[q].a[j] : (knn_pair_t){FLT_MAX, PAD_ID};
    double t_search = MPI_Wtime() - t0;

    // ---- merge across ranks ----
    MPI_Barrier(MPI_COMM_WORLD); // so load imbalance is not counted as communication
    t0 = MPI_Wtime();
    knn_pair_t *final = rank == 0 ? malloc(nq * (size_t)k * sizeof *final) : NULL;
    if (use_reduce)
    {
        MPI_Datatype list_t; // one query's k pairs
        MPI_Op op;
        MPI_Type_contiguous(k, MPI_FLOAT_INT, &list_t);
        MPI_Type_commit(&list_t);
        MPI_Op_create(merge_topk, 1, &op);
        g_k = k;
        MPI_Reduce(local, final, (int)nq, list_t, op, 0, MPI_COMM_WORLD);
        MPI_Op_free(&op);
        MPI_Type_free(&list_t);
    }
    else
    {
        knn_pair_t *all = rank == 0 ? malloc((size_t)P * nq * k * sizeof *all) : NULL;
        MPI_Gather(local, (int)(nq * k), MPI_FLOAT_INT, all, (int)(nq * k), MPI_FLOAT_INT, 0, MPI_COMM_WORLD);
        if (rank == 0)
        {
            for (size_t q = 0; q < nq; q++)
            {
                topk_t h;
                topk_init(&h, final + q * k, k);
                for (int p = 0; p < P; p++)
                    for (int j = 0; j < k; j++)
                    {
                        knn_pair_t c = all[((size_t)p * nq + q) * k + j];
                        if (c.dist <= topk_threshold(&h))
                            topk_push(&h, c.dist, c.id);
                    }
                topk_sort(&h);
            }
            free(all);
        }
    }
    double t_comm = MPI_Wtime() - t0;

    // report the slowest rank for each phase
    double tl[4] = {t_load, t_index, t_search, t_comm}, tmax[4];
    MPI_Reduce(tl, tmax, 4, MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD);

    if (rank == 0)
    {
        if (args.out_path)
        {
            int32_t *ids = malloc(nq * (size_t)k * sizeof *ids);
            for (size_t i = 0; i < nq * (size_t)k; i++)
                ids[i] = final[i].id;
            if (ivecs_write(args.out_path, ids, nq, k) != 0)
                MPI_Abort(MPI_COMM_WORLD, 1);
            free(ids);
        }
        const char *impl = T > 1 ? (use_reduce ? "hybrid_reduce" : "hybrid_gather")
                                 : (use_reduce ? "mpi_reduce" : "mpi_gather");
        knn_report_t r = {impl, knn_method_name(m), n, nq, d, k, P, T,
                          tmax[0], tmax[2], tmax[3], tmax[1]};
        knn_print_report(&r);
        free(final);
    }

    free(base);
    free(query);
    free(pairs);
    free(heaps);
    free(bnorm);
    free(qnorm);
    free(local);
    MPI_Finalize();
    return 0;
}