// knn_serial_naive.c - brute-force exact k-NN
#include <stdio.h>
#include <stdlib.h>

#include "common/cli.h"
#include "common/timer.h"
#include "common/topk.h"
#include "common/vecio.h"

// squared L2 distance
static float l2sq(const float *x, const float *y, int d)
{
    float s = 0.0f;
    for (int j = 0; j < d; j++)
    {
        float t = x[j] - y[j];
        s += t * t;
    }
    return s;
}

int main(int argc, char **argv)
{
    knn_args_t args;
    knn_parse_args(argc, argv, &args);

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
    int32_t *ids = malloc(nq * (size_t)k * sizeof *ids);
    knn_pair_t *heap_mem = malloc((size_t)k * sizeof *heap_mem);

    // search: for each query, scan all vectors and keep top-k
    t0 = wall_time();
    for (size_t q = 0; q < nq; q++)
    {
        const float *x = query + q * (size_t)d;
        topk_t h;
        topk_init(&h, heap_mem, k);
        for (size_t i = 0; i < n; i++)
        {
            float dist = l2sq(x, base + i * (size_t)d, d);
            if (dist <= topk_threshold(&h))
                topk_push(&h, dist, (int32_t)i);
        }
        topk_sort(&h);
        for (int j = 0; j < k; j++)
            ids[q * k + j] = h.a[j].id;
    }
    double t_search = wall_time() - t0;

    if (args.out_path && ivecs_write(args.out_path, ids, nq, k) != 0)
        return 1;

    knn_report_t r = {"serial_naive", n, nq, d, k, 1, 1, t_load, t_search, 0.0};
    knn_print_report(&r);

    free(base);
    free(query);
    free(ids);
    free(heap_mem);
    return 0;
}