#include "cli.h"

#include <stdio.h>
#include <stdlib.h>
#include <unistd.h>

static void usage(const char *prog)
{
    fprintf(stderr,
            "usage: %s -b base.fvecs -q query.fvecs [-k K] [-m METHOD] [-n NQ] [-o out.ivecs]\n"
            "  -b  database vectors\n"
            "  -q  query vectors\n"
            "  -k  neighbors per query (default 10)\n"
            "  -m  kernel: naive | blocked | gemm (default blocked)\n"
            "  -s  parallel strategy: query | db (default query)\n"
            "  -r  mpi merge: gather | reduce (default reduce)\n"
            "  -n  use only the first NQ queries\n"
            "  -o  save result ids (.ivecs)\n",
            prog);
    exit(1);
}

void knn_parse_args(int argc, char **argv, knn_args_t *a)
{
    a->base_path = a->query_path = a->out_path = NULL;
    a->method = "blocked";
    a->strategy = "query";
    a->merge = "reduce";
    a->k = 10;
    a->nq_limit = 0;
    int c;
    while ((c = getopt(argc, argv, "b:q:k:m:n:o:r:s:h")) != -1)
    {
        switch (c)
        {
        case 'b':
            a->base_path = optarg;
            break;
        case 'q':
            a->query_path = optarg;
            break;
        case 'k':
            a->k = atoi(optarg);
            break;
        case 'm':
            a->method = optarg;
            break;
        case 's':
            a->strategy = optarg;
            break;
        case 'r':
            a->merge = optarg;
            break;
        case 'n':
            a->nq_limit = (size_t)atoll(optarg);
            break;
        case 'o':
            a->out_path = optarg;
            break;
        default:
            usage(argv[0]);
        }
    }
    if (!a->base_path || !a->query_path || a->k <= 0)
        usage(argv[0]);
}

void knn_print_report(const knn_report_t *r)
{
    double flops = 3.0 * r->d * (double)r->n * (double)r->nq;
    double gflops = r->t_search > 0 ? flops / r->t_search * 1e-9 : 0.0;
    double qps = r->t_search > 0 ? r->nq / r->t_search : 0.0;
    printf("RESULT impl=%s method=%s n=%zu d=%d nq=%zu k=%d procs=%d threads=%d "
           "t_load=%.6f t_index=%.6f t_search=%.6f t_comm=%.6f qps=%.2f gflops=%.3f\n",
           r->impl, r->method, r->n, r->d, r->nq, r->k, r->procs, r->threads,
           r->t_load, r->t_index, r->t_search, r->t_comm, qps, gflops);
}