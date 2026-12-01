// cli.h - command-line options and result output shared by all versions
#ifndef KNN_CLI_H
#define KNN_CLI_H

#include <stddef.h>

typedef struct
{
    const char *base_path;
    const char *query_path;
    const char *out_path; // optional: save result ids
    int k;
    size_t nq_limit; // 0 = use all queries
} knn_args_t;

void knn_parse_args(int argc, char **argv, knn_args_t *a);

typedef struct
{
    const char *impl;
    size_t n, nq;
    int d, k;
    int procs, threads;
    double t_load, t_search, t_comm; // seconds
} knn_report_t;

// prints one "RESULT ..." line; flops counted as 3*d per distance
void knn_print_report(const knn_report_t *r);

#endif