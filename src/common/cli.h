// cli.h - command-line options and result output shared by all versions
#ifndef KNN_CLI_H
#define KNN_CLI_H

#include <stddef.h>

#ifdef __cplusplus
extern "C"
{
#endif

    typedef struct
    {
        const char *base_path;
        const char *query_path;
        const char *out_path; // optional: save result ids
        const char *method;
        const char *strategy; // omp: query | db
        const char *merge;    // mpi: gather | reduce

        int k;
        size_t nq_limit; // 0 = use all queries
    } knn_args_t;

    void knn_parse_args(int argc, char **argv, knn_args_t *a);

    typedef struct
    {
        const char *impl;
        const char *method;
        size_t n, nq;
        int d, k;
        int procs, threads;
        double t_load, t_search, t_comm; // seconds
        double t_index;                  // database norms (index build, done once)
    } knn_report_t;

    void knn_print_report(const knn_report_t *r);

#endif

#ifdef __cplusplus
}
#endif