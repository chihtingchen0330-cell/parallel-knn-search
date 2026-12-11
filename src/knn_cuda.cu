// knn_cuda.cu - exact k-NN on one GPU
// cuBLAS computes dot products, a custom kernel picks the top-k,
// and the CPU refines the final results. Supports k <= 32.
// Set KNN_NO_SPLIT=1 to disable splitting small batches across blocks (for comparison).
#include <cfloat>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cublas_v2.h>
#include <cuda_runtime.h>

#include "common/cli.h"
#include "common/kernels.h"
#include "common/timer.h"
#include "common/topk.h"
#include "common/vecio.h"

#define MAXKC 64                   // max candidates per query on the GPU
#define THREADS 64                 // threads per select block
#define QB 1024                    // queries per tile
#define IPBUF ((size_t)QB * 32768) // floats in the dot-product buffer (128 MB)
#define SMAX 128                   // max blocks per query

#define CUDA_CHECK(x)                                                                               \
    do                                                                                              \
    {                                                                                               \
        cudaError_t e = (x);                                                                        \
        if (e != cudaSuccess)                                                                       \
        {                                                                                           \
            fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e), __FILE__, __LINE__); \
            exit(1);                                                                                \
        }                                                                                           \
    } while (0)
#define CUBLAS_CHECK(x)                                                                \
    do                                                                                 \
    {                                                                                  \
        cublasStatus_t s = (x);                                                        \
        if (s != CUBLAS_STATUS_SUCCESS)                                                \
        {                                                                              \
            fprintf(stderr, "cuBLAS error %d at %s:%d\n", (int)s, __FILE__, __LINE__); \
            exit(1);                                                                   \
        }                                                                              \
    } while (0)

// same ordering as topk.h: by distance, ties by smaller id
__device__ __forceinline__ bool less_pair(knn_pair_t a, knn_pair_t b)
{
    return a.dist < b.dist || (a.dist == b.dist && a.id < b.id);
}

// insert p into a sorted ascending list of length kc (drops the last element)
__device__ __forceinline__ void insert_sorted(knn_pair_t *list, int kc, knn_pair_t p)
{
    if (!less_pair(p, list[kc - 1]))
        return;
    int j = kc - 1;
    while (j > 0 && less_pair(p, list[j - 1]))
    {
        list[j] = list[j - 1];
        j--;
    }
    list[j] = p;
}

// merge two sorted lists of length kc, keep the kc best in out
__device__ void merge_lists(const knn_pair_t *a, const knn_pair_t *b, knn_pair_t *out, int kc)
{
    knn_pair_t tmp[MAXKC];
    int i = 0, j = 0;
    for (int c = 0; c < kc; c++)
        tmp[c] = less_pair(b[j], a[i]) ? b[j++] : a[i++];
    for (int c = 0; c < kc; c++)
        out[c] = tmp[c];
}

// tree merge of blockDim.x sorted lists in shared memory; result ends up in sh[0..kc)
__device__ void tree_merge(knn_pair_t *sh, int kc)
{
    int t = threadIdx.x;
    for (int s = blockDim.x / 2; s > 0; s >>= 1)
    {
        if (t < s)
            merge_lists(sh + t * kc, sh + (t + s) * kc, sh + t * kc, kc);
        __syncthreads();
    }
}

__global__ void norms_kernel(const float *x, size_t n, int d, float *norms)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    const float *r = x + i * d;
    float s = 0.0f;
    for (int j = 0; j < d; j++)
        s += r[j] * r[j];
    norms[i] = s;
}

__global__ void init_lists(knn_pair_t *lists, size_t count)
{
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        lists[i] = knn_pair_t{FLT_MAX, INT_MAX};
}

// grid (qn, S): block (q, s) scans slice s of query q's row of dot products and keeps
// the best kc. S == 1: merge straight into the running list. S > 1: write a partial list.
__global__ void select_kernel(const float *ip, int ld, int nb, const float *bnorm,
                              const float *qnorm, int id0, knn_pair_t *running,
                              knn_pair_t *partial, int kc)
{
    extern __shared__ knn_pair_t sh[];
    int q = blockIdx.x, s = blockIdx.y, S = gridDim.y, t = threadIdx.x;
    int lo = (int)((long long)nb * s / S), hi = (int)((long long)nb * (s + 1) / S);
    const float *row = ip + (size_t)q * ld;
    float qn = qnorm[q];
    // kc-th best so far from earlier chunks: anything not better can be skipped
    knn_pair_t thr = running[(size_t)q * kc + kc - 1];

    // 1. each thread keeps its own sorted top-kc over a strided part of the slice
    knn_pair_t loc[MAXKC];
    for (int c = 0; c < kc; c++)
        loc[c] = knn_pair_t{FLT_MAX, INT_MAX};
    for (int i = lo + t; i < hi; i += blockDim.x)
    {
        knn_pair_t p{qn + bnorm[i] - 2.0f * row[i], id0 + i};
        if (less_pair(p, thr))
            insert_sorted(loc, kc, p);
    }
    for (int c = 0; c < kc; c++)
        sh[t * kc + c] = loc[c];
    __syncthreads();

    // 2. combine the threads' lists
    tree_merge(sh, kc);

    // 3. publish the block's result
    if (t == 0)
    {
        if (S == 1)
        {
            merge_lists(sh, running + (size_t)q * kc, running + (size_t)q * kc, kc);
        }
        else
        {
            knn_pair_t *out = partial + ((size_t)q * S + s) * kc;
            for (int c = 0; c < kc; c++)
                out[c] = sh[c];
        }
    }
}

// one block per query with S threads: merge the S partial lists, then into the running list
__global__ void merge_partials(const knn_pair_t *partial, knn_pair_t *running, int kc)
{
    extern __shared__ knn_pair_t sh[]; // S * kc pairs
    int q = blockIdx.x, t = threadIdx.x, S = blockDim.x;
    const knn_pair_t *src = partial + ((size_t)q * S + t) * kc;
    for (int c = 0; c < kc; c++)
        sh[t * kc + c] = src[c];
    __syncthreads();
    tree_merge(sh, kc);
    if (t == 0)
        merge_lists(sh, running + (size_t)q * kc, running + (size_t)q * kc, kc);
}

int main(int argc, char **argv)
{
    knn_args_t args;
    knn_parse_args(argc, argv, &args);
    knn_blas_single_thread(); // CPU BLAS is not used here, but keep the CPU side single-threaded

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
    const int k = args.k;
    const int kc = knn_candidates(k, n);
    if (kc > MAXKC)
    {
        fprintf(stderr, "knn_cuda supports k <= %d\n", MAXKC / 2);
        return 1;
    }
    if (n > INT_MAX)
    {
        fprintf(stderr, "database too large for int32 ids\n");
        return 1;
    }
    double t_load = wall_time() - t0;

    int dev;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    fprintf(stderr, "GPU: %s (%d SMs)\n", prop.name, prop.multiProcessorCount);

    // largest power-of-two split whose merge still fits in 48 KB of shared memory
    int smax = 1;
    while (smax * 2 <= SMAX && (size_t)smax * 2 * kc * sizeof(knn_pair_t) <= 48 * 1024)
        smax *= 2;

    cublasHandle_t handle;
    CUBLAS_CHECK(cublasCreate(&handle));

    // ---- index build: database to GPU + norms ----
    float *d_base, *d_bnorm;
    CUDA_CHECK(cudaDeviceSynchronize());
    t0 = wall_time();
    CUDA_CHECK(cudaMalloc(&d_base, n * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_bnorm, n * sizeof(float)));
    CUDA_CHECK(cudaMemcpy(d_base, base, n * d * sizeof(float), cudaMemcpyHostToDevice));
    norms_kernel<<<(n + 255) / 256, 256>>>(d_base, n, d, d_bnorm);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    double t_index = wall_time() - t0;

    // ---- search ----
    float *d_query, *d_qnorm, *d_ip;
    knn_pair_t *d_lists, *d_partial;
    CUDA_CHECK(cudaMalloc(&d_query, nq * d * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_qnorm, nq * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ip, IPBUF * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_lists, nq * kc * sizeof(knn_pair_t)));
    CUDA_CHECK(cudaMalloc(&d_partial, (size_t)QB * smax * kc * sizeof(knn_pair_t)));
    knn_pair_t *pairs = (knn_pair_t *)malloc(nq * kc * sizeof(knn_pair_t));
    topk_t *heaps = (topk_t *)malloc(nq * sizeof(topk_t));
    int32_t *ids = (int32_t *)malloc(nq * k * sizeof(int32_t));
    size_t shmem = (size_t)THREADS * kc * sizeof(knn_pair_t);

    const bool split = getenv("KNN_NO_SPLIT") == NULL;
    const float one = 1.0f, zero = 0.0f;

    // one full search on the GPU: copy queries, norms, then gemm + select per tile
    auto gpu_search = [&]()
    {
        CUDA_CHECK(cudaMemcpy(d_query, query, nq * d * sizeof(float), cudaMemcpyHostToDevice));
        norms_kernel<<<(nq + 255) / 256, 256>>>(d_query, nq, d, d_qnorm);
        init_lists<<<(nq * kc + 255) / 256, 256>>>(d_lists, nq * kc);
        for (size_t q0 = 0; q0 < nq; q0 += QB)
        {
            int qn = (int)(nq - q0 < QB ? nq - q0 : QB);
            // small batch: split each query over S blocks and use bigger database chunks
            int S = 1;
            size_t chunk = (size_t)32768 < n ? (size_t)32768 : n;
            if (split)
            {
                while (S < smax && (long long)S * qn < 4LL * prop.multiProcessorCount)
                    S *= 2;
                chunk = IPBUF / qn < n ? IPBUF / qn : n;
            }
            for (size_t i0 = 0; i0 < n; i0 += chunk)
            {
                int nb = (int)(n - i0 < chunk ? n - i0 : chunk);
                // row-major ip (qn x nb) = Q (qn x d) * B^T, written as column-major B^T * Q
                CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, nb, qn, d, &one,
                                         d_base + i0 * d, d, d_query + q0 * d, d, &zero, d_ip, nb));
                dim3 grid(qn, S);
                select_kernel<<<grid, THREADS, shmem>>>(d_ip, nb, nb, d_bnorm + i0, d_qnorm + q0,
                                                        (int)i0, d_lists + q0 * kc, d_partial, kc);
                CUDA_CHECK(cudaGetLastError());
                if (S > 1)
                {
                    merge_partials<<<qn, S, (size_t)S * kc * sizeof(knn_pair_t)>>>(
                        d_partial, d_lists + q0 * kc, kc);
                    CUDA_CHECK(cudaGetLastError());
                }
            }
        }
        CUDA_CHECK(cudaMemcpy(pairs, d_lists, nq * kc * sizeof(knn_pair_t), cudaMemcpyDeviceToHost));
    };

    // warm-up: the first run pays one-time costs (kernel loading, cuBLAS setup)
    gpu_search();
    t0 = wall_time();
    gpu_search();

    // exact refinement on the CPU, same code as every other version
    for (size_t q = 0; q < nq; q++)
    {
        topk_init(&heaps[q], pairs + q * kc, kc);
        heaps[q].size = kc;
    }
    knn_refine(base, 0, query, nq, d, heaps);
    for (size_t q = 0; q < nq; q++)
        for (int j = 0; j < k; j++)
            ids[q * k + j] = heaps[q].a[j].id;
    double t_search = wall_time() - t0;

    if (args.out_path && ivecs_write(args.out_path, ids, nq, k) != 0)
        return 1;

    knn_report_t r = {"cuda", "gemm", n, nq, d, k, 1, 1, t_load, t_search, 0.0, t_index};
    knn_print_report(&r);

    cublasDestroy(handle);
    cudaFree(d_base);
    cudaFree(d_bnorm);
    cudaFree(d_query);
    cudaFree(d_qnorm);
    cudaFree(d_ip);
    cudaFree(d_lists);
    cudaFree(d_partial);
    free(base);
    free(query);
    free(pairs);
    free(heaps);
    free(ids);
    return 0;
}