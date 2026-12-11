# Parallel Exact k-NN Vector Search (MPI · OpenMP · CUDA)

[![tests](https://github.com/chihtingchen0330-cell/parallel-knn-search/actions/workflows/ci.yml/badge.svg)](https://github.com/chihtingchen0330-cell/parallel-knn-search/actions/workflows/ci.yml)

CSCI 596 final project, Fall 2026 · Chih-Ting Chen

Finding the top-k most similar vectors in a large dataset, using OpenMP, MPI, and CUDA.

## Overview

I started from a plain brute-force search and made it faster one step at a time:

1. **Serial**: rewrote the distance computation so most of the work becomes a matrix multiply, then used cache blocking and BLAS GEMM.
2. **OpenMP**: split the work across threads, either by queries or by the database.
3. **MPI**: each process holds one part of the database, and the partial top-k results are merged at the end.
4. **Hybrid**: MPI across processes and OpenMP inside each one.
5. **CUDA**: cuBLAS for the matrix multiply and my own kernel to pick the top-k.

Every version returns the same exact answer, checked on the SIFT1M benchmark (1 million vectors). I ran the scaling experiments on USC CARC.

I also compared exact search with an approximate method, FAISS HNSW. Approximate search is about 13× faster at 97% recall, but as recall gets close to 100%, the advantage shrinks to under 2×.

![Exact vs approximate search](figs/mac_faiss.png)

## Results

All numbers are medians of 3 runs on SIFT1M (1 million vectors, 128 dimensions, k = 10).

### Single core

![Serial kernels](figs/mac_kernels.png)

Turning the distance computation into a matrix multiply (BLAS GEMM) made single-core search 8.7× faster than the plain loop (Apple M-series laptop).

### One CARC node, up to 32 cores

![Strong scaling on CARC](figs/carc_scaling.png)

Database-parallel OpenMP and MPI both reach about 22× on 32 cores. Query-parallel OpenMP stops at 15×: 1,000 queries in chunks of 64 give only 16 chunks, so half of the 32 threads have nothing to do.

Hybrid MPI + OpenMP (4 ranks × 8 threads) lands in between: 0.185 s, compared with 0.160 s for OpenMP and 0.204 s for MPI on 32 cores.

![MPI breakdown on one node](figs/carc_mpi_breakdown.png)

### Multiple nodes

![MPI across 1, 2, 4 nodes](figs/carc_multi_mpi_breakdown.png)

With 8 ranks per node and 10,000 queries, search time drops from 5.9 s on 1 node to 1.8 s on 4 nodes. Communication stays under 1% of the time, but the merge method matters as ranks grow: gathering all results on rank 0 takes 36 ms at 32 ranks, while the tree reduction takes 13 ms.

### GPU

![GPU vs CPU by batch size](figs/carc_a100_batch.png)

On an NVIDIA A100, large batches run at about 25,000 queries/s, around 11× an 8-core CPU. At first, a single query took 9.7 ms because only one thread block worked on it. Splitting each query across many blocks brought it down to 1.2 ms. For 1,000 or more queries both GPU versions run the same code, so the gap at 1,000 is run-to-run noise.

### Notes on measurement

- On CARC, OpenBLAS ignored the single-thread setting, so unpinned "serial" runs used about 7 cores. All scaling baselines use single-core runs pinned with `OMP_PLACES` or `--bind-to core`.
- GPU timings exclude one warm-up run, which pays one-time setup costs such as loading kernels.

## Future work

- Multi-GPU search (MPI + CUDA)
- Overlapping MPI communication with computation
- Datasets larger than GPU memory

## Motivation

In a previous RAG project, I used a vector database, but the search part was a black box to me. I wanted to understand how it works and how to make it fast.

Most vector databases use approximate search. It is fast, but it can miss the true nearest neighbors. Exact search always gives the right answer, but it has to compare the query with every vector in the dataset. Tree-based indexes don't help much in high dimensions (Weber et al., 1998), similar to how linked-list cells in our MD code stop helping beyond 3D. So the way to make exact search fast is parallel computing.

## Quick start

```bash
make            # build CPU versions (serial, OpenMP, MPI, hybrid)
make test       # verify every version against exact ground truth
make cuda       # build the GPU version (on a GPU node)

./data/download_sift.sh
./bin/knn_serial -m gemm -b data/sift/sift_base.fvecs -q data/sift/sift_query.fvecs -k 10 -n 1000
```

## Repository layout

```
src/common/     shared code: vector I/O, top-k heap, distance kernels
src/knn_*.c     one file per implementation (serial, omp, mpi); knn_cuda.cu for GPU
data/           dataset generation / download scripts (data itself is not committed)
tools/          recall evaluation, result parsing
tests/          correctness tests (run by `make test` and GitHub Actions)
scripts/        benchmark runners and Slurm job scripts for CARC
analysis/       plotting and FAISS comparison
figs/           result figures
```

## References

1. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS 2020.
2. R. Weber, H.-J. Schek, S. Blott, "A Quantitative Analysis and Performance Study for Similarity-Search Methods in High-Dimensional Spaces," VLDB 1998.
3. J. Johnson, M. Douze, H. Jégou, "Billion-Scale Similarity Search with GPUs," IEEE Trans. Big Data 7(3), 2019.