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

Every version returns the same exact answer, checked on the SIFT1M benchmark (1 million vectors). I'm now running scaling experiments on USC CARC.

I also compared exact search with an approximate method, FAISS HNSW. Approximate search is much faster if a few mistakes are OK, but as recall gets close to 100%, it is barely faster than exact search.

![Exact vs approximate search](figs/mac_faiss.png)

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

## Next steps

- Multi-node strong and weak scaling on CARC
- Multi-GPU search (MPI + CUDA)
- Splitting a single query across GPU blocks to reduce single-query latency
- Overlapping MPI communication with computation

## References

1. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS 2020.
2. R. Weber, H.-J. Schek, S. Blott, "A Quantitative Analysis and Performance Study for Similarity-Search Methods in High-Dimensional Spaces," VLDB 1998.
3. J. Johnson, M. Douze, H. Jégou, "Billion-Scale Similarity Search with GPUs," IEEE Trans. Big Data 7(3), 2019.