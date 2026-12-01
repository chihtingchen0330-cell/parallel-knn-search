# Parallel Exact k-NN Vector Search (MPI · OpenMP · CUDA)

[![tests](https://github.com/chihtingchen0330-cell/parallel-knn-search/actions/workflows/ci.yml/badge.svg)](https://github.com/chihtingchen0330-cell/parallel-knn-search/actions/workflows/ci.yml)

CSCI 596 final project, Fall 2026 · Chih-Ting Chen

Exact (brute-force) top-k nearest-neighbor search over large vector datasets,
parallelized step by step from an optimized serial kernel to hybrid
MPI + OpenMP and GPU versions, with scaling analysis on USC CARC.

## Motivation

I previously built a RAG pipeline on top of a vector database, where vector
search was a black box. This project explores how exact k-NN search works at a
lower level and how to make it fast through parallelization.

Vector databases usually rely on approximate indexes for speed, which can miss
the true nearest neighbors. Exact search always returns the correct answer and
is the ground truth used to evaluate approximate methods, but its cost grows
linearly with the dataset. Tree-style space-partitioning indexes do not rescue
it in high dimensions: they degrade to a linear scan (Weber et al., 1998), much
as linked-list cells in molecular dynamics lose their advantage beyond 3D. So
the path to fast exact search is parallelism.

## Roadmap

- [ ] Common library (vector I/O, top-k heap), synthetic data with exact ground truth, recall checker
- [ ] Optimized serial: norm decomposition, cache blocking, SIMD, BLAS GEMM; roofline analysis
- [ ] OpenMP: query-parallel vs database-parallel strategies, thread affinity
- [ ] MPI: sharded database, MPI-IO, top-k merge (gather vs custom reduction)
- [ ] Hybrid MPI + OpenMP with communication/computation overlap
- [ ] CUDA kernel and multi-GPU (MPI + CUDA)
- [ ] Strong/weak scaling experiments on CARC
- [ ] Comparison with FAISS (exact throughput, HNSW recall)

## Repository layout

```
src/common/     shared code: vector I/O, top-k heap, distance kernels
src/knn_*.c     one file per implementation
data/           dataset generation / download scripts (data itself is not committed)
tools/          recall evaluation
tests/          correctness tests
scripts/        Slurm job scripts for CARC
analysis/       plotting
docs/           references and design notes
```

## References

1. P. Lewis et al., "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks," NeurIPS 2020.
2. R. Weber, H.-J. Schek, S. Blott, "A Quantitative Analysis and Performance Study for Similarity-Search Methods in High-Dimensional Spaces," VLDB 1998.
3. J. Johnson, M. Douze, H. Jégou, "Billion-Scale Similarity Search with GPUs," IEEE Trans. Big Data 7(3), 2019.
