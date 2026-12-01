# Generate synthetic vectors (base, query) and exact ground truth.
import argparse
import time

import numpy as np


def write_vecs(path, arr):
    # .fvecs (float32) or .ivecs (int32): each row = [d, x0, ..., x(d-1)]
    n, d = arr.shape
    dtype = np.float32 if path.endswith(".fvecs") else np.int32
    out = np.empty((n, d + 1), dtype=np.int32)
    out[:, 0] = d
    out[:, 1:] = arr.astype(dtype).view(np.int32)
    out.tofile(path)


def gaussian_mixture(rng, n, d, n_clusters, spread):
    # clustered data looks more like real embeddings than uniform noise
    centers = rng.standard_normal((n_clusters, d)).astype(np.float32)
    labels = rng.integers(0, n_clusters, size=n)
    return centers[labels] + spread * rng.standard_normal((n, d)).astype(np.float32)


def exact_knn(base, query, k, chunk=20000):
    # exact top-k by squared L2, in float64, chunk by chunk to save memory
    q = query.astype(np.float64)
    q_norm = (q * q).sum(1)[:, None]
    best_d = np.full((len(q), 0), np.inf)
    best_i = np.empty((len(q), 0), dtype=np.int64)
    for s in range(0, len(base), chunk):
        b = base[s:s + chunk].astype(np.float64)
        dist = q_norm + (b * b).sum(1)[None, :] - 2.0 * q @ b.T
        cand_d = np.concatenate([best_d, dist], axis=1)
        cand_i = np.concatenate([best_i, np.broadcast_to(
            np.arange(s, s + len(b)), dist.shape)], axis=1)
        kk = min(k, cand_d.shape[1])
        part = np.argpartition(cand_d, kk - 1, axis=1)[:, :kk]
        best_d = np.take_along_axis(cand_d, part, 1)
        best_i = np.take_along_axis(cand_i, part, 1)
    # sort by distance, ties by smaller id (same rule as topk.h)
    order = np.lexsort((best_i, best_d), axis=1)
    return np.take_along_axis(best_i, order, 1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=100_000, help="database size")
    p.add_argument("--nq", type=int, default=100, help="number of queries")
    p.add_argument("--d", type=int, default=128, help="dimension")
    p.add_argument("--k", type=int, default=100,
                   help="neighbors in ground truth")
    p.add_argument("--clusters", type=int, default=256)
    p.add_argument("--spread", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=596)
    p.add_argument("--no-gt", action="store_true",
                   help="skip ground truth (large runs)")
    p.add_argument("--out", required=True,
                   help="output prefix, e.g. data/syn100k")
    a = p.parse_args()

    rng = np.random.default_rng(a.seed)
    t = time.time()
    base = gaussian_mixture(rng, a.n, a.d, a.clusters, a.spread)
    query = gaussian_mixture(rng, a.nq, a.d, a.clusters, a.spread)
    write_vecs(f"{a.out}_base.fvecs", base)
    write_vecs(f"{a.out}_query.fvecs", query)
    print(
        f"wrote base {base.shape} and query {query.shape} in {time.time() - t:.1f}s")

    if not a.no_gt:
        t = time.time()
        gt = exact_knn(base, query, min(a.k, a.n))
        write_vecs(f"{a.out}_groundtruth.ivecs", gt)
        print(f"wrote ground truth {gt.shape} in {time.time() - t:.1f}s")


if __name__ == "__main__":
    main()
