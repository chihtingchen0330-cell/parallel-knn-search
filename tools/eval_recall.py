import argparse
import sys

import numpy as np


def read_ivecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    return raw.reshape(-1, d + 1)[:, 1:]


def open_fvecs(path):
    # memory-mapped, so a 1M-vector file is not loaded all at once
    d = int(np.fromfile(path, dtype=np.int32, count=1)[0])
    return np.memmap(path, dtype=np.float32, mode="r").reshape(-1, d + 1)[:, 1:]


def sqdist(base, x, ids):
    diff = base[ids].astype(np.float64) - x.astype(np.float64)
    return (diff * diff).sum(1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("groundtruth")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--min-recall", type=float,
                   default=0.0, help="fail if below this")
    p.add_argument("--base", help="base .fvecs, enables distance-based recall")
    p.add_argument("--query", help="query .fvecs, needed with --base")
    a = p.parse_args()

    res = read_ivecs(a.result)
    gt = read_ivecs(a.groundtruth)
    k = a.k or res.shape[1]
    if k > res.shape[1] or k > gt.shape[1]:
        sys.exit(f"k={k} is larger than result or ground truth width")
    nq = res.shape[0]
    gt = gt[:nq]

    hits = [len(set(res[i, :k]) & set(gt[i, :k])) for i in range(nq)]
    recall = sum(hits) / (nq * k)
    exact = sum(h == k for h in hits)
    print(
        f"recall@{k} (by id)       = {recall:.6f}  ({exact}/{nq} queries exact)")

    if a.base:
        if not a.query:
            sys.exit("--base needs --query")
        base, query = open_fvecs(a.base), open_fvecs(a.query)
        dhits, ties = 0, 0
        for i in range(nq):
            if hits[i] == k:
                dhits += k
                continue
            kth = sqdist(base, query[i], gt[i, k - 1:k])[0]
            d_res = sqdist(base, query[i], res[i, :k])
            ok = int((d_res <= kth * (1 + 1e-9)).sum())
            dhits += ok
            ties += ok == k
        recall = dhits / (nq * k)
        print(f"recall@{k} (by distance) = {recall:.6f}  "
              f"({ties} of {nq - exact} id mismatches are ties at the k-th distance)")

    if recall < a.min_recall:
        print(f"FAIL: recall below {a.min_recall}")
        sys.exit(1)


if __name__ == "__main__":
    main()
