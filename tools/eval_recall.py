import argparse
import sys

import numpy as np


def read_ivecs(path):
    raw = np.fromfile(path, dtype=np.int32)
    d = raw[0]
    return raw.reshape(-1, d + 1)[:, 1:]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("result")
    p.add_argument("groundtruth")
    p.add_argument("--k", type=int, default=None)
    p.add_argument("--min-recall", type=float,
                   default=0.0, help="fail if below this")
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
    print(f"recall@{k} = {recall:.6f}  ({exact}/{nq} queries exact)")
    if recall < a.min_recall:
        print(f"FAIL: recall below {a.min_recall}")
        sys.exit(1)


if __name__ == "__main__":
    main()
