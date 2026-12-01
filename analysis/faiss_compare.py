# Compare our exact search with FAISS on the same data:
#   - FAISS IndexFlatL2: exact brute force (the industry baseline)
#   - FAISS HNSW: approximate graph index, swept over efSearch (speed vs recall)
#   - ours: knn_serial / knn_omp (gemm kernel), run as subprocesses
# Writes results/<prefix>_faiss.csv and figs/<prefix>_faiss.png
import matplotlib.pyplot as plt
import argparse
import csv
import os
import re
import subprocess
import time

import faiss
import numpy as np

import matplotlib

matplotlib.use("Agg")

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150,
})


def read_fvecs(path, n=None):
    d = int(np.fromfile(path, dtype=np.int32, count=1)[0])
    a = np.fromfile(path, dtype=np.float32, count=-
                    1 if n is None else n * (d + 1))
    return np.ascontiguousarray(a.reshape(-1, d + 1)[:, 1:])


def read_ivecs(path):
    a = np.fromfile(path, dtype=np.int32)
    return a.reshape(-1, a[0] + 1)[:, 1:]


def recall_by_distance(base, query, ids, gt, k):
    # a returned id is correct if its exact distance <= the true k-th distance (ties allowed)
    hits = 0
    for i in range(len(query)):
        x = query[i].astype(np.float64)
        kth = ((base[gt[i, k - 1]].astype(np.float64) - x) ** 2).sum()
        valid = ids[i, :k][ids[i, :k] >= 0]
        d = ((base[valid].astype(np.float64) - x) ** 2).sum(1)
        hits += int((d <= kth * (1 + 1e-9)).sum())
    return hits / (len(query) * k)


def timed_search(index, query, k, repeat=3):
    best = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        _, ids = index.search(query, k)
        t = time.perf_counter() - t0
        best = t if best is None or t < best else best
    return best, ids


def run_ours(data, nq, k, threads):
    # serial binary for 1 thread, OpenMP database-parallel otherwise
    if threads == 1:
        cmd = ["./bin/knn_serial", "-m", "gemm"]
    else:
        cmd = ["./bin/knn_omp", "-s", "db", "-m", "gemm"]
    if not os.path.exists(cmd[0]):
        return None
    cmd += ["-b", f"{data}_base.fvecs", "-q",
            f"{data}_query.fvecs", "-k", str(k), "-n", str(nq)]
    env = dict(os.environ, OMP_NUM_THREADS=str(threads))
    times = []
    for _ in range(3):
        out = subprocess.run(cmd, env=env, capture_output=True,
                             text=True, check=True).stdout
        times.append(float(re.search(r"t_search=(\S+)", out).group(1)))
    return min(times)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/sift/sift",
                   help="prefix of _base/_query/_groundtruth files")
    p.add_argument("--nq", type=int, default=1000)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--threads", type=int, nargs="+", default=[1, 4])
    p.add_argument("--hnsw-m", type=int, default=32)
    p.add_argument("--ef-construction", type=int, default=200)
    p.add_argument("--ef-search", type=int, nargs="+",
                   default=[16, 32, 64, 128, 256, 512])
    p.add_argument("--prefix", default="local")
    a = p.parse_args()

    base = read_fvecs(f"{a.data}_base.fvecs")
    query = read_fvecs(f"{a.data}_query.fvecs", a.nq)
    gt = read_ivecs(f"{a.data}_groundtruth.ivecs")[: len(query)]
    n, d = base.shape
    nq, k = len(query), a.k
    tmax = max(a.threads)
    print(f"data: n={n} d={d} nq={nq} k={k}")
    rows = []

    def add(impl, threads, t_search, recall, param="", t_build=0.0):
        rows.append(dict(impl=impl, threads=threads, param=param, t_search=f"{t_search:.6f}",
                         qps=f"{nq / t_search:.2f}", recall=f"{recall:.6f}", t_build=f"{t_build:.3f}"))
        print(f"{impl:12s} threads={threads:<3d} {param:8s} t_search={t_search:.4f}s "
              f"qps={nq / t_search:10.1f} recall@{k}={recall:.4f}")

    # exact: ours vs FAISS flat
    flat = faiss.IndexFlatL2(d)
    flat.add(base)
    for t in a.threads:
        ours = run_ours(a.data, nq, k, t)
        if ours is not None:
            # verified exact (recall 1.0) by tools/eval_recall.py
            add("ours_exact", t, ours, 1.0)
        faiss.omp_set_num_threads(t)
        ts, ids = timed_search(flat, query, k)
        add("faiss_flat", t, ts, recall_by_distance(base, query, ids, gt, k))

    # approximate: FAISS HNSW, built once with all threads
    faiss.omp_set_num_threads(tmax)
    hnsw = faiss.IndexHNSWFlat(d, a.hnsw_m)
    hnsw.hnsw.efConstruction = a.ef_construction
    print(
        f"building HNSW (M={a.hnsw_m}, efConstruction={a.ef_construction}) ...")
    t0 = time.perf_counter()
    hnsw.add(base)
    t_build = time.perf_counter() - t0
    print(f"  built in {t_build:.1f}s")
    for ef in a.ef_search:
        hnsw.hnsw.efSearch = ef
        ts, ids = timed_search(hnsw, query, k)
        add("faiss_hnsw", tmax, ts, recall_by_distance(
            base, query, ids, gt, k), f"ef={ef}", t_build)

    os.makedirs("results", exist_ok=True)
    out_csv = f"results/{a.prefix}_faiss.csv"
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {out_csv}")
    plot(rows, a.threads, tmax, k, n, f"figs/{a.prefix}_faiss.png")


def plot(rows, threads, tmax, k, n, out):
    def get(impl, t):
        return next((r for r in rows if r["impl"] == impl and r["threads"] == t), None)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(
        11, 4.2), gridspec_kw={"width_ratios": [1, 1.4]})

    # left: exact search throughput, ours vs FAISS flat
    x = np.arange(len(threads))
    w = 0.36
    for off, (impl, label, color) in zip((-w / 2, w / 2), [("ours_exact", "ours (gemm)", BLUE),
                                                           ("faiss_flat", "FAISS IndexFlatL2", AQUA)]):
        vals = [float(get(impl, t)["qps"]) if get(
            impl, t) else 0 for t in threads]
        ax1.bar(x + off, vals, width=w, color=color,
                label=label, edgecolor="white", linewidth=2)
        for xi, v in zip(x, vals):
            if v:
                ax1.text(xi + off, v, f"{v:.0f}", ha="center",
                         va="bottom", color=INK2, fontsize=9)
    top = max(float(r["qps"])
              for r in rows if r["impl"] in ("ours_exact", "faiss_flat"))
    ax1.set_ylim(0, top * 1.4)  # headroom for the legend
    ax1.set_xticks(x, [f"{t} thread" + ("s" if t > 1 else "")
                   for t in threads])
    ax1.set_ylabel("queries / s")
    ax1.grid(axis="x", visible=False)
    ax1.legend(loc="upper left")
    ax1.set_title("Exact search throughput", loc="left", color=INK)

    # right: recall vs speed, HNSW sweep against exact points
    h = [r for r in rows if r["impl"] == "faiss_hnsw"]
    rx, qy = [float(r["recall"]) for r in h], [float(r["qps"]) for r in h]
    ax2.plot(rx, qy, "-o", color=ORANGE, lw=2, ms=6, label=f"FAISS HNSW ({tmax} threads)",
             markeredgecolor="white", markeredgewidth=1.5)
    for r, xv, yv in zip(h, rx, qy):
        ax2.annotate(r["param"], (xv, yv), xytext=(0, 9), textcoords="offset points",
                     ha="center", color=INK2, fontsize=8)
    for impl, label, color, marker in [("ours_exact", f"ours, exact ({tmax} threads)", BLUE, "s"),
                                       ("faiss_flat", f"FAISS flat, exact ({tmax} threads)", AQUA, "D")]:
        r = get(impl, tmax)
        if r:
            ax2.plot([float(r["recall"])], [float(r["qps"])], marker, color=color, ms=9, label=label,
                     markeredgecolor="white", markeredgewidth=1.5, linestyle="none")
    ax2.set_yscale("log")
    allq = [float(r["qps"]) for r in rows if r["threads"]
            == tmax or r["impl"] == "faiss_hnsw"]
    ax2.set_ylim(min(allq) / 1.8, max(allq) * 1.8)
    ax2.set_xlim(min(rx + [1.0]) - 0.05, 1.03)
    ax2.set_xlabel(f"recall@{k}")
    ax2.set_ylabel("queries / s (log)")
    ax2.legend(loc="lower left")
    ax2.set_title(f"Speed vs accuracy (n = {n:,})", loc="left", color=INK)

    fig.tight_layout()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out)
    plt.close(fig)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
