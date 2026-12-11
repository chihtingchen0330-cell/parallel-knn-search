import matplotlib.pyplot as plt
import argparse
import csv
import os
from collections import defaultdict
from statistics import median

import matplotlib

matplotlib.use("Agg")

# colors and inks (fixed order: series 1 = blue, series 2 = orange)
BLUE, ORANGE = "#257de0", "#f47230"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
NEUTRAL = "#9c9c9c"  # single non-categorical series

plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "axes.axisbelow": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "legend.frameon": False, "figure.dpi": 150,
})


def load(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def med(rows, key, **where):
    # median of `key` over repeated runs matching all conditions
    vals = [float(r[key]) for r in rows if all(r.get(k) == str(v)
                                               for k, v in where.items())]
    return median(vals) if vals else None


def workers(r):
    return int(r["procs"]) * int(r["threads"])


def plot_kernels(rows, out):
    names = ["naive", "blocked", "gemm"]
    times = [med(rows, "t_search", impl="serial", method=m) for m in names]
    if None in times:
        return
    fig, ax = plt.subplots(figsize=(6, 2.6))
    y = range(len(names))[::-1]
    ax.barh(list(y), times, color=BLUE, height=0.55)
    for yi, t in zip(y, times):
        ax.text(
            t, yi, f"  {t:.2f} s  ({times[0] / t:.1f}x)", va="center", color=INK)
    ax.set_yticks(list(y), names)
    ax.set_xlabel("search time (s), single core")
    ax.set_xlim(0, times[0] * 1.45)
    ax.grid(axis="y", visible=False)
    ax.set_title("Serial kernels", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def scaling_series(rows, impl):
    # speedup vs number of workers, relative to the 1-worker run of the same impl
    by_w = defaultdict(list)
    for r in rows:
        if r["impl"] == impl and r["method"] == "gemm":
            by_w[workers(r)].append(float(r["t_search"]))
    if 1 not in by_w:
        return [], []
    base = median(by_w[1])
    ws = sorted(by_w)
    return ws, [base / median(by_w[w]) for w in ws]


def plot_scaling(rows, out):
    impls = ("omp_query", "omp_db", "mpi_gather", "mpi_reduce")
    if not any(len(scaling_series(rows, i)[0]) > 1 for i in impls):
        return
    panels = [("OpenMP threads", [("omp_query", "query-parallel"), ("omp_db", "database-parallel")]),
              ("MPI ranks", [("mpi_gather", "gather merge"), ("mpi_reduce", "reduce merge")])]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    all_ends = []
    for ax, (xlabel, series) in zip(axes, panels):
        wmax, ends = 1, []
        for (impl, label), color in zip(series, [BLUE, ORANGE]):
            ws, sp = scaling_series(rows, impl)
            if not ws:
                continue
            wmax = max(wmax, ws[-1])
            ax.plot(ws, sp, "-o", color=color, lw=2, ms=6, label=label,
                    markeredgecolor="white", markeredgewidth=1.5)
            ends.append((ws[-1], sp[-1]))
        all_ends.append((ax, ends))
        ax.plot([1, wmax], [1, wmax], "--", color=AXIS, lw=1.2, label="ideal")
        ax.set_xlabel(xlabel)
        ax.set_xticks(
            sorted({w for impl, _ in series for w in scaling_series(rows, impl)[0]}))
        ax.legend(loc="upper left")
    # end labels; push them apart if two lines finish close together (in axis units)
    lo, hi = axes[0].get_ylim()
    for ax, ends in all_ends:
        close = len(ends) == 2 and abs(
            ends[0][1] - ends[1][1]) < 0.06 * (hi - lo)
        for w, v in ends:
            dy = (7 if v >= max(e[1] for e in ends) else -7) if close else 0
            ax.annotate(f"{v:.1f}x", (w, v), xytext=(6, dy),
                        textcoords="offset points", va="center", color=INK)
    axes[0].set_ylabel("speedup")
    axes[0].set_title("Strong scaling (gemm kernel)", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_breakdown(rows, out):
    # left: local search time; right: merge time in ms (gather vs reduce)
    ps = sorted({int(r["procs"])
                for r in rows if r["impl"] in ("mpi_gather", "mpi_reduce")})
    if not ps:
        return
    search = [med(rows, "t_search", impl="mpi_reduce",
                  method="gemm", procs=p) for p in ps]
    merge = {impl: [med(rows, "t_comm", impl=impl, method="gemm", procs=p) for p in ps]
             for impl in ("mpi_gather", "mpi_reduce")}
    x = list(range(len(ps)))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 3.8))

    ax1.bar(x, search, color=NEUTRAL, width=0.6)
    for xi, s, c in zip(x, search, merge["mpi_reduce"]):
        if s is not None and c is not None:
            ax1.text(xi, s, f"{s:.3f} s\ncomm {100 * c / (s + c):.1f}%",
                     ha="center", va="bottom", color=INK2, fontsize=9)
    ax1.set_ylim(0, max(v for v in search if v) * 1.25)
    ax1.set_title("Local search time (s)", loc="left", color=INK)

    w = 0.36
    for off, (impl, label, color) in zip((-w / 2, w / 2), [("mpi_gather", "gather", BLUE),
                                                           ("mpi_reduce", "reduce", ORANGE)]):
        ms = [1000 * v if v is not None else 0 for v in merge[impl]]
        ax2.bar([xi + off for xi in x], ms, width=w, color=color, label=label,
                edgecolor="white", linewidth=2)
        for xi, v in zip(x, ms):
            ax2.text(xi + off, v, f"{v:.1f}", ha="center",
                     va="bottom", color=INK2, fontsize=9)
    top = max(1000 * v for vals in merge.values()
              for v in vals if v is not None)
    ax2.set_ylim(0, top * 1.25 if top > 0 else 1)
    ax2.set_title("Merge / communication time (ms)", loc="left", color=INK)
    ax2.legend(loc="upper left")

    for ax in (ax1, ax2):
        ax.set_xticks(x, [str(p) for p in ps])
        ax.set_xlabel("MPI ranks")
        ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def plot_batch(rows, out):
    # throughput vs batch size (queries per call): GPU vs multi-core CPU
    series = [("cuda", "GPU", BLUE), ("omp_db", "CPU", ORANGE)]
    if not any(r["impl"] == "cuda" for r in rows):
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    for impl, name, color in series:
        nqs = sorted({int(r["nq"]) for r in rows if r["impl"] == impl})
        if not nqs:
            continue
        threads = next(r["threads"] for r in rows if r["impl"] == impl)
        label = f"{name} ({threads} threads)" if impl != "cuda" else name
        qps = [n / med(rows, "t_search", impl=impl, nq=n) for n in nqs]
        ax.plot(nqs, qps, "-o", color=color, lw=2, ms=6, label=label,
                markeredgecolor="white", markeredgewidth=1.5)
        ax.annotate(f"{qps[-1]:,.0f}", (nqs[-1], qps[-1]), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK)
    ax.set_xscale("log")
    ax.set_yscale("log")
    xs = sorted({int(r["nq"])
                for r in rows if r["impl"] in ("cuda", "omp_db")})
    ax.set_xticks(xs, [f"{x:,}" for x in xs])
    ax.minorticks_off()
    ax.set_xlabel("queries per batch")
    ax.set_ylabel("queries / s (log)")
    ax.legend(loc="upper left")
    ax.set_title("Throughput vs batch size", loc="left", color=INK)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("csv")
    p.add_argument("--prefix", default="local")
    p.add_argument("--outdir", default="figs")
    a = p.parse_args()

    rows = load(a.csv)
    os.makedirs(a.outdir, exist_ok=True)
    plot_kernels(rows, f"{a.outdir}/{a.prefix}_kernels.png")
    plot_scaling(rows, f"{a.outdir}/{a.prefix}_scaling.png")
    plot_breakdown(rows, f"{a.outdir}/{a.prefix}_mpi_breakdown.png")
    plot_batch(rows, f"{a.outdir}/{a.prefix}_batch.png")
    print(f"figures written to {a.outdir}/")


if __name__ == "__main__":
    main()
