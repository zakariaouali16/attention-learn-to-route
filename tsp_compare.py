"""
Compare the pretrained attention model against classic TSP methods on the same instances.

Methods:
    Nearest Neighbor        greedy construction heuristic
    Farthest Insertion      classic insertion heuristic
    NN + 2-opt              construction + local search
    Attention (greedy)      pretrained model, one forward pass
    Attention (sample 1280) pretrained model, best of 1280 sampled tours
    OR-Tools (GLS)          Google OR-Tools with guided local search: near-optimal reference

Gap is measured against the best tour found by any method on each instance
(usually OR-Tools or attention sampling), so gap = how much longer than the best known tour.

Examples:
    python tsp_compare.py                          # n = 20, 50, 100; 50 instances each
    python tsp_compare.py --sizes 20 50 --n_instances 20 --ortools_time 1

Writes to results/comparison/:
    results.csv          every instance x method: length, time
    summary.csv          mean length, gap, time per size x method
    gap_by_method.png    bar chart of optimality gap
    time_vs_gap.png      speed / quality trade-off
    tours_n<size>.png    the same instance solved by each method
"""
import argparse
import csv
import os
import time

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import distance_matrix

from utils import load_model
from problems.tsp.tsp_baseline import run_insertion

torch.set_num_threads(max(1, os.cpu_count() or 1))


def tour_length(D, tour):
    return D[tour, np.roll(tour, -1)].sum()


def nearest_neighbor(D):
    n = len(D)
    visited = np.zeros(n, bool)
    tour = [0]
    visited[0] = True
    for _ in range(n - 1):
        d = np.where(visited, np.inf, D[tour[-1]])
        nxt = int(d.argmin())
        tour.append(nxt)
        visited[nxt] = True
    return tour


def two_opt(D, tour):
    """First-improvement 2-opt, vectorized per i."""
    tour = np.array(tour)
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 2):
            a, b = tour[i], tour[i + 1]
            js = np.arange(i + 2, n if i > 0 else n - 1)
            c, d = tour[js], tour[(js + 1) % n]
            delta = D[a, c] + D[b, d] - D[a, b] - D[c, d]
            k = delta.argmin()
            if delta[k] < -1e-10:
                j = js[k]
                tour[i + 1:j + 1] = tour[i + 1:j + 1][::-1]
                improved = True
    return tour.tolist()


def ortools_solve(D, seconds):
    from ortools.constraint_solver import pywrapcp, routing_enums_pb2
    scale = 1e6
    Di = np.round(D * scale).astype(np.int64)
    n = len(D)
    manager = pywrapcp.RoutingIndexManager(n, 1, 0)
    routing = pywrapcp.RoutingModel(manager)
    cb = routing.RegisterTransitCallback(
        lambda i, j: int(Di[manager.IndexToNode(i), manager.IndexToNode(j)]))
    routing.SetArcCostEvaluatorOfAllVehicles(cb)
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromMilliseconds(int(seconds * 1000))
    sol = routing.SolveWithParameters(params)
    idx, tour = routing.Start(0), []
    while not routing.IsEnd(idx):
        tour.append(manager.IndexToNode(idx))
        idx = sol.Value(routing.NextVar(idx))
    return tour


def attention_solve(model, coords, decode, width=1280):
    x = torch.tensor(coords, dtype=torch.float32)[None]
    with torch.no_grad():
        if decode == "greedy":
            model.set_decode_type("greedy")
            _, _, pi = model(x, return_pi=True)
        else:
            model.set_decode_type("sampling")
            pi, _ = model.sample_many(x, batch_rep=width, iter_rep=1)
    return pi[0].tolist()


# Order fixes the color/marker of each method in every chart
METHODS = ["Nearest Neighbor", "Farthest Insertion", "NN + 2-opt",
           "Attention (greedy)", "Attention (sample 1280)", "OR-Tools (GLS)"]


def run(sizes, n_instances, seed, ortools_time, out_dir):
    rows = []
    example = {}  # size -> (coords, {method: tour})
    for n in sizes:
        model, _ = load_model(os.path.join("pretrained", "tsp_{}".format(n)))
        model.eval()
        rng = np.random.RandomState(seed)
        instances = rng.uniform(size=(n_instances, n, 2))
        # warm-up so one-time import / init cost is not counted in the timings
        attention_solve(model, instances[0], "greedy")
        ortools_solve(distance_matrix(instances[0], instances[0]), 0.1)
        print("n = {}: {} instances".format(n, n_instances))
        for i, coords in enumerate(instances):
            D = distance_matrix(coords, coords)
            solvers = {
                "Nearest Neighbor": lambda: nearest_neighbor(D),
                "Farthest Insertion": lambda: run_insertion(coords, "farthest")[1],
                "NN + 2-opt": lambda: two_opt(D, nearest_neighbor(D)),
                "Attention (greedy)": lambda: attention_solve(model, coords, "greedy"),
                "Attention (sample 1280)": lambda: attention_solve(model, coords, "sample"),
                "OR-Tools (GLS)": lambda: ortools_solve(D, ortools_time),
            }
            tours = {}
            for m in METHODS:
                t0 = time.perf_counter()
                tour = solvers[m]()
                sec = time.perf_counter() - t0
                assert sorted(tour) == list(range(n)), m
                tours[m] = tour
                rows.append({"n": n, "instance": i, "method": m,
                             "length": tour_length(D, tour), "seconds": sec})
            if i == 0:
                example[n] = (coords, tours)
            print("  instance {:3d} done".format(i), end="\r")
        print()

    # Gap vs best known per instance
    best = {}
    for r in rows:
        k = (r["n"], r["instance"])
        best[k] = min(best.get(k, np.inf), r["length"])
    for r in rows:
        r["gap_pct"] = 100 * (r["length"] / best[(r["n"], r["instance"])] - 1)

    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "results.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "instance", "method", "length", "gap_pct", "seconds"])
        w.writeheader()
        w.writerows(rows)

    summary = []
    for n in sizes:
        for m in METHODS:
            sel = [r for r in rows if r["n"] == n and r["method"] == m]
            summary.append({"n": n, "method": m,
                            "avg_length": np.mean([r["length"] for r in sel]),
                            "avg_gap_pct": np.mean([r["gap_pct"] for r in sel]),
                            "avg_seconds": np.mean([r["seconds"] for r in sel])})
    with open(os.path.join(out_dir, "summary.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["n", "method", "avg_length", "avg_gap_pct", "avg_seconds"])
        w.writeheader()
        for s in summary:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in s.items()})
    return summary, example


# ---------- charts (static PNGs for slides) ----------
SIZE_COLORS = ["#257de0", "#f47230", "#00b894"]  # validated categorical slots 1-3
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"


def style(ax):
    for s in ["top", "right"]:
        ax.spines[s].set_visible(False)
    for s in ["left", "bottom"]:
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_gap(summary, sizes, out_file):
    methods = METHODS
    fig, ax = plt.subplots(figsize=(12.5, 5.5))
    width = 0.8 / len(sizes)
    x = np.arange(len(methods))
    for k, n in enumerate(sizes):
        vals = [next(s["avg_gap_pct"] for s in summary if s["n"] == n and s["method"] == m) for m in methods]
        bars = ax.bar(x + (k - (len(sizes) - 1) / 2) * width, vals, width * 0.92,
                      color=SIZE_COLORS[k], label="n = {}".format(n))
        for b, v in zip(bars, vals):
            ax.annotate("{:.1f}%".format(v), (b.get_x() + b.get_width() / 2, v),
                        xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8, color=TEXT2)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, color=TEXT)
    ax.set_ylabel("Gap vs best tour found (%)  - lower is better", color=TEXT2)
    ax.set_title("Tour quality: how much longer than the best tour any method found", color=TEXT, loc="left", fontsize=13)
    style(ax)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_time_vs_gap(summary, sizes, out_file):
    markers = ["o", "s", "D", "^", "v", "*"]
    fig, axes = plt.subplots(1, len(sizes), figsize=(5.5 * len(sizes), 5.4), sharey=False)
    axes = np.atleast_1d(axes)
    for ax, n in zip(axes, sizes):
        for m, mk in zip(METHODS, markers):
            s = next(s for s in summary if s["n"] == n and s["method"] == m)
            is_attn = m.startswith("Attention")
            ax.scatter(s["avg_seconds"], s["avg_gap_pct"], s=180 if mk == "*" else (110 if is_attn else 70),
                       marker=mk, color=SIZE_COLORS[0] if is_attn else "#7a7a7a",
                       edgecolor="white", linewidth=1.5, zorder=3, clip_on=False, label=m)
        ax.set_ylim(bottom=-0.08 * ax.get_ylim()[1])
        ax.margins(x=0.15)
        ax.set_xscale("log")
        ax.set_xlabel("Time per instance (s, log scale)", color=TEXT2)
        ax.set_title("n = {}".format(n), color=TEXT, loc="left")
        style(ax)
    axes[0].set_ylabel("Gap vs best tour found (%)", color=TEXT2)
    fig.suptitle("Speed vs quality (bottom-left is best)", color=TEXT, x=0.01, ha="left", fontsize=13)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=len(METHODS), frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(out_file, dpi=180)
    plt.close(fig)


def plot_tours(coords, tours, n, out_file):
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    D = distance_matrix(coords, coords)
    for ax, m in zip(axes.flat, METHODS):
        t = tours[m] + [tours[m][0]]
        ax.plot(coords[t, 0], coords[t, 1], "-", color=SIZE_COLORS[0], linewidth=1.3, zorder=1)
        ax.scatter(coords[:, 0], coords[:, 1], s=14, color=TEXT, zorder=2)
        ax.set_title("{}\nlength {:.3f}".format(m, tour_length(D, tours[m])), color=TEXT, fontsize=10)
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_color(GRID)
    fig.suptitle("Same {}-node instance, six methods".format(n), color=TEXT, fontsize=13)
    fig.tight_layout()
    fig.savefig(out_file, dpi=160)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sizes", type=int, nargs="+", default=[20, 50, 100], choices=[20, 50, 100])
    p.add_argument("--n_instances", type=int, default=50)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--ortools_time", type=float, default=2.0, help="Seconds per instance for OR-Tools")
    p.add_argument("--out_dir", default=os.path.join("results", "comparison"))
    p.add_argument("--plot_only", action="store_true", help="Redraw charts from an existing summary.csv")
    o = p.parse_args()

    if o.plot_only:
        with open(os.path.join(o.out_dir, "summary.csv")) as f:
            summary = [{"n": int(r["n"]), "method": r["method"], "avg_length": float(r["avg_length"]),
                        "avg_gap_pct": float(r["avg_gap_pct"]), "avg_seconds": float(r["avg_seconds"])}
                       for r in csv.DictReader(f)]
        sizes = sorted({s["n"] for s in summary})
        plot_gap(summary, sizes, os.path.join(o.out_dir, "gap_by_method.png"))
        plot_time_vs_gap(summary, sizes, os.path.join(o.out_dir, "time_vs_gap.png"))
        print("Redrew charts in {}".format(o.out_dir))
        return

    summary, example = run(o.sizes, o.n_instances, o.seed, o.ortools_time, o.out_dir)

    print("\n{:>4}  {:<24} {:>10} {:>8} {:>10}".format("n", "method", "avg len", "gap %", "sec/inst"))
    for s in summary:
        print("{:>4}  {:<24} {:>10.4f} {:>7.2f}% {:>10.4f}".format(
            s["n"], s["method"], s["avg_length"], s["avg_gap_pct"], s["avg_seconds"]))

    plot_gap(summary, o.sizes, os.path.join(o.out_dir, "gap_by_method.png"))
    plot_time_vs_gap(summary, o.sizes, os.path.join(o.out_dir, "time_vs_gap.png"))
    for n, (coords, tours) in example.items():
        plot_tours(coords, tours, n, os.path.join(o.out_dir, "tours_n{}.png".format(n)))
    print("\nSaved CSVs and charts to {}".format(o.out_dir))


if __name__ == "__main__":
    main()
