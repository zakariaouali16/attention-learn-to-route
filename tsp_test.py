"""
Test the pretrained attention model on TSP and save a plot of every tour.

Examples:
    python tsp_test.py --n_nodes 20
    python tsp_test.py --n_nodes 100 --n_instances 5 --seed 42
    python tsp_test.py --n_nodes 2000
    python tsp_test.py --n_nodes 50 --decode sample --width 1280
    python tsp_test.py --nodes_file my_nodes.csv      # one "x,y" per line

Each run writes to results/tsp_runs/<date>_n<nodes>/:
    instance_000.png, instance_001.png, ...   one plot per instance
    summary.csv                               tour length and time per instance
"""
import argparse
import csv
import os
import time
from datetime import datetime

import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")  # save to file, no window needed
import matplotlib.pyplot as plt

from utils import load_model

PRETRAINED_SIZES = [20, 50, 100]


def pick_model(n_nodes):
    """Use the pretrained TSP model trained on the closest graph size."""
    size = min(PRETRAINED_SIZES, key=lambda s: abs(s - n_nodes))
    return os.path.join("pretrained", "tsp_{}".format(size))


def load_nodes_file(path):
    if not os.path.isfile(path):
        raise SystemExit("Nodes file '{}' not found. Create a CSV with one 'x,y' per line, e.g.:\n"
                         "  0.1,0.2\n  0.5,0.9\n  0.8,0.3".format(path))
    with open(path) as f:
        first = f.readline()
    has_header = any(c.isalpha() for c in first.replace("e", "").replace("E", ""))
    pts = np.loadtxt(path, delimiter=",", dtype=float, skiprows=1 if has_header else 0, usecols=(0, 1), ndmin=2)
    # Scale into the unit square (what the model was trained on), keeping the aspect ratio
    pts = (pts - pts.min(0)) / max((pts.max(0) - pts.min(0)).max(), 1e-12)
    return pts[None]  # one instance


def solve(model, coords, decode, width):
    x = torch.tensor(coords, dtype=torch.float32)[None]  # (1, n, 2)
    with torch.no_grad():
        if decode == "greedy":
            model.set_decode_type("greedy")
            cost, _, pi = model(x, return_pi=True)
        else:
            model.set_decode_type("sampling")
            pi, cost = model.sample_many(x, batch_rep=width, iter_rep=1)
    return cost.item(), pi[0].tolist()


def plot_tour(coords, tour, length, seconds, title, out_file):
    n = len(coords)
    order = tour + [tour[0]]  # return to start
    xs, ys = coords[order, 0], coords[order, 1]
    small = n <= 100

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.plot(xs, ys, "-", color="tab:blue", linewidth=1.2 if small else 0.5, zorder=1)
    ax.scatter(coords[:, 0], coords[:, 1], s=30 if small else 3, color="tab:red", zorder=2)
    ax.scatter(*coords[tour[0]], s=120 if small else 30, marker="*", color="gold",
               edgecolor="black", zorder=3, label="start")
    if n <= 50:
        for i, (px, py) in enumerate(coords):
            ax.annotate(str(i), (px, py), textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_title("{}\n{} nodes | tour length = {:.4f} | {:.2f}s".format(title, n, length, seconds))
    ax.set_aspect("equal")
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_file, dpi=150)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description="Test pretrained TSP model and plot every tour")
    p.add_argument("--n_nodes", type=int, default=20, help="Nodes per instance")
    p.add_argument("--n_instances", type=int, default=1, help="How many random instances")
    p.add_argument("--seed", type=int, default=1234, help="Random seed (same seed = same nodes)")
    p.add_argument("--nodes_file", default=None, help="CSV of x,y coordinates instead of random nodes")
    p.add_argument("--model", default=None, help="Model dir (default: closest pretrained/tsp_*)")
    p.add_argument("--decode", choices=["greedy", "sample"], default="greedy")
    p.add_argument("--width", type=int, default=1280, help="Number of samples when --decode sample")
    p.add_argument("--out_dir", default=os.path.join("results", "tsp_runs"))
    opts = p.parse_args()

    if opts.nodes_file:
        instances = load_nodes_file(opts.nodes_file)
    else:
        rng = np.random.RandomState(opts.seed)
        instances = rng.uniform(size=(opts.n_instances, opts.n_nodes, 2))
    n_nodes = instances.shape[1]

    model_path = opts.model or pick_model(n_nodes)
    model, _ = load_model(model_path)
    model.eval()

    run_dir = os.path.join(opts.out_dir, "{}_n{}".format(datetime.now().strftime("%Y%m%d_%H%M%S"), n_nodes))
    os.makedirs(run_dir, exist_ok=True)
    print("Model: {} | decode: {} | output: {}".format(model_path, opts.decode, run_dir))

    rows = []
    for i, coords in enumerate(instances):
        start = time.time()
        length, tour = solve(model, coords, opts.decode, opts.width)
        seconds = time.time() - start

        out_file = os.path.join(run_dir, "instance_{:03d}.png".format(i))
        title = "TSP instance {} ({}, {})".format(i, os.path.basename(model_path), opts.decode)
        plot_tour(coords, tour, length, seconds, title, out_file)
        rows.append([i, n_nodes, round(length, 6), round(seconds, 4), out_file])
        print("  instance {:3d}: length {:.4f}  ({:.2f}s)  -> {}".format(i, length, seconds, out_file))

    with open(os.path.join(run_dir, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["instance", "n_nodes", "tour_length", "seconds", "plot"])
        w.writerows(rows)

    lengths = [r[2] for r in rows]
    print("Average tour length: {:.4f} over {} instance(s)".format(np.mean(lengths), len(lengths)))
    print("Saved plots and summary.csv to {}".format(run_dir))


if __name__ == "__main__":
    main()
