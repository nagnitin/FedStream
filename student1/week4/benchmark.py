"""Benchmark the local solve, or plot the saved laptop measurement."""
import argparse
import json
import os
import platform
import time

os.environ["OPENBLAS_NUM_THREADS"] = os.environ["MKL_NUM_THREADS"] = "1"
import numpy as np
from .fed_ridge import OUT, records, solve, summary, unpack


def measure():
    fit = json.loads((OUT / "ridge.json").read_text())
    w, k = np.array(fit["weights"]), fit["kappa"]
    a, b = unpack(summary(next(records("train"))[1]["data"]))
    times = []
    for _ in range(6):
        start = time.perf_counter_ns()
        for _ in range(2000):
            result = solve(a, b, k, w)
        times.append((time.perf_counter_ns() - start) / 2e6)
    residual = np.max(abs((a + k * np.eye(11)) @ result - (b + k * w)))
    return dict(processor=platform.processor(), os=platform.system(),
                python=platform.python_version(), numpy=np.__version__,
                threads_requested=1, warmup=2000, solves_per_block=2000,
                us_per_solve=times[1:], median_us=float(np.median(times[1:])),
                max_abs_residual=float(residual))


def plot():
    import matplotlib.pyplot as plt
    plt.rcParams["svg.hashsalt"] = "fedstream"
    run = json.loads((OUT / "laptop.json").read_text())
    values = run["us_per_solve"]
    blocks = range(1, len(values) + 1)
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    ax.bar(blocks, values, width=.55, color="#096f69")
    ax.axhline(np.median(values), color="#ac4808", linestyle="--")
    for x, y in zip(blocks, values):
        ax.text(x, y / 2, f"{y:.3f}", ha="center", color="white")
    ax.set(xticks=list(blocks), xlabel=f"Timed block ({run['solves_per_block']:,} solves each)",
           ylabel="Mean time per solve (μs)", ylim=(0, max(values) * 1.15))
    ax.set_title(f"{run['model']}   /   Ridge personalization   /   Median {np.median(values):.3f} μs")
    ax.spines[["top", "right"]].set_visible(False)
    fig.savefig(OUT / "laptop.svg", metadata={"Date": None})
    plt.close(fig)
    path = OUT / "laptop.svg"
    path.write_text("".join(line.rstrip() + "\n" for line in path.read_text().splitlines()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plot", action="store_true", help="Read laptop.json without timing this host")
    if parser.parse_args().plot:
        plot()
    else:
        print(json.dumps(measure(), indent=2))
