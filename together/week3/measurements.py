"""Draw only measured host timings from the two independent benchmarks."""

import matplotlib.pyplot as plt
import pandas as pd
from .common import ROOT


def main():
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "host-measurements"})
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), layout="constrained")
    log = pd.read_csv(ROOT / "student2/week3/decode_log.csv")
    cpu = pd.read_csv(ROOT / "student4/week3/workload.csv")
    for mode, label, color in [
        ("default", "Default MPC schedule", "#23466b"),
        ("lstm_cap", "Capped LSTM schedule", "#00786a"),
    ]:
        waits = log[log["mode"] == mode].groupby("chunk").stall_s.sum().cumsum()
        axes[0].step(waits.index, waits, where="post", label=label, color=color, lw=2)
    axes[0].set(
        title="Decode queue waits · five selected traces",
        xlabel="Video chunk",
        ylabel="Cumulative wait (s)",
    )
    for policy, color in [("random", "#23466b"), ("aware", "#00786a")]:
        for budget, line in [("full", "-"), ("four", "--")]:
            sub = cpu[(cpu.policy == policy) & (cpu.budget == budget)].sort_values(
                "slot"
            )
            axes[1].plot(
                sub.slot,
                sub.cpu_s.cumsum(),
                line,
                label=policy.title()
                + " · "
                + ("full" if budget == "full" else "4 batches"),
                color=color,
                lw=2,
            )
    axes[1].set(
        title="Host CPU time · 960 updates per condition",
        xlabel="Scheduled slot",
        ylabel="Cumulative CPU time (s)",
    )
    for ax in axes:
        ax.legend(frameon=False, loc="upper left", fontsize=9)
        ax.grid(alpha=0.2)
        ax.set(xticks=[1, 8, 16, 24, 32, 40, 48], xlim=(1, 48))
    path = ROOT / "together/week3/measurements.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
