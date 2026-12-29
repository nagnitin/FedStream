"""Rebuild the Week 3 README figures from the public result tables."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
NAVY, TEAL, BLUE, ORANGE = "#18334b", "#00796b", "#3861a0", "#b35422"
plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "fedstream-readme",
        "font.size": 12,
        "text.color": NAVY,
        "axes.labelcolor": NAVY,
        "ytick.color": NAVY,
        "xtick.color": NAVY,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.edgecolor": "#aebeca",
        "axes.titleweight": "bold",
        "axes.titlepad": 14,
        "axes.axisbelow": True,
        "grid.color": "#dae3ec",
        "ytick.major.size": 0,
    }
)


def finish(fig, name):
    path = OUT / (name + ".svg")
    fig.savefig(path, metadata={"Date": None}, bbox_inches="tight", pad_inches=0.24)
    path.write_text(
        "\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


def bars(labels, series, colors, name):
    fig, axes = plt.subplots(
        1, len(series), figsize=(12, 3.1), sharey=True, layout="constrained"
    )
    for ax, (title, values, fmt) in zip(axes, series):
        b = ax.barh(labels, values, color=colors, height=0.55)
        ax.bar_label(b, labels=[format(v, fmt) for v in values], padding=5, fontsize=11)
        ax.set_xlim(0, max(values) * 1.33)
        ax.set_xticks([])
        ax.set_title(title, fontsize=13, loc="left")
        ax.spines["bottom"].set_visible(False)
    axes[0].invert_yaxis()
    finish(fig, name)


def main():
    s1, s2, s3, s4 = [ROOT / f"student{i}/week3" for i in range(1, 5)]
    play = (
        pd.read_csv(s2 / "stalls.csv")
        .groupby("mode")
        .agg({"stall_s": "sum", "mean_kbps": "mean", "qoe": "sum"})
    )
    p = play.loc[["default", "ridge_cap", "lstm_cap"]]
    bars(
        ["Default MPC", "Capped Ridge", "Capped LSTM"],
        [
            ("Total stalls (s)", p.stall_s, ".2f"),
            ("Mean bitrate (kbps)", p.mean_kbps, ",.0f"),
            ("Total QoE", p.qoe, ",.1f"),
        ],
        [NAVY, BLUE, TEAL],
        "playback",
    )
    q = (
        pd.read_csv(s1 / "quantization.csv")
        .set_index("model")
        .loc[["lstm", "lstm_int8"]]
    )
    bars(
        ["FP32", "INT8"],
        [
            ("Model size (bytes)", q.bytes, ",.0f"),
            ("Latency (ms)", q.median_ms, ".4f"),
            ("Test RMSE (Mbps)", q.rmse, ".4f"),
        ],
        [BLUE, TEAL],
        "compression",
    )
    day = pd.concat(
        [
            pd.read_csv(s4 / f).set_index("policy").loc[["random", "aware"]]
            for f in ["scheduler.csv", "budget.csv"]
        ]
    )
    bars(
        ["Random · full", "Aware · full", "Random · 4 batches", "Aware · 4 batches"],
        [
            ("Estimated training energy (J)", day.training_J, ".2f"),
            ("Test RMSE (Mbps)", day.rmse, ".3f"),
        ],
        [BLUE, TEAL, BLUE, TEAL],
        "energy",
    )
    full = pd.read_csv(s3 / "full95.csv")
    control = pd.read_csv(s3 / "rounds.csv").query("policy=='central95'").iloc[-1]
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    for ax, key in zip(axes, ["rmse", "mae"]):
        values = full[key]
        ax.plot(full["round"], values, color=TEAL, lw=2.6, label="FedAvg · 95 phones")
        ax.axhline(
            control[key],
            color=ORANGE,
            ls="--",
            lw=2,
            label=f"Centralized · {control[key]:.3f}",
        )
        ax.set(
            title=f"Test {key.upper()} (Mbps)",
            xlabel="Federated round",
            xticks=[1, 5, 10, 15, 20, 25, 30],
            xlim=(0, 31),
        )
        ax.grid(axis="y")
        for i in [0, 9, 19, 29]:
            x, y = i + 1, values.iloc[i]
            ax.scatter(x, y, color=TEAL, zorder=3)
            ax.annotate(
                f"{y:.3f}",
                (x, y),
                xytext=(6, 0) if i == 0 else (0, 13),
                textcoords="offset points",
                ha="left" if i == 0 else "right" if i == 29 else "center",
                fontsize=11,
            )
        ax.margins(y=0.13)
        ax.legend(frameon=False, loc="upper right", fontsize=10)
    finish(fig, "fedavg")
    hist = pd.read_csv(s1 / "history.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.5), layout="constrained")
    for ax, metric, title in zip(
        axes, ["validation_rmse", "rmse"], ["Validation", "Test"]
    ):
        for family, color, marker in [("LSTM", TEAL, "o"), ("CNN", BLUE, "s")]:
            sub = hist[hist.model == family]
            ax.plot(
                sub.seconds,
                sub[metric],
                marker=marker,
                color=color,
                label=family,
                lw=2.5,
                ms=7,
            )
        ax.set(
            title=f"{title} RMSE (Mbps)",
            xlabel="History (seconds)",
            xticks=[10, 15, 20],
            xlim=(9, 21),
        )
        ax.grid(axis="y")
        ax.margins(y=0.24)
    axes[0].legend(ncol=2, loc="center", frameon=False)
    finish(fig, "history")


if __name__ == "__main__":
    main()
