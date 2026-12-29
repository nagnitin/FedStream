"""Rebuild the Week 3 README figures from the public result tables."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .common import battery_slots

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


def main():
    s1, s2, s3, s4 = [ROOT / f"student{i}/week3" for i in range(1, 5)]
    chunks = pd.read_csv(
        s2 / ("chunks.csv" if (s2 / "chunks.csv").exists() else "playback_inputs.csv")
    )
    sessions = pd.read_csv(s2 / "stalls.csv")
    fig, axes = plt.subplots(2, 1, figsize=(12, 6), sharex=True, layout="constrained")
    for mode, label, color, style in [
        ("default", "Default MPC", NAVY, "-"),
        ("ridge_cap", "Capped Ridge", BLUE, "--"),
        ("lstm_cap", "Capped LSTM", TEAL, "-."),
    ]:
        part = chunks[chunks["mode"] == mode]
        by_chunk = part.groupby("chunk")
        stalls = by_chunk.rebuf_s.sum()
        stalls.loc[1] = 0  # Initial buffering is startup.
        np.testing.assert_allclose(
            stalls.sum(), sessions.loc[sessions["mode"] == mode, "stall_s"].sum()
        )
        axes[0].step(
            stalls.index,
            stalls.cumsum(),
            where="post",
            color=color,
            label=label,
            ls=style,
            lw=2.3,
        )
        rates = by_chunk.kbps.mean()
        axes[1].plot(rates.index, rates, color=color, ls=style, lw=2)
    axes[0].set(
        ylabel="Total stall time (s)", title="Cumulative rebuffering across 20 sessions"
    )
    axes[0].margins(y=0.24)
    axes[0].legend(frameon=False, ncol=3, loc="upper left")
    axes[1].set(
        xlabel="Video chunk",
        ylabel="Mean bitrate (kbps)",
        xlim=(1, 48),
        xticks=[1, 8, 16, 24, 32, 40, 48],
    )
    for ax in axes:
        ax.grid(alpha=0.3)
    finish(fig, "playback")

    q = pd.read_csv(s1 / "quantization.csv").set_index("model")
    fig, ax = plt.subplots(figsize=(11, 3.5), layout="constrained")
    for model, label, color in [("lstm", "FP32", BLUE), ("lstm_int8", "INT8", TEAL)]:
        samples = q.loc[model, [f"ms{i}" for i in range(1, 6)]].to_numpy(dtype=float)
        np.testing.assert_allclose(np.median(samples), q.loc[model, "median_ms"])
        ax.plot(
            range(1, 6),
            samples,
            "o-",
            color=color,
            label=f"{label} · median {np.median(samples):.4f} ms",
            lw=2,
        )
        ax.axhline(np.median(samples), color=color, ls=":", alpha=0.65)
    ax.set(
        title="CPU inference time over five timing trials",
        xlabel="Trial",
        xticks=range(1, 6),
        ylabel="Latency (ms)",
        ylim=(0, None),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(frameon=False, ncol=2, loc="lower center")
    finish(fig, "compression")

    battery = battery_slots(s4)
    totals = pd.read_csv(s4 / "scheduler.csv").set_index("policy")
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.8), layout="constrained")
    for policy, label, color in [
        ("random", "Random", BLUE),
        ("aware", "Battery-aware", TEAL),
    ]:
        part = battery[battery.policy == policy]
        low = part.low
        energy = part.groupby("round").training_J.sum().cumsum()
        count = low.groupby(part["round"]).sum().cumsum()
        np.testing.assert_allclose(
            [energy.iloc[-1], count.iloc[-1]],
            totals.loc[policy, ["training_J", "low_charge_updates"]].to_numpy(
                dtype=float
            ),
        )
        for ax, values in zip(axes, [energy, count]):
            ax.plot(values.index, values, color=color, label=label, lw=2.3)
            ax.set(xlabel="Half-hour slot", xticks=[1, 12, 24, 36, 48])
            ax.grid(alpha=0.25)
    axes[0].set(title="Estimated training energy", ylabel="Cumulative energy (J)")
    axes[1].set(
        title="Unplugged training at or below 40% charge", ylabel="Cumulative updates"
    )
    axes[0].legend(frameon=False)
    finish(fig, "energy")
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
