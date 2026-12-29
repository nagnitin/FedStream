"""Build the shared metrics and figures from the students' CSVs."""

import pandas as pd
import matplotlib.pyplot as plt
from .common import ROOT, save

OUT = ROOT / "together/week3"


def main():
    a, b, c, d = [ROOT / f"student{i}/week3" for i in range(1, 5)]
    logs = pd.concat([pd.read_csv(c / f) for f in ["full95.csv", "rounds.csv"]])
    stalls = (
        pd.read_csv(b / "stalls.csv")
        .groupby("mode")
        .agg(
            dict(
                stall_s="sum", stalls="sum", mean_kbps="mean", switches="sum", qoe="sum"
            )
        )
    )
    quant = pd.read_csv(a / "quantization.csv").set_index("model")
    sched = pd.read_csv(d / "scheduler.csv").set_index("policy")
    history = pd.read_csv(a / "history.csv")
    rows = []

    def add(topic, table):
        for method, row in table.iterrows():
            for k, v in row.items():
                rows.append(dict(experiment=topic, method=method, metric=k, value=v))

    add("quantization", quant[["rmse", "mae", "bytes", "median_ms"]])
    add(
        "history",
        history.set_index(["model", "seconds"])[["validation_rmse", "rmse", "mae"]],
    )
    add("playback", stalls)
    add(
        "training",
        logs.groupby("policy").last()[["round", "rmse", "mae", "validation_rmse"]],
    )
    add("day", sched)
    save(OUT / "results.csv", rows)
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "week3",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    colors = ["#24588a", "#ce632e", "#008678", "#735595"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), layout="constrained")
    ax, ay, az, aw = axes.flat
    for color, name in zip(colors, ["full", "pilot", "random", "aware"]):
        part = logs[logs.policy == name]
        ax.plot(part["round"], part.rmse, label=name, color=color)
    ax.set(
        title="FedAvg on held-out recordings", xlabel="Round", ylabel="Test RMSE (Mbps)"
    )
    ax.legend(ncol=2, frameon=False)
    for axis, key, title, unit in [
        (ay, "stall_s", "Interruptions after startup", "Total seconds"),
        (az, "mean_kbps", "Video quality", "Mean kbps"),
    ]:
        bars = axis.bar(
            ["BB", "Default MPC", "LSTM", "Ridge"], stalls[key], color=colors
        )
        axis.bar_label(bars, fmt="%.1f")
        axis.set(title=title, ylabel=unit, ylim=(0, 1.16 * stalls[key].max()))
    bat = pd.read_csv(d / "battery.csv")
    for color, arm in zip(colors, ["random", "aware"]):
        dist = (
            bat[bat.policy == arm]
            .groupby("round")
            .status.apply(lambda x: (x == "trained").sum())
        )
        aw.plot(dist.index, dist.values, label=arm, color=color)
    aw.set(
        title="Completed client updates",
        xlabel="Half-hour slot",
        ylabel="Clients",
        ylim=(0, 22),
    )
    aw.legend(frameon=False)
    fig.savefig(OUT / "week3.svg", metadata={"Date": None})
    svg = OUT / "week3.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    main()
