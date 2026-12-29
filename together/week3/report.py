"""Build the shared metrics and figures from the students' CSVs."""

import pandas as pd
import matplotlib.pyplot as plt
from .common import ROOT, save, battery_slots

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
    fp, q = quant.loc["lstm"], quant.loc["lstm_int8"]
    add(
        "quantization_delta",
        pd.DataFrame(
            {
                "rmse_increase_mbps": [q.rmse - fp.rmse],
                "mae_increase_mbps": [q.mae - fp.mae],
                "size_reduction_pct": [100 * (1 - q.bytes / fp.bytes)],
                "latency_ratio": [q.median_ms / fp.median_ms],
            },
            index=["int8_vs_fp32"],
        ),
    )
    add(
        "history",
        history.set_index(["model", "seconds"])[["validation_rmse", "rmse", "mae"]],
    )
    add("playback", stalls)
    paired = pd.read_csv(b / "stalls.csv").pivot(
        index="phone", columns="mode", values="stall_s"
    )
    diff = paired.subtract(paired["default"], axis=0)
    comparisons = pd.DataFrame(
        dict(
            improved=(diff < -1e-9).sum(),
            tied=(diff.abs() <= 1e-9).sum(),
            worse=(diff > 1e-9).sum(),
            stall_delta_s=diff.sum(),
            bitrate_delta_pct=100
            * (stalls.mean_kbps / stalls.loc["default", "mean_kbps"] - 1),
            qoe_delta=stalls.qoe - stalls.loc["default", "qoe"],
        )
    )
    comparisons.to_csv(OUT / "paired.csv")
    add("vs_default", comparisons)
    add(
        "training",
        logs.groupby("policy").last()[["round", "rmse", "mae", "validation_rmse"]],
    )
    add("day", sched)
    add("four_batch_limit", pd.read_csv(d / "budget.csv").set_index("policy"))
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
    fig, axes = plt.subplots(2, 2, figsize=(13, 9), layout="constrained")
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
        order = [
            "BB",
            "harmonic",
            "default",
            "harmonic_cap",
            "lstm",
            "lstm_guard",
            "lstm_cap",
            "ridge",
            "ridge_guard",
            "ridge_cap",
        ]
        labels = [
            "BB",
            "Harmonic",
            "Default MPC",
            "Harmonic cap",
            "LSTM",
            "LSTM guard",
            "LSTM cap",
            "Ridge",
            "Ridge guard",
            "Ridge cap",
        ]
        bars = axis.barh(
            labels,
            stalls.loc[order, key],
            color=[colors[i] for i in [3, 0, 0, 0, 1, 1, 1, 2, 2, 2]],
        )
        axis.invert_yaxis()
        axis.bar_label(bars, fmt="%.2f" if key == "stall_s" else "%.0f", padding=3)
        axis.set(title=title, xlabel=unit, xlim=(0, 1.24 * stalls[key].max()))
    bat = battery_slots(d)
    for color, arm in zip(colors, ["random", "aware"]):
        sub = bat[bat.policy == arm]
        low = sub.low
        dist = low.groupby(sub["round"]).sum().cumsum()
        aw.plot(dist.index, dist.values, label=arm, color=color)
    aw.set(
        title="Unplugged updates at or below 40%",
        xlabel="Half-hour slot",
        ylabel="Cumulative count",
    )
    aw.legend(frameon=False)
    fig.savefig(OUT / "week3.svg", metadata={"Date": None})
    svg = OUT / "week3.svg"
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )


if __name__ == "__main__":
    main()
