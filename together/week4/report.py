"""Aggregate recorded Week 4 results. No modeled device joules."""

import json
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from together.week4.data import ROOT, records, PREFIX
from student1.week2.search_models import Network
from student1.week2.train import predict

OUT = ROOT / "together/week4"
A, B, C = [ROOT / f"student{i}/week4" for i in (1, 2, 3)]


def main():
    torch.set_num_threads(1)
    avg = Network("LSTM", 24)
    state = json.loads((ROOT / "student3/week3/full.json").read_text())
    avg.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
    avg.eval()
    data = np.concatenate(
        [r["data"][r["origin"] >= PREFIX] for _, r in records("test")]
    )
    xy = torch.tensor(data, dtype=torch.float32)
    e = (predict(avg, xy[:, :10]) - xy[:, 10:]).double()
    avg_rmse = float(e.square().mean().sqrt())
    summary = [
        dict(
            model="fedavg", rmse=avg_rmse, mae=float(e.abs().mean()), windows=len(data)
        )
    ]
    plt.rcParams.update(
        {
            "svg.fonttype": "none",
            "svg.hashsalt": "week4",
            "axes.spines.right": False,
            "axes.spines.top": False,
        }
    )
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), layout="constrained")
    ax, bx, cx, dx = axes.flat
    colors = ["#17628b", "#bf591f", "#097960"]
    for name, col in zip(["fedprox", "fedper"], colors):
        tab = pd.read_csv(C / (name + ".csv"))
        assert (
            tab["round"].tolist() == list(range(1, 31))
            and tab.clients.eq(95).all()
            and tab.test_windows.eq(len(data)).all()
        )
        summary.append(
            dict(
                model=name,
                rmse=tab.rmse.iloc[-1],
                mae=tab.mae.iloc[-1],
                windows=len(data),
            )
        )
        ax.plot(
            tab["round"],
            tab.rmse,
            label={"fedprox": "FedProx", "fedper": "FedPer"}[name],
            color=col,
            lw=2,
        )
    ax.axhline(avg_rmse, ls="--", label="FedAvg at round 30", color=colors[2])
    ax.legend(frameon=False)
    ax.set(
        title="Held-out traces after the first 60 samples",
        xlabel="Round",
        ylabel="RMSE (Mbps)",
    )
    pd.DataFrame(summary).to_csv(OUT / "baselines.csv", index=False)
    val = pd.read_csv(A / "validation.csv")
    gains = val.global_rmse - val.personal_rmse
    bx.bar(
        range(1, 21), gains, color=[colors[2] if g > 0 else colors[1] for g in gains]
    )
    bx.set(
        title="Personalization gain on validation recordings",
        xlabel="Recording in validation table order",
        ylabel="Global − personal RMSE (Mbps)",
        xticks=[1, 5, 10, 15, 20],
    )
    bx.axhline(0, color="black", lw=0.6)
    coverage = pd.read_csv(C / "coverage.csv")
    rows = []
    for (model, mode), f in coverage.groupby(["model", "mode"]):
        assert len(f) == 20 and f.windows.sum() == len(data)
        rows.append(
            dict(
                model=model,
                mode=mode,
                rmse=np.sqrt(np.average(f.rmse**2, weights=f.windows)),
                coverage=np.average(f.coverage, weights=f.windows),
            )
        )
    table = pd.DataFrame(rows)
    table.to_csv(OUT / "coverage.csv", index=False)
    labels = ["Global Ridge", "Personal Ridge", "LSTM"]
    models = ["fed_ridge", "pers_ridge", "lstm"]
    for j, mode in enumerate(["plain", "blend"]):
        subset = table[table["mode"] == mode].set_index("model")
        cx.bar(
            np.arange(3) + 0.35 * (j - 0.5),
            100 * subset.loc[models, "coverage"],
            0.35,
            color=colors[j],
            label=mode.title(),
        )
    cx.axhline(90, color="black", ls="--", lw=1)
    cx.set(
        title="Lower-bound coverage on 20 test recordings",
        xticks=range(3),
        xticklabels=labels,
        ylabel="Coverage (%)",
        ylim=(0, 105),
    )
    cx.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 0.86))
    play = pd.read_csv(B / "one_trace.csv")
    for j, model in enumerate(models):
        subset = play[play.model == model].set_index("mode")
        dx.bar(
            np.arange(4) + 0.26 * (j - 1),
            subset.loc[["plain", "blend", "safe", "blend_safe"], "stall_s"],
            0.26,
            label=labels[j],
            color=colors[j],
        )
    dx.set(
        title="One simulated session · phone 002",
        xticks=range(4),
        xticklabels=["Plain", "Blend", "Safe", "Blend + safe"],
        ylabel="Stall seconds",
        ylim=(0, 22),
    )
    dx.legend(ncol=3, frameon=False, fontsize=9)
    for axis in axes.flat:
        axis.set_axisbelow(True)
        axis.grid(axis="y", alpha=0.22)
    chart = OUT / "results.svg"
    fig.savefig(chart, metadata={"Date": None})
    chart.write_text(
        "\n".join(s.rstrip() for s in chart.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
