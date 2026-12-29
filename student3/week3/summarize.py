"""Summarize fixed endpoints across paired seeds. Bands show sample SD."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).parent


def main():
    frames = []
    for seed in range(42, 47):
        frame = pd.read_csv(HERE / f"seed{seed}.csv")
        assert frame.seed.eq(seed).all() and len(frame) == 36
        for method, n in [("fedavg", 30), ("central", 6)]:
            part = frame[frame.method == method]
            assert list(part.step) == list(range(1, n + 1))
            if seed == 42:
                ref = pd.read_csv(
                    HERE / ("full95.csv" if method == "fedavg" else "rounds.csv")
                )
                if method == "central":
                    ref = ref[ref.policy == "central95"]
                for k in ["rmse", "mae", "validation_rmse"]:
                    np.testing.assert_allclose(part[k], ref[k], atol=1e-5, rtol=0)
        frames.append(frame)
    data = pd.concat(frames, ignore_index=True)
    keys = ["rmse", "mae", "validation_rmse"]
    assert np.isfinite(data[keys]).all().all()
    stats = data.groupby(["method", "step"])[keys].agg(["mean", "std"])
    stats.columns = ["_".join(c) for c in stats.columns]
    stats.to_csv(HERE / "convergence.csv")
    print(stats.groupby(level=0).tail(1).to_string())
    plt.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "seed-plot"})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for ax, k in zip(axes, keys):
        fed = stats.loc["fedavg"]
        center = fed[k + "_mean"].to_numpy()
        sd = fed[k + "_std"].to_numpy()
        central = stats.loc[("central", 6), k + "_mean"]
        ax.plot(fed.index, center, color="#087a70", label="FedAvg mean")
        ax.fill_between(
            fed.index,
            center - sd,
            center + sd,
            color="#087a70",
            alpha=0.24,
            label="±1 sample SD",
        )
        ax.axhline(central, ls="--", color="#b35422", label="Pooled mean at epoch 6")
        ax.set(
            xlabel="Federated round",
            ylabel="Test " + k.upper() + " (Mbps)",
            xticks=[1, 5, 10, 15, 20, 25, 30],
        )
        ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.suptitle("95 simulated clients   /   5 seeds   /   same 20 held-out recordings")
    path = HERE / "seeds.svg"
    fig.savefig(path, metadata={"Date": None})
    path.write_text("\n".join(x.rstrip() for x in path.read_text().splitlines()) + "\n")


if __name__ == "__main__":
    main()
