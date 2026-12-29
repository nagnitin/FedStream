"""Plot the measured Week 2 runs without loading or training models."""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPORT = Path(__file__).resolve().parent
BLUE, ORANGE, TEAL = "#254da1", "#c44916", "#00786a"
plt.rcParams.update(
    {
        "svg.fonttype": "none",
        "svg.hashsalt": "fedstream-efficiency",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.axisbelow": True,
        "font.size": 11,
        "axes.titleweight": "bold",
    }
)


def read(filename):
    with (REPORT / filename).open() as f:
        return list(csv.DictReader(f))


def save(fig, name):
    path = REPORT / (name + ".svg")
    fig.savefig(path, metadata={"Date": None})
    plt.close(fig)
    path.write_text("\n".join(s.rstrip() for s in path.read_text().splitlines()) + "\n")


def bars(rows, name, title, caption, columns):
    fig, axes = plt.subplots(
        1,
        len(columns),
        sharey=True,
        figsize=(14, 1.55 + 0.36 * len(rows)),
        layout="constrained",
    )
    fig.suptitle(title + "\n" + caption, fontsize=13)
    for ax, (key, label, digits), color in zip(
        axes, columns, [BLUE, TEAL, ORANGE, "#7657a3"]
    ):
        values = [float(r[key]) if r[key] else np.nan for r in rows]
        rects = ax.barh([r["model"] for r in rows], values, color=color, height=0.58)
        ax.bar_label(
            rects, labels=[f"{v:,.{digits}f}" for v in values], padding=4, fontsize=9
        )
        for y, v in enumerate(values):
            if np.isnan(v):
                ax.text(0, y, "n/a", va="center")
        ax.set(xlim=(0, 1.75 * np.nanmax(values)), xticks=[])
        ax.set_title(label, fontsize=11)
    axes[0].invert_yaxis()
    save(fig, name)


def curves():
    rows = read("history.csv")
    fig, axes = plt.subplots(2, 3, sharey=True, figsize=(12, 6), layout="constrained")
    for column, name in enumerate(["MLP", "CNN", "TCN"]):
        runs = [r for r in rows if r["model"] == name]
        for ax, width in zip(
            axes[:, column], dict.fromkeys(r["setting"] for r in runs), strict=True
        ):
            part = [r for r in runs if r["setting"] == width]
            epochs = [int(r["epoch"]) for r in part]
            for key, color, label in [
                ("train_mse", BLUE, "Training"),
                ("validation_mse", ORANGE, "Validation"),
            ]:
                ax.plot(
                    epochs,
                    [float(r[key]) for r in part],
                    "o-",
                    color=color,
                    label=label,
                    ms=4,
                )
            ax.set(title=f"{name} · width {width}", xticks=epochs)
            ax.grid(axis="y", alpha=0.3)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Epoch")
    fig.supylabel("Mean squared error (Mbps²)")
    save(fig, "loss")


def tradeoff(rows):
    fig, ax = plt.subplots(figsize=(11, 5.5), layout="constrained")
    x = np.array([float(r["predict_ms"]) for r in rows])
    y = np.array([float(r["test_rmse"]) for r in rows])
    ax.set(
        xscale="log",
        xlabel="Prediction time (ms, logarithmic scale)",
        ylabel="Test RMSE (Mbps)",
        title="Prediction time and test error across 21 methods",
    )
    ax.grid(alpha=0.3, which="both")
    ax.margins(x=0.14, y=0.14)
    for r, ms, err in zip(rows, x, y):
        name = r["model"]
        front = not np.any((x <= ms) & (y <= err) & ((x < ms) | (y < err)))
        if front:
            ax.scatter(ms, err, s=220, facecolors="none", edgecolors="#18304b")
        labeled = name in (
            "Ridge",
            "LSTM",
            "CNN",
            "MLP",
            "Last value",
            "Mean of 10",
            "ARIMA",
            "TCN",
        )
        color = ORANGE if name in ("LSTM", "Ridge") else TEAL if labeled else "#8d9eb7"
        ax.scatter(ms, err, color=color, s=48)
        if labeled:
            ax.annotate(
                name,
                (ms, err),
                xytext=(8, -19 if name == "LSTM" else 8),
                textcoords="offset points",
                color=color,
            )
    save(fig, "tradeoff")


def main():
    rows = read("comparison.csv")
    bars(
        sorted(rows, key=lambda r: float(r["test_rmse"])),
        "accuracy",
        "Accuracy and prediction cost across 21 forecasts",
        "Lower is better. Each call uses ten readings and returns five speeds. Energy is estimated on a laptop.",
        [
            ("test_rmse", "Test RMSE (Mbps)", 4),
            ("test_mae", "Test MAE (Mbps)", 4),
            ("predict_ms", "Time (ms)", 4),
            ("predict_mJ", "CPU + RAM (mJ)", 3),
        ],
    )
    bars(
        [r for r in rows if r["update_ms"]],
        "training",
        "Training cost on the same laptop",
        "Updates use 256 windows. Ridge and ARIMA refit on that batch. Ensemble costs sum the member costs.",
        [
            ("fit_s", "Full fit (s)", 4),
            ("update_ms", "Update (ms)", 3),
            ("update_mJ", "Update (mJ)", 2),
            ("update_rss_MiB", "Process RSS (MiB)", 1),
        ],
    )
    bars(
        rows,
        "resources",
        "Memory and communication per forecast method",
        "Model tensors include cached coefficients. RSS covers the whole process. Round trips model one download and one upload.",
        [
            ("parameters", "Parameters", 0),
            ("resident_tensor_bytes", "Model tensors (bytes)", 0),
            ("predict_rss_MiB", "Process RSS (MiB)", 1),
            ("roundtrip_bytes", "Round trip (bytes)", 0),
        ],
    )
    curves()
    tradeoff(rows)


if __name__ == "__main__":
    main()
