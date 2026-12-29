from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parents[2]


def save(path, rows):
    rows = iter(rows)
    first = next(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(first), lineterminator="\n")
        out.writeheader()
        out.writerow(first)
        out.writerows(rows)


def battery_slots(folder):
    """Use fresh event logs when present, or the published per-slot sums."""
    import pandas as pd

    raw = folder / "battery.csv"
    if not raw.exists():
        return pd.read_csv(folder / "slot_totals.csv")
    df = pd.read_csv(raw)
    df["low"] = (
        (df.before <= 40) & (df.charging == 0) & (df.status == "trained")
    ).astype(int)
    return df.groupby(["policy", "round"], as_index=False)[["low", "training_J"]].sum()
