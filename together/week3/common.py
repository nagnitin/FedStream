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
