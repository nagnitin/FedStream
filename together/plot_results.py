"""Rebuild both weeks' plots from the published logs without retraining."""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    # Separate processes keep the plotting styles isolated, as in Colab.
    for module in (
        "student1.week2.plots",
        "together.week2.efficiency.graphs",
        "together.week3.report",
        "together.week3.figures",
        "student3.week3.summarize",
        "together.week3.measurements",
    ):
        print(f"Running {module}", flush=True)
        subprocess.run(
            [sys.executable, "-m", module],
            cwd=ROOT,
            env={**os.environ, "MPLBACKEND": "Agg"},
            check=True,
        )


if __name__ == "__main__":
    main()
