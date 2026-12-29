"""Check vectorized planning against Week 2's upstream Python loop."""

import sys, subprocess, tempfile, csv
from pathlib import Path
import numpy as np
from .replay import OUT, prepare, load_phone


def check():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        prepare(d)
        with (OUT / "chunks.csv").open() as f:
            rows = [
                r
                for r in csv.DictReader(f)
                if r["mode"] == "default" and r["phone"] == "phone_017"
            ]
        segment = load_phone("phone_017")[int(rows[0]["segment"])]
        (d / "cooked_traces" / "check").write_text(
            "0 0\n" + "".join(f"{i} {v}\n" for i, (_, v) in enumerate(segment[10:], 1))
        )
        subprocess.run(
            [sys.executable, "-c", "import mpc;mpc.main()"], cwd=d, check=True
        )
        ref = np.loadtxt(d / "results" / "log_sim_mpc_check")
        np.testing.assert_allclose(
            ref[:, [1, 2, 3, 5]],
            [
                [float(r[k]) for k in ("kbps", "buffer_s", "rebuf_s", "delay_ms")]
                for r in rows
            ],
        )
        print("48 chunks matched upstream MPC")


if __name__ == "__main__":
    check()
