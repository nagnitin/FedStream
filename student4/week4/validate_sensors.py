"""Audit preliminary phone logs. No idle or workload energy is inferred."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd

WEEK = Path(__file__).resolve().parents[1]
FILES = ("sensor_validation_20261231_193119.csv", "extended_validation_20261231_193727.csv")
FIELDS = "uptime_s current_raw voltage_raw charge_counter_raw temp_raw capacity_pct status".split()


def load(path):
    raw = path.read_bytes()
    encoding = "utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8-sig"
    frame = pd.read_csv(io.BytesIO(raw), encoding=encoding, skip_blank_lines=False)
    if list(frame) != FIELDS or len(frame) < 2 or frame.isna().any().any():
        raise ValueError(f"Check columns, length or missing fields in {path.name}")
    return frame, hashlib.sha256(raw).hexdigest()


def audit(name):
    paths = [d / name for d in (WEEK / "raw_measurements", WEEK.parents[1] / "together/week4")
             if (d / name).is_file()]
    if not paths:
        raise FileNotFoundError(name)
    frame, digest = load(paths[0])
    for other in paths[1:]:
        pd.testing.assert_frame_equal(frame, load(other)[0], check_exact=True)
    values = frame[FIELDS[:-1]].to_numpy(dtype=float)
    t, current, voltage, charge, temp, capacity = values.T
    dt = np.diff(t)
    if not np.isfinite(values).all() or (dt <= 0).any():
        raise ValueError(f"Nonfinite value or unordered timestamps in {name}")
    if not frame.status.eq("Discharging").all() or (current < 0).any():
        raise ValueError(f"Review charging status and current sign in {name}")
    duration = t[-1] - t[0]
    # Test candidate units against each other. Neither source is a calibrated meter.
    integral = np.trapezoid(current, t) / 3600
    drop = (charge[0] - charge[-1]) / 1000
    channels = {}
    for key, x in zip(FIELDS[1:-1], values.T[1:]):
        steps = np.diff(np.unique(x))
        channels[key] = dict(min=x.min(), max=x.max(), changes=int(np.count_nonzero(np.diff(x))),
                             smallest_observed_spacing=steps.min() if steps.size else None)
    return dict(file=name, sha256=digest, samples=len(t), missing_fields=0,
                start_uptime_s=t[0], end_uptime_s=t[-1], duration_s=duration,
                frequency_Hz=len(dt)/duration, median_interval_s=np.median(dt),
                max_interval_s=dt.max(), gaps_over_2s=int((dt > 2).sum()),
                capacity_pct=[capacity[0], capacity[-1]], temperature_raw=[temp[0], temp[-1]],
                channels=channels, counter_changes_raw=np.diff(charge)[np.diff(charge) != 0].tolist(),
                candidate_units_only=dict(integrated_mAh_if_mA=integral, drop_mAh_if_uAh=drop,
                    mean_mA_if_mA=3600*integral/duration, mean_mA_if_uAh=3600*drop/duration,
                    difference_pct_of_counter=100*(integral-drop)/drop if drop else None),
                idle_baseline_verified=False)


if __name__ == "__main__":
    data = [audit(name) for name in FILES]
    output = Path(__file__).with_name("sensor_audit.json")
    output.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for row in data:
        print(row["file"], row["samples"], row["candidate_units_only"])
