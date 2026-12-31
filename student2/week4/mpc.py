"""Trace-driven MPC with causal per-second forecasts and one-sided margins."""

import json, math, tempfile
from pathlib import Path
import numpy as np
from student2.week3.replay import RATES, choose, engine
from student2.week4.blend import blend
from student3.week2.phones import load_phone
from together.week3.common import ROOT, save

HERE = Path(__file__).parent
MODES = ("plain", "blend", "safe", "blend_safe")
BASE = ("last", "harmonic", "robust")
SOURCES = ("fed_ridge", "pers_ridge", "lstm")


def per_chunk(pred, margin, next_bytes, last_mbps):
    seconds = 8 * next_bytes / 1e6 / max(last_mbps, 1e-9)
    h = min(5, max(1, math.ceil(seconds)))
    return float(np.maximum(0, pred[:h] - margin[:h]).mean()), h


def load_inputs():
    config = json.loads((HERE / "blend_config.json").read_text())["models"]
    margins = json.loads((ROOT / "student3/week4/margins.json").read_text())["models"]
    tables = {}
    for name in SOURCES:
        week = "week3" if name == "lstm" else "week4"
        with np.load(
            ROOT / "student1" / week / "forecasts" / name / "test.npz"
        ) as data:
            tables[name] = dict(
                zip(
                    zip(data["phone"], data["segment"], data["stamp"]),
                    data["mbps"].astype(float),
                    strict=True,
                )
            )
    return tables, config, margins


def session(env, phone, inputs):
    tables, config, margins = inputs
    seg, rows = max(load_phone(phone).items(), key=lambda pair: len(pair[1]))
    speeds = [0] + [v for _, v in rows[10:]]
    x = np.lib.stride_tricks.sliding_window_view(np.array([v for _, v in rows]), 15)
    rec = dict(segment=np.full(len(x), seg), data=x)
    estimates = {}
    for name in SOURCES:
        raw = np.array([tables[name][phone, seg, t.isoformat()] for t, _ in rows[9:-5]])
        cfg = config[name]
        estimates[name] = (raw, blend(raw, rec, cfg["k"], cfg["tau"]))
    cases = [("baseline", m) for m in BASE] + [(s, m) for s in SOURCES for m in MODES]
    for name, mode in cases:
        sim = env([np.arange(len(speeds), dtype=float)], [speeds])
        sizes = np.array(list(sim.video_size.values()))
        q = 1
        obs, errors, stalls, rates, horizons = [], [], [], [], []
        prev = 1.0
        last_clock = 0
        for step in range(1, 49):
            delay, _, buf, stall, size, _, end, _ = sim.get_video_chunk(q)
            rates.append(int(RATES[q]))
            stalls.append(float(stall))
            assert end == (step == 48)
            if end:
                break
            clock = sim.last_mahimahi_time
            assert clock >= last_clock
            last_clock = clock
            obs.append(size / delay / 1000)
            errors.append(abs(prev - obs[-1]) / obs[-1] if step > 1 else 0.0)
            prev = len(obs[-5:]) / sum(1 / v for v in obs[-5:])
            if name == "baseline":
                speed = {
                    "last": obs[-1],
                    "harmonic": prev,
                    "robust": prev / (1 + max(errors[-5:])),
                }[mode]
            else:
                mixed = "blend" in mode
                pred = estimates[name][int(mixed)][int(clock)]
                margin = (
                    np.array(margins[name]["blend" if mixed else "plain"])
                    if "safe" in mode
                    else np.zeros(5)
                )
                mbps, h = per_chunk(pred, margin, sizes[q, step], x[int(clock), 9])
                horizons.append(h)
                speed = mbps / 8
            q = choose(sizes, step, buf, q, max(speed, 1e-6))
        delta = abs(np.diff(rates))
        yield dict(
            phone=phone,
            model=name,
            mode=mode,
            chunks=len(rates),
            startup_s=stalls[0],
            stall_s=sum(stalls[1:]),
            stalls=sum(v > 0 for v in stalls[1:]),
            mean_kbps=np.mean(rates),
            switches=np.count_nonzero(delta),
            qoe=(sum(rates) - delta.sum()) / 1000 - 4.3 * sum(stalls),
            mean_horizon=np.mean(horizons) if horizons else "",
        )


def main():
    inputs = load_inputs()
    with tempfile.TemporaryDirectory() as folder:
        results = list(session(engine(Path(folder)), "phone_002", inputs))
    save(HERE / "one_trace.csv", results)


if __name__ == "__main__":
    main()
