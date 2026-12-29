"""Replay the fixed Pensieve video on the longest contiguous stretch per phone."""

import importlib.util, itertools, tempfile
from pathlib import Path
import numpy as np
from student2.week2.mpc import prepare, bandwidth
from student3.week2.phones import assignments, load_phone
from together.week3.common import ROOT, save

OUT = ROOT / "student2/week3"
RATES = np.array([300, 750, 1200, 1850, 2850, 4300])
OPTIONS = {
    k: np.array(list(itertools.product(range(6), repeat=k))) for k in range(1, 6)
}


def engine(folder):
    prepare(folder)
    spec = importlib.util.spec_from_file_location("fixed_env", folder / "fixed_env.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.VIDEO_SIZE_FILE = str(folder / "video_size_")
    return mod.Environment


def choose(sizes, done, buf, last, mbs):
    # Keep the original planning index and last-max tie break from test/mpc.py.
    options = OPTIONS[min(5, 48 - done)]
    stalls = np.zeros(len(options))
    reward = np.zeros(len(options))
    smooth = np.zeros(len(options))
    for i, q in enumerate(options.T):
        dt = sizes[q, done + i + 1] / 1e6 / mbs
        stalls += np.maximum(dt - buf, 0)
        buf = np.maximum(buf - dt, 0) + 4
        reward += RATES[q]
        smooth += abs(RATES[q] - RATES[last])
        last = q
    score = reward / 1000 - 4.3 * stalls - smooth / 1000
    return int(options[-1 - score[::-1].argmax(), 0])


def forecasts(name):
    with np.load(ROOT / "student1/week3/forecasts" / name / "test.npz") as f:
        return dict(
            zip(zip(f["phone"], f["segment"], f["stamp"]), f["mbps"], strict=True)
        )


MODES = (
    "BB",
    "harmonic",
    "default",
    "ridge",
    "lstm",
    "ridge_guard",
    "lstm_guard",
    "harmonic_cap",
    "ridge_cap",
    "lstm_cap",
)


def play(env, p, segment, rows, mode, lookup, log):
    # Reserve the first ten complete samples for history. Index 1 covers (0,1].
    speeds = [0] + [v for _, v in rows[10:]]
    sim = env([np.arange(len(speeds), dtype=float)], [speeds])
    sizes = np.array(list(sim.video_size.values()))
    q = prev = 1
    obs, errors, reb, rates = [], [], [], []
    model_errors = []
    previous_model = None
    for k in range(1, 49):
        delay, _, buf, stall, size, _, end, _ = sim.get_video_chunk(q)
        assert end == (k == 48)
        rates.append(int(RATES[q]))
        reb.append(float(stall))
        row = dict(
            phone=p,
            mode=mode,
            segment=segment,
            chunk=k,
            kbps=rates[-1],
            delay_ms=delay,
            size_bytes=size,
            buffer_s=buf,
            rebuf_s=stall,
            network_s="",
            input_end="",
            next_MBps="",
        )
        log.append(row)
        if end:
            break
        clock = sim.last_mahimahi_time
        if k > 1:
            assert clock >= float(log[-2]["network_s"])
        row["network_s"] = clock
        if mode == "BB":
            q = int(np.clip((buf - 5) / 2, 0, 5))
            continue
        obs.append(size / delay / 1000)
        errors.append(abs(prev - obs[-1]) / obs[-1] if k > 1 else 0)
        prev = 1.0 / (sum(1.0 / float(v) for v in obs[-5:]) / len(obs[-5:]))
        guarded = prev / (1 + max(errors[-5:]))
        estimate = prev if mode == "harmonic" else guarded
        if lookup is not None:
            stamp = rows[9 + int(clock)][0].isoformat()
            row["input_end"] = stamp
            estimate = bandwidth(lookup[p, segment, stamp].tolist(), estimate)
            # Score only a prediction issued before the completed transfer.
            model_errors.append(
                0 if previous_model is None else abs(previous_model - obs[-1]) / obs[-1]
            )
            previous_model = estimate
            if mode.endswith(("_guard", "_cap")):
                estimate /= 1 + max(model_errors[-5:])
        if mode.endswith("_cap"):
            estimate = min(estimate, guarded, obs[-1])
        row["next_MBps"] = estimate
        q = choose(sizes, k, buf, q, estimate)
    delta = np.abs(np.diff(rates))
    return dict(
        phone=p,
        mode=mode,
        segment=segment,
        startup_s=reb[0],
        stall_s=sum(reb[1:]),
        stalls=sum(v > 0 for v in reb[1:]),
        mean_kbps=np.mean(rates),
        switches=np.count_nonzero(delta),
        qoe=(sum(rates) - delta.sum()) / 1000 - 4.3 * sum(reb),
    )


def main():
    results, log = [], []
    tables = {name: forecasts(name) for name in ("ridge", "lstm")}
    modes = {mode: tables.get(mode.split("_")[0]) for mode in MODES}
    with tempfile.TemporaryDirectory() as d:
        env = engine(Path(d))
        for p, (_, group) in assignments().items():
            if group != "test":
                continue
            segment, rows = max(load_phone(p).items(), key=lambda kv: len(kv[1]))
            for mode, lookup in modes.items():
                results.append(play(env, p, segment, rows, mode, lookup, log))
    save(OUT / "stalls.csv", results)
    save(OUT / "chunks.csv", log)


if __name__ == "__main__":
    main()
