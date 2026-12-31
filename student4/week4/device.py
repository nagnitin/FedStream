"""Collect timed work intervals on a Raspberry Pi, then align external meter samples."""

import csv, json, platform, sys, time, math
from pathlib import Path
import numpy as np
from together.week3.common import ROOT, save

OUT = Path(__file__).parent
MODEL = Path("/proc/device-tree/model")


def operations():
    import torch
    from student1.week3.checkpoint import restore
    from student1.week4.fed_ridge import summary, unpack, solve
    from together.week4.data import records

    torch.set_num_threads(1)
    if (
        "qnnpack" in torch.backends.quantized.supported_engines
        and platform.machine().startswith(("arm", "aarch"))
    ):
        torch.backends.quantized.engine = "qnnpack"
    ridge = json.loads((ROOT / "student1/week4/ridge.json").read_text())
    cfg = json.loads((ROOT / "student2/week4/blend_config.json").read_text())["models"][
        "fed_ridge"
    ]
    _, r = next(records("train"))
    data = r["data"]
    x = torch.tensor(data[:256, :10], dtype=torch.float32)
    y = torch.tensor(data[:256, 10:], dtype=torch.float32)
    w = np.array(ridge["weights"])
    a, b = unpack(summary(data))
    personal = lambda: solve(a, b, ridge["kappa"], w)
    local = personal()
    v = np.r_[data[0, :10], 1.0]
    models = ROOT / "student1/week3/models"
    fp = restore(models / "lstm.pt", False)
    q = restore(models / "lstm_int8.pt", True)
    learner = restore(models / "lstm.pt", False).train()
    opt = torch.optim.Adam(learner.parameters(), lr=0.005)

    def step():
        opt.zero_grad()
        (learner(x) - y).square().mean().backward()
        opt.step()

    @torch.inference_mode()
    def infer(m):
        return m(x[:1])

    k = cfg["k"]
    history = np.maximum(0, np.column_stack([data[: k + 5, :10], np.ones(k + 5)]) @ w)

    def blend_update():
        weights = []
        for h in range(1, 6):
            obs = data[5 : k + 5, 9]
            rel = np.abs(history[5 - h : k + 5 - h, h - 1] - obs).sum() / max(
                1e-6 * k, obs.sum()
            )
            weights.append(math.exp(-rel / cfg["tau"]))
        weight = np.array(weights)
        return weight * history[-1] + (1 - weight) * data[k + 4, 9]

    return dict(
        ridge=lambda: np.maximum(v @ w, 0),
        personalized=lambda: np.maximum(v @ local, 0),
        lstm=lambda: infer(fp),
        int8=lambda: infer(q),
        train_step=step,
        summary=lambda: summary(data),
        solve=personal,
        blend=blend_update,
    )


def collect(smoke=False):
    if not smoke and (not MODEL.exists() or "Raspberry Pi" not in MODEL.read_text()):
        raise RuntimeError("Use a Raspberry Pi and start external logging first")
    ops = operations()
    for op in ops.values():
        op()
    if smoke:
        print("Smoke test passed for", list(ops))
        return
    if (OUT / "intervals.csv").exists():
        raise FileExistsError("Archive previous intervals first")
    device = MODEL.read_text().strip("\0")
    print("Idle baseline starting", flush=True)
    start = time.time()
    time.sleep(300)
    rows = [
        dict(
            device=device,
            os=platform.platform(),
            method="idle",
            trial=0,
            start=start,
            end=time.time(),
            count=0,
        )
    ]
    for j in range(3):
        names = list(ops)
        for name in names[3 * j :] + names[: 3 * j]:
            time.sleep(3)
            n = 0
            start = time.time()
            stop = time.monotonic() + 30
            while time.monotonic() < stop:
                ops[name]()
                n += 1
            rows.append(
                dict(
                    device=device,
                    os=platform.platform(),
                    method=name,
                    trial=j + 1,
                    start=start,
                    end=time.time(),
                    count=n,
                )
            )
            save(OUT / "intervals.csv", rows)


def integrate(t, p, a, b):
    if not (t[0] <= a < b <= t[-1]):
        raise ValueError("Missing samples at interval boundary")
    times = np.r_[a, t[(t > a) & (t < b)], b]
    if np.diff(times).max() > 2:
        raise ValueError("Meter sampling gap over two seconds")
    return np.trapezoid(np.interp(times, t, p), times)


def analyze(file):
    meter = np.genfromtxt(file, delimiter=",", names=True)
    t = meter["unix_s"]
    p = meter["volts"] * meter["amps"]
    if not (
        np.all(np.isfinite(t))
        and np.all(np.diff(t) > 0)
        and np.all(np.isfinite(p))
        and np.all(p >= 0)
    ):
        raise ValueError("Invalid timestamps or readings")
    with (OUT / "intervals.csv").open() as f:
        idle, *runs = list(csv.DictReader(f))
    a, b = float(idle["start"]), float(idle["end"])
    if idle["method"] != "idle" or b - a < 300:
        raise ValueError("Incomplete baseline")
    baseline = integrate(t, p, a, b) / (b - a)
    expected = {
        (name, j)
        for name in (
            "ridge",
            "personalized",
            "lstm",
            "int8",
            "train_step",
            "summary",
            "solve",
            "blend",
        )
        for j in (1, 2, 3)
    }
    if len(runs) != 24 or {(r["method"], int(r["trial"])) for r in runs} != expected:
        raise ValueError("Incomplete trials")
    for r in runs:
        prev = b
        a, b = float(r["start"]), float(r["end"])
        if a < prev or b - a < 29.9 or int(r["count"]) < 1:
            raise ValueError("Invalid measurement interval")
        joules = integrate(t, p, a, b)
        r.update(
            idle_W=baseline,
            total_J=joules,
            net_J_per_op=(joules - baseline * (b - a)) / int(r["count"]),
        )
    save(OUT / "device_energy.csv", runs)


if __name__ == "__main__":
    if sys.argv[1:] == ["smoke"]:
        collect(True)
    elif sys.argv[1:] == ["collect"]:
        collect()
    elif len(sys.argv) == 3 and sys.argv[1] == "analyze":
        analyze(sys.argv[2])
    else:
        raise SystemExit("Use smoke, collect or analyze meter.csv")
