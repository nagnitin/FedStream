"""One communication round. Local adaptation never uses evaluation labels."""

import json, time
from pathlib import Path
import numpy as np
from together.week3.common import save
from together.week4.data import records, PREFIX

OUT = Path(__file__).parent
TRI = np.triu_indices(11)
KAPPAS = (1, 10, 100, 1000, 10000, 100000)


def design(rows):
    return np.column_stack((rows[:, :10], np.ones(len(rows))))


def summary(rows):
    x = design(rows)
    return np.r_[(x.T @ x)[TRI], (x.T @ rows[:, 10:]).ravel()]


def unpack(packet):
    a = np.empty((11, 11))
    a[TRI] = packet[:66]
    a[(TRI[1], TRI[0])] = packet[:66]
    return a, packet[66:].reshape(11, 5)


def solve(a, b, k, prior):
    return np.linalg.solve(a + k * np.eye(11), b + k * prior)


def adapt(rec, w, k):
    return solve(*unpack(summary(rec["data"][rec["origin"] + 5 <= PREFIX])), k, w)


def forecast(rec, w, k=None):
    x = design(rec["data"])
    out = x @ w
    if k is not None:
        mask = rec["origin"] >= PREFIX
        out[mask] = x[mask] @ adapt(rec, w, k)
    return np.maximum(0, out)


def rmse(p, y):
    return float(np.sqrt(np.mean((p - y) ** 2)))


def main():
    phones = [rec["data"] for _, rec in records("train")]
    packets = np.stack([summary(rows) for rows in phones])
    assert packets.shape == (95, 121)
    w = solve(*unpack(packets.sum(0)), 1, 0)
    # Independent pooled reference with the same penalized bias as the brief.
    pooled = np.concatenate(phones)
    x = design(pooled)
    central = np.linalg.solve(x.T @ x + np.eye(11), x.T @ pooled[:, 10:])
    diff = float(abs(w - central).max())
    assert diff < 1e-8
    valid = dict(records("validation"))
    tune = list(valid)[::2]
    scores = []
    for phone, rec in valid.items():
        idx = rec["origin"] >= PREFIX
        truth = rec["data"][idx, 10:]
        row = dict(
            phone=phone,
            role="tune" if phone in tune else "calibrate",
            global_rmse=rmse(forecast(rec, w)[idx], truth),
        )
        for k in KAPPAS:
            row[str(k)] = rmse(forecast(rec, w, k)[idx], truth)
        scores.append(row)
    k = min(
        KAPPAS,
        key=lambda v: np.mean([r[str(v)] for r in scores if r["role"] == "tune"]),
    )
    for row in scores:
        row["personal_rmse"] = row[str(k)]
    save(OUT / "validation.csv", scores)
    packet = summary(phones[0])
    a, b = unpack(packet)
    times = []
    for _ in range(6):
        start = time.perf_counter_ns()
        for _ in range(2000):
            solve(a, b, k, w)
        times.append((time.perf_counter_ns() - start) / 2e6)
    details = dict(
        kappa=k,
        lambda_global=1,
        max_abs_weight_error=diff,
        upload_bytes=int(packets[0].nbytes),
        host_us_per_solve=times[1:],
        weights=w.tolist(),
    )
    (OUT / "ridge.json").write_text(json.dumps(details, indent=2) + "\n")
    print(k, diff, np.median(times[1:]))
    tests = dict(records("test"))
    for name, strength in [("fed_ridge", None), ("pers_ridge", k)]:
        folder = OUT / "forecasts" / name
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            folder / "test.npz",
            phone=np.concatenate(
                [np.repeat(p, len(r["data"])) for p, r in tests.items()]
            ),
            segment=np.concatenate([r["segment"] for r in tests.values()]),
            stamp=np.concatenate([r["stamp"] for r in tests.values()]),
            mbps=np.concatenate([forecast(r, w, strength) for r in tests.values()]),
        )


if __name__ == "__main__":
    main()
