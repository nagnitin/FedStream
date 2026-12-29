"""Time actual local update workloads. Read package counters only when accessible."""

import csv
from pathlib import Path
from time import monotonic, process_time
import torch
from student3.week3.flower_lstm import Phone, assignments, start, OUT, BAT
from together.week3.common import save


def counters():
    meters = {}
    for path in Path("/sys/class/powercap").glob("intel-rapl:*"):
        if path.name.count(":") != 1:
            continue
        try:
            if (path / "name").read_text().strip().startswith("package-"):
                sensor = path / "energy_uj"
                int(sensor.read_text())
                meters[sensor] = int((path / "max_energy_range_uj").read_text())
        except OSError:
            return {}
    return meters


def read(meters):
    return {s: int(s.read_text()) for s in meters}


def main():
    torch.set_num_threads(1)
    meters = counters()
    print("Package sensors", list(meters), flush=True)
    pool = {p: Phone(p) for p, (_, split) in assignments().items() if split == "train"}
    with (OUT / "rounds.csv").open() as f:
        groups = {
            (r["policy"], int(r["round"])): r["phones"].split()
            for r in csv.DictReader(f)
        }
    params = [t.numpy().copy() for t in start().state_dict().values()]
    next(iter(pool.values())).fit(params, {"round": 1})
    records = []
    cases = [(policy, cap) for policy in ("random", "aware") for cap in (False, True)]
    for step in range(1, 49):
        for policy, cap in cases[step % 4 :] + cases[: step % 4]:
            phones = groups[policy, step]
            cfg = {"round": step}
            if cap:
                cfg["limit"] = 1024
            before = read(meters)
            cpu = process_time()
            start_s = monotonic()
            windows = sum(pool[p].fit(params, cfg)[1] for p in phones)
            elapsed = monotonic() - start_s
            used = process_time() - cpu
            after = read(meters)
            energy = (
                sum((after[s] - before[s]) % meters[s] for s in meters) / 1e6
                if meters
                else ""
            )
            records.append(
                dict(
                    policy=policy,
                    budget="four" if cap else "full",
                    slot=step,
                    clients=len(phones),
                    windows=windows,
                    cpu_s=used,
                    wall_s=elapsed,
                    package_J=energy,
                )
            )
    save(BAT / "workload.csv", records)


if __name__ == "__main__":
    main()
