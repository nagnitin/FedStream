"""Estimate per-operation laptop cost using sustained, repeated CPU workloads."""
import csv
from pathlib import Path
from time import perf_counter

import torch
from codecarbon import OfflineEmissionsTracker
from student1.week2.train import dataset, restore

HERE = Path(__file__).resolve().parent


def measure(kind, trial, x, y, seconds):
    model = restore()
    training = kind == "train"
    model.train(training)
    batch = 256 if training else 1
    opt = torch.optim.Adam(model.parameters(), lr=.005)

    def operation(i):
        start = (i * batch) % (len(x) - batch + 1)
        if training:
            opt.zero_grad()
            loss = (model(x[start:start+batch]) - y[start:start+batch]).square().mean()
            loss.backward()
            opt.step()
        else:
            model(x[start:start+batch])

    tracker = OfflineEmissionsTracker(
        project_name="FedStream", country_iso_code="IND", tracking_mode="process",
        measure_power_secs=1, save_to_file=False, save_to_api=False,
        log_level="warning", allow_multiple_runs=True)
    with torch.set_grad_enabled(training):
        for i in range(50):
            operation(i)
        tracker.start()
        try:
            start = perf_counter()
            n = 0
            while perf_counter() - start < seconds:
                operation(n)
                n += 1
            elapsed = perf_counter() - start
        finally:
            tracker.stop()
    data = tracker.final_emissions_data
    if data is None or not data.energy_consumed > 0:
        raise RuntimeError("CodeCarbon did not report usable energy")
    return [kind, trial, batch, n, elapsed, data.duration, data.energy_consumed,
            elapsed * 1000/n, data.energy_consumed * 3600000/n,
            data.cpu_energy, data.ram_energy, data.gpu_energy, data.cpu_model]


if __name__ == "__main__":
    torch.set_num_threads(1)
    _, x, y = dataset("train")
    rows = []
    for trial, order in enumerate([("predict", "train"), ("train", "predict")], 1):
        for kind in order:
            row = measure(kind, trial, x, y, 15)
            print(row, flush=True)
            rows.append(row)
    with (HERE / "measurements.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["operation","trial","batch","calls","elapsed_s","tracker_s",
                         "energy_kwh","ms_per_call","joules_per_call","cpu_kwh",
                         "ram_kwh","gpu_kwh","cpu"])
        writer.writerows(rows)
