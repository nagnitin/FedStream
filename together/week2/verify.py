"""Independent cross-checks. Run from the repository root without Python -O."""
import csv
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import torch
from student1.week2.train import restore, predict
from student2.week2.mpc import bandwidth
from student3.week2.phones import ARCHIVE, partition

ROOT = Path(__file__).resolve().parents[2]


def records(owner, name):
    with (ROOT / owner / "week2" / name).open(newline="") as f:
        return list(csv.DictReader(f))


def check_data():
    clients = records("student3", "clients.csv")
    assert len(clients) == len({r["phone"] for r in clients}) == 135
    assert Counter(r["split"] for r in clients) == dict(train=95, validation=20, test=20)
    sets = {"test": [], "validation": []}
    keys = []
    with TemporaryDirectory() as td, ZipFile(ARCHIVE) as raw:
        folder = Path(td) / "phones"
        partition(folder)
        assert len(list(folder.rglob("*.csv"))) == 135
        assert {r["trace"] for r in clients} == {n for n in raw.namelist() if n.endswith(".csv")}
        for r in clients:
            path = folder / r["split"] / r["phone"]
            files = list(path.iterdir())
            assert len(files) == 1 and files[0].read_bytes() == raw.read(r["trace"])
            with files[0].open(encoding="utf-8-sig") as f:
                rows = list(csv.DictReader(f))
            assert len(rows) == int(r["samples"])
            assert len(set(x["Segment_ID"] for x in rows)) == int(r["segments"])
            speeds = np.array([float(x["Bandwidth_Mbps"]) for x in rows], dtype="float32")
            assert np.isfinite(speeds).all() and speeds.min() >= 0
            stamps = [datetime.fromisoformat(x["Timestamp"]) for x in rows]
            cuts = [0] + [j for j in range(1, len(rows))
                          if rows[j]["Segment_ID"] != rows[j-1]["Segment_ID"]
                          or (stamps[j] - stamps[j-1]).total_seconds() != 1] + [len(rows)]
            assert sum(max(0, b-a-14) for a,b in zip(cuts,cuts[1:])) == int(r["windows"])
            if r["split"] in sets:
                for a,b in zip(cuts,cuts[1:]):
                    if b-a < 15:
                        continue
                    sets[r["split"]].append(np.lib.stride_tricks.sliding_window_view(speeds[a:b], 15))
                    if r["split"] == "test":
                        keys.extend((r["phone"], rows[j]["Segment_ID"], stamps[j].isoformat())
                                    for j in range(a+9,b-5))
    assert sum(int(r["windows"]) for r in clients) == 182833
    print("PASS: 135 isolated file copies, 182833 windows")
    return np.vstack(sets["test"]), np.vstack(sets["validation"]), keys


def check_model(test, valid, keys):
    torch.set_num_threads(1)
    model = restore()
    def forecasts(data):
        return predict(model, torch.tensor(data[:, :10])).numpy()
    val_rmse = np.sqrt(np.mean((forecasts(valid) - valid[:, 10:])**2))
    best = min(float(r["validation_rmse_mbps"]) for r in records("student1", "learning.csv"))
    assert math.isclose(val_rmse, best, rel_tol=1e-5)
    y = test[:, 10:]
    methods = {"LSTM": forecasts(test), "Mean of 10": test[:, :10].mean(1, keepdims=True),
               "Last value": test[:, 9:10]}
    errors = records("student1", "errors.csv")
    assert len(errors) == 18
    for r in errors:
        assert int(r["windows"]) == len(test)
        e = (methods[r["model"]] - y).astype(float)
        if r["ahead_s"] != "all":
            e = e[:, int(r["ahead_s"])-1]
        assert math.isclose(np.sqrt(np.mean(e**2)), float(r["rmse_mbps"]), rel_tol=1e-5)
        assert math.isclose(np.mean(abs(e)), float(r["mae_mbps"]), rel_tol=1e-5)
    for r in records("student1", "examples.csv"):
        i = keys.index((r["phone"], r["segment"], r["last_input_time"]))
        j = int(r["ahead_s"]) - 1
        assert y[i,j] == float(r["actual_mbps"])
        assert math.isclose(methods["LSTM"][i,j], float(r["forecast_mbps"]), rel_tol=1e-5)
    print("PASS: validation checkpoint, all model errors and saved examples")


def check_player():
    assert bandwidth(None, 3) == 3 and bandwidth([4,6,8,10,12], 0) == 1
    assert bandwidth([0]*5, 1) == .001 / 8
    for bad in [[0]*4,[1]*6,[math.nan]*5,[-1]*5,[math.inf]*5]:
        try:
            bandwidth(bad, 1)
        except ValueError:
            continue
        raise AssertionError(bad)
    default, low, high = records("student2", "control.csv")
    assert all(int(r["decisions"]) == 47 for r in [default, low, high])
    assert int(low["next_kbps"]) < int(high["next_kbps"])
    print("PASS: forecast conversion, fallback, invalid inputs and control runs")


def check_energy():
    runs = records("student4", "measurements.csv")
    assert len(runs) == 4
    assert {(r["operation"],r["trial"]) for r in runs} == {(k,t) for k in ("predict","train") for t in ("1","2")}
    for r in runs:
        calls = int(r["calls"])
        assert int(r["batch"]) == (1 if r["operation"] == "predict" else 256)
        assert calls > 0 and float(r["elapsed_s"]) >= 15
        assert math.isclose(float(r["elapsed_s"])*1000/calls, float(r["ms_per_call"]))
        assert math.isclose(float(r["energy_kwh"])*3600000/calls, float(r["joules_per_call"]))
        assert r["cpu_method"].strip() and float(r["gpu_kwh"]) == 0
        cpu, ram = float(r["cpu_kwh"]), float(r["ram_kwh"])
        assert cpu > 0 and ram >= 0 and math.isfinite(cpu + ram)
        assert math.isclose(cpu + ram, float(r["energy_kwh"]))
        assert math.isfinite(float(r["elapsed_s"]))
    print("PASS: timing and energy calculations in both trials")


if __name__ == "__main__":
    from student1.week2.check_search import verify_search
    data = check_data()
    check_model(*data)
    verify_search(*data)
    from .audit import verify_alternatives, verify_cost
    verify_alternatives(*data[:2])
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--retrained",action="store_true",
                        help="Report validation differences against separate laptop timing runs")
    verify_cost(retrained=parser.parse_args().retrained)
    check_player()
    check_energy()
    from .results import build
    with (ROOT / "together/week2/results.csv").open() as f:
        sheet = list(csv.reader(f))[1:]
    assert sheet == [[str(v) for v in row] for row in build()]
    for op in ["train", "predict"]:
        data = [r for r in records("student4","measurements.csv") if r["operation"] == op]
        count = sum(int(r["calls"]) for r in data)
        energy = sum(float(r[k]) for r in data for k in ["cpu_kwh","ram_kwh"])
        pooled = [float(r[3]) for r in sheet if r[1] == op+" pooled"]
        assert math.isclose(pooled[1]*count/3600000, energy) and energy > 0
        assert math.isclose(pooled[0]*count/1000, sum(float(r["elapsed_s"]) for r in data))
    print("PASS: shared results sheet and pooled CPU + RAM estimates")
