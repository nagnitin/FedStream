"""Build one tidy results sheet from the recorded Week 2 experiments."""
import csv
from pathlib import Path
from .verify import records

HERE = Path(__file__).resolve().parent


def build():
    rows = []

    def add(owner, run, metric, value, unit, source):
        rows.append([owner, run, metric, value, unit, source])

    for r in records("student1", "errors.csv"):
        label = r["model"] + (" overall" if r["ahead_s"] == "all" else " +" + r["ahead_s"] + "s")
        for key in ["rmse", "mae"]:
            add(1, label, key.upper(), r[key+"_mbps"], "Mbps", "errors.csv")
    for r in records("student1", "learning.csv"):
        add(1, "Epoch "+r["epoch"], "Validation RMSE", r["validation_rmse_mbps"], "Mbps", "learning.csv")
    for r in records("student1", "search/trials.csv"):
        add(1, r["run"], "Validation RMSE", r["validation_rmse"], "Mbps", "search/trials.csv")
    for r in records("student1", "search/mixes.csv"):
        add(1, "Search "+r["model"], "Validation RMSE", r["validation_rmse"], "Mbps", "search/mixes.csv")
    for r in records("student1", "search/test.csv"):
        if r["ahead_s"] == "all":
            for key in ("rmse", "mae"):
                add(1, "Search "+r["model"], "Test "+key.upper(), r[key+"_mbps"], "Mbps", "search/test.csv")
    for r in records("student2", "control.csv"):
        for key, unit in [("forecast_mbps","Mbps"),("decisions","chunks"),
                          ("next_kbps","kbps"),("mean_selected_kbps","kbps")]:
            if r[key]:
                add(2, r["mode"], key, r[key], unit, "control.csv")
    clients = records("student3", "clients.csv")
    for group in ["all","train","validation","test"]:
        part = [r for r in clients if group == "all" or r["split"] == group]
        add(3, group, "phones", len(part), "phones", "clients.csv")
        for key in ["segments","samples","windows"]:
            add(3, group, key, sum(int(r[key]) for r in part), key, "clients.csv")
    runs = records("student4", "measurements.csv")
    for r in runs:
        for key, unit in [("batch","windows"),("calls","calls"),("elapsed_s","s"),
                          ("tracker_s","s"),("energy_kwh","kWh"),("ms_per_call","ms"),
                          ("joules_per_call","J"),("cpu_kwh","kWh"),("ram_kwh","kWh"),("gpu_kwh","kWh")]:
            label = "raw_" + key if key in ("joules_per_call", "energy_kwh", "gpu_kwh") else key
            add(4, r["operation"]+" trial "+r["trial"], label, r[key], unit, "measurements.csv")
        r["cpu_ram"] = float(r["cpu_kwh"]) + float(r["ram_kwh"])
        add(4, r["operation"]+" trial "+r["trial"], "CPU + RAM per call",
            r["cpu_ram"]*3600000/int(r["calls"]), "J", "measurements.csv")
    for kind in ["predict", "train"]:
        selected = [r for r in runs if r["operation"] == kind]
        calls = sum(int(r["calls"]) for r in selected)
        for key, scale, label, unit in [("elapsed_s",1000,"Time per call","ms"),
                                        ("cpu_ram",3600000,"CPU + RAM per call","J")]:
            value = sum(float(r[key]) for r in selected) * scale / calls
            add(4, kind+" pooled", label, value, unit, "measurements.csv")
    from student1.week2.alternatives import read
    for r in read("comparison.csv"):
        for key,unit in [("test_rmse","Mbps"),("test_mae","Mbps"),("predict_ms","ms"),
                         ("predict_mJ","mJ"),("update_ms","ms"),("update_mJ","mJ"),
                         ("fit_s","s"),("predict_rss_MiB","MiB"),("update_rss_MiB","MiB"),
                         ("parameters","count"),("weight_bytes","bytes"),("resident_tensor_bytes","bytes"),
                         ("roundtrip_bytes","bytes"),("ten_client_bytes","bytes")]:
            if r[key]:
                add("Team",r["model"],key,r[key],unit,"efficiency/comparison.csv")
    return rows


if __name__ == "__main__":
    with (HERE/"results.csv").open("w", newline="") as stream:
        output = csv.writer(stream, lineterminator="\n")
        output.writerow(["Student","Experiment","Metric","Value","Unit","Source file"])
        output.writerows(build())
