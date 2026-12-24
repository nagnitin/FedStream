"""Combine saved laptop measurements with the current accuracy run."""
import csv
from student1.week2.alternatives import BASE, FAMILIES, NEW, REPORT, blends, load, read, write

ROOT = REPORT.parents[2]
MIX = dict(list(blends())[3:])
RULES = ("Last value", "Mean of 10")
NAMES = (*BASE, *MIX, *RULES)


def components(name):
    if name in MIX:
        return [m for m,w in zip(FAMILIES, MIX[name]) if w]
    return [] if name in RULES else [name]


def source(path):
    with (ROOT / path).open() as f:
        return list(csv.DictReader(f))


def measurements():
    return source("student4/week2/costs.csv")


def pooled(raw, name, op):
    runs = [r for r in raw if r["model"] == name and r["operation"] == op]
    if len(runs) != 2 or {r["trial"] for r in runs} != {"1","2"}:
        raise ValueError((name,op,"Need both laptop trials"))
    calls = sum(int(r["calls"]) for r in runs)
    ms = 1000*sum(float(r["seconds"]) for r in runs)/calls
    mj = 3.6e9*sum(float(r[k]) for r in runs for k in ("cpu_kwh","ram_kwh"))/calls
    rss = max(int(r["peak_rss_bytes"]) for r in runs)/2**20
    return ms,mj,rss


def build():
    raw = measurements()
    fits = {r["model"]:float(r["elapsed_s"]) for r in read("fit_times.csv")}
    accuracy = {r["model"]:r for r in source("student1/week2/search/test.csv")+read("errors.csv")
                if r["ahead_s"] == "all"}
    accuracy["Original"] = source("student1/week2/errors.csv")[0]
    models = {m:load(m) for m in BASE}
    table = []
    for name in NAMES:
        row = accuracy[name]
        parts = components(name)
        params = sum(p.numel() for m in parts for p in models[m].parameters())
        buffers = sum(b.numel() for m in parts for b in models[m].buffers())
        ms,mj,rss = pooled(raw,name,"predict")
        train = [pooled(raw,m,"update") for m in parts]
        table.append(dict(model=name, test_rmse=float(row["rmse_mbps"]), test_mae=float(row["mae_mbps"]),
                          predict_ms=ms, predict_mJ=mj, predict_rss_MiB=rss,
                          fit_s=sum(fits[m] for m in parts) if parts else "",
                          update_ms=sum(t[0] for t in train) if train else "",
                          update_mJ=sum(t[1] for t in train) if train else "",
                          update_rss_MiB=max(t[2] for t in train) if train else "",
                          parameters=params, weight_bytes=params*4, resident_tensor_bytes=(params+buffers)*4,
                          roundtrip_bytes=8*params, ten_client_bytes=80*params))
    return table


if __name__ == "__main__":
    write("comparison.csv",build())
