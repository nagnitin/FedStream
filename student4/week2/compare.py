"""Run on a laptop, separately from Colab training. One CPU thread."""
import csv
from pathlib import Path
from time import perf_counter
import psutil
import torch
from student1.week2.alternatives import BASE, FAMILIES, dataset, load, solve
from together.week2.efficiency.cost import MIX, NAMES
from student4.cpu_tracker import checked_energy, cpu_tracker

LOG = Path(__file__).with_name("costs.csv")


def measure(name, action, trial, x, y):
    training = action == "update"
    batch = 256 if training else 1
    if name in MIX:
        parts = [(w,load(n)) for n,w in zip(FAMILIES, MIX[name]) if w]
    elif name in BASE:
        model = load(name)
        if name in ("Ridge", "ARIMA"):
            from student1.week2.alternatives import REPORT
            import json
            setting = json.loads((REPORT/(name+".json")).read_text())["setting"]
        elif training:
            model.train()
            optimizer = torch.optim.Adam(model.parameters(), lr=.005)

    def call(i):
        j = i*batch % (len(x)-batch+1)
        a = x[j:j+batch]
        if not training:
            if name in MIX:
                return sum(w*m(a) for w,m in parts)
            if name == "Last value":
                return a[:, -1:].expand(-1,5).clone()
            if name == "Mean of 10":
                return a.mean(1,keepdim=True).expand(-1,5).clone()
            return model(a)
        b = y[j:j+batch]
        if name in ("Ridge", "ARIMA"):
            solve(model, setting, a, b)
        else:
            optimizer.zero_grad()
            loss = (model(a)-b).square().mean()
            loss.backward()
            optimizer.step()

    proc = psutil.Process()
    tracker = cpu_tracker("FedStream")
    with torch.set_grad_enabled(training):
        for i in range(30):
            call(i)
        tracker.start()
        try:
            start = perf_counter()
            peak = proc.memory_info().rss
            n = 0
            while perf_counter()-start < 5:
                for _ in range(8 if training else 128):
                    call(n)
                    n += 1
                peak = max(peak, proc.memory_info().rss)
            seconds = perf_counter()-start
        finally:
            tracker.stop()
    d = checked_energy(tracker)
    return dict(model=name, operation=action, trial=trial, batch=batch, calls=n,
                seconds=seconds, tracker_s=d.duration, cpu_kwh=d.cpu_energy,
                ram_kwh=d.ram_energy, gpu_kwh=d.gpu_energy, peak_rss_bytes=peak,
                cpu=d.cpu_model, method=tracker.cpu_method)


def main():
    torch.set_num_threads(1)
    _, x, y = dataset("train")
    jobs = [(m,"predict") for m in NAMES]+[(m,"update") for m in BASE]
    with LOG.open("w",newline="") as f:
        for trial, order in enumerate((jobs,jobs[::-1]),1):
            for name, action in order:
                row = measure(name,action,trial,x,y)
                if not f.tell():
                    out = csv.DictWriter(f,fieldnames=list(row),lineterminator="\n")
                    out.writeheader()
                out.writerow(row)
                f.flush()
                print(trial,name,action,row["calls"],flush=True)


if __name__ == "__main__":
    main()
