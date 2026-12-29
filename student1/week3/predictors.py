"""Export the frozen Week 2 checkpoints and test dynamic quantization and history."""

import statistics, time
from .checkpoint import quantized, save_int8, restore
import torch, numpy as np
from torch import nn
from student1.week2.alternatives import load
from student1.week2.search_models import Network, metrics
from student1.week2.train import dataset, predict
from student3.week2.phones import assignments, load_phone
from together.week3.common import ROOT, save

OUT = ROOT / "student1/week3"


@torch.inference_mode()
def export():
    ids, x, y = dataset("test")
    models = {"ridge": load("Ridge"), "lstm": load("LSTM")}
    for name, m in models.items():
        folder = OUT / "forecasts" / name
        folder.mkdir(exist_ok=True, parents=True)
        phone, segment, stamp = zip(*ids)
        np.savez_compressed(
            folder / "test.npz",
            phone=phone,
            segment=segment,
            stamp=stamp,
            mbps=predict(m, x).numpy(),
        )
    models["lstm_int8"] = quantized(models["lstm"])
    rows = []
    for name in ["lstm", "lstm_int8"]:
        m = models[name]
        path = OUT / "models" / (name + ".pt")
        path.parent.mkdir(exist_ok=True)
        int8 = name == "lstm_int8"
        if int8:
            save_int8(m, path)
        else:
            torch.save(m.state_dict(), path)
        restored = restore(path, int8)
        torch.testing.assert_close(predict(restored, x), predict(m, x), rtol=0, atol=0)
        m = restored
        rmse, mae = metrics(predict(m, x), y)
        times = []
        for i in range(6):
            t = time.perf_counter_ns()
            for sample in x[:500].split(1):
                m(sample)
            if i:
                times.append((time.perf_counter_ns() - t) / 5e8)
        rows.append(
            dict(
                model=name,
                rmse=rmse,
                mae=mae,
                bytes=path.stat().st_size,
                median_ms=statistics.median(times),
                **{f"ms{j+1}": v for j, v in enumerate(times)},
            )
        )
    save(OUT / "quantization.csv", rows)


def history():
    groups = {s: [] for s in ("train", "validation", "test")}
    for p, (_, s) in assignments().items():
        for rows in load_phone(p).values():
            if len(rows) >= 25:
                groups[s].append(torch.tensor([v for _, v in rows]).unfold(0, 25, 1))
    tr, va, te = [torch.cat(g) for g in groups.values()]
    scores = []
    for family in ["LSTM", "CNN"]:
        for h in (10, 15, 20):
            torch.manual_seed(42)
            gen = torch.Generator().manual_seed(42)
            m = (
                Network("LSTM", 24)
                if family == "LSTM"
                else nn.Sequential(
                    nn.Unflatten(1, (1, h)),
                    nn.Conv1d(1, 16, 3),
                    nn.ReLU(),
                    nn.Flatten(),
                    nn.Linear(16 * (h - 2), 5),
                    nn.Softplus(),
                )
            )

            def forward(t):
                x = t[:, 20 - h : 20]
                return m(x) if family == "LSTM" else 10 * m(x.log1p())

            @torch.inference_mode()
            def evaluate(t):
                return metrics(
                    torch.cat([forward(b) for b in t.split(1024)]), t[:, 20:]
                )

            opt = torch.optim.Adam(m.parameters(), lr=0.005)
            best = float("inf")
            for e in range(1, 7):
                for idx in torch.randperm(len(tr), generator=gen).split(1024):
                    b = tr[idx]
                    opt.zero_grad()
                    loss = (forward(b) - b[:, 20:]).square().mean()
                    loss.backward()
                    opt.step()
                val = evaluate(va)[0]
                if val < best:
                    best = val
                    epoch = e
                    weights = {k: v.clone() for k, v in m.state_dict().items()}
            m.load_state_dict(weights)
            rmse, mae = evaluate(te)
            scores.append(
                dict(
                    model=family,
                    seconds=h,
                    epoch=epoch,
                    validation_rmse=best,
                    rmse=rmse,
                    mae=mae,
                    train=len(tr),
                    validation=len(va),
                    test=len(te),
                )
            )
            print(scores[-1], flush=True)
            save(OUT / "history.csv", scores)


if __name__ == "__main__":
    torch.set_num_threads(1)
    export()
    history()
