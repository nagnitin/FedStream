"""Week 2 validation-only architecture and ensemble search on real recordings."""
import csv
import json
from itertools import combinations, product
from pathlib import Path

import torch
from torch import nn
from .train import SEED, dataset, predict

OUT = Path(__file__).with_name("search")
FAMILIES = ("LSTM", "GRU", "RNN")
WIDTHS = (12, 24)
RATES = (.001, .005)
EPOCHS = 6
BATCH = 1024


class Network(nn.Module):
    def __init__(self, family, width):
        super().__init__()
        self.core = getattr(nn, family)(1, width, batch_first=True)
        self.head = nn.Sequential(nn.Linear(width, 5), nn.Softplus())

    def forward(self, x):
        seq, _ = self.core(torch.log1p(x).unsqueeze(-1))
        return 10 * self.head(seq[:, -1])


def save(name, rows):
    with (OUT / name).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def metrics(p, y):
    err = p.double() - y
    return err.square().mean().sqrt().item(), err.abs().mean().item()


def fit(family, width, lr, x, y, vx, vy, history):
    torch.manual_seed(SEED)
    shuffle = torch.Generator().manual_seed(SEED)
    model = Network(family, width)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    best = float("inf")
    config = dict(run=f"{family}-{width}-{lr}", family=family, hidden=width,
                  lr=lr, batch=BATCH, seed=SEED, epochs=EPOCHS,
                  parameters=sum(p.numel() for p in model.parameters()))
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for idx in torch.randperm(len(x), generator=shuffle).split(BATCH):
            opt.zero_grad()
            loss = (model(x[idx]) - y[idx]).square().mean()
            loss.backward()
            opt.step()
        model.eval()
        train = metrics(predict(model, x), y)[0]
        valid = metrics(predict(model, vx), vy)[0]
        history.append(dict(run=config["run"], epoch=epoch, train_mse=train**2,
                            validation_mse=valid**2))
        if valid < best:
            best = valid
            checkpoint = {k: v.clone() for k, v in model.state_dict().items()}
            record = dict(config, best_epoch=epoch, validation_rmse=valid)
    model.load_state_dict(checkpoint)
    print(record, flush=True)
    return record, model


def blends():
    for i in range(3):
        yield FAMILIES[i], tuple(int(i == j) for j in range(3))
    for i, j in combinations(range(3), 2):
        for w in (.25, .5, .75):
            yield f"{FAMILIES[i]} + {FAMILIES[j]} ({int(w*100)}/{int(100-w*100)})", tuple(
                w if k == i else 1-w if k == j else 0 for k in range(3))
    yield "All three", (1/3,)*3


def forecasts(models, x):
    outputs = [predict(m, x) for m in models]
    return {name: sum(w*p for w, p in zip(weights, outputs) if w)
            for name, weights in blends()}


def main():
    torch.set_num_threads(1)
    OUT.mkdir(exist_ok=True)
    _, x, y = dataset("train")
    _, vx, vy = dataset("validation")
    history, trials, models = [], [], []
    for family in FAMILIES:
        candidates = []
        for width, rate in product(WIDTHS, RATES):
            result, model = fit(family, width, rate, x, y, vx, vy, history)
            trials.append(result)
            candidates.append((result, model))
        winner, model = min(candidates, key=lambda c: c[0]["validation_rmse"])
        models.append(model)
        (OUT / (family + ".json")).write_text(json.dumps({
            "run": winner["run"], "weights": {k: v.tolist() for k,v in model.state_dict().items()}
        }) + "\n")
    save("epochs.csv", history)
    save("trials.csv", trials)
    scores = forecasts(models, vx)
    choices = []
    for name, weights in blends():
        rmse, mae = metrics(scores[name], vy)
        choices.append(dict(model=name, **dict(zip(FAMILIES, weights)),
                            validation_rmse=rmse, validation_mae=mae))
    selected = min(choices, key=lambda r: r["validation_rmse"])["model"]
    for row in choices:
        row["selected"] = int(row["model"] == selected)
    save("mixes.csv", choices)
    print("Locked before test:", selected, flush=True)

    ids, tx, ty = dataset("test")
    outputs = forecasts(models, tx)
    outputs["Last value"] = tx[:, -1:].expand_as(ty)
    outputs["Mean of 10"] = tx.mean(1, keepdim=True).expand_as(ty)
    rows = []
    for name, p in outputs.items():
        for h in range(6):
            col = slice(None) if not h else h-1
            rmse, mae = metrics(p[:, col], ty[:, col])
            rows.append(dict(model=name, ahead_s=h or "all", windows=len(ids),
                             rmse_mbps=rmse, mae_mbps=mae))
    save("test.csv", rows)
    # First contiguous test series, chosen by file order, never by fit.
    series = []
    for i, (phone, segment, time) in enumerate(ids[:120]):
        if (phone, segment) != ids[0][:2]:
            break
        series.append(dict(phone=phone, segment=segment, input_end=time,
                           actual_5s=ty[i, 4].item(), predicted_5s=outputs[selected][i, 4].item()))
    save("trace.csv", series)


if __name__ == "__main__":
    main()
