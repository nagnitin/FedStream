"""Additional five-step bandwidth models. Inputs and targets are in Mbps."""
import csv
import json
from pathlib import Path
import torch
from torch import nn
from .search_models import FAMILIES, Network, OUT, blends, metrics
from .train import dataset, predict, restore

REPORT = Path(__file__).resolve().parents[2] / "together/week2/efficiency"
NEW = ("Ridge", "ARIMA", "MLP", "CNN", "TCN")
OPTIONS = {"Ridge": (1, 10000), "ARIMA": (1, 3), "MLP": (16, 32),
           "CNN": (8, 16), "TCN": (8, 16)}
BASE = ("Original", *FAMILIES, *NEW)


def write(name, rows):
    with (REPORT / name).open("w", newline="") as f:
        out = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        out.writeheader()
        out.writerows(rows)


def read(name):
    with (REPORT / name).open() as f:
        return list(csv.DictReader(f))


class IntegratedAR(nn.Module):
    """Pooled ARIMA(p,1,0) without drift. Collapse recursion to a linear map."""
    def __init__(self, order):
        super().__init__()
        self.coef = nn.Parameter(torch.zeros(order), requires_grad=False)
        self.register_buffer("derived", torch.zeros(order, 5), persistent=False)

    def prepare(self):
        # Rows propagate the response to each unit lag, most recent last.
        state = torch.eye(len(self.coef))
        forecasts = []
        for _ in range(5):
            step = state @ self.coef
            forecasts.append(step)
            state = torch.cat((state[:, 1:], step[:, None]), 1)
        self.derived.copy_(torch.stack(forecasts, 1).cumsum(1))

    def forward(self, x):
        changes = x[:, -len(self.coef)-1:].diff(dim=1)
        return (x[:, -1:] + changes @ self.derived).clamp_min(0)


class Temporal(nn.Module):
    def __init__(self, kind, size):
        super().__init__()
        if kind == "MLP":
            self.body = nn.Sequential(nn.Linear(10, size), nn.ReLU(), nn.Linear(size, 5))
        elif kind == "CNN":
            self.body = nn.Sequential(nn.Unflatten(1, (1, 10)), nn.Conv1d(1, size, 3),
                                      nn.ReLU(), nn.Flatten(), nn.Linear(8*size, 5))
        else:
            layers = [nn.Unflatten(1, (1, 10))]
            for d in (1, 2, 4):
                layers.extend([nn.ConstantPad1d((2*d, 0), 0),
                               nn.Conv1d(1 if d == 1 else size, size, 3, dilation=d), nn.ReLU()])
            self.body = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(size, 5))

    def forward(self, x):
        return 10 * nn.functional.softplus(self.body(torch.log1p(x)))


def create(name, setting):
    if name == "Ridge":
        return nn.Sequential(nn.Linear(10, 5), nn.ReLU())
    if name == "ARIMA":
        return IntegratedAR(setting)
    return Temporal(name, setting)


@torch.no_grad()
def solve(model, setting, x, y):
    if isinstance(model, IntegratedAR):
        # Predict the first future difference once per window, then recurse.
        a = x[:, -setting-1:].double().diff(dim=1)
        b = y[:, 0].double() - x[:, -1].double()
        model.coef.copy_(torch.linalg.solve(a.T@a, a.T@b))
        model.prepare()
    else:
        a, b = x.double(), y.double()
        ma, mb = a.mean(0), b.mean(0)
        a, b = a-ma, b-mb
        coef = torch.linalg.solve(a.T@a + setting*torch.eye(10), a.T@b)
        model[0].weight.copy_(coef.T)
        model[0].bias.copy_(mb-ma@coef)


def load(name):
    if name == "Original":
        return restore()
    if name in FAMILIES:
        saved = json.loads((OUT/(name+".json")).read_text())
        model = Network(name, int(saved["run"].split("-")[1]))
    else:
        saved = json.loads((REPORT/(name+".json")).read_text())
        model = create(name, saved["setting"])
    model.load_state_dict({k: torch.tensor(v) for k,v in saved["weights"].items()})
    if name == "ARIMA":
        model.prepare()
    return model.eval()


def fit(name, setting, x, y, vx, vy, history):
    torch.manual_seed(42)
    shuffle = torch.Generator().manual_seed(42)
    model = create(name, setting)
    closed = name in ("Ridge", "ARIMA")
    if not closed:
        opt = torch.optim.Adam(model.parameters(), lr=.005)
    best = float("inf")
    for epoch in range(1, 2 if closed else 7):
        if closed:
            solve(model, setting, x, y)
        else:
            model.train()
            for idx in torch.randperm(len(x), generator=shuffle).split(1024):
                opt.zero_grad()
                (model(x[idx])-y[idx]).square().mean().backward()
                opt.step()
        model.eval()
        tr = metrics(predict(model, x), y)[0]
        val = metrics(predict(model, vx), vy)[0]
        history.append(dict(model=name, setting=setting, epoch=epoch,
                            train_mse=tr**2, validation_mse=val**2))
        if val < best:
            best = val
            result = dict(setting=setting, epoch=epoch, validation_rmse=val,
                          weights={k:v.tolist() for k,v in model.state_dict().items()})
    return result


def main():
    torch.set_num_threads(1)
    _, x, y = dataset("train")
    _, vx, vy = dataset("validation")
    history = []
    for name in NEW:
        variants = [fit(name, s, x, y, vx, vy, history) for s in OPTIONS[name]]
        best = min(variants, key=lambda r:r["validation_rmse"])
        (REPORT/(name+".json")).write_text(json.dumps(best)+"\n")
        print(name, best["setting"], best["epoch"], best["validation_rmse"], flush=True)
    write("history.csv", history)
    _, tx, ty = dataset("test")
    rows = []
    for name in NEW:
        p = predict(load(name), tx)
        for i in range(6):
            h = i-1 if i else slice(None)
            rmse, mae = metrics(p[:, h], ty[:, h])
            rows.append(dict(model=name, ahead_s=i or "all", windows=len(tx),
                             rmse_mbps=rmse, mae_mbps=mae))
    write("errors.csv", rows)


if __name__ == "__main__":
    main()
