"""Centralized CPU reference. Run python -m student1.week2.train."""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from student3.week2.phones import assignments, load_phone, windows

HERE = Path(__file__).resolve().parent
SEED = 42


class Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(1, 24, batch_first=True)
        self.head = nn.Sequential(nn.Linear(24, 5), nn.Softplus())

    def forward(self, x):
        sequence, _ = self.lstm(torch.log1p(x).unsqueeze(-1))
        return self.head(sequence[:, -1]) * 10


def dataset(split):
    ids, data = [], []
    for phone, (_, group) in assignments().items():
        if group == split:
            for segment, stamp, values in windows(load_phone(phone)):
                ids.append((phone, segment, stamp.isoformat()))
                data.append(values)
    rows = torch.tensor(data, dtype=torch.float32)
    return ids, rows[:, :10], rows[:, 10:]


def restore():
    model = Predictor()
    state = json.loads((HERE / "weights.json").read_text())
    model.load_state_dict({k: torch.tensor(v) for k, v in state.items()})
    return model.eval()


@torch.inference_mode()
def predict(model, x):
    return torch.cat([model(batch) for batch in x.split(1024)])


def main():
    torch.manual_seed(SEED)
    torch.set_num_threads(1)
    _, x, y = dataset("train")
    _, vx, vy = dataset("validation")
    model = Predictor()
    opt = torch.optim.Adam(model.parameters(), lr=.005)
    best = float("inf")
    with (HERE / "learning.csv").open("w", newline="") as f:
        log = csv.writer(f, lineterminator="\n")
        log.writerow(["epoch","validation_rmse_mbps","train_mse","validation_mse"])
        for epoch in range(1, 11):
            model.train()
            for idx in torch.randperm(len(x)).split(256):
                opt.zero_grad()
                loss = (model(x[idx]) - y[idx]).square().mean()
                loss.backward()
                opt.step()
            score = (predict(model.eval(), vx) - vy).square().mean().sqrt().item()
            train_mse = (predict(model, x) - y).double().square().mean().item()
            log.writerow([epoch, score, train_mse, score**2])
            print(epoch, score, flush=True)
            if score < best:
                best = score
                state = {k: v.tolist() for k, v in model.state_dict().items()}
                (HERE / "weights.json").write_text(json.dumps(state, indent=0)+"\n")
    ids, tx, ty = dataset("test")
    forecast = predict(restore(), tx)
    assert forecast.shape == ty.shape and torch.isfinite(forecast).all()
    with (HERE / "errors.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["model","ahead_s","windows","rmse_mbps","mae_mbps"])
        for label, estimate in [("LSTM", forecast), ("Last value", tx[:, -1:]),
                                ("Mean of 10", tx.mean(1, keepdim=True))]:
            error = (estimate - ty).double().numpy()
            for i in range(6):
                e = error[:, i-1] if i else error
                out.writerow([label, i or "all", len(ids), np.sqrt(np.mean(e**2)), np.mean(abs(e))])
    with (HERE / "examples.csv").open("w", newline="") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["phone","segment","last_input_time","ahead_s","actual_mbps","forecast_mbps"])
        for j in np.linspace(0, len(ids)-1, 10, dtype=int):
            for h in range(5):
                out.writerow([*ids[j], h+1, float(ty[j,h]), float(forecast[j,h])])


if __name__ == "__main__":
    main()
