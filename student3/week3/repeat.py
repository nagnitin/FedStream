"""Paired 95-client and pooled trials with a fixed recording split."""

import sys
import torch
from flwr.server.strategy.aggregate import aggregate
from student1.week2.search_models import Network, metrics
from student1.week2.train import dataset, predict
from student3.week2.phones import assignments
from .flower_lstm import Phone, OUT, train
from together.week3.common import save

SEEDS = (42, 43, 44, 45, 46)


def run(seed):
    assert seed in SEEDS
    torch.set_num_threads(1)
    clients = [Phone(p) for p, (_, split) in assignments().items() if split == "train"]
    data = torch.cat([c.data for c in clients])
    assert len(clients) == 95 and len(data) == 119881
    _, vx, vy = dataset("validation")
    _, x, y = dataset("test")
    rows = []
    for method in ("fedavg", "central"):
        torch.manual_seed(seed)
        model = Network("LSTM", 24)
        for step in range(1, 31 if method == "fedavg" else 7):
            if method == "fedavg":
                params = [v.numpy().copy() for v in model.state_dict().values()]
                updates = [
                    c.fit(params, dict(round=step, offset=(seed - 42) * 100000))
                    for c in clients
                ]
                weights = aggregate([(w, n) for w, n, _ in updates])
                model.load_state_dict(
                    dict(
                        zip(
                            model.state_dict(),
                            map(torch.from_numpy, weights),
                            strict=True,
                        )
                    )
                )
            else:
                train(model, data, seed + step + (seed - 42) * 100000)
            model.eval()
            rmse, mae = metrics(predict(model, x), y)
            val = metrics(predict(model, vx), vy)[0]
            rows.append(
                dict(
                    seed=seed,
                    method=method,
                    step=step,
                    validation_rmse=val,
                    rmse=rmse,
                    mae=mae,
                )
            )
            print(seed, method, step, rmse, flush=True)
    save(OUT / f"seed{seed}.csv", rows)


if __name__ == "__main__":
    for seed in map(int, sys.argv[1:]) if sys.argv[1:] else SEEDS:
        run(seed)
