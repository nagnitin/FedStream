"""Sequential Flower clients, one recording per client. Run as a module."""

import json, random
import torch
from flwr.client import NumPyClient
from flwr.server.strategy.aggregate import aggregate
from student3.week2.phones import assignments, windows, load_phone
from student1.week2.search_models import Network, metrics
from student1.week2.train import dataset, predict

from student4.week3.scheduler import Day
from together.week3.common import ROOT, save

OUT = ROOT / "student3/week3"
BAT = ROOT / "student4/week3"


def start():
    torch.manual_seed(42)
    return Network("LSTM", 24)


def train(model, data, seed):
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for idx in torch.randperm(
        len(data), generator=torch.Generator().manual_seed(seed)
    ).split(256):
        opt.zero_grad()
        loss = (model(data[idx, :10]) - data[idx, 10:]).square().mean()
        loss.backward()
        opt.step()


class Phone(NumPyClient):
    def __init__(self, p):
        self.num = int(p[-3:])
        self.data = torch.tensor([w for _, _, w in windows(load_phone(p))])

    def fit(self, parameters, config):
        model = Network("LSTM", 24)
        model.load_state_dict(
            dict(
                zip(model.state_dict(), map(torch.from_numpy, parameters), strict=True)
            )
        )
        train(model, self.data, config["round"] * 1000 + self.num)
        return (
            [v.numpy().copy() for v in model.state_dict().values()],
            len(self.data),
            {},
        )


def main(full=False):
    torch.set_num_threads(1)
    pool = {p: Phone(p) for p, (_, s) in assignments().items() if s == "train"}
    assert len(pool) == 95 and sum(len(c.data) for c in pool.values()) == 119881
    _, vx, vy = dataset("validation")
    _, x, y = dataset("test")

    def score(model):
        model.eval()
        return dict(
            validation_rmse=metrics(predict(model, vx), vy)[0],
            **dict(zip(("rmse", "mae"), metrics(predict(model, x), y)))
        )

    logs, history, summary = [], [], []
    small = random.Random(42).sample(list(pool), 20)
    cases = (
        [("full", list(pool))]
        if full
        else [("pilot", small), ("random", list(pool)), ("aware", list(pool))]
    )
    for name, ids in cases:
        clients = {p: pool[p] for p in ids}
        day = (
            None
            if name in ("pilot", "full")
            else Day({p: len(c.data) for p, c in clients.items()}, name)
        )
        model = start()
        rounds = 30 if day is None else 48
        for r in range(1, rounds + 1):
            selected = ids if day is None else day.tick(r)
            params = [v.numpy().copy() for v in model.state_dict().values()]
            updates = [clients[p].fit(params, {"round": r}) for p in selected]
            assert updates
            weights = aggregate([(w, n) for w, n, _ in updates])
            model.load_state_dict(
                dict(
                    zip(model.state_dict(), map(torch.from_numpy, weights), strict=True)
                )
            )
            logs.append(
                dict(
                    policy=name,
                    round=r,
                    participants=len(selected),
                    windows=sum(n for _, n, _ in updates),
                    phones=" ".join(selected),
                    **score(model)
                )
            )
            if r % 6 == 0:
                print(name, r, logs[-1]["rmse"], flush=True)
        (OUT / (name + ".json")).write_text(
            json.dumps({k: v.tolist() for k, v in model.state_dict().items()}) + "\n"
        )
        if day:
            history.extend(day.history)
            summary.append(
                dict(
                    policy=name,
                    rounds=rounds,
                    completed=sum(a["status"] == "trained" for a in day.history),
                    dropouts=sum(a["status"] == "dropout" for a in day.history),
                    training_J=sum(a["training_J"] for a in day.history),
                    training_pp=sum(a["training_J"] for a in day.history) / 554.4,
                    **score(model)
                )
            )
        if full:
            save(OUT / "full95.csv", logs)
            return
        if name == "aware":
            continue
        # Matched pool, same initialization and optimizer settings. Six centralized passes.
        data = torch.cat([c.data for c in clients.values()])
        central = start()
        for e in range(1, 7):
            train(central, data, 42 + e)
            logs.append(
                dict(
                    policy="central" + str(len(ids)),
                    round=e,
                    participants=len(ids),
                    windows=len(data),
                    phones="",
                    **score(central)
                )
            )
    save(OUT / "rounds.csv", logs)
    save(BAT / "battery.csv", history)
    save(BAT / "scheduler.csv", summary)


if __name__ == "__main__":
    main(full=True)
    main()
