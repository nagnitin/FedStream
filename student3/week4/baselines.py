"""FedProx and FedPer with Flower aggregation, one logical client per training trace."""

import sys
from pathlib import Path
import torch
from flwr.server.strategy.aggregate import aggregate
from student3.week3.flower_lstm import Phone, start, train, assignments
from together.week3.common import save
from together.week4.data import PREFIX, records

OUT = Path(__file__).parent


def proximal(model, data, seed, mu):
    center = [p.detach().clone() for p in model.parameters()]
    opt = torch.optim.Adam(model.parameters(), lr=0.005)
    for idx in torch.randperm(
        len(data), generator=torch.Generator().manual_seed(seed)
    ).split(256):
        opt.zero_grad()
        loss = (model(data[idx, :10]) - data[idx, 10:]).square().mean()
        penalty = sum(
            (p - c).square().sum() for p, c in zip(model.parameters(), center)
        )
        (loss + mu * 0.5 * penalty).backward()
        opt.step()


def evaluate(model, held, personal, initial):
    # A new client's head is fitted exclusively on its own first 60 samples.
    errors = []
    for support, query in held:
        if personal:
            model.head.load_state_dict(initial)
            opt = torch.optim.Adam(model.head.parameters(), lr=0.005)
            with torch.no_grad():
                features = model.core(torch.log1p(support[:, :10]).unsqueeze(-1))[0][
                    :, -1
                ]
            for _ in range(30):
                opt.zero_grad()
                (10 * model.head(features) - support[:, 10:]).square().mean().backward()
                opt.step()
        with torch.no_grad():
            errors.append(model(query[:, :10]) - query[:, 10:])
    e = torch.cat(errors).double()
    return e.square().mean().sqrt().item(), e.abs().mean().item(), len(e)


def main(method):
    assert method in ("fedprox", "fedper")
    torch.set_num_threads(1)
    personal = method == "fedper"
    clients = [Phone(p) for p, (_, s) in assignments().items() if s == "train"]
    assert len(clients) == 95
    held = []
    for phone, rec in records("test"):
        w = torch.tensor(rec["data"], dtype=torch.float32)
        a = w[rec["origin"] + 5 <= PREFIX]
        q = w[rec["origin"] >= PREFIX]
        assert len(a) and len(q)
        held.append((a, q))
    global_model = start()
    initial = {k: v.clone() for k, v in global_model.head.state_dict().items()}
    local = start()
    heads = {}
    rows = []
    for r in range(1, 31):
        updates = []
        for client in clients:
            local.load_state_dict(global_model.state_dict())
            seed = r * 1000 + client.num
            if personal:
                local.head.load_state_dict(heads.get(client.num, initial))
                train(local, client.data, seed)
                heads[client.num] = {
                    k: v.clone() for k, v in local.head.state_dict().items()
                }
            else:
                proximal(local, client.data, seed, 0.1)
            shared = local.core if personal else local
            updates.append(
                (
                    [v.numpy().copy() for v in shared.state_dict().values()],
                    len(client.data),
                )
            )
        target = global_model.core if personal else global_model
        target.load_state_dict(
            dict(
                zip(
                    target.state_dict(),
                    map(torch.from_numpy, aggregate(updates)),
                    strict=True,
                )
            )
        )
        rmse, mae, n = evaluate(global_model, held, personal, initial)
        if personal:
            global_model.head.load_state_dict(initial)
        rows.append(
            dict(
                method=method,
                round=r,
                clients=len(clients),
                test_windows=n,
                rmse=rmse,
                mae=mae,
            )
        )
        print(rows[-1], flush=True)
    save(OUT / (method + ".csv"), rows)


if __name__ == "__main__":
    for method in sys.argv[1:] or ["fedprox", "fedper"]:
        main(method)
