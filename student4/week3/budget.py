"""Exploratory paired compute budget. Same clients as the two full-epoch arms."""

import csv
import torch
from student3.week3.flower_lstm import (
    Phone,
    start,
    aggregate,
    dataset,
    metrics,
    predict,
    assignments,
    OUT,
    BAT,
)
from student4.week3.scheduler import Day, summarize
from together.week3.common import save

LIMIT = 4 * 256


def main():
    torch.set_num_threads(1)
    pool = {p: Phone(p) for p, (_, s) in assignments().items() if s == "train"}
    sizes = {p: min(len(c.data), LIMIT) for p, c in pool.items()}
    _, x, y = dataset("test")
    _, vx, vy = dataset("validation")
    with (OUT / "rounds.csv").open() as f:
        original = {
            (r["policy"], int(r["round"])): r["phones"].split()
            for r in csv.DictReader(f)
        }
    records = []
    summary = []
    for policy in ("random", "aware"):
        model = start()
        day = Day(sizes, policy)
        for r in range(1, 49):
            ids = day.tick(r)
            assert ids == original[policy, r]
            params = [v.numpy().copy() for v in model.state_dict().values()]
            updates = []
            for p in ids:
                phone = pool[p]
                # Use the identical shuffle and keep only its first four batches.
                w, n, _ = phone.fit(params, {"round": r, "limit": LIMIT})
                assert n == sizes[p]
                updates.append((w, n))
            model.load_state_dict(
                dict(
                    zip(
                        model.state_dict(),
                        map(torch.from_numpy, aggregate(updates)),
                        strict=True,
                    )
                )
            )
            model.eval()
            rmse, mae = metrics(predict(model, x), y)
            val = metrics(predict(model, vx), vy)[0]
            records.append(
                dict(
                    policy=policy,
                    round=r,
                    windows=sum(sizes[p] for p in ids),
                    validation_rmse=val,
                    rmse=rmse,
                    mae=mae,
                )
            )
        summary.append(
            dict(
                policy=policy,
                **summarize(day, sizes),
                validation_rmse=val,
                rmse=rmse,
                mae=mae
            )
        )
        print(summary[-1], flush=True)
    save(BAT / "budget_rounds.csv", records)
    save(BAT / "budget.csv", summary)


if __name__ == "__main__":
    main()
