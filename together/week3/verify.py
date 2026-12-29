"""Check the independently saved outputs after training and replay."""

import json
import numpy as np, pandas as pd, torch
from student1.week2.train import dataset, predict
from student1.week2.alternatives import load
from student1.week2.search_models import Network, metrics
from student3.week2.phones import load_phone
from .common import ROOT


def main():
    torch.set_num_threads(1)
    a, b, c, d = [ROOT / f"student{i}/week3" for i in range(1, 5)]
    clients = pd.read_csv(ROOT / "student3/week2/clients.csv").set_index("phone")
    train = clients.query("split=='train'")
    ids, x, y = dataset("test")
    logs = pd.concat([pd.read_csv(c / f) for f in ["full95.csv", "rounds.csv"]])
    day = pd.read_csv(d / "battery.csv")
    assert len(day) == 95 * 48 * 2 and len(pd.read_csv(d / "idle.csv")) == 40 * 48
    for policy, n in [("pilot", 30), ("full", 30), ("random", 48), ("aware", 48)]:
        records = logs[logs.policy == policy]
        assert list(records["round"]) == list(range(1, n + 1))
        for r in records.itertuples():
            phones = r.phones.split()
            assert len(set(phones)) == r.participants == len(phones)
            assert train.loc[phones, "windows"].sum() == r.windows
            if policy == "full":
                assert len(phones) == 95
            if policy == "pilot":
                assert len(phones) == 20
            if policy in ["random", "aware"]:
                step = day[(day.policy == policy) & (day["round"] == r.round)]
                assert set(step.phone) == set(train.index)
                assert list(step[step.status == "trained"].phone) == phones
                if policy == "aware":
                    assert (
                        (step.status == "idle")
                        | (step.charging == 1)
                        | (step.before > 40)
                    ).all()
        model = Network("LSTM", 24)
        model.load_state_dict(
            {
                k: torch.tensor(v)
                for k, v in json.loads((c / (policy + ".json")).read_text()).items()
            }
        )
        np.testing.assert_allclose(
            metrics(predict(model.eval(), x), y), [r.rmse, r.mae], rtol=1e-5
        )
    for row in pd.read_csv(d / "scheduler.csv").itertuples():
        arm = day[day.policy == row.policy]
        assert row.dropouts == (arm.status == "dropout").sum()
        assert row.completed == (arm.status == "trained").sum()
        np.testing.assert_allclose(row.training_J, arm.training_J.sum())
    from student4.week3.scheduler import Day

    for policy in ["random", "aware"]:
        sim = Day(train.windows.to_dict(), policy)
        for r in range(1, 49):
            assert sim.tick(r) == list(
                day[
                    (day.policy == policy)
                    & (day["round"] == r)
                    & (day.status == "trained")
                ].phone
            )
        pd.testing.assert_frame_equal(
            pd.DataFrame(sim.history),
            day[day.policy == policy].reset_index(drop=True),
            check_dtype=False,
        )
    assert day.after.between(0, 100).all()
    for r in pd.read_csv(a / "quantization.csv").itertuples():
        m = load("LSTM")
        if r.model == "lstm_int8":
            m = torch.ao.quantization.quantize_dynamic(
                m, {torch.nn.LSTM, torch.nn.Linear}, dtype=torch.qint8
            )
        file = a / "models" / (r.model + ".pt")
        assert file.stat().st_size == r.bytes
        np.testing.assert_allclose(
            metrics(predict(m, x), y), [r.rmse, r.mae], rtol=1e-5
        )
    forecasts = {}
    for name in ["ridge", "lstm"]:
        with np.load(a / "forecasts" / name / "test.npz") as f:
            assert list(zip(f["phone"], f["segment"], f["stamp"])) == ids
            p = f["mbps"]
            np.testing.assert_allclose(
                p,
                predict(load("Ridge" if name == "ridge" else "LSTM"), x).numpy(),
                atol=2e-5,
            )
            forecasts[name] = dict(zip(ids, p))
    chunks = pd.read_csv(b / "chunks.csv")
    scores = pd.read_csv(b / "stalls.csv")
    assert len(scores) == 80 and len(chunks) == 3840
    for p, group in scores.groupby("phone"):
        assert clients.loc[p, "split"] == "test"
        assert set(group["mode"]) == {"BB", "default", "lstm", "ridge"}
        assert group.startup_s.nunique() == 1
        parts = load_phone(p)
        for r in group.itertuples():
            q = chunks[(chunks.phone == p) & (chunks["mode"] == r.mode)]
            assert list(q.chunk) == list(range(1, 49))
            stalls = q.rebuf_s.iloc[1:]
            delta = q.kbps.diff().abs()
            np.testing.assert_allclose(
                [r.stall_s, r.stalls, r.mean_kbps, r.switches, r.qoe],
                [
                    stalls.sum(),
                    (stalls > 0).sum(),
                    q.kbps.mean(),
                    (delta > 0).sum(),
                    (q.kbps.sum() - delta.sum()) / 1000 - 4.3 * q.rebuf_s.sum(),
                ],
            )
            if r.mode in forecasts:
                for t in q.iloc[:-1].itertuples():
                    stamp = parts[t.segment][9 + int(t.network_s)][0].isoformat()
                    assert stamp == t.input_end
                    np.testing.assert_allclose(
                        t.next_MBps,
                        max(
                            0.001,
                            forecasts[r.mode][p, t.segment, stamp].astype(float).mean(),
                        )
                        / 8,
                    )
    print(
        "PASS: FedAvg checkpoints, rounds, eligibility, day logs, forecast alignment, units and playback totals"
    )


if __name__ == "__main__":
    main()
