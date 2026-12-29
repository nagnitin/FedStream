"""Check the independently saved outputs after training and replay."""

import json
from student1.week3.checkpoint import restore, quantized
from student2.week3.replay import MODES, forecasts as replay_forecasts
import numpy as np, pandas as pd, torch
from student1.week2.train import dataset, predict
from student1.week2.alternatives import load
from student1.week2.search_models import Network, metrics
from student3.week2.phones import load_phone
from .common import ROOT


def check_plan(q, mode, phone, parts, forecasts):
    """Reconstruct causal planning inputs from byte counts, delays and archive rows."""
    observed = []
    base = []
    model = []
    buf = 0

    def discount(series):
        ratios = [
            abs(estimate / actual - 1)
            for estimate, actual in zip(series[:-1], observed[1:])
        ]
        return series[-1] / (1 + max(ratios[-5:], default=0))

    for row in q.itertuples():
        elapsed = row.delay_ms / 1000
        assert abs(row.rebuf_s - max(0, elapsed - buf)) < 1e-8
        buf = max(0, buf - elapsed) + 4
        if buf > 60:
            buf -= np.ceil((buf - 60) * 2) / 2
        assert abs(buf - row.buffer_s) < 1e-8
        if row.chunk == 48:
            break
        if mode == "BB":
            expected = [300, 750, 1200, 1850, 2850, 4300][
                int(np.clip((buf - 5) / 2, 0, 5))
            ]
            assert q.iloc[row.chunk].kbps == expected
            continue
        observed.append(row.size_bytes / (elapsed * 1e6))
        base.append(1 / np.mean(1 / np.array(observed[-5:])))
        expected = base[-1] if mode == "harmonic" else discount(base)
        name = mode.split("_")[0]
        if name in forecasts:
            stamp = parts[row.segment][9 + int(row.network_s)][0].isoformat()
            assert stamp == row.input_end
            model.append(
                max(
                    0.001,
                    forecasts[name][phone, row.segment, stamp].astype(float).mean(),
                )
                / 8
            )
            expected = model[-1] if name == mode else discount(model)
        if mode.endswith("_cap"):
            expected = min(expected, discount(base), observed[-1])
        np.testing.assert_allclose(row.next_MBps, expected, rtol=1e-8, atol=1e-12)


def main():
    torch.set_num_threads(1)
    a, b, c, d = [ROOT / f"student{i}/week3" for i in range(1, 5)]
    clients = pd.read_csv(ROOT / "student3/week2/clients.csv").set_index("phone")
    train = clients.query("split=='train'")
    ids, x, y = dataset("test")
    logs = pd.concat([pd.read_csv(c / f) for f in ["full95.csv", "rounds.csv"]])
    day = pd.read_csv(d / "battery.csv")
    assert clients.index.is_unique and clients.trace.is_unique
    assert clients.split.value_counts().to_dict() == {
        "train": 95,
        "validation": 20,
        "test": 20,
    }
    assert len(set(ids)) == len(ids) == 28387
    assert {p for p, _, _ in ids} == set(clients.query("split=='test'").index)
    idle = pd.read_csv(d / "idle.csv")
    assert set(idle.phone) == set(clients.index) - set(train.index)
    assert idle.after.between(0, 100).all() and idle.charging.isin([0, 1]).all()
    assert len(day) == 95 * 48 * 2 and len(idle) == 40 * 48
    assert all(
        sorted(slots) == list(range(1, 49))
        for _, slots in idle.groupby("phone")["round"]
    )
    assert not day.duplicated(["policy", "phone", "round"]).any()
    history = pd.read_csv(a / "history.csv")
    assert len(history) == 6 and set(zip(history.model, history.seconds)) == {
        (family, h) for family in ("LSTM", "CNN") for h in [10, 15, 20]
    }
    assert (
        history.test.eq(27920).all()
        and np.isfinite(history[["validation_rmse", "rmse", "mae"]]).all().all()
    )
    central = logs[logs.policy == "central95"]
    assert (
        central["round"].tolist() == list(range(1, 7))
        and central.windows.eq(train.windows.sum()).all()
    )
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
    for row in pd.read_csv(d / "scheduler.csv").itertuples():
        arm = day[day.policy == row.policy]
        completed = arm[arm.status == "trained"]
        assert len(completed) == 960
        assert arm.loc[arm.online == 0, "status"].eq("idle").all()
        assert row.offline_slots == (arm.online == 0).sum()
        assert (
            row.low_charge_updates
            == ((completed.before <= 40) & (completed.charging == 0)).sum()
        )
        assert row.clients == completed.phone.nunique()
        assert row.windows == train.loc[completed.phone, "windows"].sum()
        assert np.isclose(row.mean_final_pct, arm[arm["round"] == 48].after.mean())
        control = Day(train.windows.to_dict(), row.policy, zero_cost=True)
        for i in range(1, 49):
            control.tick(i)
        assert row.zero_cost_dropouts == sum(
            t["status"] == "dropout" for t in control.history
        )
        assert np.isclose(
            row.mean_net_cost_pp,
            np.mean([b.battery_level for b, _, _ in control.states.values()])
            - row.mean_final_pct,
        )
        end = logs[logs.policy == row.policy].iloc[-1]
        np.testing.assert_allclose([row.rmse, row.mae], [end.rmse, end.mae])
    assert day.after.between(0, 100).all()
    bounded = pd.read_csv(d / "budget_rounds.csv")
    from student4.week3.scheduler import step_joules

    for row in pd.read_csv(d / "budget.csv").itertuples():
        sub = bounded[bounded.policy == row.policy]
        assert list(sub["round"]) == list(range(1, 49))
        assert row.completed == 960 and row.dropouts == 0
        counts = []
        for old, new in zip(
            logs[logs.policy == row.policy].itertuples(), sub.itertuples(), strict=True
        ):
            sizes = train.loc[old.phones.split(), "windows"].clip(upper=1024)
            assert sizes.sum() == new.windows
            counts.extend(sizes)
        assert row.windows == sum(counts)
        assert np.isclose(
            row.training_J, sum(np.ceil(np.array(counts) / 256)) * step_joules()
        )
        np.testing.assert_allclose([row.rmse, row.mae], [new.rmse, new.mae])
    for r in pd.read_csv(a / "quantization.csv").itertuples():
        int8 = r.model == "lstm_int8"
        file = a / "models" / (r.model + ".pt")
        m = restore(file, int8)
        reference = load("LSTM")
        if int8:
            reference = quantized(reference)
            assert all(
                w.dtype == torch.qint8
                for w in [*m.core.get_weight().values(), m.head[0].weight()]
            )
        torch.testing.assert_close(predict(m, x), predict(reference, x), rtol=0, atol=0)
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
            assert p.shape == (len(ids), 5) and np.isfinite(p).all()
            forecasts[name] = replay_forecasts(name)
            np.testing.assert_array_equal(
                np.stack([forecasts[name][key] for key in ids]), p
            )
    chunks = pd.read_csv(b / "chunks.csv")
    scores = pd.read_csv(b / "stalls.csv")
    assert len(scores) == 20 * len(MODES) and len(chunks) == len(scores) * 48
    assert set(scores.phone) == set(clients.query("split=='test'").index)
    for p, group in scores.groupby("phone"):
        assert clients.loc[p, "split"] == "test"
        assert set(group["mode"]) == set(MODES)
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
            check_plan(q, r.mode, p, parts, forecasts)
    print(
        "PASS: FedAvg checkpoints, rounds, eligibility, day logs, forecast alignment, units and playback totals"
    )


if __name__ == "__main__":
    main()
