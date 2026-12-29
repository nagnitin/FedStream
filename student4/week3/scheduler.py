"""Paired day simulation. Each tick represents 30 minutes."""

import csv, random, math
from student4.week1.battery_model import PhoneBattery, drain_from_joules
from together.week3.common import ROOT


def step_joules():
    with (ROOT / "student4/week2/costs.csv").open() as f:
        trials = [
            r for r in csv.DictReader(f) if r["model"] == "LSTM" and r["batch"] == "256"
        ]
    assert len(trials) == 2
    return (
        3.6e6
        * sum(float(r["cpu_kwh"]) + float(r["ram_kwh"]) for r in trials)
        / sum(int(r["calls"]) for r in trials)
    )


class Day:
    def __init__(self, sizes, policy, *, zero_cost=False):
        rng = random.Random(42)
        self.policy = policy
        unit = 0 if zero_cost else step_joules()
        self.cost = {p: math.ceil(n / 256) * unit for p, n in sizes.items()}
        self.states = {}
        self.history = []
        for i, p in enumerate(sizes):
            battery = PhoneBattery(
                i,
                rng.uniform(15, 100),
                False,
                drain_from_joules(self.cost[p], 4000, 3.85),
                12,
                rng.uniform(0.8, 2.2),
            )
            self.states[p] = (battery, rng.randrange(24, 36), rng.randrange(8, 15))

    def tick(self, r):
        # Start at 08:00. Same ranking and charge schedule in both arms.
        order = list(self.states)
        random.Random(1200 + r).shuffle(order)
        selected = []
        trained = []
        for p in order:
            b, start, length = self.states[p]
            b.is_charging = start <= r - 1 < start + length
            eligible = self.policy == "random" or b.is_charging or b.battery_level > 40
            before = b.battery_level
            # A phone with no power after background use cannot accept an invitation.
            available = (
                before + (b.charge_per_round if b.is_charging else 0) - b.idle_drain
            )
            online = available > 0
            status = b.advance_round(online and eligible and len(selected) < 20)
            if status != "idle":
                selected.append(p)
            if status == "trained":
                trained.append(p)
            self.history.append(
                dict(
                    policy=self.policy,
                    round=r,
                    phone=p,
                    before=before,
                    charging=int(b.is_charging),
                    online=int(online),
                    status=status,
                    after=b.battery_level,
                    training_J=(
                        min(self.cost[p], available * 554.4) if status != "idle" else 0
                    ),
                )
            )
        return trained


def summarize(day, sizes):
    baseline = Day(sizes, day.policy, zero_cost=True)
    for r in range(1, 49):
        baseline.tick(r)
    history = day.history
    successful = [a for a in history if a["status"] == "trained"]
    joules = sum(a["training_J"] for a in history)
    return dict(
        completed=len(successful),
        dropouts=sum(a["status"] == "dropout" for a in history),
        offline_slots=sum(1 - a["online"] for a in history),
        zero_cost_dropouts=sum(a["status"] == "dropout" for a in baseline.history),
        low_charge_updates=sum(
            a["before"] <= 40 and not a["charging"] for a in successful
        ),
        clients=len(set(a["phone"] for a in successful)),
        windows=sum(sizes[a["phone"]] for a in successful),
        training_J=joules,
        training_pp=joules / 554.4,
        joules_per_update=joules / len(successful),
        mean_final_pct=sum(b.battery_level for b, _, _ in day.states.values())
        / len(sizes),
        mean_net_cost_pp=sum(
            baseline.states[p][0].battery_level - day.states[p][0].battery_level
            for p in sizes
        )
        / len(sizes),
    )


def held_out_day():
    """Simulate validation and test batteries for completeness, never request updates."""
    from together.week3.common import save

    with (ROOT / "student3/week2/clients.csv").open() as f:
        sizes = {r["phone"]: 0 for r in csv.DictReader(f) if r["split"] != "train"}
    day = Day(sizes, "held-out")
    rows = []
    for r in range(1, 49):
        for p, (b, start, length) in day.states.items():
            b.is_charging = start <= r - 1 < start + length
            b.advance_round(False)
            rows.append(
                dict(
                    round=r, phone=p, charging=int(b.is_charging), after=b.battery_level
                )
            )
    save(ROOT / "student4/week3/idle.csv", rows)


if __name__ == "__main__":
    held_out_day()
