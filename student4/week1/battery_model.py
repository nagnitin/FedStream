"""FedStream S4, Week 1. Run with Python 3.8+ or import PhoneBattery.

Example: python battery_model.py --phones 20 --rounds 10 --csv history.csv
All rates are percentage points (pp) per equal-length simulation round.
Demo values are synthetic. No machine learning or hardware readings are used.
"""

import argparse
import csv
import math
import random
from dataclasses import dataclass
from pathlib import Path


def drain_from_joules(energy_j: float, capacity_mah: float, voltage_v: float) -> float:
    """Convert one client's local training energy for a whole round into pp.

    A laptop estimate used here is a simulation proxy for phone energy.
    Multiply a per-step estimate by the number of local steps first.
    """
    if not all(math.isfinite(x) for x in (energy_j, capacity_mah, voltage_v)):
        raise ValueError("Energy, capacity and voltage must be finite.")
    if energy_j < 0 or capacity_mah <= 0 or voltage_v <= 0:
        raise ValueError("Use nonnegative energy and positive capacity and voltage.")
    full_battery_j = capacity_mah * voltage_v * 3.6
    return 100 * energy_j / full_battery_j


@dataclass
class PhoneBattery:
    phone_id: int
    battery_level: float             
    is_charging: bool
    drain_per_round: float           
    charge_per_round: float = 1.0    # Gross pp supplied while plugged in
    idle_drain: float = 0.0          # Background use in every round, even during training

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if not 0 <= self.battery_level <= 100:
            raise ValueError("Battery level must be between 0 and 100.")
        if not isinstance(self.is_charging, bool):
            raise ValueError("is_charging must be True or False.")
        for rate in (self.drain_per_round, self.charge_per_round, self.idle_drain):
            if not math.isfinite(rate) or rate < 0:
                raise ValueError("Battery rates must be finite and nonnegative.")

    def advance_round(self, selected: bool) -> str:
        """Update this phone once per global round. Set is_charging before calling.

        Charging and consumption happen concurrently. An attempted round that
        runs out of power uses the remaining charge and returns 'dropout'.
        The caller decides which phones participate.
        """
        self._validate()
        if not isinstance(selected, bool):
            raise ValueError("selected must be True or False.")

        supplied = self.charge_per_round if self.is_charging else 0.0
        available = self.battery_level + supplied - self.idle_drain
        if selected:
            remaining = available - self.drain_per_round
            # Absorb floating-point error when the battery exactly covers a round.
            completed = available > 0 and remaining >= -1e-12
            status = "trained" if completed else "dropout"
        else:
            remaining = available
            status = "idle"

        self.battery_level = round(max(0.0, min(100.0, remaining)), 12)
        return status


def simulate(num_phones=20, rounds=10, seed=42):
    """Yield one record per phone per round using reproducible example inputs."""
    if num_phones < 1 or rounds < 1:
        raise ValueError("Use at least one phone and one round.")
    rng = random.Random(seed)
    phones = [
        PhoneBattery(
            phone_id=i,
            battery_level=rng.randint(10, 95),
            is_charging=rng.random() < 0.25,
            drain_per_round=rng.choice([0.2, 0.3, 0.4, 0.5]),
            charge_per_round=1.0,
            idle_drain=0.05,
        )
        for i in range(1, num_phones + 1)
    ]

    for r in range(1, rounds + 1):
        # Simple demo only. A federated scheduler can supply these IDs later.
        selected_ids = set(rng.sample(range(1, num_phones + 1), min(5, num_phones)))
        for phone in phones:
            before = phone.battery_level
            status = phone.advance_round(selected=phone.phone_id in selected_ids)
            yield {
                "round": r,
                "phone_id": phone.phone_id,
                "charging": phone.is_charging,
                "status": status,
                "before_pct": before,
                "training_cost_pp_if_selected": phone.drain_per_round,
                "idle_drain_pp": phone.idle_drain,
                "charger_supply_pp": phone.charge_per_round if phone.is_charging else 0.0,
                "after_pct": phone.battery_level,
            }


def main():
    parser = argparse.ArgumentParser(description="FedStream battery simulation")
    parser.add_argument("--phones", type=int, default=20)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--csv", type=Path, help="Optional path for the full round history")
    args = parser.parse_args()
    if args.phones < 1 or args.rounds < 1:
        parser.error("Phone and round counts must both be positive.")

    history = list(simulate(args.phones, args.rounds, args.seed))
    print(f"Simulated {args.phones} phones for {args.rounds} rounds (example rates)")
    print("Phone  Charging  Start     End     Trained  Dropouts")
    for i in range(args.phones):
        records = history[i::args.phones]
        first, last = records[0], records[-1]
        trained = sum(row["status"] == "trained" for row in records)
        dropped = sum(row["status"] == "dropout" for row in records)
        print(f"{i+1:5}  {str(first['charging']):8}  {first['before_pct']:5.2f}%  "
              f"{last['after_pct']:6.2f}%  {trained:7}  {dropped:8}")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=history[0].keys())
            writer.writeheader()
            writer.writerows(history)
        print(f"Saved {len(history)} records to {args.csv}")


if __name__ == "__main__":
    main()
