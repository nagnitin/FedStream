"""FedStream S4 | Week 1 battery simulation. Requires only Python 3.8+.

Run the demo with: python battery_model.py
Run the examples as tests with: python -m doctest -v battery_model.py

One step represents one fixed-length federated round. All rates are in
percentage points of a full battery per round. Demo rates are illustrative.
No background drain, charging taper or network cost is included.
"""

from dataclasses import dataclass
from decimal import Decimal
from math import isfinite


@dataclass
class PhoneBattery:
    """Battery state for one client. Set charging before each step if it changes.

    >>> phone = PhoneBattery("P01", 80, False, 0.5, 2)
    >>> phone.step(selected=True)     # unplugged training
    True
    >>> phone.battery_level
    79.5
    >>> phone.charging = True
    >>> phone.step(selected=True)     # gain 2 points and spend 0.5
    True
    >>> phone.battery_level
    81.0
    >>> phone.step(selected=False)    # charging while idle
    False
    >>> phone.battery_level
    83.0
    """

    phone_id: str
    battery_level: float
    charging: bool
    drain_per_round: float
    charge_per_round: float = 2.0

    def __post_init__(self):
        self._validate()

    def _validate(self):
        if not isinstance(self.charging, bool):
            raise TypeError("charging must be True or False")
        for name in ("battery_level", "drain_per_round", "charge_per_round"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise TypeError(f"{name} must be a number")
            if not 0 <= value <= 100 or not isfinite(value):
                raise ValueError(f"{name} must be between 0 and 100")

    def step(self, selected: bool) -> bool:
        """Advance one round, even for idle phones. Return whether training ran.

        The charger can supply power directly to training. Any surplus charges
        the battery up to 100%. If energy is insufficient for a complete round,
        the phone skips training and keeps any charge gained.
        """
        self._validate()
        if not isinstance(selected, bool):
            raise TypeError("selected must be True or False")

        incoming = self.charge_per_round if self.charging else 0.0
        # Decimal arithmetic keeps 0.7 + 0.1 sufficient for a 0.8-point round.
        available = Decimal(str(self.battery_level)) + Decimal(str(incoming))
        cost = Decimal(str(self.drain_per_round))
        trained = selected and available > 0 and available >= cost
        if trained:
            available -= cost
        self.battery_level = min(100.0, float(available))
        return trained


def demo():
    # Replace these example rates with your own estimates for each phone.
    phones = [
        PhoneBattery("P01", 80, False, 0.5),
        PhoneBattery("P02", 35, True, 0.8, charge_per_round=2.0),
        PhoneBattery("P03", 1, False, 0.6),
    ]
    # The training server supplies the selected IDs for each round.
    selections = [{"P01", "P02", "P03"}, {"P01", "P03"}, {"P02", "P03"}]
    print("Round  Phone  Charging  Before    After   Status")
    for number, selected_ids in enumerate(selections, start=1):
        if number == 3:
            phones[1].charging = False  # P02 is unplugged.
        for phone in phones:
            before = phone.battery_level
            selected = phone.phone_id in selected_ids
            trained = phone.step(selected)
            status = "trained" if trained else ("low battery" if selected else "idle")
            print(f"{number:>5}  {phone.phone_id:<5}  {str(phone.charging):<8}  "
                  f"{before:5.1f}%   {phone.battery_level:5.1f}%   {status}")


if __name__ == "__main__":
    demo()
