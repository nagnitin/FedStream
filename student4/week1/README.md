# Student 4 | Simulating phone battery use during training

[Team index](../../README.md) · [Shared model format](../../together/week1/README.md)

**Student 4 · Energy and Efficiency Lead · Bhargab Saikia**

**Week 1 outcome.** We built a model that records the charge left on a phone after each training round. Every phone has its own starting battery level, charging state and training cost. This gives us a way to test what happens when a phone lacks enough energy to finish an update.

## What happened in the simulation

We followed 20 simulated phones for ten rounds. In each round, we randomly selected five phones to train. The others stayed idle but continued to use a small amount of power.

| Outcome | Records | Interpretation |
| --- | ---: | --- |
| Training completed | 50 | Every selected phone had enough simulated energy in this run. |
| Idle | 150 | These phones still used background power and could receive charge. |
| Dropped out | 0 | No selected phone ran out of charge in this particular run. |
| **Total** | **200** | One observation per phone per round. |

## Why a phone can train and still gain charge

In round 1, phone 3 trained while charging. It started at 79%, received 1.0 pp, spent 0.05 pp on background use and 0.5 pp on training, and finished at **79.45%**. The column `training_cost_pp_if_selected` lists a phone’s configured cost even on idle rows. Count that cost only when the phone attempts training.

## What happens near an empty battery?

We checked a phone with 0.1% charge and a training cost of 0.5 percentage points. With no charger connected, the model recorded a dropout and stopped at zero. We also checked that a charging phone never exceeds 100%. These cases exercise behaviour that did not occur in the main run.

## How the battery changes

The main model applies these rates in **percentage points (pp) per round**. A decline from 80% to 79.5% costs 0.5 pp.

| Component | Command-line simulation |
| --- | --- |
| Initial level | Random integer from 10% to 95% |
| Charging state | 25% chance of starting plugged in, fixed for the run |
| Charger supply | +1.0 pp when plugged in |
| Background drain | −0.05 pp every round, including idle rounds |
| Training cost | 0.2, 0.3, 0.4 or 0.5 pp assigned to each phone at initialization |

Each round, the command-line simulator randomly selects up to five phones. It adds charger supply, subtracts background drain, then deducts training cost for selected phones. The final level stays between 0% and 100%.

| Status | Meaning |
| --- | --- |
| `trained` | The selected phone completed its update. |
| `idle` | The phone was unselected. Only charging and background drain apply. |
| `dropout` | The selected phone lacked enough energy to finish. Its remaining charge fell to zero. |

## What the result means for FedStream

The [saved history](sample_battery_history.csv) reproduced all 200 records when we repeated the same settings. The rates are simulated. We did not measure energy on a real phone or run the Flower model inside this test. The 50 completed updates here and the 50 in Student 3’s experiment belong to different simulations.


<details>
<summary>How to reproduce the work and inspect the files</summary>

## Quick start

From the root of the [FedStream repository](https://github.com/nagnitin/FedStream), run the following commands with Python 3.8 or newer. The command-line simulation uses only the standard library.

```bash
cd student4/week1
python battery_model.py --phones 20 --rounds 10 --seed 42 --csv history.csv
```

The terminal shows each phone’s starting and ending battery levels, completed rounds and dropouts. The command writes **200 data rows** to `history.csv`, one per phone per round. Omit `--csv` for a terminal summary only. Choose a new filename to keep an earlier run.

| Option | Default | Purpose |
| --- | --- | --- |
| `--phones` | `20` | Number of simulated clients |
| `--rounds` | `10` | Number of equal-length global rounds |
| `--seed` | `42` | Reproduce the initial phone states and random selections |
| `--csv` | No file | Save the complete history to the specified path |

## Verify the Week 1 battery model

The required fields are `battery_level` (current percent), `is_charging` (plugged in or unplugged) and `drain_per_round` (training cost in percentage points). The [main implementation](battery_model.py) stores these independently for each phone. The command-line run is sufficient to reproduce the Week 1 battery experiment.

The following checks use a 0.5 pp training cost, a 1.0 pp charger supply and zero background drain. The command-line example above uses a separate 0.05 pp background drain.

| Start | Charging | Selected | Expected status | End |
| ---: | --- | --- | --- | ---: |
| 50% | No | Yes | trained | 49.5% |
| 50% | Yes | Yes | trained | 50.5% |
| 99.9% | Yes | No | idle | 100% |
| 0.1% | No | Yes | dropout | 0% |

All four cases passed. The seed-42 command also reproduced all 200 rows of the saved example. To check a fresh run, execute this snippet from the same directory after generating `history.csv`.

```python
import csv
from collections import Counter

def read_rows(path):
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))

rows = read_rows("history.csv")
assert rows == read_rows("sample_battery_history.csv")
print(Counter(row["status"] for row in rows))
```

Changing the seed, phone count or round count changes the expected history. For a custom run, check that the number of rows equals phones × rounds and that every ending level is between 0 and 100.

## Compare selection policies (optional)

Keep [visual_simulation.py](visual_simulation.py) beside [battery_model.py](battery_model.py). Run the app on a desktop with Tkinter available.

```bash
python visual_simulation.py
```

Both policies start with copies of the same 20 phones and use the same shuffled phone order each round.

| Policy | Which phones train? |
| --- | --- |
| Random | The first five phones in the shuffled order, regardless of charge |
| Battery-aware | The first five eligible phones, or fewer if necessary. A phone qualifies if it is plugged in or its battery is **above 40%**. |

Select **Step** for one round or **Play** for continuous simulation. Click a phone to inspect its battery history. **Plug in** and **Unplug** change that phone in both simulations. **Export CSV** saves both policies, with 40 rows per round. **Reset** clears the current run.

**Try this experiment.** Select an unplugged phone below 40% and advance a few rounds. Under the battery-aware policy it stays idle but still loses background charge. Plug it in and it becomes eligible immediately. Compare completed rounds alongside dropouts because the two policies may attempt different numbers of updates.

## Interpret the history columns

| Columns | How to use them |
| --- | --- |
| `round`, `phone_id` | Together identify one state transition. |
| `charging`, `charger_supply_pp` | Charging flag and energy supplied during that round in percentage points. |
| `before_pct`, `after_pct` | The previous and updated charge levels. Each phone carries its ending level into its next round. |
| `idle_drain_pp`, `training_cost_pp_if_selected` | Background consumption and the additional cost of attempting an update. |
| `status` | Outcome of the battery calculation. A trained row means that the simulation could fund an update. |

The battery simulation and [Flower experiment](../../student3/week1/README.md) run independently. The two runs happen to have 50 completed updates each, but they use different client populations and round counts. Their records cannot be paired by phone ID.

## Use the model in a training loop

Create each phone once. Update its charging state as needed and call `advance_round` once per global round, including when the phone is idle.

```python
from battery_model import PhoneBattery

phone = PhoneBattery(
    phone_id=3,
    battery_level=79.0,
    is_charging=True,
    drain_per_round=0.5,
    charge_per_round=1.0,
    idle_drain=0.05,
)
status = phone.advance_round(selected=True)
print(status, phone.battery_level)  # trained 79.45
```

[Battery model 2](battery_model2.py) is a separate three-phone teaching example. Its `step()` method returns a Boolean and skips training when the available charge is insufficient. It omits background drain. Use the main model for dropout analysis and the desktop app.

```bash
python battery_model2.py
python -m doctest -v battery_model2.py
```

## Optional energy profiling

[Energy profiler](energy_profiler.py) times a loop that squares integers and uses CodeCarbon to estimate emissions. [Emissions log](emissions.csv) contains example tracking records. The workload is a profiler check, so its results cannot establish the energy cost of a FedStream training round.

**Before running the profiler**, replace `import timer` with `import time` in `energy_profiler.py`. The script calls `time.perf_counter()`.

```bash
python -m pip install codecarbon
python energy_profiler.py
```

For later calibration, use `drain_from_joules(energy_j, capacity_mah, voltage_v)` from the main model. Supply the total energy for one client’s full local round. If the estimate covers one step, multiply it by the number of local steps first. Use energy in joules, not the carbon emissions value in kg CO₂e. Label laptop-derived estimates as simulation inputs until validated on a phone.

</details>
