# Student 4 · Availability, charge and training cost

[Matplotlib source](../../together/week3/figures.py) · [Rebuild both weeks](../../together/plot_results.py)

[Team report](../../together/week3/README.md) · [Day simulator](scheduler.py) · [Comparison](scheduler.csv) · [Compute limit](budget.py) · [Budget results](budget.csv)

The Week 1 model advances 48 half-hour slots from 08:00. The 95 training phones have paired starting states, charge patterns and random order (1200 + round). The other 40 phones have idle-only trajectories. Seed 42 draws initial charge uniformly from 15–100%, background use of 0.8–2.2 percentage points per slot, and a charging start at slot index 24–35 for 8–14 slots at 12 points per slot.

## What changed

The [original comparison](https://github.com/nagnitin/FedStream/blob/2f43861/student4/week3/scheduler.csv) recorded 60 failed random invitations even with training drain set to zero. Both arms now check whether charge after background use and charger input is positive before inviting anyone. This assumes availability is observable. Random takes the first 20 available phones. Aware also requires charging or initial charge strictly above 40%. A dropout means an invited phone lacked enough energy to finish training. Partial work is charged up to available energy.

Both policies excluded 338 offline phone-slots and completed 960 updates with zero dropouts. Across those updates, random involved 95 clients and aware involved 94. Each had zero failures under the zero-cost control. Aware avoided 276 unplugged low-charge updates but processed more windows. Its higher estimated energy does not support a battery-saving claim.

![Estimated training energy and low-charge updates over 48 slots](../../together/week3/energy.svg)

| Policy | Windows | Estimated training J | Test RMSE (Mbps) |
|---|---:|---:|---:|
| Random | 1,204,779 | 190.76 | 4.844 |
| Aware | 1,261,450 | 199.36 | 4.790 |
| Random, four batches | 826,322 | 127.23 | 5.431 |
| Aware, four batches | 827,609 | 126.90 | 5.301 |

The optional [paired runs](budget_rounds.csv) keep exactly the same invitations, seeds and local shuffle, taking at most 1,024 windows per update. Flower weights by windows actually used. The energy reduction comes from doing less work. Error increased in both cases.

## Accounting

Each 256-window batch costs about 0.03661 J using the two Week 2 laptop update trials. A final partial batch counts as full. A synthetic 4,000 mAh, 3.85 V battery stores 55,440 J. training_pp sums training energy in percentage points across phones. mean_net_cost_pp measures the average end-of-day charge difference against a zero-training-cost run after charging and saturation. The tiny differences are model outputs. Radio traffic and direct handset power measurements are outside this simulation.
