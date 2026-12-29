# Student 4 · Battery-aware selection

[Team report](../../together/week3/README.md) · [Day simulator](scheduler.py) · [Comparison](scheduler.csv)

The Week 1 battery model advances 48 half-hour slots starting at 08:00. The 95 training phones share identical starting states and charge patterns between policies. The other 40 phones receive idle-only trajectories and never train. Seed 42 draws initial charge uniformly from 15–100%, background use of 0.8–2.2 percentage points per slot, and charging starting at slot index 24–35 for 8–14 slots at 12 points per slot. These are synthetic scenarios.

Each slot uses the same shuffled order in both arms (seed 1200 + round). Random invites 20 without checking charge. Aware invites up to 20 charging phones or phones strictly above 40%. A powered-off phone can receive a random invitation. Failure to power an attempted update counts as a dropout, with no replacement. The 60 random failures affected 26 distinct phones. These failures largely reflect assumed background use. No training-induced battery savings can be inferred.

The proxy for one completed epoch is the number of 256-window batches rounded up times 0.03661 J, from the two Week 2 laptop LSTM update trials. The last partial batch counts as a full one. A 4,000 mAh, 3.85 V battery stores 55,440 J. The training_pp column sums percentage points across phones. Costs exclude failed work, communication and idle use. The simulator includes background drain and charging separately.

Aware completed 960 updates versus 900 for random. It used 199.36 vs 178.71 estimated training joules across the fleet. Mean final charge was about 85.56% for both policies. These values are estimates under one schedule, without a device power measurement.
