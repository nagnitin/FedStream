# Student 4 | What does one prediction or training step cost?

## Extended comparison

The [new benchmark](compare.py) measures all 21 forecast methods and 9 update workloads twice. The [60 raw trials](costs.csv) include timing, RSS and CodeCarbon estimates. The [full fit measurements](../../together/week2/efficiency/fit_times.csv) are separate from per-batch updates. The older 15-second reference experiment below used a different timing protocol.

[View all efficiency graphs and assumptions](../../together/week2/efficiency/README.md)

[Team report](../../README.md) · [Shared results sheet](../../together/week2/results.csv) · [Reproduction guide](../../together/week2/README.md)

**Week 2 finding.** On the test laptop, one prediction took about **0.284 ms** and one training step took **5.050 ms**. CodeCarbon estimated CPU and memory energy of **3.94 millijoules** per prediction and **69.87 millijoules** per training step. These are estimates from repeated work on this laptop. They do not measure phone battery drain.

## What we timed

We loaded [Student 1’s saved model](../../student1/week2/weights.json) and used real training windows. One prediction takes a single ten-second history and produces the next five speeds in one call. One training step accepts a batch of 256 windows, clears old gradients, computes the predictions and loss, propagates the error backwards and updates the weights with Adam. The two operations process different amounts of data.

| Workload | Trial | Calls | Mean time per call (ms) | Estimated CPU + RAM per call (mJ) |
| --- | ---: | ---: | ---: | ---: |
| Prediction | 1 | 75,125 | 0.200 | 2.79 |
| Prediction | 2 | 30,530 | 0.491 | 6.78 |
| Training step | 1 | 3,796 | 3.953 | 55.05 |
| Training step | 2 | 2,147 | 6.988 | 96.07 |

We used a Windows laptop with an Intel Core i5-13450HX, one PyTorch CPU thread and CodeCarbon 3.3.3 in offline process mode. Each trial started from a fresh copy of the saved model and ran 50 warm-up calls. We measured at least 15 seconds of repeated calls, sampling power every second. Trial 1 ran prediction first. Trial 2 reversed the order. The pooled values use total time or energy divided by total calls, so a faster trial contributes more observations.

## How reliable are the energy estimates?

CodeCarbon could not read a hardware energy meter or identify this CPU’s rated power. It used a load-based estimate with a default 64 W reference across 16 logical threads. The [CPU and RAM tracker](../cpu_tracker.py) skips GPU monitoring for these CPU-only operations. Background activity, tracker overhead and the fallback power model add uncertainty. These numbers are suitable for a preliminary laptop comparison.

The [raw measurements](measurements.csv) record CPU and RAM totals in `energy_kwh` and `joules_per_call`. The [results sheet](../../together/week2/results.csv) labels these raw values separately. Use the **CPU + RAM per call** rows for the figures above.

- Mean time in milliseconds = 1,000 × timed loop seconds / calls.
- Estimated joules per call = 3,600,000 × (CPU kWh + RAM kWh) / calls.
- The tracker interval includes startup and stop overhead around the loop. We did not subtract an idle baseline.

## Reproduce on a laptop

From the root run `python -m student4.week2.benchmark`, followed by `python -m together.week2.results`. The [benchmark](benchmark.py) reloads the checkpoint for each trial and leaves the original parameters unchanged. Repeat runs replace the measurement CSV and will vary with the hardware and system load. Use the published rows when comparing with this report.
