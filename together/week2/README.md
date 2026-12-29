# Together | Week 2 results

## Week 2 efficiency results

[Training and forecast code](../../student1/week2/plots.py) · [Efficiency plotting code](../../together/week2/efficiency/graphs.py) · [Recorded predictions](../../student1/week2/search/trace.csv)

The first plot shows how forecast error changes with the prediction horizon. The second compares 120 five-second forecasts with observed bandwidth on the first test sequence.

![Error by horizon and observed versus predicted bandwidth](../../student1/week2/search/forecast.svg)

**[Read the full efficiency comparison with graphs](efficiency/README.md)** · [All 21 methods](efficiency/comparison.csv)

We added Ridge regression, ARIMA, a feed-forward network (MLP), a 1D CNN and a temporal convolutional network (TCN). The search LSTM achieved the lowest test RMSE at 4.624 Mbps. Ridge came close at 4.637 Mbps with 55 parameters instead of 2,717.

On the laptop, Ridge took **0.0154 ms** per five-value forecast against **0.1308 ms** for the search LSTM. That is about **8.5 times faster** in these two trials. Estimated energy per forecast was 0.215 mJ for Ridge and 1.822 mJ for the search LSTM.

![Training and validation loss by epoch for MLP, CNN and TCN](../../together/week2/efficiency/loss.svg)

![Accuracy versus prediction time](efficiency/tradeoff.svg)

The detailed report includes all trial settings, training curves, measured timings, estimated energy, memory and model transfer calculations. Testing on a real mobile device remains open.

[Team report](../../README.md) · [Shared results sheet](results.csv) · [Open the reproduction notebook in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week2/week2.ipynb)

**The team trained and tested a five-second bandwidth predictor using real Irish 4G recordings.** We used the ten-second input and five-second output agreed in Week 1. The player can now accept an external forecast. We also completed the one-recording-per-phone assignment and measured the predictor’s cost on a laptop.

## Week 2 model comparison

We tested **12 settings across LSTM, GRU and a basic RNN**, then combined their predictions in **10 ways**. Within that six-epoch search, the 25% LSTM and 75% GRU blend won on validation data. On the test phones its RMSE was 4.655 Mbps, compared with 4.624 for the standalone search LSTM. The original ten-epoch LSTM remains a separate reference with a different training budget.

**[See every setting, combination, loss curve and real forecast](../../student1/week2/search/README.md)**

![Training and validation loss on real 4G recordings](../../student1/week2/search/loss.svg)

![Learning rate and hidden size comparisons](../../student1/week2/search/tuning.svg)

![Validation and test results for all combinations](../../student1/week2/search/comparison.svg)

## Reading the shared sheet

Rows that start with **Search** show the new experiment. The individual configuration IDs include the network, hidden size and learning rate. Plain LSTM rows refer to the original run. The [results CSV](results.csv) is a single shared table in this repository. GitHub displays it directly. Download the raw file to filter it in Excel or Google Sheets. Each row includes the student number, experiment, metric, value, unit and source file. Team rows refer to the efficiency folder here. Numbered rows refer to each student’s Week 2 folder.

| Contribution | Principal finding | Where to verify |
| --- | --- | --- |
| [Student 1](../../student1/week2/) | LSTM test RMSE 4.653 Mbps and MAE 2.758 Mbps | [All horizons and baselines](../../student1/week2/errors.csv) |
| [Student 2](../../student2/week2/) | Changing the forecast from 0.4 to 12 Mbps changed the next selection from 300 to 4,300 kbps | [Three simulator runs](../../student2/week2/control.csv) |
| [Student 3](../../student3/week2/) | 95 training, 20 validation and 20 test phones | [135 assignments](../../student3/week2/clients.csv) |
| [Student 4](../../student4/week2/) | 0.284 ms and 3.94 mJ per prediction, 5.050 ms and 69.87 mJ per 256-window training step | [Laptop measurements](../../student4/week2/measurements.csv) |

RMSE emphasizes larger misses. The model improved that score against both baselines. Repeating the last speed had a slightly better MAE. We tested MPC with controlled forecasts only. The energy figures are CPU and RAM estimates based on load because direct power readings were unavailable.

## Reproduce the work

Use a clean checkout and a separate environment from Week 1 Flower. We tested the scripts on Python 3.14 with PyTorch 2.12.1 CPU and NumPy 2.5.1. The isolated laptop benchmark used NumPy 2.5.5 with CodeCarbon 3.3.3. Use the CPU wheel appropriate to your system. Run from the root with assertions enabled.

```bash
python -m pip install -r together/week2/requirements.txt
python -m together.week2.verify
python -m together.week2.efficiency.independent
```

The [verification script](verify.py) recreates the private file layout temporarily, checks every file against the archive, independently rebuilds windows and evaluates the saved weights. It checks the MPC input rules, the logged outcomes and the energy and time conversions. It also compares the saved sheet with the [sheet generator](results.py).

To repeat the experiments, use the order below. These commands replace generated files in the checkout. The MPC replay needs internet access and the hardware benchmark should run on a laptop. The [Colab notebook](week2.ipynb) uses the recorded laptop measurements and runs the other steps in a temporary clone.

```bash
python -m student3.week2.phones
python -m student1.week2.train
python -m student1.week2.search_models
python -m student1.week2.plots
python -m student1.week2.alternatives
python -m student2.week2.mpc
# Laptop only. Skip these three commands to retain the published costs.
python -m student4.week2.benchmark
python -m student4.week2.compare
python -m student4.week2.fit_times
# All environments
python -m together.week2.efficiency.cost
python -m together.week2.efficiency.graphs
python -m together.week2.results
python -m together.week2.verify
python -m together.week2.efficiency.independent
```

After retraining elsewhere with the published laptop measurements, use `python -m together.week2.verify --retrained` for the final check. The default command checks the published fit scores before retraining. Both modes recompute errors from the current checkpoints. The second mode reports the difference between fresh validation scores and separate laptop timing runs.

## Checks performed

The original Week 2 split, training and simulator controls were run twice. The assignment register, learning history, saved model, example predictions, errors and player results matched byte for byte across both runs on the same system. Repeated hardware measurements naturally varied. The sheet includes both trials and pooled figures. Future software versions and other processors can change results.
