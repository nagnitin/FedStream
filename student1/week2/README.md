# Student 1 | Can recent speed predict the next five seconds?

## Extended comparison

We added ten settings across five more families. The [training code](alternatives.py) keeps the recording split fixed and selects each checkpoint by validation RMSE. The earlier LSTM, GRU and RNN experiments are below.

[View all efficiency graphs and assumptions](../../together/week2/efficiency/README.md)

[Team report](../../README.md) · [Shared results sheet](../../together/week2/results.csv) · [Reproduction guide](../../together/week2/README.md)

## Week 2 model comparison

We tested **12 settings across LSTM, GRU and a basic RNN**, then combined their predictions in **10 ways**. Within that six-epoch search, the 25% LSTM and 75% GRU blend won on validation data. On the test phones its RMSE was 4.655 Mbps, compared with 4.624 for the standalone search LSTM. The original ten-epoch LSTM remains a separate reference with a different training budget.

**[See every setting, combination, loss curve and real forecast](search/README.md)**

![Training and validation loss on real 4G recordings](search/loss.svg)

![Learning rate and hidden size comparisons](search/tuning.svg)

![Validation and test results for all combinations](search/comparison.svg)

## Original LSTM reference

**Week 2 finding.** We trained a long short-term memory network (LSTM) on real Irish 4G recordings. On 20 recordings the network had never seen during fitting or model selection, its root mean squared error (RMSE) was **4.653 Mbps**. It made fewer large errors in aggregate than either simple comparison rule. Repeating the last reading had a slightly lower mean absolute error (MAE).

## How we tested it

We used [Student 3’s split](../../student3/week2/clients.csv). The 95 training recordings supplied 119,881 examples. Another 20 recordings supplied 34,565 validation examples to select the best training round, called an epoch. We kept the last 20 recordings separate for the final test. Every example uses ten consecutive seconds as input and five later readings as targets. No example crosses a recording or segment boundary.

We trained for ten epochs and saved the model with the lowest validation RMSE, **epoch 6 at 7.031 Mbps**. The validation and test groups cover different journeys, so their error levels can differ. The test contains 28,387 overlapping windows, or 141,935 forecast values. Longer recordings have more influence because every value counts equally.

| Method | RMSE (Mbps) | MAE (Mbps) |
| --- | ---: | ---: |
| LSTM | 4.653 | 2.758 |
| Repeat the latest speed | 5.049 | 2.748 |
| Repeat the mean of the last ten speeds | 5.267 | 3.019 |

RMSE gives larger misses extra weight. MAE gives the typical absolute difference in the original units. Relative to repeating the latest speed, the LSTM lowered RMSE by **7.85%** while increasing MAE by about **0.009 Mbps**.

| Seconds ahead | 1 | 2 | 3 | 4 | 5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| RMSE (Mbps) | 3.468 | 4.296 | 4.780 | 5.100 | 5.374 |
| MAE (Mbps) | 1.984 | 2.525 | 2.868 | 3.092 | 3.319 |

The error grew with the forecast horizon. For example, the first [saved example](examples.csv) had an actual next reading of 0.928 Mbps and a prediction of 2.139 Mbps. A player relying on that prediction could choose a quality too high for the link. Measuring playback impact is a separate experiment.

## Reproduce the result

Run `python -m student1.week2.train` from the repository root. The [training script](train.py) uses one CPU thread, seed 42, a single 24-unit LSTM, log(1 + Mbps) inputs and five nonnegative outputs. Adam minimizes mean squared error with learning rate 0.005 and batches of up to 256 windows.

- [Validation history](learning.csv) records the selection criterion.
- [Model parameters](weights.json) reload through `restore()` without retraining.
- [Complete test metrics](errors.csv) include all three methods at every horizon.
- [Examples](examples.csv) contain ten evenly spaced test windows and their five actual and predicted values.

This is centralized training. It is separate from the synthetic Flower experiment in Week 1.
