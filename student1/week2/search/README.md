# Week 2 | Which model predicts mobile bandwidth best?

[See the expanded comparison of 21 forecasts and their efficiency](../../../together/week2/efficiency/README.md). The results below describe the earlier recurrent search.

**Within the new six-epoch search, a forecast made from 25% LSTM and 75% GRU had the lowest validation RMSE (7.237 Mbps).** On the held-out phones, that blend scored 4.655 Mbps. The standalone search LSTM scored 4.624 Mbps there. We kept the validation choice fixed. The extra model offered no clear test advantage in this run.

The earlier ten-epoch LSTM had an even lower validation RMSE of 7.031 Mbps and a test RMSE of 4.653 Mbps. It used smaller batches and more updates. We kept that run as a separate reference because the training budgets differ. Its laptop energy estimates apply only to that original model.

[Team report](../../../README.md) · [Run in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week2/week2.ipynb) · [Training code](../search_models.py) · [Checks](../check_search.py)

## What each model saw

We used the [same 135 Irish 4G recordings](../../../student3/week2/clients.csv) for every run. Each example contains ten consecutive seconds of recorded bandwidth and the following five observed values as targets. Windows stay inside recording segments. All windows from one recording belong to one split.

| Purpose | Phones | Windows |
| --- | ---: | ---: |
| Update the weights | 95 | 119,881 |
| Choose epoch, settings and combination | 20 | 34,565 |
| Report final errors | 20 | 28,387 |

These are centralized experiments. The recordings differ between splits, which helps explain why validation errors can exceed test errors. Each window has equal weight, so longer recordings contribute more. The test set was already used in the original Week 2 report. No test scores enter the new selection code.

## How training changed the loss

An epoch is one pass through the training windows. After each epoch we evaluated the current weights on the full training and validation splits. Mean squared error (MSE) penalizes large misses. The ring shows the lowest validation loss for that run. Panel scales differ to make changes visible.

![Original LSTM and three finalists, training and validation MSE by epoch](loss.svg)

The GRU reached its lowest validation loss at epoch five. At epoch six its validation error rose, so we restored the fifth checkpoint. The search LSTM was still improving at the six-epoch limit.

[Original ten epochs](../learning.csv) · [All 72 search epochs](epochs.csv)

## Which settings helped?

The search crossed three recurrent architectures, two hidden sizes and two learning rates. All six matched comparisons favored learning rate 0.005 over 0.001. At 0.005, going from 12 to 24 units reduced validation RMSE for all three architectures.

![Validation errors by learning rate and hidden size](tuning.svg)

| Network | Hidden units | Adam learning rate | Trainable parameters | Best epoch | Validation RMSE (Mbps) |
| --- | ---: | ---: | ---: | ---: | ---: |
| LSTM | 12 | 0.001 | 785 | 6 | 8.5365 |
| LSTM | 12 | 0.005 | 785 | 5 | 7.3522 |
| LSTM | 24 | 0.001 | 2717 | 6 | 7.9556 |
| LSTM | 24 | 0.005 | 2717 | 6 | 7.2694 |
| GRU | 12 | 0.001 | 605 | 6 | 8.7417 |
| GRU | 12 | 0.005 | 605 | 6 | 7.4075 |
| GRU | 24 | 0.001 | 2069 | 6 | 7.9372 |
| GRU | 24 | 0.005 | 2069 | 5 | 7.2448 |
| RNN | 12 | 0.001 | 245 | 6 | 8.8507 |
| RNN | 12 | 0.005 | 245 | 5 | 7.5568 |
| RNN | 24 | 0.001 | 773 | 6 | 7.9675 |
| RNN | 24 | 0.005 | 773 | 5 | 7.3979 |

**Fixed settings.** Each model used one recurrent layer, no dropout, a single input channel, log(1 + Mbps) input, a linear five-output head and Softplus scaled by 10. The basic RNN used tanh. We minimized MSE using Adam with betas 0.9 and 0.999, epsilon 1e-8 and no weight decay or learning rate schedule. Each run used CPU float32, one thread, seed 42, the same seeded shuffling order, six epochs and batches of up to 1,024 windows including the final partial batch. The original LSTM used 24 units, learning rate 0.005, batches of 256 and ten epochs. Batch size was fixed within the grid. We have one seed per setting, so small differences may change across runs.

![Full per-epoch curves for every hyperparameter combination](grid.svg)

[Download trial details](trials.csv) · [LSTM weights](LSTM.json) · [GRU weights](GRU.json) · [RNN weights](RNN.json)

## Does combining models help?

We retained the lowest validation RMSE checkpoint in each family. For each of the five seconds ahead, we averaged the resulting predictions in Mbps. A 25/75 split means 0.25 times the first forecast plus 0.75 times the second. We tested each pair at three ratios and one equal three-way average. The two simple rules are test references only.

![All single models, weighted forecasts and reference rules](comparison.svg)

| Forecast | Validation RMSE | Test RMSE | Test MAE |
| --- | ---: | ---: | ---: |
| LSTM | 7.2694 | 4.6236 | 2.6145 |
| GRU | 7.2448 | 4.6751 | 2.6320 |
| RNN | 7.3979 | 4.6895 | 2.6648 |
| LSTM + GRU (25/75) | 7.2373 | 4.6546 | 2.6230 |
| LSTM + GRU (50/50) | 7.2389 | 4.6392 | 2.6170 |
| LSTM + GRU (75/25) | 7.2497 | 4.6288 | 2.6141 |
| LSTM + RNN (25/75) | 7.3528 | 4.6612 | 2.6416 |
| LSTM + RNN (50/50) | 7.3164 | 4.6407 | 2.6256 |
| LSTM + RNN (75/25) | 7.2885 | 4.6281 | 2.6166 |
| GRU + RNN (25/75) | 7.3493 | 4.6765 | 2.6473 |
| GRU + RNN (50/50) | 7.3076 | 4.6697 | 2.6360 |
| GRU + RNN (75/25) | 7.2727 | 4.6693 | 2.6309 |
| All three | 7.2821 | 4.6456 | 2.6225 |
| Last value | — | 5.0490 | 2.7484 |
| Mean of 10 | — | 5.2670 | 3.0185 |

All errors above are in Mbps. RMSE gives larger misses extra weight. MAE is the average absolute miss. The selected blend improved validation RMSE over the best standalone search model, GRU, by only 0.0075 Mbps. We cannot conclude that the blend justifies running two networks on a phone.

[Exact weights and validation errors](mixes.csv) · [Test errors at each horizon](test.csv)

## Where do forecasts miss?

![Errors from one to five seconds ahead and a real test sequence](forecast.svg)

The bottom graph compares each prediction with the observed speed five seconds later, using the first 120 consecutive windows from phone 002. Near the right edge the link speed jumps while the prediction stays low. This example shows why a lower average error alone cannot establish fewer playback stalls.

[Plotted observations and forecasts](trace.csv) · [Graph generation](../plots.py) · [Reproduction steps](../../../together/week2/README.md)

## What Colab reproduced

All six code cells ran on a hosted Google Colab CPU using [commit 00f13f6](https://github.com/nagnitin/FedStream/commit/00f13f6e5e9e0a4cee11306c70c8f00aff8f3e06). The notebook first checked the published files, retrained the reference and all 12 configurations, selected the same 25% LSTM and 75% GRU blend, displayed five figures and rebuilt the [176-row results sheet](../../../together/week2/results.csv).

| Check across 15 forecasts including the two simple rules | Largest absolute difference between Colab and published results |
| --- | ---: |
| Overall RMSE | 0.0000004163 Mbps |
| Overall MAE | 0.0000006243 Mbps |

The [verifier](../check_search.py) checked all 72 search epochs for completeness, reloaded the three selected checkpoints and recomputed all 90 test rows and 120 plotted predictions. Both verification passes succeeded. The figures above use the published CPU run. Colab regenerated them from fresh training in a temporary checkout. Laptop energy readings stayed fixed throughout.
