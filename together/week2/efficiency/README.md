# Week 2 | Which forecast is worth running on a phone?

**Ridge regression is the strongest lightweight candidate in these experiments.** It used 55 coefficients including biases. The search LSTM used 2,717. Ridge had the lowest validation RMSE of the additional models at 6.947 Mbps. Its test RMSE was 4.637 Mbps against 4.624 for the search LSTM. That difference is about 0.013 Mbps. The LSTM also had slightly lower mean absolute error.

On the laptop, Ridge took **0.0154 ms** per five-value forecast against **0.1308 ms** for the search LSTM. That is about **8.5 times faster** in these two trials. Estimated energy per forecast was 0.215 mJ for Ridge and 1.822 mJ for the search LSTM.

The measurements support testing Ridge alongside the LSTM on a phone. They do not establish battery savings or fewer stalls on a real device. This is a centralized Week 2 benchmark with simulated client assignments.

[Open Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week2/week2.ipynb) · [Download all results](comparison.csv) · [Shared sheet](../results.csv) · [Original model search](../../../student1/week2/search/README.md)

## 1. Accuracy and speed

We compared eight model families, including two separately trained LSTMs, ten weighted ensembles and two simple rules. This gives 21 forecast methods. Each sees the previous ten seconds and predicts the next five. A prediction call returns all five values. Each plot uses measured values or explicit calculations from them.

![Prediction time versus test error with efficient options outlined](tradeoff.svg)

The outline marks forecasts for which no other method is both at least as fast and at least as accurate with one strict improvement. The last-value rule is fast but misses more large changes. The 25% LSTM and 75% GRU blend won the earlier six-epoch validation search. It needs both networks at inference. The new results give little reason to pay that extra cost on this dataset.

![All 21 methods with test errors, measured CPU time and estimated energy](accuracy.svg)

Root mean squared error (RMSE) gives large misses extra weight. Mean absolute error (MAE) is the average absolute miss. The same [95 training, 20 validation and 20 test recordings](../../../student3/week2/clients.csv) produced 119,881 training, 34,565 validation and 28,387 test windows. Each window contributes equally. Recording boundaries and gaps stay intact. Settings and checkpoints use validation RMSE. This existing test split has been inspected in earlier reports, so small differences need confirmation on new recordings.

## 2. What was tuned?

The [original trials](../../../student1/week2/search/trials.csv) crossed 3 recurrent models with 2 widths and 2 learning rates. The [ensemble log](../../../student1/week2/search/mixes.csv) lists each pair at 25/75, 50/50 and 75/25 plus an equal three-way average. The new [training script](../../../student1/week2/alternatives.py) adds ten more configurations.

| Method | Setting tested | Best epoch or solve | Validation RMSE (Mbps) |
| --- | --- | ---: | ---: |
| Ridge | penalty = 1 | one solve | 6.9472 |
| Ridge | penalty = 10000 | one solve | 6.9476 |
| ARIMA | order p = 1 | one solve | 7.2901 |
| ARIMA | order p = 3 | one solve | 7.1692 |
| MLP | hidden units = 16 | 5 | 8.1339 |
| MLP | hidden units = 32 | 6 | 7.8217 |
| CNN | filters = 8 | 6 | 7.4405 |
| CNN | filters = 16 | 6 | 7.4600 |
| TCN | channels = 8 | 6 | 8.1016 |
| TCN | channels = 16 | 6 | 7.5380 |

- **Ridge** fits five linear regressions together on raw Mbps, with an unpenalized intercept and squared coefficient penalty. Predictions are clipped at zero.
- **ARIMA** uses a pooled ARIMA(p,1,0) without drift. We fit the first future change to the last p changes across training windows by conditional least squares. We forecast recursively using past predictions and clip the output at zero. A cached matrix implements the five recursive steps. No per-test-recording refit occurs.
- **MLP** uses one fully connected ReLU hidden layer. **CNN** uses one 1D convolution with kernel length three, ReLU and flattening. **TCN** uses three causal convolution layers with left padding, kernel three, dilations 1, 2 and 4, ReLU and temporal average pooling.
- These three neural families use log(1 + Mbps) input, a five-output linear layer, Softplus scaled by ten, seed 42 and the same shuffle order. Each uses six epochs, batch size 1,024, Adam at 0.005, default betas 0.9 and 0.999, epsilon 1e-8, no dropout or weight decay and mean squared error (MSE). We retained the lowest validation loss. The original reference used ten epochs and batches of 256. Training budgets differ.

![Training and validation loss for both widths of all three new neural families](loss.svg)

The linear methods solve once, so they have no epoch curve. Blue and orange represent full training and validation MSE after each epoch. The [40 new loss records](history.csv) and [horizon errors](errors.csv) complement the [earlier 72 epochs](../../../student1/week2/search/epochs.csv). The ten blends combine trained outputs without another optimization step.

## 3. Training cost and energy

![Full fit time, cost per 256-window update and process memory](training.svg)

[Fit times](fit_times.csv) measure one complete run per selected configuration, including scoring during training, excluding data loading, the grid search and disk writes. The fit runs on a laptop CPU with one PyTorch thread. Very short fits are especially sensitive to timing noise.

A separate [laptop benchmark](../../../student4/week2/compare.py) used the same 256-window batch size for the update comparison. Neural models perform one Adam step at 0.005 on a copy of the checkpoint. Ridge and ARIMA solve again on that batch. Those operations have different statistical meanings. For ensembles, full fit time and update cost sum their members and update RSS takes the maximum member reading. Rules have no training step. Ensemble inference includes actual weighted combination.

We ran **60 timed loops** on an Intel Core i5-13450HX. Each of 21 inference and 9 training workloads ran twice in reverse order on the second pass, after 30 warm-ups each, with at least five seconds per timed loop. We used real training inputs. Time per call is total loop time divided by total calls across both trials. Each loop includes input slicing and periodic memory sampling.

CodeCarbon 3.3.3 estimated process CPU power from load because a hardware energy meter was unavailable. RAM is estimated too. GPU monitoring was disabled. Energy per call in millijoules equals 3.6 billion times summed CPU and RAM kWh divided by summed calls. The tracker interval includes some overhead. No idle baseline was subtracted. Because the power estimate varies little across these short runs, energy rankings largely reflect elapsed time. These are preliminary laptop estimates.

[All raw trials](../../../student4/week2/costs.csv) · [Full fit code](../../../student4/week2/fit_times.py) · [Calculation code](cost.py)

## 4. Memory, model size and communication

![Parameter counts, tensor storage, process RSS and modeled transfer volume](resources.svg)

Model weights use four bytes per FP32 value. Resident model tensors include ARIMA's derived forecast matrix. These sizes exclude Python, activations, gradients, optimizer state and the data. RSS is the largest sampled resident memory of the entire Python process during the timed loop, checked every 128 predictions or eight updates. Shared caches and library allocations can persist between trials. RSS is context for the benchmark and cannot isolate a model's incremental memory.

Student 3's [client split](../../../student3/week2/README.md) lets us estimate one dense download and upload per participating client. The **modeled** round trip uses eight bytes per learned scalar. With ten clients, Ridge would transfer 4,400 bytes against 217,360 bytes for the search LSTM. Ensemble coefficients are assumed known. Protocol overhead, retries and optimizer state are excluded. A distributed least-squares implementation could exchange sufficient statistics instead. These figures describe an illustrative payload, not actual network traffic.

## 5. Reproduction and checks

Follow the [team instructions](../README.md). The notebook verifies the published files, reruns training, displays the graphs and rebuilds the shared sheet. It retains the original laptop cost measurements. The [first check](../audit.py) scores checkpoints against independently reconstructed windows, checks forecasts through the MPC adapter and validates trial arithmetic. The [second check](independent.py) refits Ridge with augmented least squares, independently recurses the ARIMA forecasts and recomputes cost metrics from the trial logs. The player control experiment tests its input interface. We did not run a streaming-quality comparison for all 21 methods.

## 6. What the Colab rerun confirmed

All eight code cells of [the verified notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/8e7478319cbca15b644824d14f17c6d8daa017cd/together/week2/week2.ipynb) ran on a fresh Colab CPU at [commit 8e74783](https://github.com/nagnitin/FedStream/commit/8e7478319cbca15b644824d14f17c6d8daa017cd). The run displayed ten figures and rebuilt 462 rows. Independent calculations reproduced the Ridge and ARIMA test RMSE values of 4.636975 and 4.842341 Mbps and checked 286 efficiency entries.

| Scope | Largest absolute RMSE difference (Mbps) | Largest absolute MAE difference (Mbps) |
| --- | ---: | ---: |
| Earlier recurrent search, blends and rules, overall test results | 0.00000042 | 0.00000063 |
| Five new families, all 30 test rows including individual horizons | 0.002171 | 0.002105 |

The original verifier compared separate training runs as if their validation errors had to match. The TCN validation RMSE differed by 0.003765 Mbps. We retained the strict published-file check, then checked each retrained model against its own saved predictions and logged its difference from the laptop. All selected sizes and epochs matched. The measurements in this report remain the original laptop results. Independent training runs can differ across hardware. A fresh local checkout reproduced the data, checkpoints, graphs and result tables after line-ending normalization.
