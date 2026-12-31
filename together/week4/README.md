# Week 4 · Federated prediction and playback

**Software experiments completed. The [laptop solve](../../student1/week4/README.md#laptop-benchmark) took 7.43 μs at the median. Physical energy measurements remain pending.** The 90% safety target was missed. On the single playback check, RobustMPC had no stalls. The new modes need broader evaluation.

![Week 4 held-out error, personalization gain, coverage and trace replay](results.svg)

## Who did what

| Student | Experiment | Result and evidence |
|---|---|---|
| [1 · Prediction](../../student1/week4/README.md) | One-round and personalized Ridge | Weight difference 5.19 × 10⁻¹⁴. No clear gain from personalization. [Validation table](../../student1/week4/validation.csv) |
| [2 · Streaming](../../student2/week4/README.md) | Per-chunk forecasts, error weighting, safe margins and controls | All 15 modes completed 48 chunks on one recording. [Session results](../../student2/week4/one_trace.csv) |
| [3 · Federation](../../student3/week4/README.md) | FedProx, FedPer and one-sided margins | Both baselines completed 30 rounds. [Margins for six configurations](../../student3/week4/margins.json) |
| [4 · Energy](../../student4/week4/README.md) | Raspberry Pi benchmark and meter analysis | Eight operations passed a CPU smoke test. Physical readings pending. |

## Test errors after the first 60 samples

These [results](baselines.csv) use the same 27,387 windows from 20 recordings. Each client is simulated using its own recorded trace. FedAvg and FedProx were nearly tied. FedPer's local output layer produced larger errors with this short adaptation period.

| Method | RMSE (Mbps) | MAE (Mbps) |
|---|---:|---:|
| FedAvg | 4.77636 | 2.75402 |
| FedProx | 4.77589 | 2.75583 |
| FedPer | 6.57819 | 4.41313 |

## Safety margin and playback

[Coverage](coverage.csv) is the fraction of actual values at or above the lower forecast bound, pooled across five horizons. The last two columns show simulated rebuffering after startup on phone 002 only. These are different evaluations.

| Predictor | Raw coverage | Blended coverage | Plain stalls (s) | Blend + margin stalls (s) |
|---|---:|---:|---:|---:|
| Global Ridge | 57.85% | 55.48% | 15.17 | 1.19 |
| Personalized Ridge | 57.90% | 54.90% | 15.17 | 0.68 |
| LSTM | 61.07% | 55.77% | 9.88 | 2.75 |

RobustMPC achieved zero stalls at 2,754 kbps on the same recording. Personalized Ridge with blending and a margin delivered 3,143 kbps with 0.68 seconds of stalls. The bitrate trade-off on one trace cannot establish a general improvement.

## Detailed plots from the experiment logs

[Plotting code](plots.py) · [Validation values](../../student1/week4/validation.csv) · [Round logs](../../student3/week4/README.md) · [Coverage by horizon](../../student3/week4/coverage.csv) · [Playback values](../../student2/week4/one_trace.csv)

![Per-recording validation error changes](validation.svg)

![Test errors across rounds](rounds.svg)

![Observed coverage for horizons one through five](horizons.svg)

![Stall time, bitrate and QoE for all 15 player configurations](playback.svg)

## Reproduce from the repository root

Use the [Week 3 CPU environment](../week3/README.md#reproduce-from-the-repository-root). Keep one BLAS thread for the solve benchmark. The prediction command writes both forecast arrays locally. The playback and integration commands download the pinned Pensieve files and verify their digests. The code uses the Week 3 LSTM and FedAvg outputs from this checkout.

```bash
export OPENBLAS_NUM_THREADS=1
python -m student1.week4.fed_ridge
python -m student3.week4.baselines
python -m student3.week4.fed_margin
python -m student2.week4.mpc
python -m unittest student2.week4.test_replay
python -m student4.week4.device smoke
python -m together.week4.report
python -m together.week4.plots
python -m unittest discover -s tests
```

Use a fresh checkout for regeneration. The scripts overwrite the corresponding result files and measured timing varies by host. The [report script](report.py) can also regenerate this figure from saved tables without rerunning training. The [device instructions](../../student4/week4/README.md) cover external meter collection.
