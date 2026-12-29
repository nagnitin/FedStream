# Week 3 · What happened when the player used the forecasts?

## Week 3 deliverables

| Student | Original and revised work | Evidence |
|---|---|---|
| 1 · Prediction | LSTM and CNN at 10, 15 and 20 seconds. Both Ridge and LSTM exports load in the player with 28,387 five-step predictions each. INT8 added 0.00506 Mbps test RMSE, reduced file size by 54.33% and took 1.96 times as long per prediction on this CPU. | [History](../../student1/week3/history.csv) · [Export code](../../student1/week3/predictors.py) · [Compression changes](results.csv) |
| 2 · Streaming | All 20 test recordings have results for BB, default MPC, plain LSTM and plain Ridge plus six variants. Each row includes stall time, stall count, bitrate, switches and QoE. | [Per-session results](../../student2/week3/stalls.csv) · [Paired differences](paired.csv) |
| 3 · Federation | The original 20-client pilot and revised 95-client Flower runs each logged 30 rounds. Each logical client used one real recording. Both pooled and federated models used the same 20 test recordings. | [Pilot and controls](../../student3/week3/rounds.csv) · [Full run](../../student3/week3/full95.csv) |
| 4 · Scheduling | Two simulated 24-hour schedules cover 95 training clients and 40 held-out idle clients. Each arm completed 960 updates with zero dropouts. The aware arm avoided 276 low-charge updates and used more estimated energy. | [Scheduling comparison](../../student4/week3/scheduler.csv) · [Simulation](../../student4/week3/scheduler.py) |

**Joint outcome.** The plain predictors increased stall time. Only the capped variants reduced total stall time relative to default MPC, with lower bitrate and QoE. The updated brief requests a first stall comparison. These exploratory results support a limited trade-off, not a general claim that prediction improves playback.

### Five paired training runs

Each seed used the same 95 training, 20 validation and 20 test recordings. The clients ran sequentially in software. The values below are means ± sample standard deviations across seeds 42–46. They describe variation in training on this split.

| Training method | Fixed endpoint | Test RMSE (Mbps) | Test MAE (Mbps) |
|---|---:|---:|---:|
| Flower FedAvg | 30 rounds | 4.806 ± 0.029 | 2.774 ± 0.018 |
| Centralized | 6 epochs | 4.673 ± 0.087 | 2.690 ± 0.060 |

FedAvg averaged 0.133 Mbps higher test RMSE. The methods used different training budgets. This comparison cannot isolate the effect of federation.

![FedAvg convergence across five seeds](../../student3/week3/seeds.svg)

[Run code](../../student3/week3/repeat.py) · [Per-step statistics](../../student3/week3/convergence.csv) · [Analysis code](../../student3/week3/summarize.py)

### Measured host timings

[Headless playback protocol](../../student2/week3/README.md) · [Per-session results](../../student2/week3/decode_summary.csv) · [CPU benchmark](../../student4/week3/README.md) · [Plot code](../../together/week3/measurements.py)

![Measured decoder waits and host CPU seconds](../../together/week3/measurements.svg)

We replayed fixed bitrate schedules on the four traces where default MPC stalled in simulation and one control. Each run transferred and decoded 48 real video segments over a paced local connection. The table sums five sessions per schedule. Startup is separate from subsequent queue waits.

| Fixed schedule | Startup (s) | Queue waits (s) | Empty events | QoE proxy | Simulated stalls (s) | Simulated QoE |
|---|---:|---:|---:|---:|---:|---:|
| Default MPC | 12.53 | 46.70 | 15 | 294.32 | 5.62 | 463.21 |
| Capped LSTM | 12.56 | 29.86 | 9 | 317.38 | 1.79 | 430.46 |

The capped schedule had shorter waits on four traces. The QoE ranking reversed relative to simulation on this subset. Different segment sizes, decoding overhead and concurrent host workloads limit comparisons. These timings cannot establish live player performance. The separate CPU benchmark recorded 3,840 updates. No device energy readings were available.

### Original seed-42 results and trace-driven simulations

Playback stalls and QoE below come from Pensieve replay. Charge states are simulated and joules are modeled from laptop measurements. The forecasts use cleaned Irish 4G recordings. Each client represents one recording.

[Matplotlib source](../../together/week3/figures.py) · [Rebuild both weeks](../../together/plot_results.py)

**Capped LSTM reduced total rebuffering by 3.83 seconds over 20 sessions.** Two phones improved, 18 tied. Average bitrate fell 2.72% and total QoE fell 97.35 points compared with default MPC. Treat this as an exploratory trade-off on previously inspected test data.

[Results CSV](results.csv) · [Colab notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week3/week3.ipynb) · [Week 2](../week2/README.md)

![Test errors by round, playback stalls, bitrate and low-charge updates](week3.svg)

## Playback

![Cumulative stalls and mean bitrate over 48 chunks for three policies](playback.svg)

Totals across 20 equal-length video sessions. Mean bitrate averages 960 chunks per method. Startup is excluded from stalls and included in QoE.

| Player | Stall seconds | Stalls | Mean kbps | Switches | Total QoE |
|---|---:|---:|---:|---:|---:|
| Buffer-based | 16.76 | 7 | 3,415 | 231 | 2,728.62 |
| Harmonic | 152.31 | 42 | 3,629 | 118 | 2,443.94 |
| Default MPC (guarded harmonic) | 5.62 | 5 | 3,337 | 128 | 2,769.58 |
| Capped harmonic | 5.62 | 5 | 3,337 | 128 | 2,769.58 |
| Plain LSTM | 163.73 | 47 | 3,686 | 142 | 2,378.33 |
| Guarded LSTM | 7.93 | 2 | 3,384 | 143 | 2,763.65 |
| Capped LSTM | 1.79 | 3 | 3,247 | 146 | 2,672.23 |
| Plain Ridge | 278.55 | 92 | 3,804 | 144 | 1,996.85 |
| Guarded Ridge | 25.25 | 7 | 3,403 | 139 | 2,710.85 |
| Capped Ridge | 4.32 | 6 | 3,283 | 139 | 2,704.76 |

Guarded estimates use each estimator's own completed-transfer errors. The cap also limits planning to the guarded harmonic rate and latest measured transfer. The [paired comparison](paired.csv) includes all modes. The two original plain models still stall more than default. See the [prior run](https://github.com/nagnitin/FedStream/tree/2f43861/together/week3) for the original figures. Playback here uses centralized forecasts.

## Forecast history and compression

The 10-second LSTM had the lowest validation RMSE. All six settings share 27,920 test windows. Errors are in Mbps.

![Validation and test RMSE for LSTM and CNN at 10, 15 and 20 seconds](history.svg)

| History | LSTM validation / test RMSE | CNN validation / test RMSE |
|---|---:|---:|
| 10 s | 7.174 / 4.714 | 7.355 / 4.735 |
| 15 s | 7.196 / 4.717 | 7.406 / 4.685 |
| 20 s | 7.215 / 4.709 | 7.425 / 4.758 |

The compression test uses the frozen Week 2 LSTM on 28,387 test windows. INT8 reduced storage by 54.3% and nearly doubled inference time on the test CPU.

![FP32 and INT8 latency over five CPU timing trials](compression.svg)

| LSTM | Bytes | Median CPU time (ms) | Test RMSE (Mbps) | Test MAE (Mbps) |
|---|---:|---:|---:|---:|
| FP32 | 13,553 | 0.0959 | 4.6236 | 2.6145 |
| INT8 | 6,189 | 0.1883 | 4.6286 | 2.6162 |

## Federated learning across 95 simulated clients

Test RMSE fell from 8.929 to 4.812 Mbps. The centralized model reached 4.658 Mbps in six epochs. The two training budgets differ.

![Test RMSE and MAE across 30 rounds of 95-client FedAvg with centralized controls](fedavg.svg)

| Round | Validation RMSE (Mbps) | Test RMSE (Mbps) | Test MAE (Mbps) |
|---:|---:|---:|---:|
| 1 | 17.656 | 8.929 | 6.464 |
| 5 | 13.567 | 6.019 | 3.740 |
| 10 | 11.437 | 5.249 | 3.156 |
| 15 | 10.812 | 5.077 | 2.974 |
| 20 | 10.428 | 4.952 | 2.893 |
| 25 | 10.020 | 4.847 | 2.814 |
| 30 | 9.844 | 4.812 | 2.784 |

## Battery-aware scheduling

Both policies completed 960 updates. Battery-aware scheduling avoided all 276 low-charge updates seen under random selection. With full local training, estimated energy rose by 4.5%. Limiting each update to four batches reduced energy and increased forecast error.

![Estimated training energy and low-charge updates over 48 slots](energy.svg)

| Policy | Windows | Estimated training J | Test RMSE (Mbps) |
|---|---:|---:|---:|
| Random | 1,204,779 | 190.76 | 4.844 |
| Aware | 1,261,450 | 199.36 | 4.790 |
| Random, four batches | 826,322 | 127.23 | 5.431 |
| Aware, four batches | 827,609 | 126.90 | 5.301 |

## Findings by student

1. [Forecasting](../../student1/week3/README.md) · A 10-second LSTM had the lowest validation error across six history/model settings. Dynamic INT8 reduced stored size by 54.3% but increased latency on this CPU.
2. [Streaming](../../student2/week3/README.md) · Ten modes produced 200 per-phone records and 9,600 chunk records. The independent pinned MPC replay matched all 48 chunks on the reference phone.
3. [Federation](../../student3/week3/README.md) · Full 95-phone FedAvg reached 4.812 Mbps test RMSE after 30 rounds versus 4.658 for the fresh six-epoch centralized control. A separate 20-client pilot covers the original plan.
4. [Battery](../../student4/week3/README.md) · Both policies now exclude offline phones. Both completed 960 updates with zero dropouts. Aware avoided 276 low-charge updates and used 4.5% more estimated training energy. A four-batch limit reduced its estimated cost from 199.36 to 126.90 J but raised test RMSE from 4.790 to 5.301 Mbps.

These are single-seed results on the fixed 95/20/20 split. The original Week 2 tables are preserved. The quantization rows are in this week's results sheet. Device measurements, five-fold evaluation and safety margins are outside this run.

## Run in Colab

Open the linked notebook in a fresh CPU runtime. Confirm that the first line ends with **Colab CPU setup v2**. An older open tab or saved Drive copy may still contain the previous setup. Choose Runtime → Run all. The first cell clones the current main branch, prints the revision and creates an isolated environment with uv. It runs a dependency check and the regression tests before training. It does not change the kernel's installed packages or require ensurepip.

If uv is missing, the cell downloads the pinned Linux x86-64 wheel from PyPI and verifies its SHA-256 digest before extraction. The runner forwards each command's output and errors to the cell. Setup ends with **Setup passed**. The later verification and reference cells must also pass. The final cell displays the graph and results table.

## Reproduce from the repository root

Use a clean Python 3.12 or 3.13 environment. The recorded run used PyTorch 2.16.0+cpu on x86. PyTorch dynamic quantization issues a deprecation warning in this version. The replay requires network access for digest-checked Pensieve source. Only run in a working copy where regenerated Week 3 outputs may be overwritten.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r together/week3/requirements.txt
python -m student1.week3.predictors
python -m student2.week3.replay
python -m student3.week3.flower_lstm
python -m student4.week3.scheduler
python -m student4.week3.budget
python -m unittest discover -s tests
python -m together.week3.verify
python -m student2.week3.reference
python -m together.week3.report
python -m together.week3.figures
```

### Verify the saved outputs

The 11 saved outputs are included in this repository. Run `python -m together.week3.verify` from the repository root after installing dependencies. No retraining or network connection is required for this check.

| Student | Published outputs |
|---|---|
| 1 | [LSTM forecasts](../../student1/week3/forecasts/lstm/test.npz) · [Ridge forecasts](../../student1/week3/forecasts/ridge/test.npz) · [FP32 model](../../student1/week3/models/lstm.pt) · [INT8 model](../../student1/week3/models/lstm_int8.pt) |
| 2 | [Chunk log](../../student2/week3/chunks.csv) |
| 3 | [Full FedAvg](../../student3/week3/full.json) · [Pilot](../../student3/week3/pilot.json) · [Random](../../student3/week3/random.json) · [Battery-aware](../../student3/week3/aware.json) |
| 4 | [Simulated battery log](../../student4/week3/battery.csv) · [Idle trajectories](../../student4/week3/idle.csv) |

To export a verified copy with checksums, run `python -m together.week3.handoff ../week3-outputs.zip`. The logs use logical client identifiers for recordings.

The Flower command runs both scheduling policies. The standalone scheduler adds the held-out idle trajectories. Rerunning the pipeline replaces the saved outputs locally. Hardware and library differences can change timing and numeric results. Use the notebook in a fresh CPU runtime.
