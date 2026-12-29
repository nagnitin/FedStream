# Week 3 · What happened when the player used the forecasts?

**Capped LSTM reduced total rebuffering by 3.83 seconds over 20 sessions.** Two phones improved, 18 tied. Average bitrate fell 2.72% and total QoE fell 97.35 points compared with default MPC. Treat this as an exploratory trade-off on previously inspected test data.

[Results CSV](results.csv) · [Colab notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week3/week3.ipynb) · [Week 2](../week2/README.md)

![Test errors by round, playback stalls, bitrate and low-charge updates](week3.svg)

## Playback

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
```

The Flower command runs both scheduling policies. The standalone scheduler adds the held-out idle trajectories. Forecasts, model files, chunk logs and battery trajectories are generated locally. If using an archived run, extract those outputs into the repository root before running the checks. Hardware and library differences can change timing and numeric results. Use the notebook in a fresh CPU runtime.
