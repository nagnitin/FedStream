# Week 3 · What happened when the player used the forecasts?

**Default MPC had the fewest interruptions.** Directly feeding the trained forecasts into MPC increased average bitrate and rebuffering. The planned reduction in stalls remains unproven.

[Results CSV](results.csv) · [Colab notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week3/week3.ipynb) · [Week 2](../week2/README.md)

![Test errors by round, playback stalls, bitrate and completed updates](week3.svg)

## Playback

Totals across 20 equal-length video sessions. Mean bitrate averages 960 chunks per method. Startup is excluded from stalls and included in QoE.

| Player | Stall seconds | Stalls | Mean kbps | Switches | Total QoE |
|---|---:|---:|---:|---:|---:|
| Buffer-based | 16.76 | 7 | 3,415 | 231 | 2,728.62 |
| Default MPC | 5.62 | 5 | 3,337 | 128 | 2,769.58 |
| MPC + LSTM | 163.73 | 47 | 3,686 | 142 | 2,378.33 |
| MPC + Ridge | 278.55 | 92 | 3,804 | 144 | 1,996.85 |

Default Pensieve MPC already guards against recent overestimates. The two plain centralized forecast variants replace that guarded estimate. A fair follow-up should compare the same forecasts with and without the guard. The replay does not test federated playback yet.

## Findings by student

1. [Forecasting](../../student1/week3/README.md) · A 10-second LSTM had the lowest validation error across six history/model settings. Dynamic INT8 reduced stored size by 45.4% but increased latency on this CPU.
2. [Streaming](../../student2/week3/README.md) · Four players produced 80 per-phone records and 3,840 chunk decisions. The independent pinned MPC replay matched all 48 chunks on the reference phone.
3. [Federation](../../student3/week3/README.md) · Full 95-phone FedAvg reached 4.812 Mbps test RMSE after 30 rounds versus 4.658 for the fresh six-epoch centralized control. A separate 20-client pilot covers the original plan.
4. [Battery](../../student4/week3/README.md) · Across a simulated day, the scheduling rule reduced failed invitations from 60 to zero. Test RMSE changed from 4.842 to 4.790 Mbps. More completed work raised estimated training energy by 11.6%.

These are single-seed results on the fixed 95/20/20 split. The original Week 2 tables are preserved. The quantization rows are in this week's results sheet. Device measurements, five-fold evaluation and safety margins are outside this run.

## Reproduce from the repository root

Use a clean Python 3.12 environment. The recorded run used PyTorch 2.16.0+cpu on x86. PyTorch dynamic quantization issues a deprecation warning in this version. The replay requires network access for digest-checked Pensieve source. Only run in a working copy where regenerated Week 3 outputs may be overwritten.

```bash
python -m pip install torch==2.16.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r together/week3/requirements.txt
python -m student1.week3.predictors
python -m student2.week3.replay
python -m student3.week3.flower_lstm
python -m student4.week3.scheduler
python -m together.week3.verify
python -m student2.week3.reference
python -m together.week3.report
```

The Flower command runs both scheduling policies. The standalone scheduler adds the held-out idle trajectories. Forecasts, model files, chunk logs and battery trajectories are generated locally. If using an archived run, extract those outputs into the repository root before running the checks. Hardware and library differences can change timing and numeric results. Use the notebook in a fresh CPU runtime.
