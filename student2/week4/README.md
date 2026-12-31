# One-trace streaming check

## Playback results for recording 002

![Stalls, bitrate and QoE for all 15 modes](../../together/week4/playback.svg)

RobustMPC had zero stalls at 2,754 kbps. Personalized Ridge with blending and a margin had 0.68 seconds of stalls at 3,143 kbps and the highest QoE on this trace. [Recorded values](one_trace.csv) · [Plotting code](../../together/week4/plots.py)

[All 15 modes](one_trace.csv) · [Controller](mpc.py) · [Blend settings](blend_config.json) · [Integration test](test_replay.py)

The first held-out recording, phone 002, uses its longest segment. We reserve ten seconds of history and start at 750 kbps. Each run covers 48 four-second chunks. The baseline estimates are the last transfer speed, the harmonic mean of up to five completed transfers and the harmonic mean discounted by the maximum recent relative error (RobustMPC). The last two reproduce the corresponding Week 3 baselines.

For each learned predictor the adapter uses the latest complete one-second trace reading. It estimates the next download duration from the next chunk's size at the current quality divided by that reading, converting bytes to megabits. It rounds up to 1–5 seconds and averages just those forecast horizons. A zero reading uses the longest horizon. Planning retains the existing Pensieve quality search and tie break. The solver floors capacity at 0.000001 MB/s to avoid division by zero.

For each horizon h, the rolling mean uses only errors whose outcomes have arrived. With no resolved errors it retains the original prediction. The weight is exp(−relative error / τ), where relative error is the sum of absolute misses over the last k available seconds divided by the sum of observed speeds, floored at 0.000001 Mbps per sample. History resets at gaps. The other term is the last measured one-second speed. This assumes continuous trace telemetry.

| Predictor | k | τ |
|---|---:|---:|
| Global Ridge | 10 | 5 |
| Personalized Ridge | 20 | 2 |
| LSTM | 20 | 1 |

Ten tuning recordings selected k from 3, 5, 10 and 20 and τ from 0.1, 0.25, 0.5, 1, 2 and 5 by mean per-recording forecast RMSE. The safe modes subtract the matching raw or blended margin at each horizon and clip at zero. The word “safe” labels the formula. Empirical coverage fell short of target.

Run the [team sequence](../../together/week4/README.md). The explicit integration test checks all 15 configurations against the recorded session using digest-verified Pensieve files. This one recording is a functional check. The multi-recording playback comparison belongs to Week 5.
