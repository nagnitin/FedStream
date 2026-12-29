# Student 2 · Playback on 20 held-out recordings

[Matplotlib source](../../together/week3/figures.py) · [Rebuild both weeks](../../together/plot_results.py)

[Team results](../../together/week3/README.md) · [Per-phone scores](stalls.csv) · [Replay](replay.py) · [Reference check](reference.py)

## Playback results

![Cumulative stalls and mean bitrate over 48 chunks for three policies](../../together/week3/playback.svg)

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

Each policy plays the same 48 four-second chunks once per test phone, starting at 750 kbps. We use the longest continuous segment per phone, reserve ten readings for history and begin downloading at the eleventh. This represents one session per phone, not every minute of the data. The first download is startup. Each later chunk with positive rebuffering counts as one stall. QoE sums bitrate in Mbps minus absolute switches in Mbps and 4.3 times rebuffer seconds including startup, following Pensieve. Total startup across phones was 54.945 s in each arm.

The Week 2 download helper verifies three files from [Pensieve](https://github.com/hongzimao/pensieve/tree/1120bb173958dc9bc9f2ebff1a8fe688b6f4e93c/test) by SHA-256. We run fixed_env with the pinned MPC size tables. BB uses a 5 s reservoir and 10 s cushion. The vectorized MPC evaluates up to five chunks with the original table indexing and last-maximum tie rule. The reference check compares every bitrate, buffer, stall and delay for phone_017 with the pinned Python MPC loop.

Default MPC already discounts the harmonic mean of the last five transfers by one plus the maximum recent relative error. The two plain learned arms replace that estimate with the plain mean of five predicted Mbps values divided by eight. They have no safety margin. Forecast lookup uses the simulator's network clock including buffer sleep, only completed seconds, and never the future target. This assumes per-second link observations are available even while the player is idle. The chunk log retains the input timestamp and planning estimate.

## Guard and cap comparisons

The harmonic, LSTM and Ridge estimates each have three policies. Plain uses the raw estimate. Guard divides it by one plus the largest relative error from the last five completed transfers. The first error is zero. Each estimator compares its own previous raw estimate against the next completed transfer in MB/s. The harmonic guard is default MPC. Cap takes the minimum of the guarded estimate, guarded harmonic estimate and most recent completed transfer rate. This prevents an optimistic forecast from overriding both available throughput checks. No future observations enter the calculation.

The raw learned estimates increased stalls. The LSTM cap lowered total stall time but gave up bitrate and QoE. Its two improvements came from phone_006 and phone_088. Ridge improved on those phones but worsened phone_017. The harmonic cap matched default playback. [Paired results](../../together/week3/paired.csv) report ties as absolute differences of at most 1e-9 seconds.

This is an exploratory check after seeing the original test results. No thresholds were selected by searching test scores. Confirm on additional recordings before claiming generalization. The cap is separate from the proposed federated calibration and blending experiments.
