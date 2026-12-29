# Student 2 · Playback on 20 held-out recordings

[Matplotlib source](../../together/week3/figures.py) · [Rebuild both weeks](../../together/plot_results.py)

[Team results](../../together/week3/README.md) · [Per-phone scores](stalls.csv) · [Replay](replay.py) · [Reference check](reference.py)

## Headless playback check

[Fixed bitrate schedules](playback_inputs.csv) · [HTTP and decoder code](decode.py) · [Per-chunk measurements](decode_log.csv) · [Session comparison](decode_summary.csv)

We selected all four test recordings where default MPC stalled in the original replay (006, 044, 088, 125) and the first test recording as a no-stall control (002). This deliberately selected stress test cannot estimate performance across the full test set.

Each of ten concurrent runs downloaded 48 four-second H.264 segments over loopback HTTP. A Python server paced delivery against the original one-second throughput readings after the ten-sample history. FFmpeg decoded each complete segment to 40 YUV frames. A headless consumer read the frames at 10 fps with a queue of 14 segments. Startup ends when the first decoded segment is available. A later empty queue counts as one interruption, timed until the next decoded segment arrives.

The bitrate choices were fixed from the simulator. This check measures the transfer and decode pipeline under those choices. It does not exercise an online DASH controller, a phone display or a live 4G connection. The test video, constant-rate encoding, local scheduling overhead and buffer implementation differ from Pensieve. The QoE proxy uses nominal Mbps summed over chunks, minus absolute changes in Mbps and 4.3 times startup plus subsequent wait seconds. It is a computed score, not a user rating.

### Measured host timings

[Headless playback protocol](../../student2/week3/README.md) · [Per-session results](../../student2/week3/decode_summary.csv) · [CPU benchmark](../../student4/week3/README.md) · [Plot code](../../together/week3/measurements.py)

![Measured decoder waits and host CPU seconds](../../together/week3/measurements.svg)

We replayed fixed bitrate schedules on the four traces where default MPC stalled in simulation and one control. Each run transferred and decoded 48 real video segments over a paced local connection. The table sums five sessions per schedule. Startup is separate from subsequent queue waits.

| Fixed schedule | Startup (s) | Queue waits (s) | Empty events | QoE proxy | Simulated stalls (s) | Simulated QoE |
|---|---:|---:|---:|---:|---:|---:|
| Default MPC | 12.53 | 46.70 | 15 | 294.32 | 5.62 | 463.21 |
| Capped LSTM | 12.56 | 29.86 | 9 | 317.38 | 1.79 | 430.46 |

The capped schedule had shorter waits on four traces. The QoE ranking reversed relative to simulation on this subset. Different segment sizes, decoding overhead and concurrent host workloads limit comparisons. These timings cannot establish live player performance. The separate CPU benchmark recorded 3,840 updates. No device energy readings were available.

### Reproduce the headless check

Use FFmpeg with libx264 and Python with NumPy and pandas. This run used FFmpeg 7.1.6 and the local TeX Live MWE example movie, SHA-256 `6ae61bde7f8023c4cf1a2e7415f255d9548455d5d00bd1d7f785e9b8e8d6835b`. The [encoder](encode.sh) loops the silent video input and creates six 320 × 180 representations. No media files are distributed. Timings vary between runs.

```bash
bash student2/week3/encode.sh /usr/share/texlive/texmf-dist/tex/latex/mwe/example-movie.mp4 /tmp/fedstream-segments
python -m student2.week3.decode /tmp/fedstream-segments
python -m student2.week3.compare_decode
```

## Simulated playback results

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
