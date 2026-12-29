# Student 2 · Playback on 20 held-out recordings

[Team results](../../together/week3/README.md) · [Per-phone scores](stalls.csv) · [Replay](replay.py) · [Reference check](reference.py)

Each policy plays the same 48 four-second chunks once per test phone, starting at 750 kbps. We use the longest continuous segment per phone, reserve ten readings for history and begin downloading at the eleventh. This represents one session per phone, not every minute of the data. The first download is startup. Each later chunk with positive rebuffering counts as one stall. QoE sums bitrate in Mbps minus absolute switches in Mbps and 4.3 times rebuffer seconds including startup, following Pensieve. Total startup across phones was 54.945 s in each arm.

The Week 2 download helper verifies three files from [Pensieve](https://github.com/hongzimao/pensieve/tree/1120bb173958dc9bc9f2ebff1a8fe688b6f4e93c/test) by SHA-256. We run fixed_env with the pinned MPC size tables. BB uses a 5 s reservoir and 10 s cushion. The vectorized MPC evaluates up to five chunks with the original table indexing and last-maximum tie rule. The reference check compares every bitrate, buffer, stall and delay for phone_017 with the pinned Python MPC loop.

Default MPC already discounts the harmonic mean of the last five transfers by one plus the maximum recent relative error. The other MPC arms replace that estimate with the plain mean of five predicted Mbps values divided by eight. They have no safety margin. Forecast lookup uses the simulator's network clock including buffer sleep, only completed seconds, and never the future target. This assumes per-second link observations are available even while the player is idle. The chunk log retains the input timestamp and planning estimate.

The two raw forecasts raised video quality but also increased stalls. This comparison changes both the estimate and its guard against overprediction. It cannot isolate model error from the effect of removing that guard. Future comparisons should hold the safeguard fixed.
