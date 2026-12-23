# Student 2 | Measuring video interruptions

[Team index](../../README.md) · [Shared model format](../../together/week1/README.md)

**Week 1 outcome.** We set up the Pensieve video simulator on Google Colab and measured how long viewers would wait when playback froze. We ran the same network conditions through two built-in players so the team has a comparison for future tests.

## What we compared

The buffer-based player (BB) chooses video quality using the amount of video already downloaded and ready to play. The model predictive control player (MPC) uses its own estimate of future speed to consider several quality choices. We excluded startup delay and counted only interruptions after playback began.

A player can freeze less often and still leave the viewer waiting longer. That happened on the Norwegian sample set. MPC had **46 fewer interruptions**, but the interruptions added up to **42.31 more seconds** than BB.

## Sample traces

The original Dropbox download was unavailable during setup. The notebook downloads 142 Norway 3G traces from the [Pensieve-PPO test directory at a1b2579c](https://github.com/godka/Pensieve-PPO/tree/a1b2579ca325625a23fe7d329a186ef09e32a3f1/src/test).

| Player | Total stall time | Stalls | Stall time per video | Average bitrate |
| ------ | ---------------- | ------ | -------------------- | --------------- |
| BB     | 232 s            | 204    | 1.63 s               | 1133 kbps       |
| MPC    | 274 s            | 158    | 1.93 s               | 1150 kbps       |

MPC stalled fewer times than BB, but for longer in total.

## First Irish 4G test

We selected the three longest eligible segments in each category, 15 in total.

| Category   | BB stall time | MPC stall time | BB bitrate (kbps) | MPC bitrate (kbps) |
| ---------- | ------------- | -------------- | ----------------- | ------------------ |
| Bus        | 28.1 s        | 0 s            | 2720              | 2370               |
| Car        | 0 s           | 0 s            | 4008              | 4226               |
| Pedestrian | 0 s           | 0 s            | 2595              | 2592               |
| Static     | 0 s           | 0 s            | 3330              | 3223               |
| Train      | 354.6 s       | 353.7 s        | 2967              | 2891               |

Only bus and train had stalls. MPC removed the bus stalls but picked a lower bitrate there. Almost all of the train stall time comes from one segment (`A_2017.11.24_14.34.43`, segment 8), where both players did about the same.

## Full Irish 4G test

The full run uses 271 eligible segments across 135 recordings.

| Player | Stall time | Stall time as % of recorded duration after startup | Average bitrate |
| ------ | ---------- | ------- | --------------- |
| BB     | 1439 s     | 0.79    | 3051 kbps       |
| MPC    | 1156 s     | 0.64    | 3001 kbps       |

The percentages in both tables use the recorded network duration after startup as the denominator. A recording can outlast the 192-second video, so these percentages can understate the fraction of a playback session spent waiting. The total stall seconds above are the clearest comparison.

| Category   | BB   | MPC  |
| ---------- | ---- | ---- |
| Bus        | 4.20 | 3.82 |
| Train      | 2.28 | 1.83 |
| Pedestrian | 0.25 | 0.12 |
| Car        | 0.07 | 0.03 |
| Static     | 0.00 | 0.0011 |

On the Irish recordings, MPC reduced total waiting time by about 283 seconds (19.7%) compared with BB. The average video bitrate fell by about 50 kbps. The highest ratios occurred on buses and trains. MPC recorded 0.188 seconds of stalls in the stationary category, which rounds to 0.00% at two decimal places.

[Original category chart](results/stall_by_category.png) · The chart’s “viewing time” label refers to recorded duration after startup.

## How to compare the two tests

The players faced different network conditions. We also limited the full Irish run to the recorded duration of each segment so replaying an almost disconnected network could not inflate waiting time. Compare the players within each test. Both players used their existing rules, so these measurements establish a starting point for assessing FedStream.

## Measurement limitations

- The video is 48 chunks of 4 seconds. If a trace is shorter than the session, Pensieve starts it again from the beginning. Some segments have almost no signal, and repeating them gave stall times of millions of seconds. We therefore counted stalls only up to the recorded end in the full Irish run.
- We counted interruptions only after playback started.
- Pensieve is old Python 2 code, so the notebook converts it and fixes a few small bugs before running.
- A zero in the data could also mean the phone was not downloading. The cleaned files can't tell us which.


<details>
<summary>How to reproduce the work and inspect the files</summary>

[Open the repository notebook in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student2/week1/FedStream_Student2.ipynb) · [View source](FedStream_Student2.ipynb) · [Original Drive notebook](https://colab.research.google.com/drive/1hsBuGdmASliLvZuvOTxbJnDKOxNeSLKs?usp=sharing)

## Run in Google Colab

1. Open a fresh CPU runtime with internet access. Download the [cleaned Irish 4G ZIP](Cleaned_Data-20261221T195238Z-1-001.zip) and upload it to the Colab Files panel under `/content/`. Keep the ZIP unopened.
2. Leave exactly one file matching `/content/Cleaned_Data*.zip`. The notebook selects the first match. Choose **Runtime → Run all**.
3. The setup installs `fissix`, checks out [Pensieve at 1120bb1](https://github.com/hongzimao/pensieve/tree/1120bb173958dc9bc9f2ebff1a8fe688b6f4e93c), converts its Python 2 scripts and applies compatibility fixes. A fresh runtime avoids applying the changes twice.
4. Review the Irish basic and full runs, then the sample-trace run. Compare the outputs with the [saved results](results/). Download any new files you want to keep before discarding the runtime.

## How to verify the reported numbers

| Run | Per-trace records | Summary |
| --- | --- | --- |
| Sample set | [284 rows](results/sample_results.csv) | [Two players](results/sample_summary.csv) |
| Longest segments | [30 rows](results/basic_results.csv) | [By category](results/basic_summary.csv) |
| Irish full set | [542 rows](results/all_results.csv) | [Overall](results/summary.csv) and [by category](results/summary_by_category.csv) |

For the sample set, group by player and sum `stall_s` and `stalls`. Divide total stall seconds by 142 to get seconds per video. The sums from the individual records are **232.086 seconds** for BB and **274.400 seconds** for MPC. The sample traces come from a mirror, so the original Dropbox dataset remains unverified.

For the full Irish run, the notebook keeps segments with at least 20 readings and some positive bandwidth. It sums `stall_no_repeat_s` and divides by the sum of `watched_s`, then multiplies by 100. Despite its name, `watched_s` equals the recording length minus startup delay, with a minimum of zero. The script does not cap this value at the video duration. This avoids treating a short segment and a long segment as equally weighted percentages. The player ranking differs between the two datasets, so report the trace set alongside every result.

</details>

## Reproducing the sample replay

The original Dropbox link returned an error page. The notebook pins the mirror revision and checks a SHA-256 digest over the 142 sample files before replay. This detects changes to the inputs. It cannot prove that the mirror matches the unavailable original. For offline sample loading, place `Pensieve-PPO-a1b2579ca325625a23fe7d329a186ef09e32a3f1.zip` in the working directory.
