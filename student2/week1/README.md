# Student 2 - Week 1

My task for this week was to set up Pensieve's video streaming simulator on Colab, play traces with its built-in players and record the stall time.

I used two players, buffer based (BB) and MPC. I ran them on Pensieve's sample test traces and on the cleaned Irish 4G traces from Student 1.

## How to run

1. Open `FedStream_Student2.ipynb` in Colab ( https://colab.research.google.com/drive/1hsBuGdmASliLvZuvOTxbJnDKOxNeSLKs?usp=sharing ).
2. Upload Student 1's `Cleaned_Data.zip`.
3. Run all cells.

Student 1's data is not included here.

## Sample traces

Pensieve's Dropbox link for the sample traces is dead. I used the copy of the test set in [Pensieve-PPO](https://github.com/godka/Pensieve-PPO) (`src/test`, commit `a1b2579c`), which is by another author. It has 142 Norway 3G traces. The notebook downloads it.

| Player | Total stall time | Stalls | Stall time per video | Average bitrate |
| ------ | ---------------- | ------ | -------------------- | --------------- |
| BB     | 232 s            | 204    | 1.63 s               | 1133 kbps       |
| MPC    | 274 s            | 158    | 1.93 s               | 1150 kbps       |

MPC stalled fewer times than BB, but for longer in total.

## Basic run

The three longest segments in each category, 15 traces in total.

| Category   | BB stall time | MPC stall time | BB bitrate (kbps) | MPC bitrate (kbps) |
| ---------- | ------------- | -------------- | ----------------- | ------------------ |
| Bus        | 28.1 s        | 0 s            | 2720              | 2370               |
| Car        | 0 s           | 0 s            | 4008              | 4226               |
| Pedestrian | 0 s           | 0 s            | 2595              | 2592               |
| Static     | 0 s           | 0 s            | 3330              | 3223               |
| Train      | 354.6 s       | 353.7 s        | 2967              | 2891               |

Only bus and train had stalls. MPC removed the bus stalls but picked a lower bitrate there. Almost all of the train stall time comes from one segment (`A_2017.11.24_14.34.43`, segment 8), where both players did about the same.

## Improved run

All 135 recordings (271 segments of at least 20 seconds).

| Player | Stall time | Stall % | Average bitrate |
| ------ | ---------- | ------- | --------------- |
| BB     | 1439 s     | 0.79    | 3051 kbps       |
| MPC    | 1156 s     | 0.64    | 3001 kbps       |

Stall % by category:

| Category   | BB   | MPC  |
| ---------- | ---- | ---- |
| Bus        | 4.20 | 3.82 |
| Train      | 2.28 | 1.83 |
| Pedestrian | 0.25 | 0.12 |
| Car        | 0.07 | 0.03 |
| Static     | 0.00 | 0.00 |

On the Irish 4G data, MPC stalled about 20% less than BB with almost the same bitrate. Most of the stalling is on bus and train.

## Things to note

- The video is 48 chunks of 4 seconds. If a trace is shorter than the session, Pensieve starts it again from the beginning. Some segments have almost no signal, and repeating them gave stall times of millions of seconds. So in the improved run I only count up to the real end of each segment.
- Startup delay is not counted as stall time.
- Pensieve is old Python 2 code, so the notebook converts it and fixes a few small bugs before running.
- A zero in the data could also mean the phone was not downloading. The cleaned files can't tell us which.
- I could not compare the Pensieve-PPO traces with the original Dropbox files.

## Next week

Change MPC so it can take a bandwidth forecast as input.
