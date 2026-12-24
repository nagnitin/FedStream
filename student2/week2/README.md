# Student 2 | Giving the video player a forecast

## Extended comparison

The updated verifier sends all five additional methods’ 28,387 test forecasts each through the Mbps-to-MB/s adapter. The three control runs below test player behavior. An actual playback comparison using each predictor is still open.

[View all efficiency graphs and assumptions](../../together/week2/efficiency/README.md)

[Team report](../../README.md) · [Shared results sheet](../../together/week2/results.csv) · [Reproduction guide](../../together/week2/README.md)

**Week 2 result.** We changed the input to Pensieve’s model predictive control (MPC) player. It now accepts five one-second forecasts in Mbps before selecting a video quality. To isolate the effect of that input, we kept the simulated network fixed at 6 Mbps for every run and changed only the forecast.

| Forecast supplied | Next quality after startup | Mean of 47 selected bitrates |
| --- | ---: | ---: |
| No external forecast | 4,300 kbps | 4,300 kbps |
| 0.4 Mbps each second | 300 kbps | 1,342.55 kbps |
| 12 Mbps each second | 4,300 kbps | 4,300 kbps |

The first chunk always starts at 750 kbps. We excluded it from the average because the player had no opportunity to use a forecast yet. The lower forecast changed the very next choice. Later decisions also depend on buffered video, so the player does not stay at the minimum bitrate.

## How the input works

The [adapter](mpc.py) builds a temporary Python 3 version of the [same Pensieve test player used in Week 1](https://github.com/hongzimao/pensieve/tree/1120bb173958dc9bc9f2ebff1a8fe688b6f4e93c/test). It checks the downloaded source files against fixed hashes. It uses the chunk sizes embedded in the MPC planner for this controlled replay.

The modified player calls `provider(trace_name, completed_chunks, elapsed_seconds)` after each download except the final one. Return a list or array of five nonnegative finite values ordered from one to five seconds ahead. Returning `None` retains the original robust bandwidth estimate.

MPC expects one throughput rate in megabytes per second. We average the five predicted megabit rates and divide by eight. A floor of 0.001 Mbps prevents division by zero. This is an approximation. The five seconds describe network time, not five four-second video chunks. The planner holds the resulting rate constant until the next decision, so it cannot distinguish a rising sequence from a falling sequence with the same mean.

## Reproduce the test

Run `python -m student2.week2.mpc` with internet access. The script builds a fresh simulator, replays three 48-chunk sessions and checks for 47 calls in each run. [Recorded decisions](control.csv) list the next and average selected bitrates. The empty forecast cell denotes the original estimator. No LSTM forecast or future trace target enters these tests. The effect of the trained model on stalls is a separate experiment.
