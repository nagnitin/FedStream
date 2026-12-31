# FedStream | Weekly progress

## Week 4 results

[Team report](together/week4/README.md) · [Plotting code](together/week4/plots.py) · [Combined results graph](together/week4/results.svg)

[Student 1 · Prediction](#student-1--prediction) · [Student 2 · Playback](#student-2--playback) · [Student 3 · Federation](#student-3--federation) · [Student 4 · Energy](#student-4--energy)

### Student 1 · Prediction

[Report](student1/week4/README.md) · [Ridge code](student1/week4/fed_ridge.py) · [Validation data](student1/week4/validation.csv) · [Global forecasts](student1/week4/forecasts/fed_ridge/test.npz) · [Personalized forecasts](student1/week4/forecasts/pers_ridge/test.npz)

Each of 95 simulated clients sent 968 bytes of Ridge statistics in one round, excluding transport overhead. The largest weight difference from the pooled solution was 5.19 × 10⁻¹⁴.

Personalization reduced error on 13 of 20 validation recordings. Larger losses on a few recordings raised mean RMSE from **5.97572 to 5.97666 Mbps**.

![Change in validation RMSE for each recording](together/week4/validation.svg)

The Dell G15 5530 took **7.43 μs per solve** at the median across five blocks of 2,000 solves. The [benchmark](student1/week4/benchmark.py) excludes data loading and summary construction. [Raw timings](student1/week4/laptop.json)

![Measured Ridge solve times on the Dell G15](student1/week4/laptop.svg)

### Student 2 · Playback

[Report](student2/week4/README.md) · [Player code](student2/week4/mpc.py) · [Blending code](student2/week4/blend.py) · [All 15 results](student2/week4/one_trace.csv)

All 15 modes completed 48 chunks in a simulated replay of phone 002. RobustMPC avoided stalls. Personalized Ridge with blending and a safety margin achieved higher bitrate and QoE with one brief stall. This comparison covers a single trace.

| Mode | Stall time after startup (s) | Mean bitrate (kbps) | QoE |
|---|---:|---:|---:|
| RobustMPC | 0.00 | 2,754 | 96.12 |
| Personalized Ridge | 15.17 | 3,606 | 70.70 |
| Personalized Ridge with blending and margin | 0.68 | 3,143 | 108.23 |

![Stall time, bitrate and QoE across 15 playback modes](together/week4/playback.svg)

### Student 3 · Federation

[Report](student3/week4/README.md) · [Training code](student3/week4/baselines.py) · [FedProx rounds](student3/week4/fedprox.csv) · [FedPer rounds](student3/week4/fedper.csv) · [Test results](together/week4/baselines.csv)

FedAvg and FedProx had nearly identical errors across 27,387 common test windows from 20 recordings. FedPer had higher error after the 60-sample adaptation period.

| Method | RMSE (Mbps) | MAE (Mbps) |
|---|---:|---:|
| FedAvg | 4.77636 | 2.75402 |
| FedProx | 4.77589 | 2.75583 |
| FedPer | 6.57819 | 4.41313 |

![Test errors across federated training rounds](together/week4/rounds.svg)

Across six configurations, actual bandwidth met or exceeded the lower forecast bound **54.90–61.07%** of the time. All six missed the 90% target. [Margin code](student3/week4/fed_margin.py) · [Coverage by horizon](student3/week4/coverage.csv) · [Pooled coverage](together/week4/coverage.csv)

![Lower-bound coverage by forecast horizon](together/week4/horizons.svg)

### Student 4 · Energy

[Measurement protocol](student4/week4/README.md) · [Benchmark and meter analysis code](student4/week4/device.py)

All eight workloads passed a functional check on the hosted CPU. The Raspberry Pi protocol uses a five-minute idle baseline and three 30-second blocks per workload. The analysis subtracts idle energy and reports joules per operation.

**Physical measurements are pending.** No USB meter readings are available yet, so there is no measured energy graph.

## Week 3 results

[Week 3 deliverables by student and verification instructions](together/week3/README.md#week-3-deliverables)

### Five paired training runs

Each seed used the same 95 training, 20 validation and 20 test recordings. The clients ran sequentially in software. The values below are means ± sample standard deviations across seeds 42–46. They describe variation in training on this split.

| Training method | Fixed endpoint | Test RMSE (Mbps) | Test MAE (Mbps) |
|---|---:|---:|---:|
| Flower FedAvg | 30 rounds | 4.806 ± 0.029 | 2.774 ± 0.018 |
| Centralized | 6 epochs | 4.673 ± 0.087 | 2.690 ± 0.060 |

FedAvg averaged 0.133 Mbps higher test RMSE. The methods used different training budgets. This comparison cannot isolate the effect of federation.

![FedAvg convergence across five seeds](student3/week3/seeds.svg)

[Run code](student3/week3/repeat.py) · [Per-step statistics](student3/week3/convergence.csv) · [Analysis code](student3/week3/summarize.py)

### Measured host timings

[Headless playback protocol](student2/week3/README.md) · [Per-session results](student2/week3/decode_summary.csv) · [CPU benchmark](student4/week3/README.md) · [Plot code](together/week3/measurements.py)

![Measured decoder waits and host CPU seconds](together/week3/measurements.svg)

We replayed fixed bitrate schedules on the four traces where default MPC stalled in simulation and one control. Each run transferred and decoded 48 real video segments over a paced local connection. The table sums five sessions per schedule. Startup is separate from subsequent queue waits.

| Fixed schedule | Startup (s) | Queue waits (s) | Empty events | QoE proxy | Simulated stalls (s) | Simulated QoE |
|---|---:|---:|---:|---:|---:|---:|
| Default MPC | 12.53 | 46.70 | 15 | 294.32 | 5.62 | 463.21 |
| Capped LSTM | 12.56 | 29.86 | 9 | 317.38 | 1.79 | 430.46 |

The capped schedule had shorter waits on four traces. The QoE ranking reversed relative to simulation on this subset. Different segment sizes, decoding overhead and concurrent host workloads limit comparisons. These timings cannot establish live player performance. The separate CPU benchmark recorded 3,840 updates. No device energy readings were available.

### Original seed-42 results and trace-driven simulations

Playback stalls and QoE below come from Pensieve replay. Charge states are simulated and joules are modeled from laptop measurements. The forecasts use cleaned Irish 4G recordings. Each client represents one recording.

[Plotting code](together/week3/figures.py) · [Overview code](together/week3/report.py) · [Chunk inputs](student2/week3/playback_inputs.csv) · [Training rounds](student3/week3/full95.csv) · [Simulated slots](student4/week3/slot_totals.csv)

To regenerate all 18 Matplotlib figures for Weeks 2 and 3 from the saved experiment logs, run [the plotting script](together/plot_results.py) from the repository root with NumPy, pandas and Matplotlib installed. It also rebuilds the Week 3 summary and paired CSVs.

```bash
python -m together.plot_results
```

[Team report and graphs](together/week3/README.md) · [Shared results](together/week3/results.csv) · [Reproduce in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week3/week3.ipynb)

On 20 test recordings, capped LSTM forecasts reduced total stall time from 5.62 to 1.79 seconds. Two sessions improved and 18 tied. Mean bitrate and total QoE fell. With offline phones excluded, both scheduling policies completed 960 updates. Battery-aware selection avoided training unplugged phones at or below 40% but used more estimated training energy.

[Prediction and INT8](student1/week3/README.md) · [Playback](student2/week3/README.md) · [FedAvg](student3/week3/README.md) · [Battery scheduling](student4/week3/README.md)

### Simulated playback across 20 sessions

![Cumulative stalls and mean bitrate over 48 chunks for three policies](together/week3/playback.svg)

| Player | Stall seconds | Stalls | Mean kbps | Switches | Total QoE |
|---|---:|---:|---:|---:|---:|
| Default MPC (guarded harmonic) | 5.62 | 5 | 3,337 | 128 | 2,769.58 |
| Capped LSTM | 1.79 | 3 | 3,247 | 146 | 2,672.23 |
| Capped Ridge | 4.32 | 6 | 3,283 | 139 | 2,704.76 |

Default MPC had the highest total QoE of these three policies. Capped LSTM cut stall time by 3.83 seconds at a 2.72% lower mean bitrate. This exploratory replay used centralized forecasts. [Compare all ten policies](together/week3/README.md#playback).

### Forecast history and compression

The 10-second LSTM had the lowest validation RMSE. All six settings share 27,920 test windows. Errors are in Mbps.

![Validation and test RMSE for LSTM and CNN at 10, 15 and 20 seconds](together/week3/history.svg)

| History | LSTM validation / test RMSE | CNN validation / test RMSE |
|---|---:|---:|
| 10 s | 7.174 / 4.714 | 7.355 / 4.735 |
| 15 s | 7.196 / 4.717 | 7.406 / 4.685 |
| 20 s | 7.215 / 4.709 | 7.425 / 4.758 |

The compression test uses the frozen Week 2 LSTM on 28,387 test windows. INT8 reduced storage by 54.3% and nearly doubled inference time on the test CPU.

![FP32 and INT8 latency over five CPU timing trials](together/week3/compression.svg)

| LSTM | Bytes | Median CPU time (ms) | Test RMSE (Mbps) | Test MAE (Mbps) |
|---|---:|---:|---:|---:|
| FP32 | 13,553 | 0.0959 | 4.6236 | 2.6145 |
| INT8 | 6,189 | 0.1883 | 4.6286 | 2.6162 |

### Federated learning across 95 simulated clients

Test RMSE fell from 8.929 to 4.812 Mbps. The centralized model reached 4.658 Mbps in six epochs. The two training budgets differ.

![Test RMSE and MAE across 30 rounds of 95-client FedAvg with centralized controls](together/week3/fedavg.svg)

| Round | Validation RMSE (Mbps) | Test RMSE (Mbps) | Test MAE (Mbps) |
|---:|---:|---:|---:|
| 1 | 17.656 | 8.929 | 6.464 |
| 5 | 13.567 | 6.019 | 3.740 |
| 10 | 11.437 | 5.249 | 3.156 |
| 15 | 10.812 | 5.077 | 2.974 |
| 20 | 10.428 | 4.952 | 2.893 |
| 25 | 10.020 | 4.847 | 2.814 |
| 30 | 9.844 | 4.812 | 2.784 |

### Battery-aware scheduling

Both policies completed 960 updates. Battery-aware scheduling avoided all 276 low-charge updates seen under random selection. With full local training, estimated energy rose by 4.5%. Limiting each update to four batches reduced energy and increased forecast error.

![Estimated training energy and low-charge updates over 48 slots](together/week3/energy.svg)

| Policy | Windows | Estimated training J | Test RMSE (Mbps) |
|---|---:|---:|---:|
| Random | 1,204,779 | 190.76 | 4.844 |
| Aware | 1,261,450 | 199.36 | 4.790 |
| Random, four batches | 826,322 | 127.23 | 5.431 |
| Aware, four batches | 827,609 | 126.90 | 5.301 |

## Week 2 efficiency results

[Training and forecast code](student1/week2/plots.py) · [Efficiency plotting code](together/week2/efficiency/graphs.py) · [Recorded predictions](student1/week2/search/trace.csv)

The first plot shows how forecast error changes with the prediction horizon. The second compares 120 five-second forecasts with observed bandwidth on the first test sequence.

![Error by horizon and observed versus predicted bandwidth](student1/week2/search/forecast.svg)

**[Read the full efficiency comparison with graphs](together/week2/efficiency/README.md)** · [All 21 methods](together/week2/efficiency/comparison.csv)

We added Ridge regression, ARIMA, a feed-forward network (MLP), a 1D CNN and a temporal convolutional network (TCN). The search LSTM achieved the lowest test RMSE at 4.624 Mbps. Ridge came close at 4.637 Mbps with 55 parameters instead of 2,717.

On the laptop, Ridge took **0.0154 ms** per five-value forecast against **0.1308 ms** for the search LSTM. That is about **8.5 times faster** in these two trials. Estimated energy per forecast was 0.215 mJ for Ridge and 1.822 mJ for the search LSTM.

![Training and validation loss by epoch for MLP, CNN and TCN](together/week2/efficiency/loss.svg)

![Accuracy versus prediction time](together/week2/efficiency/tradeoff.svg)

The detailed report includes all trial settings, training curves, measured timings, estimated energy, memory and model transfer calculations. Testing on a real mobile device remains open.

[Week 2 results sheet](together/week2/results.csv) · [Reproduce Week 2](together/week2/README.md) · [Week 1 report](#week-1-progress-report)

FedStream asks whether a phone can anticipate a slowdown early enough to prevent a video from freezing, while limiting the data it shares and the battery spent on training.

## Week 2 progress report

**We trained a model on real mobile recordings that predicts the next five seconds of download speed from the previous ten seconds.** It reduced root mean squared error by about 7.9% compared with repeating the latest speed. It still struggled with sudden changes. We also prepared the video player to accept forecasts and measured the laptop cost of making one prediction and one training update.

### How we kept the test fair

[Student 3](student3/week2/README.md) gave each of 135 simulated phones a different Irish 4G recording. All parts of the same recording stayed together. We used 95 phones for training, 20 to choose the model and 20 for the final test. This prevents a model from seeing most of a test example in a neighbouring training window. The combined count of 182,833 windows matches Week 1.

### Model comparison

We tested **12 settings across LSTM, GRU and a basic RNN**, then combined their predictions in **10 ways**. Within that six-epoch search, the 25% LSTM and 75% GRU blend won on validation data. On the test phones its RMSE was 4.655 Mbps, compared with 4.624 for the standalone search LSTM. The original ten-epoch LSTM remains a separate reference with a different training budget.

**[See every setting, combination, loss curve and real forecast](student1/week2/search/README.md)**

![Training and validation loss on real 4G recordings](student1/week2/search/loss.svg)

![Learning rate and hidden size comparisons](student1/week2/search/tuning.svg)

![Validation and test results for all combinations](student1/week2/search/comparison.svg)

### Original LSTM reference

[Student 1](student1/week2/README.md) trained a long short-term memory network (LSTM) for ten epochs. We kept the version from epoch six because it had the lowest error on the validation recordings. On the 28,387 test windows, the following results cover all five forecast seconds. Lower numbers indicate smaller errors.

| Prediction method | Root mean squared error (Mbps) | Mean absolute error (Mbps) |
| --- | ---: | ---: |
| LSTM | **4.653** | 2.758 |
| Repeat the last reading | 5.049 | **2.748** |
| Repeat the average of ten readings | 5.267 | 3.019 |

The LSTM did best when we gave large errors more weight. Repeating the latest reading did slightly better on average absolute error. Forecasting further ahead was harder. The LSTM’s root mean squared error rose from 3.468 Mbps at one second to 5.374 Mbps at five seconds.

### Can the video player use a forecast?

[Student 2](student2/week2/README.md) added a forecast input to Pensieve’s model predictive control player. On the same simulated 6 Mbps connection, a low forecast led to a 300 kbps video selection and a high forecast led to 4,300 kbps. These controlled tests confirm that the player responds to the input. We have yet to measure whether the trained LSTM reduces interruptions in playback.

### What the model costs on a laptop

[Student 4](student4/week2/README.md) ran the saved LSTM repeatedly on the laptop CPU. We divided the total loop time and estimated energy by the number of calls across two trials.

| Operation | Calls | Time per call | Estimated CPU and memory energy per call |
| --- | ---: | ---: | ---: |
| Predict five values for one input | 105,655 | 0.284 ms | 3.94 mJ |
| Update weights using 256 examples | 5,943 | 5.050 ms | 69.87 mJ |

CodeCarbon estimated power from CPU load because direct metering was unavailable. The CPU-only benchmark tracks CPU and RAM with GPU monitoring disabled. These preliminary laptop estimates cannot establish phone battery savings.

### Shared deliverables

The [team results sheet](together/week2/results.csv) brings all four experiments together. The [team notebook](together/week2/week2.ipynb) and [verification guide](together/week2/README.md) explain how to check the saved model, examples, split, simulator controls and measurements. All four projects retain their original Week 1 work below.

---

## Week 1 progress report

A passenger watching a video on a train can lose signal before the player has time to lower the video quality. If a phone could anticipate that slowdown, the player could request a smaller video segment while it still has enough video buffered to keep playing.

**Our research question** is whether phones can learn to anticipate these changes together, keep their network histories on the device and limit the battery cost of training.

**What we completed this week.** We prepared real mobile network recordings, measured how often existing video players stalled, tested whether ten simulated phones could learn a common prediction rule and built a battery simulator. We also agreed on a single format for sharing predictions and checked it against all 135 recordings.

## What each student contributed

### Student 1 prepared the network data

We converted Irish 4G recordings into one download speed reading per second. We kept recorded zeros and separated long gaps so the model would never mistake two disconnected parts of a journey for consecutive seconds. We saved **135 files** in the [shared Drive folder](https://drive.google.com/drive/folders/1Dbar9C3UvY6enEqqO1xS_83WakoPND99).

| Recording environment | Bus | Car | Pedestrian | Stationary | Train | Total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Files | 16 | 53 | 31 | 15 | 20 | **135** |

The cleaned data contain **187,258 readings across 438 continuous stretches**. A recording can have several stretches when there are gaps. Student 2 used these files to replay real network conditions, and the team used them to check the shared format.

### Student 2 measured when playback froze

We used the Pensieve video simulator to compare two ways of selecting video quality. The buffer-based player (BB) looks at how much video is ready to play. The second player uses model predictive control (MPC) to consider upcoming quality choices using its own estimate of network speed.

| Network conditions | BB total time frozen | MPC total time frozen | Observation |
| --- | ---: | ---: | --- |
| 142 Norwegian 3G sample recordings | 232.09 s | 274.40 s | MPC had 158 stalls versus 204 for BB, but its total stall time was longer. |
| 271 usable stretches from the Irish 4G recordings | 1,439.02 s | 1,155.87 s | MPC spent about 20% less time frozen, with a slightly lower average video bitrate. |

The results show why we need to measure both the number and duration of interruptions. We excluded the initial wait for playback. For the Norwegian sample set we used a publicly available copy because the original download was unavailable. We could not verify that the two copies were identical.

### Student 3 tested whether phones could learn together

We used Flower in Google Colab to simulate **10 phones**. Each phone trained a simple linear model on its own generated examples and returned an updated prediction formula. The coordinator gave more weight to phones that trained on more examples. We repeated this process five times, completing **50 local updates**.

We measured prediction error in megabits per second (Mbps) using root mean squared error, which gives larger mistakes more weight. Lower values indicate closer predictions.

| Before training | After round 1 | After round 2 | After round 3 | After round 4 | After round 5 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 11.031 | 4.577 | 2.458 | 1.956 | 1.868 | **1.852** |

The untrained model always guessed zero. The decreasing error shows that the phones learned from their synthetic examples. All ten ran inside one program, so this test did not measure prediction quality on real journeys or establish a privacy guarantee.

### Student 4 modelled the cost of training

We simulated **20 phones over 10 rounds**. Each phone had a battery level, a charging state and a cost for training. For example, a phone starting at 79% gained 1 percentage point from charging, spent 0.05 on background activity and 0.5 on training, and finished at **79.45%**.

Of the 200 recorded phone states, 50 showed completed training, 150 showed idle phones and none showed a dropout. A separate low-charge test confirmed that a phone can run out of power during training. These are simulated energy costs. The battery and Flower experiments ran independently.

## What we completed together

We set up this shared repository and agreed that every prediction uses **the last 10 seconds of speed to predict the next 5 seconds**, with all speeds in Mbps. If the latest reading is at 10:00:10, the model sees readings from 10:00:01 through 10:00:10 and predicts 10:00:11 through 10:00:15. We reserve those five later readings for checking the guesses.

Our shared notebook found **182,833 valid examples** in the 135 files. Google Colab and an independent count by continuous stretch agreed. The tests confirmed that examples never cross a break in the recording.

## What the results establish

We can now prepare comparable inputs, measure playback interruptions, combine updates from simulated phones and track their battery state. **The effect of FedStream on buffering and battery life remains an open question.** The roughly 20% difference above compares two existing Pensieve players. Neither used the model trained by Student 3.

## Evidence by contribution

| Team | Week 1 work | Entry point |
| --- | --- | --- |
| [Student 1](student1/week1/) | Prepare Irish 4G traces at one-second intervals | [Data notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student1/week1/FedStream_Student1.ipynb) |
| [Student 2](student2/week1/) | Replay traces and measure video stalls | [Streaming notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student2/week1/FedStream_Student2.ipynb) |
| [Student 3](student3/week1/) | Train a simple model on ten simulated phones | [Flower notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student3/week1/flower.ipynb) |
| [Student 4](student4/week1/) | Simulate charge and battery drain | [Battery simulation guide](student4/week1/README.md) |
| [Together](together/week1/) | Define and verify the shared input and output | [Format notebook](together/week1/model_format.ipynb) |


<details>
<summary>How to reproduce the work and inspect the files</summary>

## Reproduce the checks

1. **Start with Together.** Open the shared Colab link above, select a CPU runtime and choose **Runtime → Run all**. The notebook fetches the [cleaned ZIP](student2/week1/Cleaned_Data-20261221T195238Z-1-001.zip) from GitHub. Look for `135 files | 182,833 windows | 10 in, 5 out`.
2. **Inspect the data.** Use the [preprocessing guide](student1/week1/README.md) to rebuild the traces from the original LTE dataset. This is optional when using the bundled archive.
3. **Replay the players.** Follow the [Pensieve setup](student2/week1/README.md) in a fresh Colab runtime. Upload the ZIP before running the cells. Compare sample traces and Irish traces separately.
4. **Run Flower.** Use a separate CPU runtime for the [federated experiment](student3/week1/README.md). Check that ten phones contribute every round.
5. **Check the battery calculation.** From a local checkout, run the commands below with Python 3.8 or newer. The simulation uses the standard library.

```bash
git clone https://github.com/nagnitin/FedStream.git
cd FedStream
python student4/week1/battery_model.py --phones 20 --rounds 10 --seed 42
```

## Repository layout

Keep each contributor’s notebook or scripts, results and instructions in `studentN/week1/`. Put the shared interface and its checks in `together/week1/`. When comparing a new run with a saved result, record the input dataset, runtime and configuration so another team member can reproduce it.

</details>
