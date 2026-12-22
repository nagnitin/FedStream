# FedStream | Week 1 progress report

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
