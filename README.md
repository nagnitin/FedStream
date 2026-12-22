# FedStream

FedStream explores whether predicting mobile bandwidth can reduce video stalls while phones train a shared model under battery constraints.

## Week 1 guide

Start with the [shared model format](together/week1/README.md) or [run the format checks in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week1/model_format.ipynb). Each example uses the previous **10 seconds** to predict the next **5 seconds** in **Mbps**.

| Team | Week 1 work | Entry point |
| --- | --- | --- |
| [Student 1](student1/week1/) | Prepare Irish 4G traces at one-second intervals | [Data notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student1/week1/FedStream_Student1.ipynb) |
| [Student 2](student2/week1/) | Replay traces and measure video stalls | [Streaming notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student2/week1/FedStream_Student2.ipynb) |
| [Student 3](student3/week1/) | Train a simple model on ten simulated phones | [Flower notebook](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student3/week1/flower.ipynb) |
| [Student 4](student4/week1/) | Simulate charge and battery drain | [Battery simulation guide](student4/week1/README.md) |
| [Together](together/week1/) | Define and verify the shared input and output | [Format notebook](together/week1/model_format.ipynb) |

## What Week 1 demonstrates

The team tested the components separately. The data and streaming experiments use recorded traces. The training and battery experiments use synthetic inputs so each can run independently. The shared notebook checks that the cleaned data can supply examples in the agreed format.

| Component | Evidence | How to interpret it |
| --- | --- | --- |
| Data | [135 cleaned files](https://drive.google.com/drive/folders/1Dbar9C3UvY6enEqqO1xS_83WakoPND99) with 187,258 samples across 438 segments | Within a segment, adjacent readings are one second apart. |
| Streaming | [142 sample traces per player](student2/week1/results/sample_summary.csv) with 232.09 s of stalls for BB and 274.40 s for MPC | These are total stall durations across the sample set. Startup delay is excluded. |
| Federated learning | [10 phones over 5 rounds](student3/week1/README.md) with test RMSE falling from 11.031 to 1.852 Mbps | The comparison starts from a model that always predicts zero on synthetic data. |
| Battery | [200 state records](student4/week1/sample_battery_history.csv) for 20 phones and 10 rounds | The simulation recorded 50 trained, 150 idle and zero dropout events. |
| Together | [182,833 complete windows](together/week1/model_format.ipynb) | Each window stays inside one continuous segment of one file. |

These results establish the Week 1 starting point. Measuring whether FedStream reduces stalls or saves battery requires evaluating the components together.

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

## How the parts fit

The predictor takes ten readings ordered from oldest to newest. Its five outputs correspond to one through five seconds ahead. Training compares those guesses with the observed future readings. A video player would receive only the guesses at decision time. Battery state determines whether a phone can participate in training and stays separate from the bandwidth inputs.

Throughput and prediction errors use **Mbps**. The streaming logs report video bitrate in **kbps** and stall duration in **seconds**. Battery changes use **percentage points per round**. A lower value in one metric alone does not establish an improvement in the others.

## Repository layout

Keep each contributor’s notebook or scripts, results and instructions in `studentN/week1/`. Put the shared interface and its checks in `together/week1/`. When comparing a new run with a saved result, record the input dataset, runtime and configuration so another team member can reproduce it.
