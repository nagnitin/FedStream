# Student 1 | Preparing the Irish 4G recordings

[Team index](../../README.md) · [Shared model format](../../together/week1/README.md)

**Week 1 outcome.** We cleaned 135 mobile network recordings and saved one file per recording in a shared Google Drive folder. Each row tells us how fast the phone downloaded data during one second. The streaming and prediction teams can now work from the same time scale.

## Why the recordings needed cleaning

A model that looks back ten seconds needs to know that ten readings really span ten consecutive seconds. Several readings at the same time or a gap in recording would otherwise distort the history. We kept each journey separate and assigned a new segment number whenever a long gap interrupted it.

## Cleaning method

The notebook sorts timestamps, averages download rates recorded in the same second and builds a one-second timeline for each file. It preserves recorded zeros. For an isolated missing second, it copies the previous rate. Longer gaps separate segments, so the cleaned CSVs omit those missing seconds. The notebook converts `DL_bitrate` from kbit/s to Mbps by dividing by 1,000.

## Week 1 verification

The notebook read the saved CSVs back from Drive and verified the following results.

| Check | Result |
| --- | ---: |
| CSV files | 135 |
| Continuous segments | 438 |
| Cleaned samples, including filled seconds | 187,258 |
| Missing values | 0 |
| Intervals other than one second within segments | 0 |

The five folders contain 16 bus, 53 car, 31 pedestrian, 15 static and 20 train traces.

## Worked example

Suppose a recording contains 2,000 and 4,000 kbit/s at the same second. Their mean is 3,000 kbit/s, or **3 Mbps**. If the next second alone is missing and the following second has a reading, the missing second receives 3 Mbps. A recorded zero stays zero. Two consecutive missing seconds break continuity, so the next recorded reading starts a new segment.

## How the team used the files

Student 2 replayed the changes in speed to see when video playback froze. The Together notebook found 182,833 complete examples across the recordings. Short stretches are still useful for inspecting the data even if they cannot supply a full 15 seconds.

## Using the cleaned traces

Keep each file's category and filename together as its trace ID. One trace represents one simulated phone, even when it contains several continuous segments.

| CSV column | Meaning |
| --- | --- |
| `Timestamp` | Sample time, one second apart within each segment |
| `Bandwidth_Mbps` | Download throughput in megabits per second |
| `Segment_ID` | Continuous section of a trace, numbered from 1 within each file |

For the FedStream prediction task, use the previous 10 seconds of bandwidth to predict the next 5 seconds in Mbps. Keep all 15 samples in the same file and segment. Use `Segment_ID` only to identify boundaries. Segments shorter than 15 seconds cannot provide a complete window.


<details>
<summary>How to reproduce the work and inspect the files</summary>

[Open in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student1/week1/FedStream_Student1.ipynb) · [View notebook on GitHub](https://github.com/nagnitin/FedStream/blob/main/student1/week1/FedStream_Student1.ipynb) · [Download cleaned traces from Google Drive](https://drive.google.com/drive/folders/1Dbar9C3UvY6enEqqO1xS_83WakoPND99)

## Choose the right starting point

- **Inspect the finished data.** Download the [repository copy of the cleaned ZIP](../../student2/week1/Cleaned_Data-20261221T195238Z-1-001.zip). The paths inside it follow `Cleaned_Data/<category>/<recording>.csv`.
- **Rebuild from raw data.** Follow the Colab steps below with the original LTE archive. The output goes to your mounted Drive.
- **Check model compatibility.** Run the [Together notebook](../../together/week1/model_format.ipynb). It reads the repository copy unless a local checkout is available.

## Reproduce the preprocessing in Colab

1. Download `LTE_Dataset.zip` from [Beyond Throughput, the Irish 4G LTE dataset on Zenodo](https://zenodo.org/records/1219679).
2. Place the unopened ZIP at `My Drive/FedStream/Raw_Data/LTE_Dataset.zip` in your own Google Drive.
3. Open the notebook in Colab, select **Runtime → Run all** and authorize Drive access. A CPU runtime is sufficient.
4. Check the final verification output. The notebook writes to `My Drive/FedStream/Cleaned_Data/` and replaces files with matching names. To preserve earlier results, change `output_dir` in the saving cell before running the notebook.

## Checks before sharing a new export

1. Confirm the three column names and parse timestamps as dates. Within each file and segment, consecutive timestamps should differ by exactly one second.
2. Confirm throughput is finite and nonnegative. Convert from kbit/s only once. A value of 2,500 kbit/s should appear as 2.5 Mbps.
3. Compare the total rows with the verification table and the category counts with the breakdown below it. For the Week 1 snapshot, all 135 category and filename pairs on Drive matched the archive.
4. Keep short segments in the export. The shared window builder skips those shorter than 15 seconds. The streaming simulator uses its own eligibility rules.

If Drive access fails, check the active Google account and the raw archive path. For a read-only review, use the bundled ZIP and the saved notebook outputs. File counts and matching names alone cannot establish that two exports are byte-identical.

</details>
