# Student 1 | Week 1 — Irish 4G bandwidth traces

[Open in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student1/week1/FedStream_Student1.ipynb) · [View notebook on GitHub](https://github.com/nagnitin/FedStream/blob/main/student1/week1/FedStream_Student1.ipynb) · [Download cleaned traces from Google Drive](https://drive.google.com/drive/folders/1Dbar9C3UvY6enEqqO1xS_83WakoPND99)

The notebook converts 135 Irish 4G recordings into one-second download throughput samples in Mbps. The shared Drive folder contains one CSV per original recording. Folder access requires permission from the project team.

## Using the cleaned traces

Keep each file's category and filename together as its trace ID. One trace represents one simulated phone, even when it contains several continuous segments.

| CSV column | Meaning |
| --- | --- |
| `Timestamp` | Sample time, one second apart within each segment |
| `Bandwidth_Mbps` | Download throughput in megabits per second |
| `Segment_ID` | Continuous section of a trace, numbered from 1 within each file |

For the FedStream prediction task, use the previous 10 seconds of bandwidth to predict the next 5 seconds in Mbps. Keep all 15 samples in the same file and segment. Use `Segment_ID` only to identify boundaries. Segments shorter than 15 seconds cannot provide a complete window.

## Reproduce the preprocessing in Colab

1. Download `LTE_Dataset.zip` from [Beyond Throughput, the Irish 4G LTE dataset on Zenodo](https://zenodo.org/records/1219679).
2. Place the unopened ZIP at `My Drive/FedStream/Raw_Data/LTE_Dataset.zip` in your own Google Drive.
3. Open the notebook in Colab, select **Runtime → Run all** and authorize Drive access. A CPU runtime is sufficient.
4. Check the final verification output. The notebook writes to `My Drive/FedStream/Cleaned_Data/` and replaces files with matching names. To preserve earlier results, change `output_dir` in the saving cell before running the notebook.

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
