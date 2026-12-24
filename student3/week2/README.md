# Student 3 | One network recording per simulated phone

## Extended comparison

The new efficiency comparison uses the same 95/20/20 recording split. For one dense FP32 download and upload, the estimated payload per client is 440 bytes for Ridge and 21,736 bytes for the search LSTM. These are modeled transfers. The Week 2 training runs remain centralized.

[View all efficiency graphs and assumptions](../../together/week2/efficiency/README.md)

[Team report](../../README.md) · [Shared results sheet](../../together/week2/results.csv) · [Reproduction guide](../../together/week2/README.md)

**Week 2 outcome.** We assigned all 135 Irish 4G recordings to 135 distinct simulated phones. A recording represents one journey or stationary session. If a recording contains gaps, the phone retains all its separate stretches. It never receives another recording’s samples.

## How the split works

Each phone has a stable identifier. For example, `phone_002` owns the bus recording `A_2018.01.25_16.33.53.csv`. Its category and filename together identify the trace. The [assignment register](clients.csv) lists the recording, its purpose, segment count, sample count and number of complete windows for each phone.

We ranked the filenames by a fixed SHA-256 ordering within each of the five travel categories. The first approximately 15% in each category form the test set and the next approximately 15% form the validation set. The remaining phones provide training data. We made these assignments before building windows. Otherwise adjacent windows sharing 14 of 15 readings could leak nearly identical examples into two groups.

| Purpose | Phones | Segments | Seconds sampled | Complete windows |
| --- | ---: | ---: | ---: | ---: |
| Training | 95 | 305 | 122,898 | 119,881 |
| Validation | 20 | 63 | 35,226 | 34,565 |
| Test | 20 | 70 | 29,134 | 28,387 |
| Total | 135 | 438 | 187,258 | 182,833 |

The combined count matches the independent Week 1 format check. We also created all 135 folders and compared every CSV byte for byte with its original entry in the archive.

## Inspect one phone or recreate all folders

Run from the repository root. Choose a new directory for the export. The command refuses to overwrite an existing directory.

```bash
python -m student3.week2.phones ../fedstream_phones
```

The [loader](phones.py) writes one CSV per folder under `<split>/<phone_id>/`. Without a destination, the command only regenerates the register. Use `load_phone("phone_002")` to read a single phone without unpacking the whole dataset. The original [Week 1 ZIP](../../student2/week1/Cleaned_Data-20261221T195238Z-1-001.zip) and register make the split reproducible without committing a duplicate copy of every CSV.

This is logical separation in a simulation. The host still has access to the shared archive. Student 1 uses the training subset centrally for the comparison model. Federated training across these phones is outside Week 2.
