# Together | Week 1 model format

[Open the checks in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/together/week1/model_format.ipynb) · [View the notebook](model_format.ipynb) · [Team index](../../README.md)

Select **Runtime → Run all** on a CPU. The notebook uses the Python standard library and reads the [cleaned trace archive](../../student2/week1/Cleaned_Data-20261221T195238Z-1-001.zip) directly from the checkout or GitHub. It needs no Drive mount.

## What the predictor receives and returns

Let t be the most recent completed second. All values are download throughput in megabits per second (Mbps), ordered from earliest to latest.

| Quantity | Seconds | One example | Batch of N |
| --- | --- | --- | --- |
| History X | t−9 through t | 10 values | (N, 10) |
| Forecast | t+1 through t+5 | 5 values | (N, 5) |
| Observed target Y | t+1 through t+5 | 5 values | (N, 5) |

For example, with readings numbered 1 through 15, the predictor sees only readings 1–10. Compare its five guesses with readings 11–15. Move forward one second for the next example. A continuous segment of L seconds gives max(0, L − 14) examples.

- Use [Student 1’s CSV columns](../../student1/week1/README.md). Keep category and filename together as the trace ID. Start a fresh window for each file, segment change or timestamp gap.
- Preserve zero readings. Use finite, nonnegative values. Timestamp and Segment_ID mark boundaries and stay outside the feature vector.
- Student 3 can scale values internally. Return the forecast in Mbps before Student 2 uses it. Keep video bitrate in kbps separate (1 Mbps = 1,000 kbps).
- Student 4’s battery and charging state control training participation separately. They do not change the ten inputs.

## Worked example from the archive

The first complete window in `Cleaned_Data/bus/A_2017.11.30_16.48.26.csv` produced the following values in both runs.

```text
History X   [0.003, 0.31, 0.0, 0.0, 0.0, 0.0, 1.757, 4.216, 2.874, 2.516]
Target Y    [1.386, 1.386, 2.382, 2.807, 1.666]
```

The final observed speed is 2.516 Mbps. The first future value is 1.386 Mbps. A predictor can use the first line to forecast the second. The target becomes available for scoring once those five seconds have elapsed.

## What the three code cells test

| Cell | Action | Expected outcome |
| --- | --- | --- |
| 1 | Define `windows` and `check_mbps` | The functions load without output. |
| 2 | Use small examples to test the split and invalid inputs | `Alignment, boundaries and forecast checks passed.` |
| 3 | Read every CSV, check each history and target and count valid windows | A sample window and the final PASS line below. |

A 14-second segment yields zero examples, a 15-second segment yields one and a 16-second segment yields two. Adjacent examples share 14 readings. A gap or a change in segment resets the window even if the combined rows would be long enough. The checks also reject forecast lengths of four and six, negative values, NaN and infinity.

## Verification

The Week 1 archive yielded **182,833 complete windows from 135 CSVs**. The notebook checks alignment, missing seconds, short segments, segment boundaries, zeros, forecast length and invalid numeric values. Numeric checks cannot detect a mislabeled unit, so confirm Mbps at the source.

This is a format check. Student 3’s Week 1 Flower experiment uses synthetic examples. The count above describes the cleaned archive and says nothing about prediction accuracy or buffering.

All three cells completed in Google Colab. The saved outputs in this notebook come from a local rerun of the same cells. Both runs passed the boundary checks and reported the same result.

```text
PASS | 135 files | 182,833 windows | 10 in, 5 out
```

An independent count using the 438 continuous segments in the archive also gave 182,833 windows. Each segment contributed one window for every complete 15-second span.

## Reproduce the count or investigate a mismatch

For each file, separate the observations into continuous runs. Subtract 14 from each run length, replace negative results with zero and sum across all runs. Subtracting 14 only once from the total row count would create examples spanning unrelated recordings.

- **Archive cannot be opened.** Check the [archive location](../../student2/week1/) and internet access. For a local run, launch Jupyter inside the checkout so the notebook can find the ZIP in the repository.
- **Different window count.** Compare the [data checks](../../student1/week1/README.md) against the input archive. The notebook’s final assertion checks for nonempty data, so compare the printed counts with the reference above.
- **Unexpected scale.** Verify that the source converted kbit/s to Mbps once. A finite positive number in the wrong unit can still pass the numeric checks.

The streaming player results, synthetic Flower training and battery simulation have separate experiments. This notebook verifies the shared time alignment and units expected at their interfaces. It does not run those experiments together.
