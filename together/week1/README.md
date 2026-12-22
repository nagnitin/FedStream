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

## Verification

The Week 1 archive yielded **182,833 complete windows from 135 CSVs**. The notebook checks alignment, missing seconds, short segments, segment boundaries, zeros, forecast length and invalid numeric values. Numeric checks cannot detect a mislabeled unit, so confirm Mbps at the source.

This is a format check. Student 3’s Week 1 Flower experiment uses synthetic examples. The count above describes the cleaned archive and says nothing about prediction accuracy or buffering.

All three cells completed in Google Colab. The saved outputs in this notebook come from a local rerun of the same cells. Both runs passed the boundary checks and reported the same result.

```text
PASS | 135 files | 182,833 windows | 10 in, 5 out
```

An independent count using the 438 continuous segments in the archive also gave 182,833 windows. Each segment contributed one window for every complete 15-second span.
