# Together | Agreeing on what the bandwidth model predicts

[Week 1 team report](../../README.md)

**Week 1 outcome.** We set up a shared GitHub repository for all four students and agreed on a common prediction format. The model reads **ten seconds of past download speed** and returns **five speed predictions**, one for each of the next five seconds. Both use megabits per second (Mbps).

## Why we needed one format

If the video player expects a prediction for the next second but receives the average for the next five seconds, it may miss a sudden drop in speed. Our agreement fixes the time, order and unit of every value so each student can interpret the prediction in the same way.

| Contribution | How it connects to the agreement |
| --- | --- |
| [Student 1](../../student1/week1/README.md) | Provides one reading per second and marks breaks in each recording. |
| [Student 2](../../student2/week1/README.md) | Defines where a video player could use the five forecasts to select quality. The Week 1 players use their own rules. |
| [Student 3](../../student3/week1/README.md) | Uses the same ten inputs and five outputs in the simulated training experiment. |
| [Student 4](../../student4/week1/README.md) | Models whether a phone has enough energy to train. Battery level stays separate from the speed readings. |

## How we checked the agreement

We ran the shared notebook in Google Colab against all **135 cleaned recordings**. The 187,258 readings form 438 continuous stretches. We checked that every example contained 15 consecutive readings from the same stretch. A missing second or a change of segment starts a new sequence.

| Test | Result |
| --- | --- |
| 14 consecutive readings | No complete example |
| 15 consecutive readings | One example with ten inputs and five targets |
| 16 consecutive readings | Two examples, one second apart |
| A zero-speed reading | Retained as a valid measurement |
| A gap between readings | No example crosses the gap |
| All 135 files | **182,833 complete examples** |

A separate count using the length of each continuous stretch gave the same total. Consecutive examples share 14 readings, so the result counts overlapping opportunities to make a forecast. It does not count independent journeys or successful predictions.

## One example from a bus journey

The first complete window in `Cleaned_Data/bus/A_2017.11.30_16.48.26.csv` produced the following values in both runs.

```text
Past        [0.003, 0.31, 0.0, 0.0, 0.0, 0.0, 1.757, 4.216, 2.874, 2.516]
Observed     [1.386, 1.386, 2.382, 2.807, 1.666]
```

The final observed speed is 2.516 Mbps. The first future value is 1.386 Mbps. A predictor can use the first line to forecast the second. The target becomes available for scoring once those five seconds have elapsed.

## What we can conclude

The repository and shared format are in place. The cleaned data can supply inputs and matching observations for checking a predictor. The shared notebook checks the format without training a model or measuring video playback.


<details>
<summary>How to reproduce the work and inspect the files</summary>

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

## What the three code cells test

| Cell | Action | Expected outcome |
| --- | --- | --- |
| 1 | Define `windows` and `check_mbps` | The functions load without output. |
| 2 | Use small examples to test the split and invalid inputs | `Alignment, boundaries and forecast checks passed.` |
| 3 | Read every CSV, check each history and target and count valid windows | A sample window and the final PASS line below. |

A 14-second segment yields zero examples, a 15-second segment yields one and a 16-second segment yields two. Adjacent examples share 14 readings. A gap or a change in segment resets the window even if the combined rows would be long enough. The checks also reject forecast lengths of four and six, negative values, NaN and infinity.

All three cells completed in Google Colab. The saved outputs in this notebook come from a local rerun of the same cells. Both runs passed the boundary checks and reported the same result.

```text
PASS | 135 files | 182,833 windows | 10 in, 5 out
```

## Reproduce the count or investigate a mismatch

For each file, separate the observations into continuous runs. Subtract 14 from each run length, replace negative results with zero and sum across all runs. Subtracting 14 only once from the total row count would create examples spanning unrelated recordings.

- **Archive cannot be opened.** Check the [archive location](../../student2/week1/) and internet access. For a local run, launch Jupyter inside the checkout so the notebook can find the ZIP in the repository.
- **Different window count.** Compare the [data checks](../../student1/week1/README.md) against the input archive. The notebook’s final assertion checks for nonempty data, so compare the printed counts with the reference above.
- **Unexpected scale.** Verify that the source converted kbit/s to Mbps once. A finite positive number in the wrong unit can still pass the numeric checks.

</details>
