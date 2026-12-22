# Student 3 | Week 1 Flower test

[Team index](../../README.md) · [Shared model format](../../together/week1/README.md)

[Open the notebook in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student3/week1/flower.ipynb) and choose **Runtime → Run all**. The first cell installs Flower 1.26.1. No dataset download or GPU is needed.

## What the phones do

Each of 10 simulated phones learns to predict the next 5 seconds of bandwidth from the past 10 seconds. Each round starts with a shared linear model. Phones train independently for one epoch, then Flower averages their weights in proportion to the number of training examples. The next round starts from that average.

## Run and inspect the experiment

Use a fresh Colab CPU runtime. The [notebook](flower.ipynb) contains five code cells. Run them in order so the definitions and model state come from the same session.

| Code cell | What happens | What to check |
| --- | --- | --- |
| 1 | Install the pinned Flower package | Installation finishes and the next cell can import Flower. |
| 2 | Import NumPy and Flower, then set the experiment size | Flower 1.26.1, 10 phones, 5 rounds, history 10 and horizon 5. |
| 3 | Generate repeatable synthetic speed sequences | Each 15-value row splits into ten inputs and five targets. |
| 4 | Define the phone’s training and evaluation methods | Each client has separate training and test arrays. |
| 5 | Train, average and score the shared model | Five round summaries appear, followed by the final PASS message. |

During the verified Colab run, pip reported conflicts between the installed cryptography version and unrelated preinstalled packages. All five cells completed. Keep the experiment in its own runtime and check the import and final output before interpreting a run.

## What each phone learns

Phone IDs range from 0 to 9. Each phone receives a different typical speed with sinusoidal variation and random noise. The generator uses the phone ID and split ID with a fixed seed. Phone i has `100 + 5 × i` training examples and 40 test examples. Together they provide **1,225 training windows** and **400 test windows**.

Each of the five future seconds has a separate linear equation. The model contains a 10 × 5 weight matrix and five biases, giving **55 trainable parameters**. Each phone divides training inputs and targets by 20, then takes one full-batch gradient step at learning rate 0.15. Evaluation returns predictions to Mbps.

## How a round works

1. All clients start with the same weights and biases. Each client trains on its own rows and returns updated parameters and its training count.
2. The coordinator collects ten updates. Flower’s `aggregate` function averages each parameter in proportion to the number of training rows. Phone 0 contributes 100/1,225 of the average and phone 9 contributes 145/1,225.
3. Each phone scores the updated model on its test split. The coordinator computes a weighted mean of the local mean squared errors and takes the square root. Each round covers 400 × 5 = 2,000 target values.
4. The new model becomes the starting point for the next round.

The notebook calls Flower’s `NumPyClient` methods sequentially in one process. The Python loop coordinates the clients. Raw rows stay inside the client methods during training, but a shared process offers no device isolation or formal privacy guarantee.

## Verified results

The Google Colab run and a local Windows CPU rerun produced the same rounded values below. The local environment used Python 3.14, Flower 1.26.1 and NumPy 2.5.5. The notebook's Python cells ran locally with Flower preinstalled. Each phone held 40 separate test windows. Lower root mean squared error (RMSE) is better.

| Round | Phones trained | RMSE (Mbps) |
| --- | ---: | ---: |
| Initial zero model | 0 | 11.031 |
| 1 | 10 | 4.577 |
| 2 | 10 | 2.458 |
| 3 | 10 | 1.956 |
| 4 | 10 | 1.868 |
| 5 | 10 | 1.852 |

All 50 expected client updates completed. The data are synthetic, and the clients share one process. This test verifies the training loop only. Real mobile bandwidth accuracy, video stalls and battery use remain unmeasured.

## Reading the result

The initial model predicts zero for every horizon. The first round reduced RMSE by 6.454 Mbps, while the last reduced it by 0.016 Mbps. The notebook checks for ten updates in every round, the correct model dimensions and a finite final error lower than the starting error. It does not require the error to fall in every round.

To inspect one prediction after training, run this optional cell in your own copy.

```python
x, y = phones[0].test
w, b = model
print(x.shape, y.shape)  # (40, 10) (40, 5)
print("Actual Mbps", y[0].round(2))
print("Predicted Mbps", (x[0] @ w + 20 * b).round(2))
```

Compare values at the same index. Index 0 means one second ahead and index 4 means five seconds ahead. The first target in the verified run was about 7.76 Mbps and the first prediction was about 7.42 Mbps.
