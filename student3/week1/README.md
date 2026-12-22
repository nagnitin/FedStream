# Student 3 | Training one prediction model across ten phones

[Team index](../../README.md) · [Shared model format](../../together/week1/README.md)

**Week 1 outcome.** We installed Flower in Google Colab and used it to simulate ten phones learning a common bandwidth prediction model. All ten phones completed five rounds of training. The prediction error fell from **11.031 to 1.852 Mbps** on generated test examples.

## How the phones learned together

Imagine ten students practising the same formula with different worksheets. Each student sends back a revised formula and the number of questions attempted. The teacher combines those revisions and gives everyone the updated formula for another round.

In our experiment, each phone kept its own examples. A coordinator combined the numbers in the revised formulas, giving more influence to phones with more examples. This process is called **federated averaging**. The coordinator received updated model parameters and counts. The simulation kept the original speed readings on each simulated phone.

## What the model predicted

Each example contained 15 consecutive speed readings. The phone used the first ten to predict the next five, then compared its five guesses with the actual values. We chose a simple linear model so we could check each step of training. Across the ten phones we had 1,225 practice examples and 400 separate test examples.

For one test example, the first phone predicted **7.42 Mbps** one second ahead. The actual value was **7.76 Mbps**, so the prediction was about 0.34 Mbps too low. To summarise all 2,000 test values, we used root mean squared error (RMSE). This measurement puts more weight on large mistakes. A lower score is better.

## Results over five rounds

| Round | Phones trained | RMSE (Mbps) |
| --- | ---: | ---: |
| Initial zero model | 0 | 11.031 |
| 1 | 10 | 4.577 |
| 2 | 10 | 2.458 |
| 3 | 10 | 1.956 |
| 4 | 10 | 1.868 |
| 5 | 10 | 1.852 |

The largest change came in the first round. The error then fell by smaller amounts, including a decrease of 0.016 Mbps in the last round. Each round involved ten local updates followed by one combined update, for **50 local updates and five shared models** after training.

## What this tells us

The experiment shows that ten simulated clients can contribute to the same model and improve on an initial prediction of zero. The training data were synthetic, and all clients ran in one program. The test does not establish performance on the Irish 4G recordings, privacy on physical devices, battery savings or a reduction in video stalls.


<details>
<summary>How to reproduce the work and inspect the files</summary>

[Open the notebook in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student3/week1/flower.ipynb) and choose **Runtime → Run all**. The first cell installs Flower 1.26.1. No dataset download or GPU is needed.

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

The Google Colab run and a local Windows CPU rerun produced the same rounded values below. The local environment used Python 3.14, Flower 1.26.1 and NumPy 2.5.5. The notebook's Python cells ran locally with Flower preinstalled. Each phone held 40 separate test windows. Lower root mean squared error (RMSE) is better.

To inspect one prediction after training, run this optional cell in your own copy.

```python
x, y = phones[0].test
w, b = model
print(x.shape, y.shape)  # (40, 10) (40, 5)
print("Actual Mbps", y[0].round(2))
print("Predicted Mbps", (x[0] @ w + 20 * b).round(2))
```

Compare values at the same index. Index 0 means one second ahead and index 4 means five seconds ahead. The first target in the verified run was about 7.76 Mbps and the first prediction was about 7.42 Mbps.

</details>
