# Student 3 | Week 1 Flower test

[Open the notebook in Colab](https://colab.research.google.com/github/nagnitin/FedStream/blob/main/student3/week1/flower.ipynb) and choose **Runtime → Run all**. The first cell installs Flower 1.26.1. No dataset download or GPU is needed.

## What the phones do

Each of 10 simulated phones learns to predict the next 5 seconds of bandwidth from the past 10 seconds. Each round starts with a shared linear model. Phones train independently for one epoch, then Flower averages their weights in proportion to the number of training examples. The next round starts from that average.

## Local verification

Windows CPU, Python 3.14, Flower 1.26.1, NumPy 2.5.5. The notebook's Python cells ran locally with Flower preinstalled. Each phone held 40 separate test windows. Lower root mean squared error (RMSE) is better.

| Round | Phones trained | RMSE (Mbps) |
| --- | ---: | ---: |
| Initial zero model | 0 | 11.031 |
| 1 | 10 | 4.577 |
| 2 | 10 | 2.458 |
| 3 | 10 | 1.956 |
| 4 | 10 | 1.868 |
| 5 | 10 | 1.852 |

All 50 expected client updates completed. The data are synthetic, and the clients share one process. This test verifies the training loop only. Real mobile bandwidth accuracy, video stalls and battery use remain unmeasured.
