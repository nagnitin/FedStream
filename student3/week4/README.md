# Federated baselines and safety margins

## Test error and coverage

![RMSE and MAE over 30 rounds](../../together/week4/rounds.svg)

FedProx and FedAvg finished within 0.0005 Mbps of each other in RMSE. The dashed line marks the final FedAvg result on the same windows. [Endpoint values](../../together/week4/baselines.csv)

![Observed coverage by forecast horizon](../../together/week4/horizons.svg)

All six configurations fell below the 90% target at every horizon. The plot weights each recording by its eligible window count. [Recorded values](coverage.csv) · [Plotting code](../../together/week4/plots.py)

[Training](baselines.py) · [FedProx log](fedprox.csv) · [FedPer log](fedper.csv) · [Margin code](fed_margin.py) · [Margins for playback](margins.json) · [Coverage by recording](coverage.csv)

## Training

We used the Week 3 24-unit LSTM, seed 42, 95 logical clients with one recording each, 30 full-participation rounds, one local epoch, batch size 256 and Adam at 0.005 reset each round. The single-process simulation uses Flower aggregation weighted by local window count. FedProx adds 0.1/2 times the sum of squared distances to the broadcast weights to each minibatch MSE.

The LSTM has no batch normalization. We chose the permitted FedPer alternative. Each client keeps its output layer across rounds. Only the recurrent backbone is averaged. A previously unseen client starts with the original seed-42 head and fits that head for 30 full-batch Adam steps using its first 60 recorded samples with a frozen backbone. We reset the evaluation head for every client. No test updates enter the server model.

All models use the same 27,387 evaluation windows with origins at or after sample 60 across 20 unseen recordings. FedAvg is rescored from the Week 3 full checkpoint. FedPer has local prefix supervision. These endpoints come from one seed and differ from Week 3's all-window scores.

## One-sided margin

The implementation follows [Humbert et al., ICML 2023, Algorithm 1](https://proceedings.mlr.press/v202/humbert23a.html). For each of the three predictors and its blended variant, each calibration client selects 100 evenly spaced eligible windows. It computes prediction minus observation separately for horizons 1–5 and sends one order statistic per horizon. This requires five numbers per model and mode. The server uses a second order statistic across clients.

For m clients and n samples, the probability a local rank ℓ falls below a uniform threshold u is P(Binomial(n,u) ≥ ℓ). With this probability p, integrate P(Binomial(m,p) < k) over u from 0 to 1 to get the expected server order statistic. We evaluate all rank pairs by Gauss–Legendre quadrature and minimize expected coverage subject to the 90% target. With ten clients and 100 windows, local rank 95 and server rank 1 give 0.90018035 under the independent continuous reference model. Rank 1 selects the smallest client margin.

**Coverage fell short.** The held-out rates were 54.9–61.1%. Recordings differ in scale, adjacent windows overlap, and the Week 2 LSTM had already used the original validation pool for model selection. The new validation split separates blend tuning from calibration but cannot undo prior model selection. Do not claim a distribution-free guarantee here. Preserve these results and evaluate any revised calibration with fresh folds.
