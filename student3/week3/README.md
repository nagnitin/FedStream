# Student 3 · Flower on real recordings

[Matplotlib source](../../together/week3/figures.py) · [Rebuild both weeks](../../together/plot_results.py)

[Team report](../../together/week3/README.md) · [Training code](flower_lstm.py) · [95-client rounds](full95.csv) · [Pilot, controls and scheduled rounds](rounds.csv)

The original 20-client pilot uses a fixed seed-42 sample of the training pool (33,879 windows). The revised run uses all 95 training phones and all 119,881 training windows in every round. Both train for 30 rounds. The scheduler comparison uses the same 95-phone pool for 48 half-hour slots with up to 20 participating per slot.

## Convergence across 95 clients

![Test RMSE and MAE across 30 rounds of 95-client FedAvg with centralized controls](../../together/week3/fedavg.svg)

| Round | Validation RMSE (Mbps) | Test RMSE (Mbps) | Test MAE (Mbps) |
|---:|---:|---:|---:|
| 1 | 17.656 | 8.929 | 6.464 |
| 5 | 13.567 | 6.019 | 3.740 |
| 10 | 11.437 | 5.249 | 3.156 |
| 15 | 10.812 | 5.077 | 2.974 |
| 20 | 10.428 | 4.952 | 2.893 |
| 25 | 10.020 | 4.847 | 2.814 |
| 30 | 9.844 | 4.812 | 2.784 |

## Training and controls

Each Flower NumPyClient reads its assigned recording. For a round, all selected clients start from identical weights and run one local epoch of shuffled batches of 256. Adam resets locally each round, learning rate 0.005, seed for shuffling = 1000 × round + phone number. Flower's aggregate function weights updates by local window count. This is sequential simulation in a single Python process with logical separation. There is no deployment or secure aggregation.

The fresh central controls use the same client pools, initial seed 42, 24-unit Week 2 network, MSE, batch size and learning rate, with continuous Adam for six epochs. Central rows count epochs. The federated and centralized training budgets differ. The frozen Week 2 search model uses batch 1,024 and remains a separate comparator.

| Pool | Central RMSE | FedAvg RMSE | FedAvg MAE |
|---|---:|---:|---:|
| Pilot 20 | 5.0860 | 4.7174 | 2.6831 |
| Full 95 | 4.6576 | 4.8123 | 2.7842 |

All errors are Mbps over the same 20 test phones, weighted by forecast values. Each log includes validation RMSE and test RMSE/MAE. Fixed final rounds avoid choosing a checkpoint by test performance. The pilot and full runs have different data. A single seed cannot establish superiority. Each 2,717-parameter FP32 model requires 10,868 payload bytes per direction before transport overhead.
