# Student 1 · Forecasts and compression

[Matplotlib source](../../together/week3/figures.py) · [Rebuild both weeks](../../together/plot_results.py)

[Team results and run commands](../../together/week3/README.md) · [Code](predictors.py) · [Window search](history.csv) · [Latency trials](quantization.csv)

## Which history length worked best?

All six fits used the same forecast origins. Within each continuous segment, we required 20 preceding samples and five future samples. Shorter inputs take the most recent 10 or 15 of those 20. This left 118,050 training, 34,135 validation and 27,920 test windows. These scores use a smaller set of windows than the frozen Week 2 models.

![Validation and test RMSE for LSTM and CNN at 10, 15 and 20 seconds](../../together/week3/history.svg)

| History | LSTM validation / test RMSE | CNN validation / test RMSE |
|---|---:|---:|
| 10 s | 7.174 / 4.714 | 7.355 / 4.735 |
| 15 s | 7.196 / 4.717 | 7.406 / 4.685 |
| 20 s | 7.215 / 4.709 | 7.425 / 4.758 |

The 10-second LSTM won on validation. The 15-second CNN's lower test error is descriptive. All models used log1p inputs, five Softplus outputs scaled by 10, Adam at 0.005, batch 1,024, six epochs, MSE, seed 42 and minimum validation RMSE. The LSTM has 24 units. The CNN uses 16 filters of width 3, ReLU, flattening and a linear output.

## Compression and export

![FP32 and INT8 latency over five CPU timing trials](../../together/week3/compression.svg)

| LSTM | Bytes | Median CPU time (ms) | Test RMSE (Mbps) | Test MAE (Mbps) |
|---|---:|---:|---:|---:|
| FP32 | 13,553 | 0.0959 | 4.6236 | 2.6145 |
| INT8 | 6,189 | 0.1883 | 4.6286 | 2.6162 |

The frozen search LSTM and Ridge use all 28,387 original test windows. Each forecast file under `forecasts/{ridge,lstm}/test.npz` has aligned phone, segment, stamp (last observed second) and mbps (N × 5) arrays. Regenerate with the first team command. The replay reads these directly.

Dynamic qint8 converts both recurrent and linear weights. On this x86 CPU the serialized state dictionary shrank from 13,553 to 6,189 bytes, while RMSE rose from 4.6236 to 4.6286 Mbps. Batch-one latency rose from 0.096 to 0.188 ms. Smaller storage did not yield faster execution. Timing used one CPU thread, 500 warmups, then five blocks of 500 single-window calls and the median block mean. Other workloads could run concurrently. Accuracy used batches of 1,024. Dynamic quantization can depend on batch size. The `models` directory contains regenerated FP32 and INT8 state dictionaries.

## Reload a checkpoint

[Checkpoint code](checkpoint.py) stores signed INT8 tensors, affine scales, zero points and floating biases. Loading rebuilds packed weights on the local CPU and checks all quantized codes. This avoids deserializing backend-specific Python objects. Verified on x86 with the pinned PyTorch release. Run from the repository root after export.

```python
from student1.week3.predictors import OUT
from student1.week3.checkpoint import restore
model = restore(OUT / "models/lstm_int8.pt", int8=True)
```

Regenerate older packed checkpoints with the predictor command. The exporter checks exact equality on all 28,387 test rows after saving and loading. The INT8 size now measures this portable representation. The earlier packed file occupied 7,401 bytes.
