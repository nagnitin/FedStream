# One-round Ridge and local personalization

## Validation results

![Change in RMSE by validation recording](../../together/week4/validation.svg)

Personalization reduced RMSE on 13 of 20 recordings. The losses on the remaining recordings outweighed those gains. Mean per-recording RMSE went from 5.97572 to 5.97666 Mbps. [Recorded values](validation.csv) · [Plotting code](../../together/week4/plots.py)

Each of 95 training clients sends 66 unique entries of the symmetric 11 × 11 Gram matrix and 55 entries of the 11 × 5 cross-product. The final feature is a constant. We apply λ = 1 once on the server, including the intercept as specified in the new brief. The earlier Week 2 model centered its features and left the intercept unpenalized.

The [run](ridge.json) used 121 FP64 numbers, **968 bytes per client**, excluding serialization and transport. The 484-byte FP32 alternative would require its own precision check. The largest absolute difference from a direct pooled solve on the 119,881 windows was 5.19 × 10⁻¹⁴.

## Personalized forecasts

On an unseen recording we fit one local correction using only windows whose five targets are available within the first 60 recorded samples. Windows never span gaps. Before sample 60 we output the global prediction. From sample 60 onward we solve using the local Gram matrix with κI added, and the local cross-product with κ times the global weights added. Forecasts are clipped at zero.

We selected κ from six powers of ten from 1 through 100,000 on ten alternating validation recordings in client ID order. The remaining ten were reserved for margin estimation. The [per-recording table](validation.csv) reports RMSE in Mbps after the prefix. The largest candidate won among local models, yet its mean tuning RMSE was 6.50757 versus 6.50589 globally. The other ten averaged 5.44574 versus 5.44555. There is no evidence of an improvement here.

The local solve took a median 23.68 μs on the hosted CPU across five blocks of 2,000 solves following one warm-up block. This excludes summary construction.

## Laptop benchmark

![Five timed blocks of Ridge solves on the Dell G15](laptop.svg)

On a Dell G15 5530 with an Intel Core i5-13450HX, the median block average was **7.43 μs per solve**. The five block averages ranged from 7.32 to 7.62 μs. Each block repeated the same 11 × 11 system with five outputs 2,000 times after 2,000 warm-up solves. This measures the linear solve including regularization. Data loading, summary construction and playback are excluded.

The input was the first training recording’s full summary, the saved global weights and κ = 100,000. Windows ran Python 3.14.6 and NumPy 2.5.1 with one BLAS thread requested. [Raw timings](laptop.json) · [Benchmark and plot code](benchmark.py)

From the repository root, run `python -m student1.week4.benchmark` to time the current machine. Add `--plot` to redraw the figure from the saved laptop timings with Matplotlib.

## Rebuild the exports

Run `python -m student1.week4.fed_ridge` from the project root. It writes `forecasts/fed_ridge/test.npz` and `forecasts/pers_ridge/test.npz` under this directory. Each contains 28,387 rows in the Week 3 format with phone, segment, timestamp and five predictions in Mbps. [Global forecasts](forecasts/fed_ridge/test.npz) · [Personalized forecasts](forecasts/pers_ridge/test.npz). The code also refreshes the timing and validation files.
