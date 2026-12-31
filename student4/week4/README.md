# Physical energy measurements · pending

The [runner](device.py) targets a Raspberry Pi with a logging USB power meter. All eight work functions passed a hosted CPU smoke test. No meter was attached. There are no measured joules to report.

1. Record the Pi model, OS, power supply, meter model and sampling frequency, PyTorch build, CPU settings and background load. Use an ARM-compatible PyTorch build supporting QNNPACK. Verify both LSTM checkpoints with `python -m student4.week4.device smoke` on the Pi.
2. Synchronize the meter logger and Pi to the same Unix time. Start logging voltage and current before collection. Use CSV columns `unix_s,volts,amps` with timestamps in seconds and at least 1 Hz sampling. Keep the display and radio states fixed.
3. From the repository root run `python -m student4.week4.device collect`. Allow five minutes at idle plus 24 timed blocks of 30 seconds with three-second gaps. The runner rotates the order across three repeats. Archive any previous intervals first. Stop logging after the final block.
4. Run `python -m student4.week4.device analyze /path/to/meter.csv`. Keep the original readings, setup notes, intervals and resulting `device_energy.csv` together. Inspect drift, sampling gaps and negative estimates before drawing conclusions.

The runner integrates V × A over time, interpolates boundaries, subtracts mean idle power times duration and divides by the operation count. It retains negative estimates to expose noise. Each prediction consumes one ten-sample window. Training uses one 256-window Adam step. Summary construction processes the first training recording. The local solve uses cached summaries. Blending updates five horizons for one second. The benchmark measures repeated computation with resident data and excludes radio and network energy.
