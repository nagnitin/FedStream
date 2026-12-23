"""Forecast adapter and reproducible replay for the pinned Pensieve test player."""
import ast
import csv
import hashlib
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HERE = Path(__file__).resolve().parent
BASE = "https://raw.githubusercontent.com/hongzimao/pensieve/1120bb173958dc9bc9f2ebff1a8fe688b6f4e93c/test/"
DIGESTS = {
    "mpc.py": "1ba3b9d80eb5152a10006a47e54ed4dad417482121a86b4b1758e5c0cac07c31",
    "fixed_env.py": "34b79963bfdfff6fba650c833e01ab438d8132b1c38834ef634bb7d805b816ab",
    "load_trace.py": "e509534c898ca1c8e69c55fedbe487fb0f4639c94e0e6d5decebbd0c69b762c9",
}


def bandwidth(forecast, fallback):
    """Five one-second rates (Mbps) -> Pensieve's scalar MB/s estimate."""
    if forecast is None:
        return fallback
    if isinstance(forecast, (str, bytes)):
        raise ValueError("Provide five numeric values")
    values = list(forecast)
    if len(values) != 5 or not all(math.isfinite(x) and x >= 0 for x in values):
        raise ValueError("Expected five finite nonnegative Mbps readings")
    return max(sum(values) / 5, 0.001) / 8


def prepare(folder):
    """Build an isolated Python 3 copy. The original repo stays untouched."""
    for name, digest in DIGESTS.items():
        with urlopen(BASE + name, timeout=60) as response:
            raw = response.read()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("Unexpected upstream file: " + name)
        code = raw.decode().replace("xrange(", "range(")
        if name == "mpc.py":
            changes = [
                ("import matplotlib.pyplot as plt", "from adapter import bandwidth"),
                ("def main():", "def main(provider=None):"),
                ("print \"video count\", video_count", "print('video count', video_count)"),
                ("'wb'", "'w'"),
                ("end_of_video, video_chunk_remain =", "sizes, end_of_video, video_chunk_remain ="),
                ("del r_batch[:]", "del r_batch[:]\n            past_errors.clear()\n            past_bandwidth_ests.clear()"),
                ("past_bandwidth_ests.append(harmonic_bandwidth)",
                 """past_bandwidth_ests.append(harmonic_bandwidth)
        if provider is not None and not end_of_video:
            forecast = provider(all_file_names[net_env.trace_idx],
                                TOTAL_VIDEO_CHUNKS - video_chunk_remain, time_stamp / 1000)
            future_bandwidth = bandwidth(forecast, future_bandwidth)"""),
            ]
            for before, after in changes:
                if before not in code:
                    raise ValueError(before)
                code = code.replace(before, after)
            # Use the same chunk sizes that this pinned MPC uses in planning.
            for node in ast.parse(code).body:
                if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                    key = node.targets[0].id
                    if key.startswith("size_video"):
                        sizes = ast.literal_eval(node.value)
                        (folder / f"video_size_{6-int(key[-1])}").write_text(
                            "".join(f"{v}\n" for v in sizes))
        (folder / name).write_text(code)
    (folder / "adapter.py").write_bytes(Path(__file__).read_bytes())
    (folder / "results").mkdir()
    (folder / "cooked_traces").mkdir()


def demo():
    with TemporaryDirectory() as tmp:
        folder = Path(tmp)
        prepare(folder)
        (folder / "cooked_traces" / "control").write_text(
            "".join(f"{i} 6\n" for i in range(301)))
        results = []
        for label, rate in [("default", None), ("low", 0.4), ("high", 12.0)]:
            script = f"""import mpc
calls = []
def provide(trace, completed, elapsed):
    calls.append(completed)
    return {None if rate is None else [rate]*5}
mpc.main(provide)
assert calls == list(range(1,48))
"""
            subprocess.run([sys.executable, "-c", script], cwd=folder, check=True, timeout=180)
            log = (folder / "results/log_sim_mpc_control").read_text().splitlines()
            rates = [int(row.split()[1]) for row in log if row.strip()]
            assert len(rates) == 48 and rates[0] == 750
            results.append([label, rate, len(rates)-1, rates[1], sum(rates[1:])/47])
        assert results[1][-1] < results[2][-1]
        with (HERE / "control.csv").open("w", newline="") as f:
            writer = csv.writer(f, lineterminator="\n")
            writer.writerow(["mode","forecast_mbps","decisions","next_kbps","mean_selected_kbps"])
            writer.writerows(results)


if __name__ == "__main__":
    demo()
