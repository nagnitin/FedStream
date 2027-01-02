"""Compare a single device.py training update with Java, then Android ART."""
import argparse
import inspect
import json
from pathlib import Path
import re
import struct
import subprocess
import tempfile

import numpy as np
import torch

from check_lstm import HERE, SDK, SOURCE, CHECKPOINT, ATOL, RTOL, adb, find_jdk, sha
from student4.week4.device import operations
from together.week4.data import records

SOURCES = [SOURCE, HERE / "TrainStep.java"]
KEYS = ("core.weight_ih_l0", "core.weight_hh_l0", "core.bias_ih_l0",
        "core.bias_hh_l0", "head.0.weight", "head.0.bias")


def export_training(payload):
    saved = json.loads((HERE / "reference/python_reference.json").read_bytes())
    reference = saved["outputs"]["train_step"]
    if saved["sources"]["student1/week3/models/lstm.pt"] != sha(CHECKPOINT):
        raise ValueError("Checkpoint changed")
    step = operations()["train_step"]
    state = inspect.getclosurevars(step).nonlocals
    model, x, y = state["learner"], state["x"], state["y"]
    recording, record = next(records("train"))
    batch = torch.cat([x, y], dim=1).numpy()
    np.testing.assert_array_equal(batch, record["data"][:256].astype(np.float32))
    params = dict(model.named_parameters())
    with payload.open("wb") as f:
        f.write(struct.pack(">4sI", b"FST1", len(batch)))
        for key in KEYS:
            f.write(params[key].detach().numpy().astype(">f4").tobytes())
        f.write(batch.astype(">f4").tobytes())
    with torch.no_grad():
        before = (model(x)-y).square().mean().item()
    step()
    with torch.no_grad():
        after = (model(x)-y).square().mean().item()
    losses = np.array([before, after])
    np.testing.assert_allclose(losses, [reference["mse_before"], reference["mse_after"]],
                               atol=ATOL, rtol=RTOL)
    weights = np.concatenate([params[k].detach().numpy().ravel() for k in KEYS])
    gradients = np.concatenate([params[k].grad.numpy().ravel() for k in KEYS])
    np.testing.assert_allclose(weights, np.concatenate([
        np.asarray(reference["parameters"][k]).ravel() for k in KEYS]), atol=ATOL, rtol=RTOL)
    return recording, dict(losses=losses, parameters=weights, gradients=gradients)


def compare(raw, reference):
    values = np.array(raw.strip().split(","), dtype=float)
    if len(values) != sum(a.size for a in reference.values()) or not np.isfinite(values).all():
        raise ValueError("Invalid training output")
    result = dict(mse_before=values[0], mse_after=values[1], passed=True)
    for key, target in reference.items():
        actual, values = values[:target.size], values[target.size:]
        error = np.abs(actual-target)
        failed = int(np.count_nonzero(error > ATOL+RTOL*np.abs(target)))
        result[key] = dict(count=target.size, max_abs_error=float(error.max()), failed=failed)
        result["passed"] &= failed == 0
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--local-only", action="store_true")
    args = parser.parse_args()
    home = find_jdk(False)
    java = home/"bin/java.exe"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        payload, dex = root/"batch.bin", root/"training.jar"
        recording, ref = export_training(payload)
        subprocess.run([home/"bin/javac.exe", "--release", "8", "-d", root, *SOURCES],
                       check=True, timeout=60)
        subprocess.run([java, "-cp", SDK/"build-tools/36.0.0/lib/d8.jar", "com.android.tools.r8.D8",
                        "--min-api", "26", "--lib", SDK/"platforms/android-36/android.jar",
                        "--output", dex, *[root/"fedstream"/(s.stem+".class") for s in SOURCES]],
                       check=True, timeout=90)
        host = compare(subprocess.check_output([java, "-cp", root, "fedstream.TrainStep", payload],
                                               text=True, timeout=60), ref)
        print("Laptop JVM versus PyTorch:", host, flush=True)
        if not host["passed"]:
            raise SystemExit("Local validation failed")
        if args.local_only:
            print("DEX compiled. No phone execution.")
            return
        model = adb("shell", "getprop", "ro.product.model")
        api = adb("shell", "getprop", "ro.build.version.sdk")
        if (model, api) != ("RMX3999", "36"):
            raise SystemExit("Expected Realme RMX3999 on API 36")
        remote = adb("shell", "mktemp -d /data/local/tmp/fedtrain.XXXXXXXX")
        if not re.fullmatch(r"/data/local/tmp/fedtrain\.[A-Za-z0-9]+", remote):
            raise ValueError("Unexpected device directory")
        try:
            adb("push", str(dex), remote+"/training.jar")
            adb("push", str(payload), remote+"/batch.bin")
            adb("shell", f"chmod 444 {remote}/training.jar")
            raw = adb("shell", f"CLASSPATH={remote}/training.jar app_process /system/bin "
                      f"fedstream.TrainStep {remote}/batch.bin")
        finally:
            adb("shell", f"rm -f {remote}/training.jar {remote}/batch.bin && rmdir {remote}")
        result = dict(method="train_step", model=model, api=int(api), recording=recording,
                      batch_size=256, optimizer="Adam", lr=0.005, updates=1,
                      checkpoint_sha256=sha(CHECKPOINT), payload_sha256=sha(payload),
                      sources={s.stem:sha(s) for s in SOURCES}, torch_version=torch.__version__,
                      atol=ATOL, rtol=RTOL, **compare(raw, ref))
        print("Realme versus PyTorch:")
        print(json.dumps(result, indent=2))
        out = HERE.parent/"results"
        out.mkdir(exist_ok=True)
        (out/"training_verification.json").write_text(json.dumps(result, indent=2)+"\n")
        if not result["passed"]:
            raise SystemExit("Phone validation failed. Do not benchmark.")


if __name__ == "__main__":
    main()
