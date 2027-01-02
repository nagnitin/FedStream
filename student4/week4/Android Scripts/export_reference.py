"""Run from the repository root with python -m student4.week4.android.export_reference."""
import hashlib
import inspect
import json
from pathlib import Path

import numpy as np
import torch

from student4.week4.device import operations
from together.week3.common import ROOT
from together.week4.data import records


def plain(x):
    if isinstance(x, (np.ndarray, torch.Tensor)):
        return x.tolist()
    if isinstance(x, dict):
        return {k: plain(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [plain(v) for v in x]
    return x


def main():
    output = Path(__file__).resolve().parent / "reference"
    output.mkdir(exist_ok=True)
    models = ROOT / "student1/week3/models"
    ridge = ROOT / "student1/week4/ridge.json"
    blend = ROOT / "student2/week4/blend_config.json"
    files = [models / "lstm.pt", models / "lstm_int8.pt", ridge, blend,
             ROOT / "student4/week4/device.py", ROOT / "student1/week4/fed_ridge.py",
             ROOT / "student1/week3/checkpoint.py", ROOT / "student1/week2/search_models.py",
             ROOT / "together/week4/data.py"]
    phone, record = next(records("train"))
    rows = record["data"]
    w = json.loads(ridge.read_text())
    cfg = json.loads(blend.read_text())["models"]["fed_ridge"]
    fp, q = [torch.load(p, map_location="cpu", weights_only=True) for p in files[:2]]
    if q["version"] != 1 or rows.shape[1] != 15 or len(rows) < 256:
        raise ValueError("Unexpected model format or input dimensions")
    inputs = dict(recording=phone, rows=rows, weights=w["weights"], kappa=w["kappa"],
                  k=cfg["k"], tau=cfg["tau"], fp32=fp, int8=q)
    ops = operations()
    # The reference step mutates the captured training model and returns None.
    # Read its actual parameters before and after, without altering device.py.
    state = inspect.getclosurevars(ops["train_step"]).nonlocals
    model = state["learner"]
    x, y = state["x"], state["y"]
    torch.testing.assert_close(x, torch.tensor(rows[:256, :10], dtype=x.dtype), rtol=0, atol=0)
    torch.testing.assert_close(y, torch.tensor(rows[:256, 10:], dtype=y.dtype), rtol=0, atol=0)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, fp[name], rtol=0, atol=0)
    ref = {key: fn() for key, fn in ops.items() if key != "train_step"}
    with torch.no_grad():
        before = (model(x)-y).square().mean().item()
    ops["train_step"]()
    with torch.no_grad():
        after = (model(x)-y).square().mean().item()
    updated = model.state_dict()
    if not any(not torch.equal(updated[k], fp[k]) for k in fp):
        raise ValueError("No training update")
    ref["train_step"] = dict(mse_before=before, mse_after=after, parameters=updated)
    for key, shape in dict(ridge=(5,), personalized=(5,), lstm=(1,5), int8=(1,5),
                           summary=(121,), solve=(11,5), blend=(5,)).items():
        if tuple(ref[key].shape) != shape:
            raise ValueError(key)
    def save(name, data):
        payload = json.dumps(plain(data), allow_nan=False, separators=(",", ":")).encode()
        (output / name).write_bytes(payload)
        return hashlib.sha256(payload).hexdigest()
    digest = save("inputs.json", inputs)
    save("python_reference.json", dict(source="Laptop Python reference only", torch=torch.__version__,
         engine=torch.backends.quantized.engine, inputs_sha256=digest,
         sources={p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
         outputs=ref))
    print(phone, rows.shape, list(ref), "MSE before/after", before, after)


if __name__ == "__main__":
    main()
