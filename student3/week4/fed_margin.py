"""One-sided FedCP-QQ ranks following Humbert et al. (ICML 2023), Algorithm 1."""

import json, math
from pathlib import Path
import numpy as np
import torch
from together.week4.data import ROOT, records, PREFIX
from student1.week4.fed_ridge import forecast, rmse
from student1.week2.alternatives import load
from student1.week2.train import predict
from student2.week4.blend import blend
from together.week3.common import save

OUT = Path(__file__).parent
CONFIG = ROOT / "student2/week4/blend_config.json"
N = 100


def ranks(m, n, target):
    # E[U_(k)] = integral of survival of kth smallest local order statistic.
    # Polynomial degree m*n. Gauss-Legendre is exact up to rounding.
    nodes, weights = np.polynomial.legendre.leggauss(m * n // 2 + 1)
    u = (nodes + 1) / 2

    def binom(d, p):
        return np.stack(
            [math.comb(d, i) * p**i * (1 - p) ** (d - i) for i in range(d + 1)]
        )

    tails = np.cumsum(binom(n, u)[::-1], axis=0)[::-1]
    choices = []
    for ell in range(1, n + 1):
        prob = np.clip(tails[ell], 0, 1)
        coverage = np.cumsum(binom(m, prob)[:-1] @ (weights / 2))
        for k, c in enumerate(coverage, 1):
            if c >= target - 1e-12:
                choices.append((float(c), ell, k))
    if not choices:
        raise ValueError("Insufficient calibration samples")
    return min(choices)


def predictions(rec, ridge, lstm):
    x = torch.tensor(rec["data"][:, :10], dtype=torch.float32)
    w = np.array(ridge["weights"])
    return dict(
        fed_ridge=forecast(rec, w),
        pers_ridge=forecast(rec, w, ridge["kappa"]),
        lstm=predict(lstm, x).numpy().astype(float),
    )


def main():
    torch.set_num_threads(1)
    ridge = json.loads((ROOT / "student1/week4/ridge.json").read_text())
    lstm = load("LSTM")
    validation = dict(records("validation"))
    tuning = list(validation)[::2]
    calibration = list(validation)[1::2]
    values = {p: predictions(rec, ridge, lstm) for p, rec in validation.items()}
    config = {}
    margins = {}
    expected, ell, server = ranks(len(calibration), N, 0.9)
    diagnostics = []
    for name in ("fed_ridge", "pers_ridge", "lstm"):

        def score(k, tau):
            errors = []
            for p in tuning:
                rec = validation[p]
                mask = rec["origin"] >= PREFIX
                result = blend(values[p][name], rec, k, tau)
                errors.append(rmse(result[mask], rec["data"][mask, 10:]))
            return float(np.mean(errors))

        best, k, tau = min(
            (score(k, t), k, t)
            for k in (3, 5, 10, 20)
            for t in (0.1, 0.25, 0.5, 1.0, 2.0, 5.0)
        )
        config[name] = dict(k=k, tau=tau, tune_rmse=best)
        margins[name] = {}
        for kind in ["plain", "blend"]:
            uploads = []
            for p in calibration:
                rec = validation[p]
                raw = values[p][name]
                pred = raw if kind == "plain" else blend(raw, rec, k, tau)
                valid = np.flatnonzero(rec["origin"] >= PREFIX)
                assert len(valid) >= N
                idx = valid[np.linspace(0, len(valid) - 1, N, dtype=int)]
                residual = pred[idx] - rec["data"][idx, 10:]
                uploads.append(np.sort(residual, axis=0)[ell - 1])
            margins[name][kind] = np.sort(uploads, axis=0)[server - 1].tolist()
        print(name, config[name], margins[name])
    CONFIG.write_text(json.dumps(dict(tuning=tuning, models=config), indent=2) + "\n")
    doc = dict(
        target=0.9,
        calibration=calibration,
        samples_per_client=N,
        local_rank=ell,
        server_rank=server,
        iid_reference=expected,
        models=margins,
    )
    (OUT / "margins.json").write_text(json.dumps(doc, indent=2) + "\n")
    # Evaluate the frozen ranks separately on the 20 test recordings.
    for p, rec in records("test"):
        mask = rec["origin"] >= PREFIX
        y = rec["data"][mask, 10:]
        for name, raw in predictions(rec, ridge, lstm).items():
            c = config[name]
            for kind, pred in [
                ("plain", raw),
                ("blend", blend(raw, rec, c["k"], c["tau"])),
            ]:
                lower = np.maximum(0, pred[mask] - margins[name][kind])
                diagnostics.append(
                    dict(
                        phone=p,
                        model=name,
                        mode=kind,
                        windows=len(y),
                        rmse=rmse(pred[mask], y),
                        coverage=float(np.mean(y >= lower)),
                        **{
                            f"h{h+1}": v
                            for h, v in enumerate(np.mean(y >= lower, axis=0))
                        },
                    )
                )
    save(OUT / "coverage.csv", diagnostics)


if __name__ == "__main__":
    main()
