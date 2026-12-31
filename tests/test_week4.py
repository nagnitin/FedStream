"""Offline checks on the recorded windows, fitted ranks, and playback results."""

import json
import unittest
import pandas as pd
import numpy as np
from together.week4.data import ROOT, records
from student1.week4.fed_ridge import summary, unpack, design, forecast
from student2.week4.blend import blend
from student2.week4.mpc import MODES, SOURCES, BASE, per_chunk
from student3.week4.fed_margin import ranks
from student4.week4.device import integrate


class WeekFour(unittest.TestCase):
    def test_ridge(self):
        data = [r["data"] for p, r in records("train")]
        packets = np.stack([summary(w) for w in data])
        self.assertEqual(packets.shape, (95, 121))
        a, b = unpack(packets.sum(0))
        allrows = np.concatenate(data)
        x = design(allrows)
        w = np.linalg.solve(a + np.eye(11), b)
        pooled = np.linalg.solve(x.T @ x + np.eye(11), x.T @ allrows[:, 10:])
        np.testing.assert_allclose(w, pooled, rtol=0, atol=1e-8)
        saved = json.loads((ROOT / "student1/week4/ridge.json").read_text())
        np.testing.assert_allclose(saved["weights"], w, rtol=0, atol=1e-8)

    def test_laptop_blocks(self):
        run = json.loads((ROOT / "student1/week4/laptop.json").read_text())
        self.assertEqual(len(run["us_per_solve"]), 5)
        self.assertAlmostEqual(np.median(run["us_per_solve"]), run["median_us"])
        self.assertLess(run["max_abs_residual"], 1e-8)

    def test_ridge_exports(self):
        base = ROOT / "student1/week4"
        fit = json.loads((base / "ridge.json").read_text())
        w = np.array(fit["weights"])
        rows = list(records("test"))
        with np.load(ROOT / "student1/week3/forecasts/lstm/test.npz") as reference:
            for name, k in [("fed_ridge", None), ("pers_ridge", fit["kappa"])]:
                expected = np.concatenate([forecast(rec, w, k) for _, rec in rows])
                with np.load(base / "forecasts" / name / "test.npz") as saved:
                    for key in ("phone", "segment", "stamp"):
                        np.testing.assert_array_equal(saved[key], reference[key])
                    self.assertEqual(saved["mbps"].shape, (28387, 5))
                    np.testing.assert_allclose(saved["mbps"], expected, atol=1e-8, rtol=1e-8)

    def test_causal(self):
        _, rec = next(records("test"))
        settings = json.loads((ROOT / "student1/week4/ridge.json").read_text())
        w = np.array(settings["weights"])

        def calculate(r):
            return blend(forecast(r, w, settings["kappa"]), r, 10, 1)

        altered = dict(rec, data=rec["data"].copy())
        altered["data"][rec["origin"] > 100] += 20
        altered["data"][rec["origin"] >= 96, 10:] += 10
        mask = rec["origin"] <= 100
        np.testing.assert_array_equal(calculate(rec)[mask], calculate(altered)[mask])

    def test_ranks(self):
        val = pd.read_csv(ROOT / "student1/week4/validation.csv")
        cfg = json.loads((ROOT / "student2/week4/blend_config.json").read_text())
        doc = json.loads((ROOT / "student3/week4/margins.json").read_text())
        self.assertEqual(set(val.phone), set(cfg["tuning"]) | set(doc["calibration"]))
        self.assertFalse(set(cfg["tuning"]) & set(doc["calibration"]))
        c, l, k = ranks(10, 100, 0.90)
        self.assertEqual((l, k), (doc["local_rank"], doc["server_rank"]))
        self.assertAlmostEqual(c, 0.9001803524245672)
        for name in SOURCES:
            for mode in ["plain", "blend"]:
                v = doc["models"][name][mode]
                self.assertTrue(len(v) == 5 and np.isfinite(v).all())

    def test_horizon(self):
        p = np.arange(1, 6, dtype=float)
        self.assertEqual(per_chunk(p, np.zeros(5), 125000, 1), (1.0, 1))
        self.assertEqual(per_chunk(p, np.zeros(5), 150000, 1), (1.5, 2))
        self.assertEqual(per_chunk(p, p + 1, 1000000, 0), (0.0, 5))

    def test_modes(self):
        runs = pd.read_csv(ROOT / "student2/week4/one_trace.csv")
        self.assertEqual(len(runs), 15)
        for model, modes in [("baseline", BASE)] + [(s, MODES) for s in SOURCES]:
            for mode in modes:
                with self.subTest(model=model, mode=mode):
                    row = runs[(runs.model == model) & (runs["mode"] == mode)]
                    self.assertEqual(len(row), 1)
                    self.assertEqual(row.iloc[0].chunks, 48)
                    self.assertTrue(
                        np.isfinite(row[["qoe", "mean_kbps", "stall_s"]]).all().all()
                    )
        previous = pd.read_csv(ROOT / "student2/week3/stalls.csv")
        for old, new in [("default", "robust"), ("harmonic", "harmonic")]:
            keys = ["startup_s", "stall_s", "stalls", "mean_kbps", "switches", "qoe"]
            np.testing.assert_allclose(
                previous[(previous.phone == "phone_002") & (previous["mode"] == old)][
                    keys
                ],
                runs[runs["mode"] == new][keys],
            )

    def test_meter_math(self):
        # Analytic integration fixture only. Never written to a results file.
        self.assertAlmostEqual(integrate(np.arange(5), np.arange(5), 0.5, 3.5), 6)
        with self.assertRaises(ValueError):
            integrate(np.array([0, 4]), np.ones(2), 0, 4)
