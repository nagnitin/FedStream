"""Explicit integration test. Requires generated Ridge exports and pinned Pensieve."""

import unittest, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from .mpc import HERE, engine, load_inputs, session


class Replay(unittest.TestCase):
    def test_all_modes(self):
        saved = pd.read_csv(HERE / "one_trace.csv")
        with tempfile.TemporaryDirectory() as tmp:
            runs = list(session(engine(Path(tmp)), "phone_002", load_inputs()))
        self.assertEqual(len(runs), 15)
        for row in runs:
            with self.subTest(model=row["model"], mode=row["mode"]):
                prior = saved[
                    (saved.model == row["model"]) & (saved["mode"] == row["mode"])
                ]
                self.assertEqual(len(prior), 1)
                keys = [
                    "chunks",
                    "startup_s",
                    "stall_s",
                    "stalls",
                    "mean_kbps",
                    "switches",
                    "qoe",
                ]
                np.testing.assert_allclose(
                    [row[k] for k in keys], prior[keys].to_numpy()[0], atol=1e-7
                )
