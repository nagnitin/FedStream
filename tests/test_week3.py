"""Small regression checks that need neither retraining nor network access."""

import tempfile
from pathlib import Path
import unittest
import torch
from student1.week2.alternatives import load
from student1.week3.checkpoint import quantized, restore, save_int8
from student4.week3.scheduler import Day


class WeekThree(unittest.TestCase):
    def test_eligibility_and_background(self):
        for arm in ("aware", "random"):
            sim = Day(
                dict.fromkeys(["empty", "low", "charging", "high", "offline"], 1), arm
            )
            for p, (b, _, _) in sim.states.items():
                b.battery_level = {
                    "empty": 0,
                    "low": 40,
                    "charging": 0,
                    "high": 41,
                    "offline": 0.2,
                }[p]
                b.idle_drain = 1
                sim.states[p] = (b, 0 if p == "charging" else 20, 4)
            expected = {"charging", "high"}
            if arm == "random":
                expected.add("low")
            self.assertEqual(set(sim.tick(1)), expected)
            self.assertFalse(any(a["status"] == "dropout" for a in sim.history))

    def test_failed_work_cost_only_available_charge(self):
        sim = Day({"a": 1000}, "random")
        b, _, _ = sim.states["a"]
        b.battery_level = b.idle_drain + 0.00001
        self.assertFalse(sim.tick(1))
        self.assertEqual(sim.history[0]["status"], "dropout")
        self.assertAlmostEqual(sim.history[0]["training_J"], 554.4 * 0.00001)

    def test_int8_reload(self):
        torch.set_num_threads(1)
        model = quantized(load("LSTM"))
        x = torch.linspace(0, 50, 100).reshape(10, 10)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.pt"
            save_int8(model, path)
            self.assertEqual(torch.load(path, weights_only=True)["version"], 1)
            torch.testing.assert_close(model(x), restore(path, True)(x), atol=0, rtol=0)
