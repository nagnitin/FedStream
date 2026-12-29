"""Cross-check published logs without running training or timing experiments."""

import csv
import unittest
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]


def rows(i, name):
    with (ROOT / f"student{i}/week3/{name}.csv").open() as f:
        return list(csv.DictReader(f))


class Validation(unittest.TestCase):
    def test_endpoints(self):
        stats = rows(3, "convergence")
        for method, n in (("central", 6), ("fedavg", 30)):
            records = [
                [r for r in rows(3, f"seed{s}") if r["method"] == method]
                for s in range(42, 47)
            ]
            self.assertEqual([len(r) for r in records], [n] * 5)
            for summary in stats:
                if summary["method"] != method:
                    continue
                k = int(summary["step"]) - 1
                for key in ("rmse", "mae", "validation_rmse"):
                    vals = [float(r[k][key]) for r in records]
                    self.assertAlmostEqual(mean(vals), float(summary[key + "_mean"]))
                    self.assertAlmostEqual(stdev(vals), float(summary[key + "_std"]))

    def test_workloads(self):
        logs = rows(4, "workload")
        for cap, source in (("full", "scheduler"), ("four", "budget")):
            for baseline in rows(4, source):
                group = [
                    r
                    for r in logs
                    if r["policy"] == baseline["policy"] and r["budget"] == cap
                ]
                self.assertEqual(len(group), 48)
                self.assertEqual(sum(int(r["clients"]) for r in group), 960)
                self.assertEqual(
                    sum(int(r["windows"]) for r in group), int(baseline["windows"])
                )
                self.assertTrue(
                    all(float(r["cpu_s"]) > 0 and float(r["wall_s"]) > 0 for r in group)
                )

    def test_decode_log(self):
        events = rows(2, "decode_log")
        summaries = rows(2, "decode_summary")
        self.assertEqual(len(events), 480)
        self.assertEqual(len(summaries), 10)
        for summary in summaries:
            group = [
                r
                for r in events
                if (r["phone"], r["mode"]) == (summary["phone"], summary["mode"])
            ]
            self.assertEqual([int(r["chunk"]) for r in group], list(range(1, 49)))
            self.assertAlmostEqual(
                sum(float(r["stall_s"]) for r in group), float(summary["wait_s"])
            )
            self.assertAlmostEqual(
                sum(float(r["simulated_rebuf_s"]) for r in group[1:]),
                float(summary["sim_stall_s"]),
            )
