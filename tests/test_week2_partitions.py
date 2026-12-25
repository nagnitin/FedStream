"""Run python tests/test_week2_partitions.py from the repository root."""
import csv
import unittest
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "together/week2/results.csv"


class ClientPartitions(unittest.TestCase):
    def test_split_counts(self):
        counts = {}
        splits = ("train", "validation", "test")
        metrics = ("phones", "segments", "samples", "windows")
        with RESULTS.open(encoding="utf-8-sig", newline="") as source:
            for row in csv.DictReader(source):
                if row["Student"] != "3" or row["Source file"] != "clients.csv":
                    continue
                key = row["Experiment"], row["Metric"]
                if key[1] not in metrics or key[0] not in (*splits, "all"):
                    continue
                self.assertNotIn(key, counts)
                self.assertEqual(row["Unit"], key[1], key)
                counts[key] = int(row["Value"])
                self.assertGreater(counts[key], 0, key)

        for metric in metrics:
            with self.subTest(metric=metric):
                for split in (*splits, "all"):
                    self.assertIn((split, metric), counts)
                self.assertEqual(sum(counts[split, metric] for split in splits),
                                 counts["all", metric])


if __name__ == "__main__":
    unittest.main()
