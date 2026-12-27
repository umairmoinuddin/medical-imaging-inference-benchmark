"""Fast, offline regression checks on the published run."""

import unittest
import json
import csv
from pathlib import Path
from sklearn.metrics import roc_auc_score
from math import isfinite


class Results(unittest.TestCase):
    def verify(self, name, total, positive):
        root = Path(__file__).parent / "results"
        report = json.loads((root / f"{name}.json").read_text())
        with (root / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([int(x["test_index"]) for x in rows], list(range(total)))
        truth = [int(r["target"]) for r in rows]
        self.assertEqual(sum(truth), positive)
        for model, field in [("cnn", "cnn_score"), ("logistic", "logistic_score")]:
            values = [float(r[field]) for r in rows]
            self.assertTrue(all(isfinite(v) and 0 <= v <= 1 for v in values))
            metrics = report[model]
            self.assertAlmostEqual(
                roc_auc_score(truth, values), metrics["auc"], places=6
            )
            counts = dict(tp=0, fp=0, tn=0, fn=0)
            for y, p in zip(truth, values):
                flag = int(p >= metrics["threshold"])
                counts[("t" if flag == y else "f") + ("p" if flag else "n")] += 1
            for key, n in counts.items():
                self.assertEqual(metrics[key], n)
        clean = [r for r in rows if int(r["test_index"]) not in report["exact_overlap"]]
        self.assertAlmostEqual(
            roc_auc_score(
                [int(r["target"]) for r in clean],
                [float(r["cnn_score"]) for r in clean],
            ),
            report["cnn_excluding_exact_matches"]["auc"],
            places=6,
        )

    def test_breast(self):
        self.verify("breastmnist", 156, 42)

    def test_chest(self):
        self.verify("pneumoniamnist", 624, 390)
