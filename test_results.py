"""Fast, offline regression checks on the published run."""

import unittest
from audit import unique_indices
import numpy as np
import json
import csv
from pathlib import Path
from sklearn.metrics import roc_auc_score
from math import isfinite


class Results(unittest.TestCase):
    def verify(self, name, total, positive, unique=False):
        root = Path(__file__).parent / "results"
        if unique:
            root = root / "unique"
        report = json.loads((root / f"{name}.json").read_text())
        with (root / f"{name}.csv").open() as f:
            rows = list(csv.DictReader(f))
        indices = list(range(total))
        if unique:
            omitted = {r["index"] for r in report["removed"] if r["split"] == "test"}
            indices = [i for i in indices if i not in omitted]
            self.assertEqual(report["exact_overlap"], [])
            self.assertEqual(
                report["split_sizes"],
                [546, 78, 155] if name == "breastmnist" else [4690, 516, 621],
            )
        self.assertEqual([int(x["test_index"]) for x in rows], indices)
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
            self.assertAlmostEqual(metrics["sensitivity"], counts["tp"] / positive)
            self.assertAlmostEqual(
                metrics["specificity"], counts["tn"] / (len(rows) - positive)
            )
            self.assertAlmostEqual(
                metrics["accuracy"], (counts["tp"] + counts["tn"]) / len(rows)
            )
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

    def test_unique_breast(self):
        self.verify("breastmnist", 156, 42, True)

    def test_unique_chest(self):
        self.verify("pneumoniamnist", 624, 387, True)

    def test_duplicate_precedence_and_label_conflicts(self):
        pairs = [
            (np.array([[1], [1]]), [1, 1]),
            (np.array([[2], [1]]), [1, 1]),
            (np.array([[1], [3]]), [0, 1]),
        ]
        keep, drops = unique_indices(pairs)
        self.assertEqual(keep, [[0], [0], [1]])
        self.assertEqual([r["conflicting_label"] for r in drops], [False, False, True])
        self.assertTrue(
            all(r["first_split"] == "train" and r["first_index"] == 0 for r in drops)
        )
