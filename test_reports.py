import csv
import json
import unittest
from pathlib import Path
import numpy as np


class Reports(unittest.TestCase):
    def test_frozen_results(self):
        folder = Path(__file__).parent / "reports"
        models = json.loads((folder / "models.json").read_text())
        curves = json.loads((folder / "curves.json").read_text())
        rows = list(csv.DictReader((folder / "summary.csv").read_text().splitlines()))
        self.assertEqual((len(rows), len(models)), (8, 24))
        for row in rows:
            task = row["dataset"]
            keys = [
                task + "/" + row["architecture"] + "-" + str(s) for s in (42, 73, 101)
            ]
            auc = [models[k]["cnn"]["auc"] for k in keys]
            self.assertAlmostEqual(np.mean(auc), float(row["auc"]))
            self.assertAlmostEqual(np.std(auc, ddof=1), float(row["sd"]))
            for k in keys:
                for bins in curves[k].values():
                    self.assertEqual(sum(b[1] for b in bins), int(row["n"]))
            if row["architecture"] == "cnn":
                ext = json.loads((folder / (task + "-external.json")).read_text())
                self.assertEqual(ext["weights"], models[keys[0]]["weights_sha256"])
                self.assertEqual(
                    ext["metrics"]["threshold"], models[keys[0]]["cnn"]["threshold"]
                )
                self.assertEqual(ext["images"], 1875 if task == "breastmnist" else 190)
                self.assertEqual(
                    ext["units"],
                    sum(ext["metrics"][k] for k in ("tn", "fp", "fn", "tp")),
                )
