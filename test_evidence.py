import json
import unittest
import evidence
from figure import render
from pathlib import Path

ROOT = Path(__file__).parent


class Evidence(unittest.TestCase):
    def test_saved_result(self):
        self.assertEqual(json.loads(json.dumps(evidence.run())),
                         json.loads((ROOT / "evidence.json").read_text()))

    def test_plot_tracks_results(self):
        self.assertEqual(render(evidence.run()), (ROOT / "finding.svg").read_text())

    def test_tie_is_not_an_improvement(self):
        self.assertFalse(evidence.score(dict(brier=.3, calibrated_brier=.25), 3)["beats_both"])

    def test_mismatch_rejected(self):
        with self.assertRaisesRegex(ValueError, "checkpoint"):
            evidence.compare({"weights_sha256": "a"}, {"weights": "b"})
        with self.assertRaises(ValueError):
            evidence.score(dict(brier=float("nan"), calibrated_brier=.1), 1)
