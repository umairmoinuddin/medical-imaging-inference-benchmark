import unittest
import numpy as np
from screening import screen
from analysis import interval, bins


class Checks(unittest.TestCase):
    def setUp(self):
        self.pairs = [(np.eye(6)[i : i + 2], np.array([0, 1])) for i in (0, 2, 4)]

    def test_ids(self):
        kept, dropped = screen(
            self.pairs, patient_ids=[["A", "A"], ["A", "B"], ["C", "B"]]
        )
        self.assertEqual(kept, [[0, 1], [1], [0]])
        self.assertEqual([r["reason"] for r in dropped], ["patient", "patient"])
        with self.assertRaises(ValueError):
            screen(self.pairs, patient_ids=[["", "A"], ["A", "B"], ["C", "B"]])

    def test_brightness(self):
        self.pairs[2][0][1] = self.pairs[0][0][0] * 0.7 + 0.1
        kept, dropped = screen(self.pairs)
        self.assertEqual(kept[2], [0])
        self.assertTrue(dropped[0]["conflicting_label"])

    def test_equal_scores(self):
        y = np.array([0, 0, 1, 1])
        self.assertEqual(interval(y, np.column_stack([y, y, y]), 100), [0.0, 0.0])
        self.assertEqual(interval(y, np.column_stack([y, 1 - y]), 100), [1.0, 1.0])
        self.assertEqual(bins(y, y)[-1], [9, 2, 1.0, 1.0])
