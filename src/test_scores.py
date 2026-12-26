"""Small examples of the scoring rules used for the paper."""

import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

from analyze_gaps import compare_gaps, describe, pair_summary
from case_metrics import pair_metrics, summarize_pair
from etf_reference import compare
from oracle import expected_loss


class ScoreTests(unittest.TestCase):
    def test_equal_weight_per_date(self):
        dates = pd.DataFrame({"origin": [1, 1, 2]})
        samples = np.array([[0, 1], [1, 0]])
        result = describe([2, 4, 9], dates, samples)
        # The two daily means are 3 and 9.
        self.assertEqual(result["mean"], 6)

    def test_replay_matches_direct_scoring(self):
        meta = pd.DataFrame(
            {
                "origin": ["day1", "day2"],
                "scale": [1, 2],
                "direction": ["lower", "upper"],
                "threshold": [95, 110],
            }
        )
        original = np.array([[95.0, 100.0, 105.0], [90.0, 100.0, 110.0]])
        revised = np.array([[96.0, 101.0, 106.0], [90.0, 100.0, 110.0]])
        target = np.array([98.0, 101.0])
        direct = pair_summary(original, revised, target, meta, block=1)
        cached = pair_metrics(original, revised, target, meta)
        self.assertEqual(summarize_pair(cached, block=1), direct)
        self.assertEqual(direct["alert_flip"]["mean"], 0.5)
        self.assertAlmostEqual(direct["quantile_drift_width"]["mean"], 0.05)

    def test_overlap_keeps_the_same_timestamps(self):
        targets = np.arange(16, dtype=float)[None, :]
        original = targets[:, :, None] + [-1, 0, 1]
        forecasts = {str(gap): original[:, gap:] for gap in (0, 1, 4, 8, 15)}
        windows = pd.DataFrame(
            {
                "dataset": ["ETF"],
                "origin": [1],
                "scale": [1],
                "threshold": [95],
                "direction": ["lower"],
            }
        )
        for summary in compare_gaps(forecasts, targets, windows, "ETF").values():
            for comparison in ("terminal", "suffix"):
                self.assertEqual(summary[comparison]["quantile_drift_width"]["mean"], 0)
                self.assertEqual(summary[comparison]["pinball_difference"]["mean"], 0)

    def test_etf_alert_includes_the_cutoff(self):
        before = np.array([[95, 100, 105], [99, 100, 101]])
        after = np.array([[96, 100, 105], [99, 101, 103]])
        result = compare(before, after)
        self.assertEqual(result["flips_at_95"], 1)
        self.assertEqual(result["flips_at_99"], 0)

    def test_gaussian_loss_at_the_median(self):
        # At the true median, pinball loss is half the absolute error.
        levels = np.array([0.5])
        minimum = expected_loss(np.array([100.0]), levels)
        self.assertAlmostEqual(minimum, 4 * norm.pdf(0))
        self.assertGreater(expected_loss(np.array([101.0]), levels), minimum)


if __name__ == "__main__":
    unittest.main()
