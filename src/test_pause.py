"""Run with python src/test_pause.py. These checks need no model weights."""

import unittest

import numpy as np
import pandas as pd

from pause_controls import compare
from pause_summary import summarize


class PositionForecast:
    """Encode the row position directly in each of three forecast quantiles."""

    def predict(self, context, length):
        steps = context.shape[1] + np.arange(1, length + 1)
        return np.tile(steps[:, None] + [-1, 0, 1], (len(context), 1, 1))


class PauseTests(unittest.TestCase):
    def test_shared_timestamps(self):
        model = PositionForecast()
        history = np.ones((2, 256))
        paused = np.pad(history, ((0, 0), (0, 8)), constant_values=np.nan)
        original = model.predict(history, 16)
        short = model.predict(paused, 8)
        result = compare(model, history, original, short)
        np.testing.assert_array_equal(result["request_abs_diff"], 0)
        np.testing.assert_array_equal(result["trailing"], 0)
        # The toy model counts leading blanks. The original width is two.
        np.testing.assert_array_equal(result["leading"], 4)
        short[0, 7, 1] += 1
        changed = compare(model, history, original, short)
        self.assertEqual(changed["request_abs_diff"].sum(), 1)

    def test_split_and_cancellation(self):
        data = pd.DataFrame(
            {
                "model": "test",
                "dataset": "one",
                "series": ["a", "b", "b", "a"],
                "origin": [1, 1, 2, 2],
                "native": [1, 12, 11, 2],
                "max_request_diff": 0,
                "leading": 0,
                "trailing": 0,
                "loss_change": [1, -3, 1, 3],
            }
        )
        summary = summarize(data).iloc[0]
        self.assertEqual(summary.large_absolute, 3)
        self.assertEqual(summary.large_net, 0)
        self.assertEqual(summary.large_worse, 0.5)
        self.assertEqual(summary.small_net, 1)


if __name__ == "__main__":
    unittest.main()
