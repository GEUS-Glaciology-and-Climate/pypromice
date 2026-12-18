import unittest

import numpy as np
import pandas as pd

from pypromice.core.qc.github_data_issues import rolling_median_filter


class RollingMedianFilterTestCase(unittest.TestCase):
    def test_removes_isolated_reflections(self):
        time = pd.date_range("2009-01-01", periods=6 * 48, freq="10min")
        vals = pd.Series(2.0, index=time)
        vals.iloc[[30, 31, 100]] = [1.2, 1.1, 2.6]
        out = rolling_median_filter(vals, 0.1)
        self.assertTrue(out.iloc[[30, 31, 100]].isnull().all())
        self.assertEqual(out.isnull().sum(), 3)

    def test_keeps_a_real_step(self):
        # snowfall: the surface comes 0.3 m closer and stays there
        time = pd.date_range("2009-01-01", periods=6 * 72, freq="10min")
        vals = pd.Series(np.where(np.arange(len(time)) < 6 * 36, 2.0, 1.7), index=time)
        out = rolling_median_filter(vals, 0.1)
        # only the points around the step, where the centered median has not
        # switched yet, may go: never more than half a window
        self.assertLessEqual(out.isnull().sum(), 6 * 12)
        self.assertTrue(out.iloc[: 6 * 24].notnull().all())
        self.assertTrue(out.iloc[-6 * 24:].notnull().all())

    def test_window_is_a_duration(self):
        # the same spike is removed at 10-minute and at hourly sampling
        for freq in ["10min", "h"]:
            time = pd.date_range("2009-01-01", "2009-01-05", freq=freq)
            vals = pd.Series(1.5, index=time)
            vals.iloc[len(vals) // 2] = 0.4
            out = rolling_median_filter(vals, 0.1)
            self.assertEqual(out.isnull().sum(), 1, freq)

    def test_keeps_nan(self):
        time = pd.date_range("2009-01-01", periods=100, freq="10min")
        vals = pd.Series(1.0, index=time)
        vals.iloc[10:20] = np.nan
        out = rolling_median_filter(vals, 0.1)
        self.assertEqual(out.isnull().sum(), 10)


if __name__ == "__main__":
    unittest.main()
