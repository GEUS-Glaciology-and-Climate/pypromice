import unittest

import numpy as np
import pandas as pd

from pypromice.core.qc.github_data_issues import rolling_median_smooth


class RollingMedianSmoothTestCase(unittest.TestCase):
    def test_removes_scatter_and_keeps_the_trend(self):
        # a pressure transducer melting 2 cm/day with +-0.5 m of scatter
        time = pd.date_range("2024-06-01", "2024-07-01", freq="10min")
        trend = 15 - 0.02 * (time - time[0]) / pd.Timedelta("1D")
        rng = np.random.default_rng(0)
        vals = pd.Series(trend + rng.uniform(-0.5, 0.5, len(time)), index=time)
        out = rolling_median_smooth(vals, 72)
        inner = slice(6 * 36, -6 * 36)
        err = (out - trend).iloc[inner].abs()
        self.assertLess(err.max(), 0.15)
        self.assertGreater((vals - trend).abs().max(), 0.4)

    def test_keeps_nan_and_does_not_fill_gaps(self):
        time = pd.date_range("2024-06-01", periods=500, freq="h")
        vals = pd.Series(1.0, index=time)
        vals.iloc[100:200] = np.nan
        out = rolling_median_smooth(vals, 24)
        self.assertTrue(out.iloc[100:200].isnull().all())
        self.assertEqual(out.notnull().sum(), 400)

    def test_window_is_a_duration(self):
        for freq in ["10min", "h"]:
            time = pd.date_range("2024-06-01", "2024-06-10", freq=freq)
            vals = pd.Series(np.where(np.arange(len(time)) % 2 == 0, 1.0, 1.2), index=time)
            vals.iloc[: len(vals) // 3] = 1.1
            out = rolling_median_smooth(vals, 24)
            self.assertTrue(np.isfinite(out).all(), freq)


if __name__ == "__main__":
    unittest.main()
