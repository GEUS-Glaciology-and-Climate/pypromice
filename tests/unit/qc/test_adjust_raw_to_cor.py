import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from pypromice.core.qc.github_data_issues import adjustData


class RawToCorrectedTestCase(unittest.TestCase):
    """a filter on the raw sensor variable also removes the corrected one
    (computed before the adjustments, in L0toL1), and the other way round"""

    def run_adjust(self, rows):
        time = pd.date_range("2026-06-01", periods=10, freq="h")
        raw = np.array([2.2, 2.2, 4.2, 2.3, 2.3, 2.6, 2.4, 2.4, 2.4, 2.5])
        ds = xr.Dataset({v: ("time", raw * f) for v, f in
                         [("z_stake", 1.0), ("z_stake_cor", 1.01), ("z_pt", 1.0), ("z_pt_cor", 1.0)]},
                        coords={"time": time})
        ds.attrs["station_id"] = "TEST"
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "TEST.csv"), "w") as f:
                f.write("t0,t1,variable,adjust_function,adjust_value,comment,URL_graphic\n")
                f.write("\n".join(rows) + "\n")
            return adjustData(ds, d)

    def test_raw_filter_reaches_corrected(self):
        out = self.run_adjust([",,z_stake,max_filter,3.0,,"])
        self.assertTrue(np.isnan(out.z_stake_cor.values[2]))
        self.assertEqual(int(out.z_stake_cor.isnull().sum()), 1)

    def test_corrected_filter_reaches_raw(self):
        out = self.run_adjust([",,z_stake_cor,min_filter,2.3,,"])
        np.testing.assert_array_equal(out.z_stake.isnull().values, out.z_stake_cor.isnull().values)
        self.assertEqual(int(out.z_stake.isnull().sum()), 2)

    def test_pressure_transducer(self):
        out = self.run_adjust([",,z_pt,max_filter,2.5,,"])
        self.assertEqual(int(out.z_pt_cor.isnull().sum()), 2)


if __name__ == "__main__":
    unittest.main()
