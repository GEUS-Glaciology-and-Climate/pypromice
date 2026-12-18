import os
import tempfile
import unittest

import numpy as np
import pandas as pd
import xarray as xr

from pypromice.core.qc.github_data_issues import add_linear, adjustData


class AddLinearTestCase(unittest.TestCase):
    def test_offset_grows_from_zero_to_value(self):
        time = pd.date_range("2024-01-01", "2024-01-11", freq="D").values
        off = add_linear(time, "2024-01-01", "2024-01-11", -0.5)
        self.assertAlmostEqual(off[0], 0)
        self.assertAlmostEqual(off[5], -0.25)
        self.assertAlmostEqual(off[-1], -0.5)

    def test_adjustdata_changes_only_the_period(self):
        time = pd.date_range("2024-01-01", "2024-01-31", freq="D")
        ds = xr.Dataset({"z_surf_1": ("time", np.zeros(len(time)))}, coords={"time": time})
        ds.attrs["station_id"] = "TEST"
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "TEST.csv"), "w") as f:
                f.write("t0,t1,variable,adjust_function,adjust_value,comment,url_link\n")
                f.write("2024-01-11T00:00:00+00:00,2024-01-21T00:00:00+00:00,z_surf_1,add_linear,-1.0,test,\n")
            out = adjustData(ds, d, var_list=["z_surf_1"])["z_surf_1"].to_series()
        self.assertTrue((out[:"2024-01-10"] == 0).all())
        self.assertAlmostEqual(out["2024-01-16"], -0.5)
        self.assertAlmostEqual(out["2024-01-21"], -1.0)
        self.assertTrue((out["2024-01-22":] == 0).all())


if __name__ == "__main__":
    unittest.main()
