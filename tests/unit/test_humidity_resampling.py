import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from pypromice.core.variables import humidity
from pypromice.pipeline.L2toL3 import toL3
from pypromice.pipeline.resample import resample_dataset

COR = ["rh_u_cor", "rh_u_wrt_ice_or_water_cor"]


def _ten_minute_dataset(factor=1.1, with_cor=True):
    """Ten days of 10 min data with a temperature-dependent humidity and a
    recalibrated humidity that is a constant factor times the raw one."""
    time = pd.date_range("2023-01-01", periods=10 * 144, freq="10min")
    n = len(time)
    rng = np.random.default_rng(1)
    t = -15 + 8 * np.sin(np.arange(n) / 144 * 2 * np.pi) + rng.normal(0, 1, n)
    rh = np.clip(70 + 10 * np.sin(np.arange(n) / 300) + rng.normal(0, 3, n), 20, 90)

    def da(values):
        return xr.DataArray(values, dims="time", coords={"time": time})

    ds = xr.Dataset({
        "t_u": da(t), "rh_u": da(rh),
        # the other variables needed to fill the instantaneous values
        "p_u": da(np.full(n, 800.0)), "wspd_u": da(np.full(n, 5.0)),
        "wdir_u": da(np.full(n, 90.0)), "wspd_x_u": da(np.full(n, 5.0)),
        "wspd_y_u": da(np.zeros(n)),
    })
    ds["rh_u_wrt_ice_or_water"] = humidity.adjust(ds["rh_u"], ds["t_u"])
    if with_cor:
        ds["rh_u_cor"] = ds["rh_u"] * factor
        ds["rh_u_wrt_ice_or_water_cor"] = ds["rh_u_wrt_ice_or_water"] * factor
    return ds


class TestResampleRecalibratedHumidity(unittest.TestCase):

    def test_constant_factor_is_kept_by_hourly_daily_and_monthly_means(self):
        ds = _ten_minute_dataset(factor=1.1)
        hourly = resample_dataset(ds, "60min")
        daily = resample_dataset(hourly, "1D")
        monthly = resample_dataset(hourly, "MS")
        for out in (hourly, daily, monthly):
            np.testing.assert_allclose(out["rh_u_cor"], out["rh_u"] * 1.1, rtol=1e-6)
            # the uncorrected one is rebuilt from rh_u, so it agrees to 0.3 %
            np.testing.assert_allclose(out["rh_u_wrt_ice_or_water_cor"],
                                       out["rh_u_wrt_ice_or_water"] * 1.1, rtol=3e-3)

    def test_daily_mean_from_hourly_matches_daily_mean_from_10_minutes(self):
        ds = _ten_minute_dataset(factor=1.1)
        from_hourly = resample_dataset(resample_dataset(ds, "60min"), "1D")
        direct = resample_dataset(ds, "1D")
        for v in COR:
            np.testing.assert_allclose(from_hourly[v], direct[v], atol=0.05)

    def test_instantaneous_values_are_the_10_minute_recalibrated_values(self):
        ds = _ten_minute_dataset(factor=1.1)
        hourly = resample_dataset(ds, "60min")
        # the first hour has no previous timestamp to tell the time step
        hourly = hourly.isel(time=slice(1, None))
        on_the_hour = ds.sel(time=hourly.time)
        np.testing.assert_allclose(hourly["rh_i_cor"], on_the_hour["rh_u_cor"])
        np.testing.assert_allclose(hourly["rh_i_wrt_ice_or_water_cor"],
                                   on_the_hour["rh_u_wrt_ice_or_water_cor"])

    def test_dataset_without_recalibrated_humidity_can_be_resampled(self):
        ds = _ten_minute_dataset(with_cor=False)
        hourly = resample_dataset(ds, "60min")
        self.assertIn("rh_u", hourly)
        self.assertIn("rh_i", hourly)
        for v in COR + ["rh_i_cor", "rh_i_wrt_ice_or_water_cor"]:
            self.assertNotIn(v, hourly)


class TestL3SpecificHumidityFromRecalibratedHumidity(unittest.TestCase):

    @staticmethod
    def _level_2(with_cor):
        time = pd.date_range("2023-01-01", periods=48, freq="60min")

        def da(value):
            return xr.DataArray(np.full(48, value), dims="time", coords={"time": time})

        ds = xr.Dataset({"t_u": da(-10.0), "p_u": da(800.0),
                         "rh_u_wrt_ice_or_water": da(80.0)})
        if with_cor:
            ds["rh_u_wrt_ice_or_water_cor"] = da(90.0)
        ds.attrs.update(bedrock="True", number_of_booms=1, level="L2", station_id="TST")
        return ds

    def test_specific_humidity_uses_recalibrated_humidity(self):
        q_raw = toL3(self._level_2(False), Path("."), {})["qh_u"]
        q_cor = toL3(self._level_2(True), Path("."), {})["qh_u"]
        np.testing.assert_allclose(q_cor / q_raw, 90.0 / 80.0, rtol=1e-6)

    def test_level_2_without_recalibrated_humidity_falls_back_to_uncorrected(self):
        out = toL3(self._level_2(False), Path("."), {})
        self.assertTrue(out["qh_u"].notnull().all())


if __name__ == "__main__":
    unittest.main()
