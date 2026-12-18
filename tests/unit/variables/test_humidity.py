import unittest
import numpy as np
import pandas as pd
import xarray as xr

from pypromice.core.variables.humidity import (adjust, calculate_specific_humidity, convert,
                                               fit_envelope, recalibrate)


class TestHumidityProcessing(unittest.TestCase):
    def setUp(self):
        self.time = pd.date_range("2025-08-01", periods=12, freq="h")
        # Temperatures: mix of freezing and above freezing, and NaNs
        t_values = [-10, np.nan, -2, 0, 1, 3, 5, 7, np.nan, 12, 15, 18]
        self.t = xr.DataArray(t_values, coords=[("time", self.time)])

        # Relative humidity: arbitrary values 40-95%
        rh_values = [40, 45, 50, 55, 60, 65, 70, 75, 80, 85, 90, np.nan]
        self.rh = xr.DataArray(rh_values, coords=[("time", self.time)])

        # Pressure: slightly varying around 1000 hPa
        p_values = [1015, 1013, 1012, np.nan, 1008, 1005, 1003, 1000, 998, 995, np.nan, 990]
        self.p = xr.DataArray(p_values, coords=[("time", self.time)])

        # Specific humidity: low values (kg/kg)
        qh_values = [0.00070223, np.nan, np.nan, np.nan, 0.00243658, 0.003,
                     0.00379679, 0.00468812, 0.001450, 0.00748682, 0.00309848, 0.009]
        self.qh = xr.DataArray(qh_values, coords=[("time", self.time)])

    def test_adjust_output(self):
        result = adjust(self.rh, self.t)

        # Freezing (<0) should adjust relative humidity
        self.assertNotEqual(result.values[0], self.rh.values[0])
        self.assertNotEqual(result.values[2], self.rh.values[2])

        # Non-freezing (>=0) should stay the same
        np.testing.assert_allclose(result.values[4:7], self.rh.values[4:7])

        # Coordinates preserved
        np.testing.assert_array_equal(result.time.values, self.time.values)

    def test_adjust_nans(self):
        result = adjust(self.rh, self.t)

        # t NaN values should propagate to adjusted humidity
        self.assertTrue(np.isnan(result.values[1]))  # t[1] is NaN
        self.assertTrue(np.isnan(result.values[8]))  # t[8] is NaN

        # rh NaN values should also be nan in adjusted humidity
        self.assertTrue(np.isnan(result.values[-1]))  # t[1] is NaN

    def test_calculate_specific_humidity(self):
        rh_values = [44.08321934, 45.0923485, 50.97500276, 55., 60., 65., 70.089222, 75., np.nan, np.nan, np.nan, np.nan]
        rh_corr = xr.DataArray(rh_values, coords=[("time", self.time)])
        qh = calculate_specific_humidity(self.t, self.p, rh_corr)

        # Values should be positive and reasonably small (~kg/kg)
        valid_mask = ~np.isnan(qh.values)
        self.assertTrue(np.all(qh.values[valid_mask] >= 0))
        self.assertTrue(np.all(qh.values[valid_mask] <= 0.02))  # rough upper bound

        # rh NaN masking works
        self.assertTrue(np.all(np.isnan(qh.values[8:])))

        # p NaN masking works
        self.assertTrue(qh.values[3])

        # Coordinates preserved
        np.testing.assert_array_equal(qh.time.values, self.time.values)

    def test_convert(self):
        qh_g = convert(self.qh)

        # Values scaled by 1000 (ignoring NaNs)
        valid_mask = ~np.isnan(self.qh.values)
        np.testing.assert_allclose(qh_g.values[valid_mask], self.qh.values[valid_mask] * 1000)

        # Type preserved
        self.assertIsInstance(qh_g, xr.DataArray)

        # Coordinates preserved
        np.testing.assert_array_equal(qh_g.time.values, self.time.values)


class TestHumidityRecalibration(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        self.t = rng.uniform(-40, 0, 20000)
        # saturated half of the time, drier otherwise
        self.rh = np.where(rng.random(20000) < 0.5, 100.0, rng.uniform(60, 100, 20000))

    def test_fit_finds_sensor_bias(self):
        for bias in [0.9, 1.1]:
            t_points, envelope = fit_envelope(self.t, self.rh * bias)
            np.testing.assert_allclose(envelope, 100 * bias)
            self.assertTrue(np.all(np.diff(t_points) > 0))

    def test_fit_raises_upper_edge_without_cluster(self):
        # no values gathering at the top: the upper edge is still brought to 100 %
        rh = np.random.default_rng(1).uniform(50, 95, 20000)
        _, envelope = fit_envelope(self.t, rh)
        np.testing.assert_allclose(envelope, 50 + 0.95 * 45, atol=1.5)

    def test_fit_extrapolates_cold_tail(self):
        # saturated air read with a bias that grows toward the cold
        t = np.random.default_rng(2).uniform(-30, 0, 20000)
        t_points, envelope = fit_envelope(t, 100 - 0.5 * t)
        self.assertAlmostEqual(t_points[0], -70.0, delta=0.5)
        np.testing.assert_allclose(envelope[:3], 100 - 0.5 * t_points[:3], atol=1.0)

    def test_fit_drops_cold_dip(self):
        # the coldest bin is a separate cluster far below the line of the others
        rh = np.where(self.t < -38, 60.0, self.rh)
        t_points, envelope = fit_envelope(self.t, rh)
        np.testing.assert_allclose(envelope, 100.0, atol=1.0)
        self.assertGreater(t_points[0], -70.5)

    def test_fit_finds_thin_band_at_the_top(self):
        # 3 % of the values in a saturated band above a dense cloud: the 95th
        # percentile lies in the cloud, the 99th on the band
        rng = np.random.default_rng(3)
        rh = np.where(rng.random(20000) < 0.03, 108.0, rng.uniform(40, 90, 20000))
        _, envelope = fit_envelope(self.t, rh)
        np.testing.assert_allclose(envelope, 108.0, atol=2.0)

    def test_fit_smooths_spread_out_bins(self):
        # dry air with one bin reaching higher than its neighbours
        rh = np.random.default_rng(1).uniform(50, 90, 20000)
        rh[(self.t >= -20) & (self.t < -18)] += 8
        _, raw = fit_envelope(self.t, rh, smoothing=0)
        _, smoothed = fit_envelope(self.t, rh)
        self.assertLess(smoothed.max(), raw.max() - 3)

    def test_fit_rejects(self):
        # too few samples, and a faulty sensor
        self.assertIsNone(fit_envelope(self.t[:500], self.rh[:500]))
        self.assertIsNone(fit_envelope(self.t, self.rh * 0.35))

    def test_recalibrate(self):
        time = pd.date_range("2025-01-01", periods=6, freq="D")
        t = xr.DataArray([-50, -20, -2, 1, -20, np.nan], coords=[("time", time)])
        rh = xr.DataArray([110.0] * 6, coords=[("time", time)])
        calibrations = [dict(boom="u", start="", end="2025-01-05", t=[-30.0, -10.0], envelope=[110.0, 110.0]),
                        dict(boom="l", start="", end="", t=[-30.0, -10.0], envelope=[50.0, 50.0])]

        # only the calibration of the boom is used
        result = recalibrate(rh, t, calibrations, "u")

        # colder than the first point and inside the envelope range
        np.testing.assert_allclose(result.values[:2], 100)
        # warmer than the last point the factor goes linearly to 1 at 0 degC
        factor = 100 / 110 + (1 - 100 / 110) * 0.8
        np.testing.assert_allclose(result.values[2], 110 * factor)
        # above freezing, after the period, no temperature
        np.testing.assert_allclose(result.values[3:], 110)

    def test_recalibrate_factor_is_bounded(self):
        time = pd.date_range("2025-01-01", periods=1)
        t = xr.DataArray([-20.0], coords=[("time", time)])
        rh = xr.DataArray([50.0], coords=[("time", time)])
        result = recalibrate(rh, t, [dict(boom="u", start="", end="", t=[-30.0, -10.0],
                                          envelope=[50.0, 50.0])], "u")
        np.testing.assert_allclose(result.values, 50 * 1.35)


if __name__ == "__main__":
    unittest.main()
