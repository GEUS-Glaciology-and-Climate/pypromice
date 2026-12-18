import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

from pypromice.core.qc.github_data_issues import (
    adjustData,
    get_dynamic_adjust_after,
)
from pypromice.core.variables.surface_height import (
    ADJUSTMENT_COLUMNS,
    ShiftRecorder,
    _align_after_gaps,
    _align_without_ablation,
    _fill_from_stake,
    _first,
    _interpolate_within,
    _window,
    combine_surface_height,
    find_ablation_periods,
    hampel,
    process_surface_height,
)


def _hampel_per_sample(vals_orig, k=7*24, t0=15):
    """Hampel filter with the centered window defined in number of samples
    (implementation used for hourly data before the window was defined in time)."""
    vals = vals_orig.copy()
    L = 1.4826
    rolling_median = vals.rolling(k, center=True).median()
    difference = np.abs(rolling_median - vals)
    median_abs_deviation = difference.rolling(k, center=True).median()
    threshold = t0 * L * median_abs_deviation
    outlier_idx = difference > threshold
    outlier_idx[0:round(k/2)] = False
    vals.loc[outlier_idx] = np.nan
    return vals


class TestTimeBasedHelpers(unittest.TestCase):
    def test_interpolate_within_matches_row_limit_on_hourly_data(self):
        rng = np.random.default_rng(0)
        index = pd.date_range("2020-01-01", periods=2000, freq="h")
        values = np.cumsum(rng.normal(size=len(index)))
        values[rng.random(len(index)) < 0.3] = np.nan
        values[500:700] = np.nan          # gap longer than the limit
        values[:5] = np.nan               # leading gap
        values[-5:] = np.nan              # trailing gap
        series = pd.Series(values, index=index)

        pd.testing.assert_series_equal(
            _interpolate_within(series, "3D"),
            series.interpolate(limit=72),
        )

    def test_interpolate_within_depends_on_time_not_on_rows(self):
        # 10 min data, 2 days gap: only the first 12 h after the last valid
        # value are filled with a limit of 12 h
        index = pd.date_range("2020-01-01", periods=6 * 24 * 5, freq="10min")
        series = pd.Series(1.0, index=index)
        series.iloc[6 * 24:6 * 24 * 3] = np.nan
        series.iloc[-1] = 3.0

        filled = _interpolate_within(series, "12h")
        gap = filled.iloc[6 * 24:6 * 24 * 3]
        self.assertEqual(int(gap.notnull().sum()), 6 * 12)
        self.assertTrue(gap.iloc[:6 * 12].notnull().all())

    def test_interpolate_within_irregular_time_steps(self):
        index = pd.DatetimeIndex(["2020-01-01 00:00", "2020-01-01 01:00",
                                  "2020-01-01 01:10", "2020-01-02 00:00"])
        series = pd.Series([0.0, np.nan, 1.0, 2.0], index=index)
        filled = _interpolate_within(series, "3D")
        # interpolated in time (60 min out of 70 min), not by row position
        self.assertAlmostEqual(filled.iloc[1], 60 / 70)

    def test_window_and_first(self):
        index = pd.date_range("2020-01-01", periods=10 * 24, freq="h")
        series = pd.Series(np.arange(len(index), dtype=float), index=index)
        window = _window(series, index[48], "1D", "2D")
        self.assertEqual(window.index[0], index[24])      # included
        self.assertEqual(window.index[-1], index[48 + 47])  # t + 2D excluded
        self.assertEqual(len(_first(series, "7D")), 7 * 24)
        self.assertEqual(len(_first(series.iloc[:0], "7D")), 0)


class TestHampel(unittest.TestCase):
    def test_same_as_per_sample_filter_on_hourly_data(self):
        rng = np.random.default_rng(1)
        index = pd.date_range("2020-01-01", periods=1500, freq="h")
        values = np.cumsum(rng.normal(0, 0.05, len(index)))
        values[rng.random(len(index)) < 0.02] += rng.normal(0, 3, 1)[0]
        values[rng.random(len(index)) < 0.05] = np.nan
        series = pd.Series(values, index=index)

        for k, t0 in [(7 * 24, 15), (24, 5)]:
            pd.testing.assert_series_equal(
                hampel(series, k=k, t0=t0),
                _hampel_per_sample(series, k=k, t0=t0),
            )

    def test_window_does_not_depend_on_time_step(self):
        # one isolated outlier in a smooth 10-min series is removed
        # (with some noise: on a noise-free curve the median absolute
        # deviation of a centered window is ~0 and the bends look like outliers)
        index = pd.date_range("2020-01-01", periods=6 * 24 * 20, freq="10min")
        noise = np.random.default_rng(0).normal(0, 0.001, len(index))
        series = pd.Series(np.sin(np.arange(len(index)) / 500) + noise, index=index)
        series.iloc[6 * 24 * 10] += 5
        cleaned = hampel(series, k=24, t0=5)
        self.assertTrue(np.isnan(cleaned.iloc[6 * 24 * 10]))
        self.assertEqual(int(cleaned.isnull().sum()), 1)


def _ablation_site(freq):
    """Synthetic ablation site: 3 years of PT, upper SR and stake records.

    The ice surface falls by 2.5 m every summer, snow accumulates in winter,
    the surface height records are offset when the sensors are reset in
    September and the stake record is missing for 3 weeks around that time
    (so that it only comes back well after the end of the ablation season).
    """
    index = pd.date_range("2018-01-01", "2020-12-31 23:50", freq="10min")
    t = pd.Series(index, index=index)
    doy = index.dayofyear.values + index.hour.values / 24

    ice = np.zeros(len(index))
    snow = np.zeros(len(index))
    for year in (2018, 2019, 2020):
        start = pd.Timestamp(f"{year}-06-15")
        end = pd.Timestamp(f"{year}-09-05")
        frac = np.clip((index - start) / (end - start), 0, 1)
        ice -= 2.5 * np.where(index < end, frac, 1) * (index.year == year)
        ice -= 2.5 * (index.year > year)
    snow = np.where(doy < 135, 1.0 + 0.5 * doy / 135, 0)
    snow = np.where(doy > 248, 1.5 * (doy - 248) / (365 - 248), snow)
    snow = np.where((doy >= 135) & (doy <= 166), 1.5 * (166 - doy) / 31, snow)
    snow = np.where((doy > 166) & (doy <= 248), 0, snow)

    surface = ice + snow
    rng = np.random.default_rng(0)
    offset1 = 0.8 * (index.year - 2018) + 0.8 * (doy > 253)
    offset2 = -0.5 * (index.year - 2018) - 0.5 * (doy > 253)
    df = pd.DataFrame({
        "z_surf_1": surface + offset1 + rng.normal(0, 0.01, len(index)),
        "z_surf_2": surface + offset2 + rng.normal(0, 0.01, len(index)),
        "z_ice_surf": ice + 0.3 + rng.normal(0, 0.005, len(index)),
    }, index=index)
    stake_gap = (doy > 240) & (doy < 262)
    df.loc[stake_gap, "z_surf_2"] = np.nan
    if freq == "10min":
        return df
    return df.resample(freq).mean()


class TestCombineSurfaceHeightResolution(unittest.TestCase):
    def test_result_does_not_depend_on_the_time_step(self):
        df_10min = _ablation_site("10min")
        df_hourly = _ablation_site("h")

        combined_10min, _, _, _ = combine_surface_height(df_10min.copy(), "ablation")
        combined_hourly, _, _, _ = combine_surface_height(df_hourly.copy(), "ablation")

        diff = (combined_10min.resample("h").mean() - combined_hourly).abs()
        self.assertEqual(
            (combined_10min.resample("h").mean().isnull()
             != combined_hourly.isnull()).sum(), 0)
        self.assertLess(diff.mean(), 0.02)
        self.assertLess(diff.quantile(0.999), 0.1)
        # the only larger differences are at the steps of the series, where
        # the hourly mean of the 10-min result is between the two levels: the
        # end of each ablation season and the sensor offsets of _ablation_site
        # (reset after day 253 and change of year)
        index = df_hourly.index
        doy = pd.Series(index.dayofyear + index.hour / 24, index=index)
        offsets = list(index[(doy > 253).astype(int).diff().fillna(0) != 0])
        offsets += list(index[pd.Series(index.year, index=index).diff().fillna(0) != 0])
        # the detected end of ablation is when less than 5 cm of melt is left,
        # i.e. about 2 days before Sept 5th, and varies by a few hours
        ablation_ends = [pd.Timestamp(f"{y}-09-05") for y in (2018, 2019, 2020)]
        large = diff[diff > 0.2].index
        self.assertGreater(len(large), 0)
        for t in large:
            self.assertTrue(
                min(abs(t - s) for s in offsets) <= pd.Timedelta("1h")
                or min(abs(t - s) for s in ablation_ends) <= pd.Timedelta("3D"), t)

    def test_irregular_time_steps_run(self):
        df = _ablation_site("10min")
        rng = np.random.default_rng(3)
        irregular = df.iloc[np.sort(rng.choice(len(df), len(df) // 4, replace=False))]
        combined, _, _, _ = combine_surface_height(irregular.copy(), "ablation")
        self.assertEqual(len(combined), len(irregular))
        self.assertTrue(combined.notnull().any())


class TestFindAblationPeriodsSparse(unittest.TestCase):
    def test_sparse_pressure_transducer_data(self):
        # pressure transducer sampled every 6 h on an hourly index (e.g.
        # 6-hourly transmissions): the hours in between are missing. The
        # ablation seasons must be found as with the complete record (the
        # spurious step removal used to see NaN differences everywhere and
        # flatten the series, hiding the ablation)
        df = _ablation_site("h")
        sparse = df.copy()
        sparse.loc[sparse.index.hour % 6 != 0, "z_ice_surf"] = np.nan

        ind_full = find_ablation_periods(df, threshold_ablation=-0.0002)[0]
        ind_sparse = find_ablation_periods(sparse, threshold_ablation=-0.0002)[0]

        for year in (2018, 2019, 2020):
            in_year = df.index.year == year
            n_full = int(ind_full[in_year].sum())
            n_sparse = int(ind_sparse[in_year].sum())
            # ~80 days of melt (June 15th to September 5th) every year
            self.assertGreater(n_full, 60 * 24, year)
            self.assertGreater(n_sparse, 0.9 * n_full, year)
        self.assertGreater((ind_full == ind_sparse).mean(), 0.98)


def _melt_season():
    """One summer at an ablation site. The pressure transducer comes back on
    June 1st after a gap and rises by 8 cm in June. The snow (1 m) melts from
    June 10th to July 20th. The ice melts from July 15th, fast until August
    10th and slower until September 1st."""
    index = pd.date_range("2020-01-01", "2020-12-31 23:00", freq="h")
    days = lambda start, end: np.clip(
        (index - pd.Timestamp(start)) / (pd.Timestamp(end) - pd.Timestamp(start)), 0, 1)
    ice = np.asarray(-1.5 * days("2020-07-15", "2020-08-10")
                     - 0.5 * days("2020-08-10", "2020-09-01"))
    snow = np.asarray(1.0 * (1 - days("2020-06-10", "2020-07-20")))

    pt = ice - 0.08 * np.asarray(1 - days("2020-06-01", "2020-07-01"))
    pt = pt + np.random.default_rng(0).normal(0, 0.005, len(index))
    pt[(index < "2020-06-01") & (index > "2020-01-15")] = np.nan
    df = pd.DataFrame({"z_surf_1": snow, "z_ice_surf": pt}, index=index)
    return df, pd.Series(ice, index=index), pd.Series(snow, index=index)


class TestAblationPeriodDates(unittest.TestCase):
    def test_dated_from_the_ice_melt(self):
        df, _, _ = _melt_season()
        ind = find_ablation_periods(df, threshold_ablation=-0.0002)[0]
        melting = df.index[ind]
        # not from June 1st (rise of the transducer) and not until August 10th
        # (slow down of the melt)
        self.assertLess(abs(melting[0] - pd.Timestamp("2020-07-16")),
                        pd.Timedelta("3D"))
        self.assertLess(abs(melting[-1] - pd.Timestamp("2020-08-30")),
                        pd.Timedelta("3D"))


def _melt_season_with_pt_gap(pt_return_step=-0.4, stake=True, pt_return="2020-10-10"):
    """_melt_season where the pressure transducer stops on August 15th and
    comes back on October 10th, ``pt_return_step`` away from the ice
    surface. The stake reads the surface (ice and snow): snow falls from
    September 10th."""
    df, ice, snow = _melt_season()
    index = df.index
    autumn_snow = 0.3 * np.clip((index - pd.Timestamp("2020-09-10"))
                                / pd.Timedelta("30D"), 0, 1)
    rng = np.random.default_rng(1)
    if stake:
        df["z_surf_2"] = ice + snow + autumn_snow + 0.7 + rng.normal(0, 0.01, len(index))
    gap = (index > "2020-08-15") & (index < pt_return)
    df.loc[gap, "z_ice_surf"] = np.nan
    df.loc[index >= pt_return, "z_ice_surf"] += pt_return_step
    return df, ice


class TestPressureTransducerGapInAblation(unittest.TestCase):
    def test_end_dated_from_the_stake(self):
        df, _ = _melt_season_with_pt_gap()
        ind = find_ablation_periods(df, threshold_ablation=-0.0002,
                                    z_surf_2=df["z_surf_2"])[0]
        melting = df.index[ind]
        # the stake stops going down at the end of the melt, not when the
        # pressure transducer comes back lower on October 10th
        self.assertLess(abs(melting[-1] - pd.Timestamp("2020-08-30")),
                        pd.Timedelta("3D"))
        self.assertLess(abs(melting[0] - pd.Timestamp("2020-07-16")),
                        pd.Timedelta("3D"))

    def test_without_stake_the_return_of_the_transducer_ends_the_season(self):
        # what the stake is there for
        df, _ = _melt_season_with_pt_gap(stake=False)
        ind = find_ablation_periods(df, threshold_ablation=-0.0002)[0]
        self.assertGreater(df.index[ind][-1], pd.Timestamp("2020-10-01"))

    def test_ice_surface_continued_by_the_stake(self):
        df, ice = _melt_season_with_pt_gap()
        _, z_ice, _, _ = combine_surface_height(df.copy(), "ablation")
        # from the start of the gap to the end of the melt, the ice surface
        # follows the stake (here the ice, there is no snow left)
        during = (z_ice - ice).loc["2020-08-16":"2020-08-28"].dropna()
        self.assertGreater(len(during), 10 * 24)
        self.assertLess((during - (z_ice - ice).loc["2020-08-14"].mean()).abs().max(), 0.05)

    def test_no_offset_after_the_season_ended_on_the_stake(self):
        # the stake and the sonic ranger are aligned to the ice surface
        # continued by the stake: no false snow after the end of the season
        df, ice = _melt_season_with_pt_gap()
        df["z_surf_1"] = df["z_surf_2"] + 2.0
        combined, z_ice, _, _ = combine_surface_height(df.copy(), "ablation")
        autumn = (combined - z_ice.ffill()).loc["2020-09-05":"2020-09-12"]
        self.assertLess(autumn.abs().max(), 0.15)

    def test_return_of_the_transducer_after_the_season_is_not_used(self):
        # re-installed 3 m higher two weeks after the end of the season: the
        # alignment at the end of the season does not use it
        df, ice = _melt_season_with_pt_gap(pt_return_step=3.0, pt_return="2020-09-12")
        df["z_surf_1"] = df["z_surf_2"] + 2.0
        combined, z_ice, _, _ = combine_surface_height(df.copy(), "ablation")
        autumn = (combined - z_ice.ffill()).loc["2020-09-05":"2020-09-11"]
        self.assertLess(autumn.abs().max(), 0.15)

    def test_ice_surface_interpolated_without_stake(self):
        df, ice, _ = _melt_season()
        df.loc["2020-07-25":"2020-08-05", "z_ice_surf"] = np.nan
        _, z_ice, _, _ = combine_surface_height(df.copy(), "ablation")
        gap = z_ice.loc["2020-07-25":"2020-08-05"]
        self.assertTrue(gap.notnull().all())
        # linear between the two sides (the ice melts linearly then)
        offset = (z_ice - ice).loc["2020-07-24"].mean()
        self.assertLess((gap - ice.loc[gap.index] - offset).abs().max(), 0.05)


class TestStakeStartingWithinTheGap(unittest.TestCase):
    def test_joined_to_the_return_of_the_transducer_only(self):
        index = pd.date_range("2020-07-01", "2020-08-31", freq="h")
        ice = pd.Series(-0.05 * np.arange(len(index)) / 24, index=index)
        z = ice.copy()
        z[(index > "2020-07-10") & (index < "2020-08-05")] = np.nan
        stake = (ice + 3.0).where(index >= "2020-07-25")
        out = _fill_from_stake(z, stake)
        # no stake at the start of the gap: not anchored there
        self.assertTrue(out["2020-07-11":"2020-07-24"].isnull().all())
        # the stake is joined to the return of the transducer (daily medians
        # on both sides of the return: within one day of melt, 5 cm)
        filled = out["2020-07-26":"2020-08-04"]
        np.testing.assert_allclose(filled, ice["2020-07-26":"2020-08-04"], atol=0.06)


class TestSurfaceHeightsAfterAGap(unittest.TestCase):
    def setUp(self):
        self.index = pd.date_range("2020-09-01", "2021-03-01", freq="h")
        self.surface = pd.Series(0.3 * np.arange(len(self.index)) / len(self.index),
                                 index=self.index)
        self.no_ablation = pd.Series(False, index=self.index)

    def _align(self, hs1, hs2):
        recorder = ShiftRecorder()
        _align_after_gaps(hs1, hs2, self.index[0] - pd.Timedelta("1D"),
                          self.index[-1], self.no_ablation, recorder)
        return recorder

    def test_reinstalled_stake_is_aligned_to_the_boom(self):
        hs1 = self.surface.copy()
        hs2 = self.surface.copy()
        hs2[(self.index > "2020-11-01") & (self.index < "2020-12-01")] = np.nan
        hs2[self.index >= "2020-12-01"] += 0.6
        recorder = self._align(hs1, hs2)
        np.testing.assert_allclose(hs2["2020-12-01":], hs1["2020-12-01":], atol=0.01)
        self.assertEqual(recorder.records[0]["variable"], "z_surf_2")

    def test_boom_back_after_a_gap_is_aligned_to_the_stake(self):
        hs1 = self.surface.copy()
        hs2 = self.surface.copy()
        hs1[(self.index > "2020-11-01") & (self.index < "2020-12-01")] = np.nan
        hs1[self.index >= "2020-12-01"] -= 0.4
        self._align(hs1, hs2)
        np.testing.assert_allclose(hs1["2020-12-01":], hs2["2020-12-01":], atol=0.01)

    def test_station_back_after_a_gap(self):
        # both stopped: the stake is aligned to the boom when they come back
        hs1 = self.surface.copy()
        hs2 = self.surface.copy()
        off = (self.index > "2020-11-01") & (self.index < "2020-12-01")
        hs1[off] = np.nan
        hs2[off] = np.nan
        hs2[self.index >= "2020-12-01"] += 1.0
        self._align(hs1, hs2)
        np.testing.assert_allclose(hs2["2020-12-01":], hs1["2020-12-01":], atol=0.01)

    def test_short_gaps_and_gaps_in_ablation_are_left(self):
        hs1 = self.surface.copy()
        hs2 = self.surface.copy()
        hs2[(self.index > "2020-11-01") & (self.index < "2020-11-04")] = np.nan
        hs2[self.index >= "2020-11-04"] += 0.6
        recorder = self._align(hs1, hs2)
        self.assertEqual(recorder.records, [])


def _melt_season_dataset(pt_step_after_melt=0.0):
    """The data of _melt_season as an ablation-site dataset (no stake). The
    pressure transducer is shifted by ``pt_step_after_melt`` from October 10th
    (e.g. re-installed, or frozen in and drifting)."""
    df, _, _ = _melt_season()
    pt = df["z_ice_surf"].copy()
    pt.loc["2020-10-10":] += pt_step_after_melt
    nan = np.full(len(df), np.nan)
    boom = 2.6 - df["z_surf_1"].values
    ds = xr.Dataset({
        "z_boom_u": ("time", boom), "z_boom_cor_u": ("time", boom),
        "z_stake": ("time", nan), "z_stake_cor": ("time", nan),
        "z_pt_cor": ("time", pt.values),
    }, coords={"time": df.index})
    ds.attrs.update(site_type="ablation", station_id="TST")
    return ds


class TestIceSurfaceOnlyFromAblationPeriods(unittest.TestCase):
    def test_pressure_transducer_is_only_returned_during_ablation(self):
        df, _, _ = _melt_season()
        _, z_ice, _, _ = combine_surface_height(df.copy(), "ablation")
        self.assertTrue(z_ice.loc["2020-09-10":].isna().all())
        self.assertTrue(z_ice.loc["2020-07-20":"2020-08-25"].notnull().all())

    def test_pressure_transducer_after_the_melt_does_not_reach_the_output(self):
        with tempfile.TemporaryDirectory() as directory:
            reference = process_surface_height(_melt_season_dataset(0.0), directory, {})
            shifted = process_surface_height(_melt_season_dataset(-0.3), directory, {})
        for variable in ["z_ice_surf", "z_surf_combined", "snow_height"]:
            np.testing.assert_allclose(
                reference[variable].values, shifted[variable].values,
                equal_nan=True, err_msg=variable)

    def test_ice_surface_keeps_its_level_under_the_snow_of_the_winter(self):
        with tempfile.TemporaryDirectory() as directory:
            ds = _melt_season_dataset(0.0)
            out = process_surface_height(ds, directory, {})
        # no snow after the melt in this season: the ice surface is the surface
        late = out["z_ice_surf"].loc["2020-09-15":"2020-12-31"]
        self.assertGreater(late.notnull().mean(), 0.9)
        self.assertLess(late.max() - late.min(), 0.05)


class TestSimpleRules(unittest.TestCase):
    def test_surface_is_the_ice_surface_during_ablation(self):
        df = _ablation_site("h")
        combined, ice, _, _ = combine_surface_height(df.copy(), "ablation")
        both = ice.notnull() & combined.notnull()
        self.assertGreater(int(both.sum()), 0)
        np.testing.assert_allclose(combined[both], ice[both])

    def test_transducer_back_after_a_gap_is_shifted_to_the_stake(self):
        df = _ablation_site("h")
        gap = (df.index > "2018-10-01") & (df.index < "2019-06-20")
        df.loc[gap, "z_ice_surf"] = np.nan
        df.loc[df.index >= "2019-06-20", "z_ice_surf"] += 2.0
        recorder = ShiftRecorder()
        _, ice, _, hs2 = combine_surface_height(df.copy(), "ablation", recorder=recorder)
        reasons = [r["reason"] for r in recorder.records if r["variable"] == "z_ice_surf"]
        self.assertTrue(any("2019 z_ice_surf to z_surf_2 after a gap" in r for r in reasons))
        first = ice["2019-06-20":].first_valid_index()
        self.assertLess(abs(ice[first] - hs2[first]), 0.1)


    def test_transducer_back_within_ablation_continues_the_stake(self):
        # the transducer only comes back a month into the ablation period,
        # 2 m higher: it continues the surface given by the stake before its
        # return, without a step
        df = _ablation_site("h")
        gap = (df.index > "2018-10-01") & (df.index < "2019-07-20")
        df.loc[gap, "z_ice_surf"] = np.nan
        df.loc[df.index >= "2019-07-20", "z_ice_surf"] += 2.0
        recorder = ShiftRecorder()
        combined, _, _, _ = combine_surface_height(df.copy(), "ablation", recorder=recorder)
        daily = combined.resample("D").mean()["2019-07-10":"2019-07-30"]
        # melt of ~3 cm/day, no step at the return
        self.assertLess(float(daily.diff().abs().max()), 0.1)

    def test_transducer_drift_in_winter_is_removed(self):
        df = _ablation_site("h")
        df.loc[df.index >= "2019-02-01", "z_ice_surf"] += 0.4
        recorder = ShiftRecorder()
        _, ice, _, _ = combine_surface_height(df.copy(), "ablation", recorder=recorder)
        shifts = [r["adjust_value"] for r in recorder.records
                  if r["reason"] == "2019 z_ice_surf to the ice surface at the end of the previous ablation"]
        self.assertEqual(len(shifts), 1)
        self.assertAlmostEqual(shifts[0], -0.4, delta=0.05)
        # the 2019 ablation starts from the ice surface left by 2018 (-2.5 m)
        start_2019 = ice["2019-01-01":].dropna().iloc[0]
        self.assertLess(abs(start_2019 + 2.5), 0.05)

    def test_boom_is_aligned_to_stake_after_ablation(self):
        df = _ablation_site("h")
        recorder = ShiftRecorder()
        _, _, hs1, hs2 = combine_surface_height(df.copy(), "ablation", recorder=recorder)
        reasons = [r["reason"] for r in recorder.records]
        self.assertIn("2018 z_surf_1 to z_surf_2 after ablation", reasons)
        winter = slice("2018-10-15", "2019-03-01")
        self.assertLess(abs(float((hs1[winter] - hs2[winter]).mean())), 0.05)

    def test_winter_without_ablation(self):
        index = pd.date_range("2018-01-01", "2019-06-01", freq="h")
        hs1 = pd.Series(1.0, index=index)
        hs2 = pd.Series(0.6, index=index)
        recorder = ShiftRecorder()
        self.assertFalse(_align_without_ablation(hs1, hs2, 2018, False, recorder))
        self.assertTrue((hs1[:"2018-08-31"] == 1.0).all())
        np.testing.assert_allclose(hs1["2018-09-01":], 0.6)
        # z_surf_2 coming back after a winter without it: shifted to z_surf_1
        hs1 = pd.Series(1.0, index=index)
        hs2 = pd.Series(0.6, index=index)
        self.assertFalse(_align_without_ablation(hs1, hs2, 2018, True, recorder))
        np.testing.assert_allclose(hs2["2018-01-01":], 1.0)
        hs2[:] = np.nan
        self.assertTrue(_align_without_ablation(hs1, hs2, 2018, False, recorder))


class TestShiftRecorder(unittest.TestCase):
    def setUp(self):
        index = pd.date_range("2020-01-01", periods=10 * 24, freq="h")
        self.series = pd.Series(1.0, index=index)

    def test_shift_applies_from_start_onward_and_is_recorded(self):
        recorder = ShiftRecorder()
        start = self.series.index[48]
        self.assertTrue(recorder.shift(self.series, "z_surf_1", start, 0.5, "test"))
        self.assertTrue((self.series.iloc[:48] == 1.0).all())
        self.assertTrue((self.series.iloc[48:] == 1.5).all())
        self.assertEqual(len(recorder.records), 1)

    def test_shifts_before_dynamic_adjust_after_are_skipped(self):
        recorder = ShiftRecorder(self.series.index[100])
        self.assertFalse(recorder.shift(self.series, "z_surf_1", self.series.index[99], 0.5, "early"))
        self.assertTrue(recorder.shift(self.series, "z_surf_1", self.series.index[100], 0.5, "late"))
        self.assertTrue((self.series.iloc[:100] == 1.0).all())
        self.assertTrue((self.series.iloc[100:] == 1.5).all())
        self.assertEqual([r["reason"] for r in recorder.records], ["late"])

    def test_skipped_shift_just_before_dynamic_adjust_after_is_logged(self):
        marker = self.series.index[-1]
        recorder = ShiftRecorder(marker)
        logger_name = "pypromice.core.variables.surface_height"
        with self.assertLogs(logger_name, level="INFO") as logs:
            recorder.shift(self.series, "z_surf_2", marker - pd.Timedelta("2D"),
                           0.5, "recent")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("recent", logs.output[0])
        self.assertIn("check that it is in the adjustment file", logs.output[0])
        # an older one is only logged at debug level
        with self.assertLogs(logger_name, level="DEBUG") as logs:
            recorder.shift(self.series, "z_surf_2", marker - pd.Timedelta("100D"),
                           0.5, "old")
        self.assertEqual([r.levelname for r in logs.records], ["DEBUG"])
        self.assertTrue((self.series == 1.0).all())

    def test_shift_without_start_does_nothing(self):
        recorder = ShiftRecorder()
        self.assertFalse(recorder.shift(self.series, "z_surf_1", None, 0.5, "test"))
        self.assertTrue((self.series == 1.0).all())

    def test_non_finite_shift_is_not_recorded(self):
        recorder = ShiftRecorder()
        recorder.shift(self.series, "z_surf_1", self.series.index[0], np.nan, "test")
        self.assertEqual(len(recorder.records), 0)

    def test_frame_has_adjustment_file_format(self):
        recorder = ShiftRecorder()
        t0 = self.series.index[10]
        recorder.shift(self.series, "z_surf_2", t0, 0.12346, "first, with a comma")
        recorder.shift(self.series, "z_surf_2", t0, 0.1, "second # one")
        recorder.shift(self.series, "z_ice_surf", t0, 1e-6, "negligible")
        df = recorder.to_frame()

        self.assertEqual(list(df.columns), ADJUSTMENT_COLUMNS)
        # the two shifts at the same time are summed, the negligible one dropped
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual(row["variable"], "z_surf_2")
        self.assertEqual(row["adjust_function"], "add")
        self.assertAlmostEqual(row["adjust_value"], 0.2235)
        self.assertEqual(row["t0"], "2020-01-01T10:00:00+00:00")
        # no character that would break the csv when edited by hand
        self.assertNotIn(",", row["comment"])
        self.assertNotIn("#", row["comment"])

    def test_empty_frame_has_header(self):
        self.assertEqual(list(ShiftRecorder().to_frame().columns), ADJUSTMENT_COLUMNS)


def _write_adjustments(directory, station_id, rows, marker=None):
    """Write an adjustment file with the given rows and, optionally, the
    dynamic_adjust_after row at the time ``marker``."""
    if marker is not None:
        marker_row = pd.DataFrame(
            [[pd.Timestamp(marker, tz="UTC").isoformat(), "", "z_surf_combined",
              "dynamic_adjust_after", "", "reviewed", ""]],
            columns=ADJUSTMENT_COLUMNS)
        rows = pd.concat([rows.astype(object), marker_row], ignore_index=True)
    rows.to_csv(Path(directory) / f"{station_id}.csv", index=False)


def _adjust(df, directory, station_id="TST"):
    """Apply the adjustment file to a surface height dataframe, as in the pipeline."""
    ds = df.rename_axis("time").to_xarray()
    ds.attrs["station_id"] = station_id
    ds = adjustData(ds, directory, var_list=["z_surf_1", "z_surf_2", "z_ice_surf"])
    return ds.to_dataframe()[list(df.columns)]


class TestDynamicAdjustAfter(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    def _rows(self, *specs):
        return pd.DataFrame(
            [[t0, "", var, func, val, "", ""] for t0, var, func, val in specs],
            columns=ADJUSTMENT_COLUMNS)

    def test_reads_time_of_marker(self):
        _write_adjustments(self.dir, "TST", self._rows(
            ("2019-05-01T00:00:00+00:00", "z_surf_1", "add", 0.1)),
            marker="2021-01-01T12:00:00")
        self.assertEqual(get_dynamic_adjust_after(self.dir, "TST"),
                         pd.Timestamp("2021-01-01 12:00"))

    def test_none_without_marker_or_file(self):
        _write_adjustments(self.dir, "TST", self._rows(
            ("2019-05-01T00:00:00+00:00", "z_surf_1", "add", 0.1)))
        self.assertIsNone(get_dynamic_adjust_after(self.dir, "TST"))
        self.assertIsNone(get_dynamic_adjust_after(self.dir, "OTHER"))

    def test_latest_marker_is_used(self):
        rows = self._rows(
            ("2019-05-01T00:00:00+00:00", "z_surf_combined", "dynamic_adjust_after", ""),
            ("2021-05-01T00:00:00+00:00", "z_surf_combined", "dynamic_adjust_after", ""))
        _write_adjustments(self.dir, "TST", rows)
        self.assertEqual(get_dynamic_adjust_after(self.dir, "TST"),
                         pd.Timestamp("2021-05-01"))

    def test_adjust_data_ignores_marker(self):
        index = pd.date_range("2020-01-01", periods=48, freq="h")
        df = pd.DataFrame({"z_surf_1": 1.0, "z_surf_2": 1.0, "z_ice_surf": 1.0}, index=index)
        # a marker on a variable that exists must not be applied either
        rows = self._rows(
            ("2020-01-01T10:00:00+00:00", "z_surf_1", "add", 0.5),
            ("2020-01-01T20:00:00+00:00", "z_surf_1", "dynamic_adjust_after", ""))
        _write_adjustments(self.dir, "TST", rows)
        adjusted = _adjust(df, self.dir)
        self.assertTrue((adjusted["z_surf_1"].iloc[:10] == 1.0).all())
        self.assertTrue((adjusted["z_surf_1"].iloc[10:] == 1.5).all())


def _site_variants():
    base = _ablation_site("h")
    yield "ablation", base, "ablation"

    no_pt = base.copy()
    no_pt.loc["2019", "z_ice_surf"] = np.nan
    yield "ablation without PT in 2019", no_pt, "ablation"

    no_hs2 = base.copy()
    no_hs2.loc["2019-09-01":"2020-03-01", "z_surf_2"] = np.nan
    yield "ablation without hs2 in winter", no_hs2, "ablation"

    accumulation = base[["z_surf_1", "z_surf_2"]].copy()
    yield "accumulation", accumulation, "accumulation"


class TestAutomaticAdjustmentsOffline(unittest.TestCase):
    """The shifts made automatically, once in the adjustment file, replace the
    automatic procedure."""
    # offsets are written with 0.1 mm precision
    TOLERANCE = 2e-3

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dir = Path(self.tmp.name)

    # In the adjustment file the shifts apply to the raw series, before the
    # outlier filter and the interpolation of gaps: around a shift the step is
    # smoothed into a short ramp. Further than this from a shift, the
    # two are the same. The same goes for the values interpolated in the gap
    # of a series, when a shift falls in the gap.
    NEAR_SHIFT = pd.Timedelta("4D")
    # Before the outlier filter, the start of a gap is filled by interpolating
    # towards the first value after the gap, which already includes a later
    # shift when it comes from the file. The centered filter window (24 h)
    # then sees these values from the measured values at the edge of the gap.
    NEAR_GAP = "24h"

    def _assert_same(self, expected, actual, index, shift_times, measured=None):
        near = np.zeros(len(index), dtype=bool)
        for t in shift_times:
            near |= np.abs(index - t) < self.NEAR_SHIFT
        if measured is not None:
            near |= ~measured
        expected = np.asarray(expected, float)[~near]
        actual = np.asarray(actual, float)[~near]
        self.assertEqual(int((np.isnan(expected) != np.isnan(actual)).sum()), 0)
        # (z_ice_surf is all missing at accumulation sites)
        both = ~np.isnan(expected) & ~np.isnan(actual)
        if both.any():
            self.assertLess(np.abs(expected[both] - actual[both]).max(), self.TOLERANCE)

    def _assert_all_same(self, expected, actual, df, recorder):
        """Compare the outputs of combine_surface_height: z_surf_combined,
        z_ice_surf, z_surf_1_adj and z_surf_2_adj"""
        shift_times = [r["t0"] for r in recorder.records]
        # z_surf_2_adj where z_surf_2 is measured, away from its gaps
        away_from_gaps = (df["z_surf_2"].notnull().astype(float)
                          .rolling(self.NEAR_GAP, center=True).min() == 1)
        measured = [None, None, None, away_from_gaps.values]
        for e, a, m in zip(expected, actual, measured):
            self._assert_same(e, a, df.index, shift_times, m)

    def test_adjustment_file_reproduces_automatic_result(self):
        for name, df, site_type in _site_variants():
            with self.subTest(name):
                recorder = ShiftRecorder()
                expected = combine_surface_height(df.copy(), site_type, recorder=recorder)
                self.assertGreater(len(recorder.records), 0)

                # the adjustments written offline are in the file, up to the
                # end of the record
                end = df.index[-1] + pd.Timedelta("1h")
                _write_adjustments(self.dir, "TST", recorder.to_frame(), marker=end)
                adjusted = _adjust(df, self.dir)
                T = get_dynamic_adjust_after(self.dir, "TST")
                self.assertEqual(T, end)

                recorder_static = ShiftRecorder(T)
                actual = combine_surface_height(
                    adjusted, site_type, recorder=recorder_static)

                # nothing left to adjust automatically
                self.assertEqual(len(recorder_static.records), 0)
                self._assert_all_same(expected, actual, df, recorder)

    def test_automatic_adjustments_only_after_marker(self):
        _, df, site_type = next(iter(_site_variants()))
        recorder = ShiftRecorder()
        expected = combine_surface_height(df.copy(), site_type, recorder=recorder)
        rows = recorder.to_frame()

        # the adjustments before T are in the file, the others are left to
        # the automatic procedure
        T = pd.Timestamp("2019-09-30")
        before = rows.loc[pd.to_datetime(rows["t0"], utc=True).dt.tz_localize(None) < T]
        after = rows.drop(before.index)
        self.assertGreater(len(before), 0)
        self.assertGreater(len(after), 0)

        _write_adjustments(self.dir, "TST", before, marker=T)
        adjusted = _adjust(df, self.dir)
        recorder_partial = ShiftRecorder(get_dynamic_adjust_after(self.dir, "TST"))
        actual = combine_surface_height(adjusted, site_type, recorder=recorder_partial)

        # same result, and the shifts found after T are those of the full run
        self._assert_all_same(expected, actual, df, recorder)
        found = recorder_partial.to_frame()
        self.assertEqual(list(found["variable"]), list(after["variable"]))
        self.assertEqual(list(found["t0"]), list(after["t0"]))
        np.testing.assert_allclose(found["adjust_value"], after["adjust_value"],
                                   atol=self.TOLERANCE)

    def test_written_file_can_be_read_back_by_adjust_data(self):
        _, df, site_type = next(iter(_site_variants()))
        recorder = ShiftRecorder()
        combine_surface_height(df.copy(), site_type, recorder=recorder)
        path = self.dir / "TST.csv"
        recorder.write(path)

        written = pd.read_csv(path, comment="#", skipinitialspace=True)
        self.assertEqual(list(written.columns), ADJUSTMENT_COLUMNS)
        self.assertEqual(len(written), len(recorder.to_frame()))
        # and it is a valid adjustment file
        _adjust(df, self.dir)

    def test_written_file_ends_with_dynamic_adjust_after(self):
        _, df, site_type = next(iter(_site_variants()))
        recorder = ShiftRecorder()
        expected = combine_surface_height(df.copy(), site_type, recorder=recorder)
        end = df.index[-1] + pd.Timedelta("1h")
        path = self.dir / "TST.csv"
        recorder.write(path, dynamic_adjust_after=end)

        written = pd.read_csv(path, comment="#", skipinitialspace=True)
        self.assertEqual(list(written.columns), ADJUSTMENT_COLUMNS)
        self.assertEqual(len(written), len(recorder.to_frame()) + 1)
        self.assertTrue((written["adjust_function"].iloc[:-1] == "add").all())
        last = written.iloc[-1]
        self.assertEqual(last["adjust_function"], "dynamic_adjust_after")
        self.assertEqual(get_dynamic_adjust_after(self.dir, "TST"), end)

        # as it is, the file replaces the automatic alignment of the record
        T = get_dynamic_adjust_after(self.dir, "TST")
        recorder_static = ShiftRecorder(T)
        actual = combine_surface_height(
            _adjust(df, self.dir), site_type, recorder=recorder_static)
        self.assertEqual(len(recorder_static.records), 0)
        self._assert_all_same(expected, actual, df, recorder)

    def test_written_file_without_shifts_has_only_dynamic_adjust_after(self):
        path = self.dir / "TST.csv"
        ShiftRecorder().write(path, dynamic_adjust_after=pd.Timestamp("2020-01-02"))
        written = pd.read_csv(path)
        self.assertEqual(list(written["adjust_function"]), ["dynamic_adjust_after"])
        self.assertEqual(get_dynamic_adjust_after(self.dir, "TST"),
                         pd.Timestamp("2020-01-02"))


if __name__ == "__main__":
    unittest.main()
