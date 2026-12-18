# __all__ = ["adjust", "include_uncorrected_values"]

from pathlib import Path

import pandas as pd
import numpy as np
import xarray as xr
from sklearn.linear_model import LinearRegression
from pypromice.core.qc.github_data_issues import (
    adjustData,
    get_dynamic_adjust_after,
)
import logging
logger = logging.getLogger(__name__)

ADJUSTMENT_COLUMNS = ["t0", "t1", "variable", "adjust_function",
                      "adjust_value", "comment", "URL_graphic"]

# skipped shifts dated less than this before dynamic_adjust_after are logged
# at info level (the others at debug level)
SKIPPED_SHIFT_LOG_WINDOW = "60D"

class ShiftRecorder:
    """Applies and records the constant shifts of the automatic alignment.

    Each shift adds a constant to a surface height series from a given time
    onward, which is what an ``add`` row of the adjustment files does. The
    shifts are therefore recorded as such rows, to be reviewed and added to
    the adjustment file of the station in PROMICE-AWS-data-issues.

    Parameters
    ----------
    dynamic_adjust_after : pandas.Timestamp, optional
        Time up to which the adjustments are expected to be in the adjustment
        files (see ``dynamic_adjust_after`` in PROMICE-AWS-data-issues). The
        shifts starting before it are not applied. All shifts are applied if
        None.
    """
    def __init__(self, dynamic_adjust_after=None):
        self.dynamic_adjust_after = (None if dynamic_adjust_after is None
                                     else pd.Timestamp(dynamic_adjust_after))
        self.records = []

    def shift(self, series, variable, start, delta, reason):
        """Add ``delta`` to ``series`` (in place) from ``start`` onward.

        ``variable`` is the name of the variable in the adjustment files.
        Returns True if the shift was applied.
        """
        if start is None:
            return False
        start = pd.Timestamp(start)
        if self.dynamic_adjust_after is not None and start < self.dynamic_adjust_after:
            # expected in the adjustment file. A shift dated shortly before
            # dynamic_adjust_after may only have appeared with the data that
            # came after the review, in which case it is not in the file
            msg = (f"{variable}: {delta:+.3f} m from {start} not applied "
                   f"({reason}), before dynamic_adjust_after "
                   f"{self.dynamic_adjust_after}")
            if self.dynamic_adjust_after - start < pd.Timedelta(SKIPPED_SHIFT_LOG_WINDOW):
                logger.info(msg + ": check that it is in the adjustment file")
            else:
                logger.debug(msg)
            return False
        series.loc[start:] = series.loc[start:] + delta
        if np.isfinite(delta):
            self.records.append(dict(t0=start, variable=variable,
                                     adjust_value=float(delta), reason=reason))
        else:
            logger.warning(f"{variable}: shift from {start} is not finite ({reason})")
        return True

    def to_frame(self, decimals=4):
        """Recorded shifts as the rows of an adjustment file.

        Shifts of a same variable starting at the same time are summed, and
        those that are zero once rounded are dropped.
        """
        if len(self.records) == 0:
            return pd.DataFrame(columns=ADJUSTMENT_COLUMNS)
        df = pd.DataFrame(self.records)
        # commas and # would break the csv files when they are edited by hand
        df["reason"] = df["reason"].str.replace(",", ";").str.replace("#", "")
        df = (df.groupby(["variable", "t0"], sort=True)
                .agg(adjust_value=("adjust_value", "sum"),
                     reason=("reason", "; ".join))
                .reset_index())
        df["adjust_value"] = df["adjust_value"].round(decimals)
        df = df.loc[df["adjust_value"] != 0, :]
        df["t0"] = df["t0"].dt.tz_localize("UTC").map(lambda t: t.isoformat())
        df["t1"] = ""
        df["adjust_function"] = "add"
        df["comment"] = "auto: " + df["reason"]
        df["URL_graphic"] = ""
        return df[ADJUSTMENT_COLUMNS].reset_index(drop=True)

    def write(self, path, dynamic_adjust_after=None):
        """Write the recorded shifts to ``path`` in the adjustment file format.

        If ``dynamic_adjust_after`` is given, the file ends with the
        ``dynamic_adjust_after`` row at that time: once the shifts are in the
        adjustment file of the station, they replace the automatic alignment
        up to that time.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        df = self.to_frame()
        if dynamic_adjust_after is not None:
            marker = pd.DataFrame(
                [[pd.Timestamp(dynamic_adjust_after).tz_localize("UTC").isoformat(),
                  "", "z_surf_combined", "dynamic_adjust_after", "",
                  "auto: shifts above reviewed up to here; automatic after", ""]],
                columns=ADJUSTMENT_COLUMNS)
            df = marker if df.empty else pd.concat(
                [df.astype(object), marker], ignore_index=True)
        df.to_csv(path, index=False)
        logger.info(f"Surface height adjustments written to {path}")

def _interpolate_within(series, max_gap):
    """Time interpolation limited in time, valid for irregular time steps.

    Gaps are linearly interpolated (in time) but only up to ``max_gap`` after
    the last valid sample, e.g. ``"3D"``. Unlike ``Series.interpolate(limit=n)``
    the limit does not depend on how many rows there are in a given period.
    """
    max_gap = pd.Timedelta(max_gap)
    filled = series.interpolate(method="time")
    t = series.index.to_series()
    since_valid = t - t.where(series.notnull()).ffill()
    return filled.where(series.notnull() | ~(since_valid > max_gap))

def _window(series, t, before, after):
    """Samples of ``series`` within ``t - before <= time < t + after``."""
    t = pd.Timestamp(t)
    return series[(series.index >= t - pd.Timedelta(before))
                  & (series.index < t + pd.Timedelta(after))]

def _start_before_use(t, unused, margin="3D"):
    """Earliest time, at most ``margin`` before ``t``, from which ``unused``
    is True up to ``t`` (``t`` itself if ``unused`` is False at ``t``).

    ``unused`` (boolean series) tells when a series is not used in
    z_surf_combined, e.g. z_surf_1 during the ablation period. Starting a
    shift there instead of at ``t`` does not change z_surf_combined, but keeps
    out of it the short ramps that the outlier filter and the gap filling make
    around the step when the shift is applied from the adjustment file.
    """
    t = pd.Timestamp(t)
    s = unused[(unused.index >= t - pd.Timedelta(margin)) & (unused.index <= t)]
    if len(s) == 0 or not s.iloc[-1]:
        return t
    used = s.index[~s.values]
    return s.index[0] if len(used) == 0 else s.index[s.index > used[-1]][0]

def _remove_spikes(series, window="7D", max_deviation=1):
    """Remove the values more than ``max_deviation`` away from the median of
    the ``window`` around them."""
    median = series.rolling(window, center=True, min_periods=1).median()
    return series.where(~((series - median).abs() > max_deviation))

def _gaps(series, min_gap):
    """Gaps of ``series`` longer than ``min_gap`` that follow valid data, as
    ``(t0, t1)``: last valid time before the gap and first valid time after
    it (None if the series does not come back)."""
    min_gap = pd.Timedelta(min_gap)
    valid = series.dropna().index
    if len(valid) == 0:
        return []
    dt = valid.to_series().diff()
    gaps = [(valid[i - 1], valid[i]) for i in np.flatnonzero(dt.values > min_gap)]
    if series.index[-1] - valid[-1] > min_gap:
        gaps.append((valid[-1], None))
    return gaps

def _fill_from_stake(z, stake, min_gap="3D", months=None, within=None,
                     reanchor=False, stop_month=None, max_step=None):
    """Fill the gaps of the ice surface height ``z`` (pressure transducer)
    with the surface height of the stake ``stake``.

    Only the gaps longer than ``min_gap`` that follow valid data are filled
    (shorter ones are interpolated elsewhere). The stake is shifted to continue
    ``z`` where the gap starts (medians over one day). If ``z`` comes back
    after the gap:

    - ``reanchor=False``: the difference with the stake at the return is
      distributed linearly over the gap, so that the filled series joins
      ``z`` on both sides and keeps its overall ablation;
    - ``reanchor=True``: ``z`` is shifted from its return onward to continue
      the stake, the step at the return of the sensor is then not seen as melt.

    If the stake only starts within the gap and ``z`` comes back
    (``reanchor=False``), the stake is joined to ``z`` at its return only,
    and the part of the gap before the stake is left empty.

    Parameters
    ----------
    z, stake : pandas.Series
        On the same DatetimeIndex.
    months : iterable of int, optional
        Only the gaps starting in these months are filled.
    within : pandas.Series of bool, optional
        Only these times are filled, and only the gaps starting there, up to
        the end of the period (of True values) where the gap starts. A
        return of ``z`` after it is ignored.
    stop_month : int, optional
        The filling stops at the start of this month of the year the gap
        starts (e.g. 11: the stake is not used for the next melt season).
    max_step : float, optional
        If given, within the gap a larger change of the stake within 3 days
        is a step (e.g. re-drilled stake), not melt: it is removed. Not
        used by default: the noise of hourly stake data makes it fragile and
        the re-drilled stakes are corrected in the adjustment files.

    Returns
    -------
    pandas.Series
    """
    out = z.copy()
    day = pd.Timedelta("1D")
    for t0, t1 in _gaps(z, min_gap):
        if months is not None and t0.month not in months:
            continue
        if within is not None and not within.loc[t0]:
            continue
        if within is not None and t1 is not None and not within.loc[t1]:
            # z only comes back after the period: not joined
            t1 = None
        end = t1 if t1 is not None else z.index[-1] + pd.Timedelta("1ns")
        if stop_month is not None:
            end = min(end, pd.Timestamp(year=t0.year, month=stop_month, day=1))
        if within is not None:
            # only up to the end of the period where the gap starts
            after = within[within.index > t0]
            outside = after.index[~after.values]
            if len(outside) > 0 and outside[0] < end:
                end = outside[0]
                t1 = None
        inside = (z.index > t0) & (z.index < end)
        if within is not None:
            inside &= within.values
        ref = stake[inside]
        if ref.notnull().sum() == 0:
            continue
        if max_step is not None:
            valid = ref.dropna()
            change = valid.diff().fillna(0.0)
            since_previous = valid.index.to_series().diff()
            change = change.mask((change.abs() > max_step)
                                 & (since_previous <= pd.Timedelta("3D")), 0.0)
            ref = (valid.iloc[0] + change.cumsum()).reindex(ref.index)
        before = stake[(stake.index > t0 - day) & (stake.index <= t0)].median()
        if not np.isfinite(before) and t1 is not None and not reanchor:
            # the stake starts within the gap: it is joined to the return of
            # z only, the part of the gap before it is interpolated elsewhere
            end_ref = ref.dropna()
            off1 = (out[(out.index >= t1) & (out.index < t1 + day)].median()
                    - end_ref[end_ref.index >= end_ref.index[-1] - day].median())
            if np.isfinite(off1):
                out[inside] = _interpolate_within(ref + off1, "3D").values
            continue
        if not np.isfinite(before):
            start_ref = ref.dropna()
            before = start_ref[start_ref.index <= start_ref.index[0] + day].median()
        off0 = out[(out.index > t0 - day) & (out.index <= t0)].median() - before
        if not np.isfinite(off0):
            continue
        fill = ref + off0
        if t1 is not None and not reanchor:
            # the stake at the end of the gap (not across the return of z)
            end_ref = ref.dropna()
            off1 = (out[(out.index >= t1) & (out.index < t1 + day)].median()
                    - end_ref[end_ref.index >= end_ref.index[-1] - day].median())
            if np.isfinite(off1):
                frac = (ref.index - t0) / (t1 - t0)
                fill = fill + (off1 - off0) * np.asarray(frac, dtype=float)
        fill = _interpolate_within(fill, "3D")
        out[inside] = fill.values
        filled = fill.dropna()
        if reanchor and t1 is not None and len(filled) > 0 \
                and t1 - filled.index[-1] <= pd.Timedelta("3D"):
            before = filled[filled.index >= filled.index[-1] - day].median()
            after = out[(out.index >= t1) & (out.index < t1 + day)].median()
            if np.isfinite(after):
                out[out.index >= t1] += before - after
    return out

def _in_short_gap(series, max_gap):
    """True where ``series`` is valid or in a gap of at most ``max_gap``
    between two valid values."""
    t = series.index.to_series()
    valid_t = t.where(series.notnull())
    gap = valid_t.bfill() - valid_t.ffill()
    return series.notnull() | (gap <= pd.Timedelta(max_gap))

def _align_after_gaps(hs1, hs2, t_from, t_to, in_ablation, recorder,
                      min_gap="7D"):
    """Outside the ablation periods z_surf_combined is the mean of hs1 and
    hs2. When one of them comes back after a gap longer than ``min_gap``
    (e.g. re-installed at another height), it is shifted to the other one
    (median of their difference over the 3 days after its return), so that
    the mean does not jump. When both come back together (e.g. station
    off), hs2 is shifted to hs1. Only returns between ``t_from`` (excluded)
    and ``t_to`` (included) are considered, so that the shifts are made in
    chronological order with the other alignment shifts."""
    day = pd.Timedelta("1D")
    for a, b, name_a, name_b in [(hs2, hs1, "z_surf_2", "z_surf_1"),
                                 (hs1, hs2, "z_surf_1", "z_surf_2")]:
        for t0, t1 in _gaps(a, min_gap):
            if t1 is None or not (t_from < t1 <= t_to) or in_ablation[t1]:
                continue
            # both came back together: only hs2 is shifted
            if name_a == "z_surf_1" and b[t1 - day:t1].isnull().all():
                continue
            d = (b - a)[t1:t1 + 3 * day].dropna()
            if len(d) > 0:
                logger.debug(f"adjusting {name_a} to {name_b} after a gap")
                recorder.shift(a, name_a, t1, float(d.median()),
                               f"{t1.year} {name_a} to {name_b} after a gap")

def _first(series, duration):
    """Samples of ``series`` within ``duration`` of its first timestamp."""
    if len(series) == 0:
        return series
    return series[series.index < series.index[0] + pd.Timedelta(duration)]

def process_surface_height(ds, data_adjustments_dir, station_config={},
                           adjustments_out=False):
    """
    Process surface height data for different site types and create
    surface height variables.

    The series are aligned to each other automatically (see
    ``combine_surface_height``). If the adjustment file of the station has a
    ``dynamic_adjust_after`` row, only the alignments starting at or after its
    time are applied, the earlier ones being expected in the adjustment file.

    Parameters
    ----------
    ds : xarray.Dataset
        The dataset containing various measurements and attributes including
        'site_type' which determines the type of site (e.g., 'ablation',
        'accumulation', 'bedrock') and other relevant data variables such as
        'z_boom_u', 'z_stake', 'z_pt_cor', etc.
    adjustments_out : str or pathlib.Path or False, optional
        If a path, the alignments applied automatically are written to this
        csv file as ``add`` rows of the adjustment file format, ready to be
        reviewed and added to the adjustment file of the station. The file
        ends with a ``dynamic_adjust_after`` row just after the last time of
        the record: with the rows added, the data up to that time no longer
        depends on the automatic alignment. Nothing is
        written by default (False).

    Returns
    -------
    xarray.Dataset
        The dataset with additional processed surface height variables:
        'z_surf_1', 'z_surf_2', 'z_ice_surf', 'z_surf_combined', 'snow_height',
        and possibly depth variables derived from temperature measurements.
    """
    # Initialize surface height variables with NaNs
    ds['z_surf_1'] = ('time', ds['z_boom_u'].data * np.nan)
    ds['z_surf_2'] = ('time', ds['z_boom_u'].data * np.nan)

    z_boom_best_u = ds["z_boom_cor_u"]
    # z_boom_best_u = station_boom_height.include_uncorrected_values(
    #                             ds["z_boom_u"],
    #                             ds["z_boom_cor_u"],
    #                             ds["t_l"] if "t_l" in ds.data_vars else None,
    #                             ds["t_rad"] if "t_rad" in ds.data_vars else None)



    if 'z_stake' in ds.data_vars and ds.z_stake.notnull().any():
        # Calculate stake boom height correction with uncorrected values where needed
        z_stake_best = ds["z_stake_cor"]
        # z_stake_best = station_boom_height.include_uncorrected_values(
        #                             ds["z_stake"],
        #                             ds["z_stake_cor"],
        #                             ds["t_l"] if "t_l" in ds.data_vars else None,
        #                             ds["t_rad"] if "t_rad" in ds.data_vars else None)

    if ds.attrs['site_type'] == 'ablation':
        # Calculate surface heights for ablation sites
        ds['z_surf_1'] = 2.6 - z_boom_best_u
        if ds.z_stake.notnull().any():
            first_valid_index = ds.time.where((z_stake_best + z_boom_best_u).notnull(), drop=True).data[0]
            ds['z_surf_2'] = ds.z_surf_1.sel(time=first_valid_index) + z_stake_best.sel(time=first_valid_index) - z_stake_best

        # Use corrected point data if available
        if 'z_pt_cor' in ds.data_vars:
            ds['z_ice_surf'] = ('time', ds['z_pt_cor'].data)

    else:
        # Calculate surface heights for other site types
        first_valid_index = ds.time.where(z_boom_best_u.notnull(), drop=True).data[0]
        ds['z_surf_1'] = z_boom_best_u.sel(time=first_valid_index) - z_boom_best_u

        if 'z_stake' in ds.data_vars and ds.z_stake.notnull().any():
            first_valid_index = ds.time.where(z_stake_best.notnull(), drop=True).data[0]
            ds['z_surf_2'] = z_stake_best.sel(time=first_valid_index) - z_stake_best

        if 'z_boom_l' in ds.data_vars:

            # Calculate lower boom height correction with uncorrected values where needed
            z_boom_best_l = ds["z_boom_cor_l"]
            # z_boom_best_l = station_boom_height.include_uncorrected_values(
            #                             ds["z_boom_l"],
            #                             ds["z_boom_cor_l"],
            #                             ds["t_u"] if "t_u" in ds.data_vars else None,
            #                             ds["t_rad"] if "t_rad" in ds.data_vars else None)

            # need a combine first because KAN_U switches from having a z_stake_best
            # to having a z_boom_best_l
            first_valid_index = ds.time.where(z_boom_best_l.notnull(), drop=True).data[0]
            ds['z_surf_2'] = ds['z_surf_2'].combine_first(
                z_boom_best_l.sel(time=first_valid_index) - z_boom_best_l)

    # z_surf_1 with the corrections of the sensor but without the "auto:" rows,
    # which align it to the other series: the snow depth during ablation is read
    # from it, so that it does not depend on how the alignment was done
    # The same goes for the dating of the ablation periods, from z_ice_surf and
    # z_surf_2: the "auto:" rows are dated from the ablation periods
    sensor_vars = [v for v in ['z_surf_1', 'z_surf_2', 'z_ice_surf'] if v in ds.data_vars]
    sensor = adjustData(ds[sensor_vars], data_adjustments_dir,
                        var_list=sensor_vars, skip_comment='auto:')
    z_surf_1_sensor = sensor['z_surf_1']

    # Adjust data for the created surface height variables
    ds = adjustData(ds, data_adjustments_dir, var_list=['z_surf_1', 'z_surf_2', 'z_ice_surf'])

    # Convert to dataframe and combine surface height variables
    df_in = ds[[v for v in ['z_surf_1', 'z_surf_2', 'z_ice_surf'] if v in ds.data_vars]].to_dataframe()

    df_in['z_surf_1_sensor'] = z_surf_1_sensor.to_series()
    for v in ['z_surf_2', 'z_ice_surf']:
        if v in sensor_vars:
            df_in[v + '_sensor'] = sensor[v].to_series()

    # where z_ice_surf (z_pt_cor) has data: combine_surface_height only returns
    # it within the ablation periods, but the post-processing needs to know
    # where it was available at all
    z_available = (xr.DataArray(df_in['z_ice_surf'].notnull().values,
                                dims='time', coords={'time': ds.time})
                   if 'z_ice_surf' in df_in else None)

    dynamic_adjust_after = get_dynamic_adjust_after(
        data_adjustments_dir, ds.attrs['station_id'])
    if dynamic_adjust_after is not None:
        logger.info(f'-> automatic alignment only from {dynamic_adjust_after}')
    recorder = ShiftRecorder(dynamic_adjust_after)

    (ds['z_surf_combined'], ds['z_ice_surf'],
     ds['z_surf_1_adj'], ds['z_surf_2_adj']) = combine_surface_height(
         df_in, ds.attrs['site_type'], recorder=recorder)

    if adjustments_out:
        # the shifts cover the whole record: the automatic alignment is only
        # needed for the data that will come after
        step = df_in.index.to_series().diff().median()
        end_of_record = df_in.index[-1] + (step if pd.notnull(step) else pd.Timedelta(0))
        recorder.write(adjustments_out, dynamic_adjust_after=end_of_record)


    if ds.attrs['site_type'] == 'ablation':
        # post processing of ice surface height (rolling median smoothing + gap-fill)
        if z_available is not None:
            # the gaps of the pressure transducer filled within the ablation
            # periods (from the stake or interpolated) are kept
            z_available = z_available | ds['z_ice_surf'].notnull()
        z_ice_surf = post_processing_z_ice_surf(
            ds['z_ice_surf'], ds['z_surf_combined'], ds['z_surf_2_adj'],
            z_available=z_available
        )
        ds['z_ice_surf'] = ('time', z_ice_surf.values)

        # where there is no ice surface (no pressure transducer and no stake),
        # z_surf_combined is kept rather than set to NaN; where z_surf_combined
        # is missing (no sensor measuring) it stays missing: it does not fall
        # back to the ice surface
        ds['z_surf_combined'] = xr.where(ds['z_ice_surf'].notnull(),
                                         np.maximum(ds['z_surf_combined'], ds['z_ice_surf']),
                                         ds['z_surf_combined'], keep_attrs=True)
        ds['snow_height'] = np.maximum(0, ds['z_surf_combined'] - ds['z_ice_surf'])
        ds['z_ice_surf'] = ds['z_ice_surf'].where(ds.snow_height.notnull())
    elif ds.attrs['site_type'] in ['accumulation', 'bedrock']:
        # Handle accumulation and bedrock site types
        ds['z_ice_surf'] = ('time', ds['z_surf_1'].data * np.nan)
        ds['snow_height'] = ds['z_surf_combined']
    else:
        # Log info for other site types
        logger.info('other site type')

    return ds



def find_ablation_periods(df, threshold_ablation, min_period="2D",
                       max_gap="60D", shift_threshold=3,
                       smooth_window="14D", interp_limit=72, tolerance=0.05,
                       z_surf_2=None):
    """Find ice-ablation periods from pressure-transducer surface height.

    Spurious step changes in ``z_ice_surf`` are removed before the time series
    is interpolated and smoothed. Ablation is initially detected from the
    derivative of the smoothed surface height. The beginning and end of each
    ablation season are then taken from the surface height itself: the season
    ends when it first gets within ``tolerance`` of its lowest level of the
    season, and starts when it last was within ``tolerance`` of its highest
    level before that.

    Args:
        df (pd.DataFrame): DataFrame containing ``z_ice_surf`` and a
            DatetimeIndex.
        threshold_ablation (float): Threshold applied to the hourly change in
            smoothed surface height to identify ablation.
        min_period (str, optional): Minimum duration of an ablation period.
            Defaults to ``"2D"``.
        max_gap (str, optional): Maximum gap between ablation periods that is
            filled. Defaults to ``"60D"``.
        shift_threshold (float, optional): Surface-height step larger than
            this value is considered spurious and removed. Defaults to 3 m.
        smooth_window (str, optional): Window used for each of the two
            centered smoothing operations. Defaults to ``"14D"``.
        interp_limit (int, optional): Maximum number of consecutive hourly
            values to interpolate. Defaults to 72.
        tolerance (float, optional): Ice melt that is not distinguished from
            the noise of the pressure transducer, used to date the beginning
            and end of the ablation season. Defaults to 0.05 m.
        z_surf_2 (pd.Series, optional): Surface height from the stake, on
            the index of ``df``. When the pressure transducer stops for more
            than 3 days between June and September, the stake continues it
            (see ``_fill_from_stake``, with the return of the transducer
            shifted to the stake), so that the end of the season is dated
            from when the stake stops going down.

    Returns:
        tuple: ``(ind_ablation, smoothed_PT, diff_series, ddiff_series,
        z_corrected)``. ``ind_ablation`` is on the index of ``df``, the
        others are hourly series.

    """
    # the detection works on an hourly grid so that it does not depend on the
    # time step of df (10 min, hourly, irregular)
    z = df["z_ice_surf"].resample("h").mean()

    # remove spikes: the season is dated from its lowest level, and what is left
    # of a spike after the step removal below would shift that level
    z = _remove_spikes(z)

    # the stake takes over when the pressure transducer stops during the melt
    if z_surf_2 is not None and z_surf_2.notnull().any():
        z = _fill_from_stake(z, z_surf_2.resample("h").mean().reindex(z.index),
                             months=(6, 7, 8, 9), reanchor=True, stop_month=11)

    # remove spurious shifts in z_ice_surf
    # differences are taken between consecutive valid samples, not consecutive
    # hours: with sparse data (e.g. 6-hourly transmissions) z.diff() is NaN
    # everywhere, which flattened z_corrected and hid the whole ablation season
    dz = z.dropna().diff().reindex(z.index)
    dz_clean = dz.mask(dz.abs() > shift_threshold, 0)

    first = z.first_valid_index()
    if first is None:
        # no valid z_ice_surf (z_pt) values at all: nothing to correct,
        # keep the all-NaN series instead of crashing on z.loc[None]
        z_corrected = z
    else:
        z_corrected = z.loc[first] + dz_clean.loc[first:].fillna(0).cumsum()
        z_corrected = z_corrected.reindex(z.index)

    # smoothing
    hourly_interp = z_corrected.interpolate(limit=interp_limit)
    once_smoothed = hourly_interp.rolling(
        smooth_window, center=True, min_periods=1
    ).mean()
    smoothed_PT = once_smoothed.rolling(
        smooth_window, center=True, min_periods=1
    ).mean()

    # first and second derivatives
    diff_series = (smoothed_PT.shift(-1) - smoothed_PT.shift(1)) / 2
    ddiff_series = (diff_series.shift(-1) - diff_series.shift(1)) / 2

    # initial ablation detection
    ind_ablation = (
        (diff_series.values < threshold_ablation) &
        np.isin(diff_series.index.month, [6, 7, 8, 9]) &
        ~np.isnan(smoothed_PT.values)
    )

    # reindex back to df
    ind_ablation = (
        pd.Series(ind_ablation, index=diff_series.index)
        .reindex(df.index, method="ffill")
        .fillna(False)
        .to_numpy(dtype=bool, copy=True)
    )

    # remove short spurious ablation periods
    idx = np.argwhere(
        np.diff(np.r_[False, ind_ablation, False])
    ).reshape(-1, 2)
    idx[:, 1] -= 1

    for start, end in idx:
        if df.index[end] - df.index[start] < pd.Timedelta(min_period):
            ind_ablation[start:end + 1] = False

    # fill small gaps in the ice ablation periods
    idx = np.argwhere(
        np.diff(np.r_[False, ind_ablation, False])
    ).reshape(-1, 2)
    idx[:, 1] -= 1

    for i in range(len(idx) - 1):
        if (df.index[idx[i + 1, 0]] - df.index[idx[i, 1]]
                < pd.Timedelta(max_gap)):
            ind_ablation[idx[i, 1] + 1:idx[i + 1, 0]] = True

    # redefine start and end from the ice surface height
    idx = np.argwhere(
        np.diff(np.r_[False, ind_ablation, False])
    ).reshape(-1, 2)
    idx[:, 1] -= 1

    level = hourly_interp.rolling("3D", center=True, min_periods=1).median()
    # z_corrected holds the last value through the gaps: only measured periods
    level = level.where(z.interpolate(limit=interp_limit).notnull())
    refined = np.zeros_like(ind_ablation)

    for start, end in idx:
        # the detection is restricted to June-September: the melt can start
        # some weeks before
        season = level.loc[
            df.index[start] - pd.Timedelta("30D"):
            df.index[end] + pd.Timedelta("30D")
        ].dropna()

        if season.empty:
            refined[start:end + 1] = True
            continue

        # the melt that comes after end_date is within the noise
        end_date = season.index[season.values <= season.min() + tolerance][0]
        # and so is the melt that came before start_date
        before = season.loc[:end_date]
        start_date = before.index[before.values >= before.cummax().values - tolerance][-1]
        # the data come back (after a gap) during the melt: the season starts
        # with them, the first days can not be dated from the melt
        first = before.index[0]
        after_gap = level.loc[first - pd.Timedelta("3D"):first].dropna().index[0] == first
        if after_gap and start_date - first < pd.Timedelta("7D") \
                and before.loc[start_date:].iloc[-1] < before.iloc[0] - tolerance:
            start_date = first

        if end_date - start_date < pd.Timedelta(min_period):
            # the whole drop is a single step: not enough to date the season
            refined[start:end + 1] = True
        else:
            refined |= (df.index >= start_date) & (df.index <= end_date)

    return refined, smoothed_PT, diff_series, ddiff_series, z_corrected

def estimate_ablation_period_by_year(df, ind_ablation):
    """Estimate the beginning and end of the ablation period for each year.

    For each year, the function identifies the first and last timestamp flagged
    as ablation. If ``z_ice_surf_adj`` is entirely missing during June, July,
    and August, the full JJA period is used as the ablation season instead.

    Args:
        df (pd.DataFrame): DataFrame with a DatetimeIndex and a
            ``z_ice_surf_adj`` column.
        ind_ablation (np.ndarray): Boolean array indicating ablation timestamps.

    Returns:
        tuple: ``(ind_ablation, years, ind_start, ind_end)``, where
        ``ind_start`` and ``ind_end`` contain the dataframe indices of the first
        and last ablation timestamps for each year. Years without an estimated
        ablation season are assigned ``-999``.

    """
    years = df.index.year.unique().values
    ind_start = years.copy()
    ind_end = years.copy()

    logger.debug('-> estimating ablation period for each year')

    for i, y in enumerate(years):
        # for each year
        ind_yr = df.index.year.values == y
        ind_abl_yr = np.logical_and(ind_yr, ind_ablation)

        if df.loc[
                np.logical_and(ind_yr, df.index.month.isin([6, 7, 8])),
                "z_ice_surf_adj"].isnull().all():

            ind_abl_yr = np.logical_and(
                ind_yr,
                df.index.month.isin([6, 7, 8])
            )
            ind_ablation[ind_yr] = ind_abl_yr[ind_yr]
            logger.debug(str(y) + ' no z_ice_surf, just using JJA')

        else:
            logger.debug(str(y) + ' derived from z_ice_surf')

        if np.any(ind_abl_yr):
            # if there are some ablation flagged for that year
            # then find begining and end
            ind_start[i] = np.argwhere(ind_abl_yr)[0][0]
            ind_end[i] = np.argwhere(ind_abl_yr)[-1][0]

        else:
            logger.debug(str(y) + ' could not estimate ablation season')
            # otherwise left as nan
            ind_start[i] = -999
            ind_end[i] = -999

    return ind_ablation, years, ind_start, ind_end

def align_surface_heights(hs1, hs2, z, recorder=None):
    """Align surface-height time series to a common relative reference.

    The surface-height series are shifted so that they are expressed relative
    to the beginning of the record. The pressure-transducer series is aligned
    either from its first-week mean, from the surface-height record when it was
    installed later, or from a fitted linear trend when needed.

    Args:
        hs1 (pd.Series): Primary surface-height time series.
        hs2 (pd.Series): Secondary surface-height time series.
        z (pd.Series): Pressure-transducer-derived ice surface height.
        recorder (ShiftRecorder, optional): Applies and records the shifts.

    Returns:
        tuple: Adjusted ``(hs1, hs2, z)`` series.

    """
    if recorder is None:
        recorder = ShiftRecorder()
    hs1, hs2, z = hs1.copy(), hs2.copy(), z.copy()

    # the surface heights are adjusted so that they start at 0
    if any(~np.isnan(_first(hs2, "7D"))):
        recorder.shift(hs2, "z_surf_2", hs2.first_valid_index(),
                       -_first(hs2, "7D").mean(),
                       "z_surf_2 relative to its first week")

    if any(~np.isnan(_first(hs2, "7D"))) & any(~np.isnan(_first(hs1, "7D"))):
        recorder.shift(hs2, "z_surf_2", hs2.first_valid_index(),
                       _first(hs1, "7D").mean() - _first(hs2, "7D").mean(),
                       "z_surf_2 to z_surf_1 in the first week")

    if any(~np.isnan(_first(z, "7D"))):
        # expressing ice surface height relative to its mean value in the
        # first week of the record
        recorder.shift(z, "z_ice_surf", z.first_valid_index(),
                       -_first(z, "7D").mean(),
                       "z_ice_surf relative to its first week")

    elif z.notnull().any():
        # if there is no data in the first week but that there are some
        # PT data afterwards
        if ((z.first_valid_index() - hs1.first_valid_index()) < pd.to_timedelta('251D')) & \
           ((z.first_valid_index() - hs1.first_valid_index()) > pd.to_timedelta('0H')):

            # if the pressure transducer is installed the year after then
            # we use the mean surface height 1 on its first week as a 0
            # for the ice height
            recorder.shift(
                z, "z_ice_surf", z.first_valid_index(),
                - z.loc[
                    z.first_valid_index():
                    (z.first_valid_index() + pd.to_timedelta('14D'))
                ].mean()
                + hs1.loc[
                    hs1.first_valid_index():
                    (hs1.first_valid_index() + pd.to_timedelta('7D'))
                ].mean(),
                "z_ice_surf to z_surf_1 when installed later")

        elif (z.last_valid_index() - z.first_valid_index()) > pd.to_timedelta('200D'):
            # if there is more than a year (actually 251 days) between the
            # initiation of the AWS and the installation of the pressure transducer
            # we remove the intercept in the pressure transducer data.
            # Removing the intercept
            # means that we consider the ice surface height at 0 when the AWS
            # is installed, and not when the pressure transducer is installed.
            Y = z.values.reshape(-1, 1)
            X = z.iloc[~np.isnan(Y)].index.astype(np.int64).values.reshape(-1, 1)
            Y = Y[~np.isnan(Y)]

            linear_regressor = LinearRegression()
            linear_regressor.fit(X, Y)

            Y_pred = linear_regressor.predict(
                z.index.astype(np.int64).values.reshape(-1, 1)
            )

            recorder.shift(z, "z_ice_surf", z.first_valid_index(),
                           -float(np.ravel(Y_pred)[0]),
                           "z_ice_surf intercept removed")

    return hs1, hs2, z

def _align_to_ice_at_end(hs, name, y, ice_end, t_end, t_next, z, unused,
                         half_window, recorder):
    """Shift ``hs`` to the ice surface ``ice_end`` at the end ``t_end`` of
    an ablation period: from its level on the last day of the period, or if it
    does not measure then, on its first day within the following 30 days.
    Otherwise it is shifted to the pressure transducer around the start
    ``t_next`` of the next ablation period (+/- ``half_window``)."""
    day = pd.Timedelta("1D")
    level = _window(hs, t_end, "1D", "0D").dropna()
    if len(level) == 0:
        after = _window(hs, t_end, "0D", "30D").dropna()
        if len(after) > 0:
            level = after[:after.index[0] + day]
    if len(level) > 0:
        recorder.shift(hs, name, _start_before_use(t_end, unused),
                       ice_end - float(level.median()),
                       f"{y} {name} to z_ice_surf at end of ablation")
    elif t_next is not None:
        d = (_window(z, t_next, half_window, half_window)
             - _window(hs, t_next, half_window, half_window)).dropna()
        if len(d) > 0:
            recorder.shift(hs, name, _start_before_use(t_end, unused),
                           float(d.mean()),
                           f"{y} {name} to z_ice_surf at start of next ablation")


def _align_without_ablation(hs1, hs2, y, missing_hs2, recorder):
    """Year ``y`` without ablation period: z_surf_2 coming back after a year
    without it is shifted to z_surf_1, otherwise z_surf_1 is shifted to
    z_surf_2, so that their means over the following winter (September to
    March) match. Returns whether z_surf_2 is missing that winter."""
    winter = slice(f"{y}-09-01", f"{y + 1}-03-01")
    if hs2[winter].isnull().all():
        return True
    d = (hs1[winter] - hs2[winter]).dropna()
    if len(d) == 0:
        return missing_hs2
    if missing_hs2:
        recorder.shift(hs2, "z_surf_2", pd.Timestamp(f"{y}-01-01", tz=hs2.index.tz),
                       float(d.mean()), f"{y} z_surf_2 to z_surf_1 after missing z_surf_2")
    else:
        recorder.shift(hs1, "z_surf_1", pd.Timestamp(f"{y}-09-01", tz=hs1.index.tz),
                       -float(d.mean()), f"{y} z_surf_1 to z_surf_2 in winter without ablation")
    return False


def combine_surface_height(df, site_type, threshold_ablation = -0.0002,
                           recorder=None):
    '''Combines the data from three sensors: the two sonic rangers (z_surf_1
    on the station, z_surf_2 on the stake) and the pressure transducer
    (z_ice_surf), into the surface height, the ice surface height and the
    snow depth.

    At accumulation sites, z_surf_combined is the mean of z_surf_1 and
    z_surf_2 (z_surf_2 shifted to z_surf_1 over the whole record).

    At ablation sites:

    - the ablation periods start on the first day and end on the last day
      of decrease of the ice surface height (see ``find_ablation_periods``);
    - outside the ablation periods z_surf_combined is the mean of z_surf_1
      and z_surf_2;
    - within the ablation periods it is the ice surface from the pressure
      transducer, continued by the stake where the transducer is missing;
    - at the end of each ablation period z_surf_2 is shifted to the ice
      surface, so that the next snow season starts from it, and z_surf_1 to
      z_surf_2 over the following snow season (to the ice surface without
      z_surf_2). A sensor not measuring at the end is shifted at the start of
      the next ablation period;
    - before an ablation period, the pressure transducer is shifted so that
      its level over the week before the period matches its level over the
      week after the previous one (the ice surface does not change in
      between, the transducer drifts);
    - in a year without ablation period, z_surf_1 is shifted to z_surf_2 over
      the winter (z_surf_2 to z_surf_1 if it was missing the year before);
    - a sensor that comes back after a gap is shifted to continue the
      others: the pressure transducer (gap of more than 30 days) to
      z_surf_combined just before its return in the ablation period (the ice
      surface continued by the stake, or the stake), else to the stake (or
      z_surf_1 without stake) at its return; a
      sonic ranger (gap of more than 7 days, outside the ablation periods) to
      the other one.

    These shifts are recorded by ``recorder``: before the
    ``dynamic_adjust_after`` time of the adjustment file they are not
    applied, all the shifts being in the adjustment file. Every other problem
    (outliers, drifts, re-drillings) is handled by the adjustment and flag
    files. The returned z_ice_surf is only defined within the ablation
    periods.

    Parameters
    ----------
    df : pandas.dataframe
        Dataframe with datetime index and variables z_surf_1, z_surf_2 and z_ice_surf
    site_type : str
        Either 'accumulation' or 'ablation'
    threshold_ablation : float
        Threshold to which a z_pt_cor hourly decrease is compared. If the decrease
        is higher, then there is ablation.
    recorder : ShiftRecorder, optional
        Applies and records the shifts made to align the series to each other.
        By default all shifts are applied and the record is discarded.
    '''
    logger.info('Combining surface height')
    if recorder is None:
        recorder = ShiftRecorder()

    if 'z_surf_2' not in df.columns:
        logger.info('-> did not find z_surf_2')
        df["z_surf_2"] = df["z_surf_1"].values*np.nan

    if 'z_ice_surf' not in df.columns:
        logger.info('-> did not find z_ice_surf')
        df["z_ice_surf"] = df["z_surf_1"].values*np.nan

    # an ablation station with only the boom (no pressure transducer and no
    # stake): the surface is the boom, as at the accumulation sites
    boom_only = df['z_ice_surf'].isnull().all() and df['z_surf_2'].isnull().all()
    if site_type in ['accumulation', 'bedrock'] or boom_only:
        logger.info('-> no z_pt or accumulation site: averaging z_surf_1 and z_surf_2')
        df["z_surf_1_adj"] = hampel(_interpolate_within(df["z_surf_1"], "3D")).values
        df["z_surf_2_adj"] = hampel(_interpolate_within(df["z_surf_2"], "3D")).values
        # adjusting z_surf_2 to z_surf_1
        hs2 = df["z_surf_2_adj"].copy()
        recorder.shift(hs2, "z_surf_2", hs2.first_valid_index(),
                       (df["z_surf_1_adj"] - hs2).mean(),
                       "z_surf_2 to z_surf_1 over the whole record")
        df["z_surf_2_adj"] = hs2.values
        # z_surf_combined is the average of the two z_surf
        if df.z_surf_1_adj.notnull().any() & df.z_surf_2_adj.notnull().any():
            df['z_surf_combined'] = df[['z_surf_1_adj', 'z_surf_2_adj']].mean(axis = 1).values
        elif df.z_surf_1_adj.notnull().any():
            df['z_surf_combined'] = df.z_surf_1_adj.values
        elif df.z_surf_2_adj.notnull().any():
            df['z_surf_combined'] = df.z_surf_2_adj.values

        # df["z_surf_combined"] = hampel(df["z_surf_combined"].interpolate(limit=72)).values
        return (df['z_surf_combined'], df["z_surf_combined"]*np.nan,
                    df["z_surf_1_adj"], df["z_surf_2_adj"])

    else:
        logger.info('-> ablation site')
        # smoothing and filtering pressure transducer data
        df["z_ice_surf_adj"] = hampel(_interpolate_within(
            _remove_spikes(df["z_ice_surf"]), "3D")).values
        df["z_surf_1_adj"] = hampel(_interpolate_within(df["z_surf_1"], "3D")).values
        df["z_surf_2_adj"] = hampel(_interpolate_within(df["z_surf_2"], "3D")).values

        df["z_surf_1_adj"] = hampel(_interpolate_within(df["z_surf_1"], "3D"), k=24, t0=5).values
        df["z_surf_2_adj"] = hampel(_interpolate_within(df["z_surf_2"], "3D"), k=24, t0=5).values

        # the ablation periods are dated without the "auto:" rows of the
        # adjustment files (see process_surface_height), which are dated from them
        dating = df
        if "z_ice_surf_sensor" in df:
            dating = pd.DataFrame({"z_ice_surf": df["z_ice_surf_sensor"]}, index=df.index)
        # z_surf_2 before the automatic alignment: used for the dating and to
        # fill the gaps of the pressure transducer, so that the alignment
        # shifts (also those of the "auto:" rows) do not end up in the ice surface
        stake = df["z_surf_2_adj"].copy()
        if "z_surf_2_sensor" in df:
            stake = hampel(_interpolate_within(df["z_surf_2_sensor"], "3D"), k=24, t0=5)
        ind_ablation, _, _, _, _ =  find_ablation_periods(
                        dating,  threshold_ablation=threshold_ablation,
                        z_surf_2=stake)

        hs1=_interpolate_within(df["z_surf_1_adj"], "2D").copy()
        hs2=_interpolate_within(df["z_surf_2_adj"], "2D").copy()
        z=_interpolate_within(df["z_ice_surf_adj"], "2D").copy()

        # align the two surface-height records and the pressure-transducer ice height
        hs1, hs2, z = align_surface_heights(hs1, hs2, z, recorder)

        # finding start/end index of ablation period for each year
        ind_ablation, years, ind_start, ind_end = \
            estimate_ablation_period_by_year(df, ind_ablation)

        in_ablation = pd.Series(np.asarray(ind_ablation, dtype=bool), index=df.index)
        # when hs1 and hs2 are not used in z_surf_combined: hs1 during
        # ablation, hs2 during ablation when z is available
        hs1_unused = in_ablation
        hs2_unused = in_ablation & z.notnull()
        # pressure transducer gaps longer than 3 days within the ablation
        # periods are continued by the stake (see below)
        z_measured = _in_short_gap(df["z_ice_surf"], "3D")
        day = pd.Timedelta("1D")

        t_aligned = df.index[0] - day
        prev_end = None  # (year, end) of the previous ablation period
        missing_hs2 = False
        for i, y in enumerate(years):
            if ind_start[i] == -999 or ind_end[i] == -999:
                # year without ablation period
                missing_hs2 = _align_without_ablation(hs1, hs2, y, missing_hs2, recorder)
                continue
            t_start, t_end = z.index[ind_start[i]], z.index[ind_end[i]]
            logger.debug(f'{y}: Ablation from {t_start} to {t_end}')

            # sonic rangers coming back after a gap before this period
            _align_after_gaps(hs1, hs2, t_aligned, t_start, in_ablation, recorder)
            t_aligned = t_end

            z_period = z[t_start:t_end].dropna()
            if len(z_period) > 0:
                t_first = z_period.index[0]
                last_before = z[:t_first - pd.Timedelta("1ns")].last_valid_index()
                if last_before is not None and t_first - last_before > pd.Timedelta("30D"):
                    # pressure transducer coming back after a gap (re-installed,
                    # stopped) within an ablation period: shifted to continue
                    # z_surf_combined before its return (the ice surface
                    # continued by the stake, or the stake), or if there is
                    # none, to the stake (z_surf_1 without stake) at its return
                    cont = _fill_from_stake(z.where(~in_ablation | z_measured), stake,
                                            within=in_ablation, reanchor=True)
                    before = cont[t_start:t_first - pd.Timedelta("1ns")].dropna()
                    if len(before) == 0:
                        before = hs2[t_start:t_first - pd.Timedelta("1ns")].dropna()
                    z_first = float(z[t_first:t_first + day].median())
                    if len(before) > 0 and t_first - before.index[-1] <= 3 * day:
                        level = float(before[before.index[-1] - day:].median())
                        recorder.shift(z, "z_ice_surf", t_first, level - z_first,
                                       f"{y} z_ice_surf to the surface before its return after a gap")
                    else:
                        for ref, name in [(hs2, "z_surf_2"), (hs1, "z_surf_1")]:
                            d = (ref - z)[t_first:t_first + day].dropna()
                            if len(d) > 0:
                                recorder.shift(z, "z_ice_surf", t_first, float(d.median()),
                                               f"{y} z_ice_surf to {name} after a gap")
                                break
                elif prev_end is not None and prev_end[0] == y - 1 \
                        and len(_gaps(z[prev_end[1]:t_start], "30D")) == 0:
                    # the ice surface does not change between two ablation
                    # periods, but the pressure transducer drifts (e.g. while
                    # its hole refreezes): z over the week before the period
                    # is shifted to z over the week after the previous one
                    after_end = z[prev_end[1]:prev_end[1] + 7 * day].dropna()
                    before_start = z[t_start - 7 * day:t_start].dropna()
                    if len(before_start) == 0:
                        before_start = z_period[t_first:t_first + day]
                    if len(after_end) > 0:
                        delta = float(after_end.median()) - float(before_start.median())
                        if abs(delta) > 0.05:
                            recorder.shift(z, "z_ice_surf", before_start.index[0], delta,
                                           f"{y} z_ice_surf to the ice surface at the end of the previous ablation")

            # ice surface at the end of the period (the pressure transducer,
            # continued by the stake if it stopped)
            ice = _fill_from_stake(z.where(~in_ablation | z_measured), stake,
                                   within=in_ablation)
            ice_end = _window(ice, t_end, "1D", "0D").dropna()
            if len(ice_end) == 0:
                ice_end = _window(hs2, t_end, "1D", "0D").dropna()
            prev_end = (y, t_end)
            if len(ice_end) == 0:
                continue
            ice_end = float(ice_end.median())
            t_next = (z.index[ind_start[i + 1]]
                      if i + 1 < len(years) and ind_start[i + 1] != -999 else None)

            # end of the period: hs2 shifted to the ice surface
            _align_to_ice_at_end(hs2, "z_surf_2", y, ice_end, t_end, t_next, z,
                                 hs2_unused, "7D", recorder)
            # hs1 shifted to hs2 over the following snow season (270 days),
            # or without hs2, to the ice surface
            d = (hs2 - hs1)[t_end:t_end + pd.Timedelta("270D")].dropna()
            if len(d) > 0:
                recorder.shift(hs1, "z_surf_1", _start_before_use(t_end, hs1_unused),
                               float(d.mean()), f"{y} z_surf_1 to z_surf_2 after ablation")
            else:
                _align_to_ice_at_end(hs1, "z_surf_1", y, ice_end, t_end, t_next, z,
                                     hs1_unused, "14D", recorder)

        # returns after the last ablation period
        _align_after_gaps(hs1, hs2, t_aligned, df.index[-1], in_ablation, recorder)

        df["z_surf_1_adj"] = _interpolate_within(hs1, "2D").values
        df["z_surf_2_adj"] = _interpolate_within(hs2, "2D").values
        # the successive interpolations above reach up to ~10 days after the
        # last reading of a sonic ranger (e.g. a stake flagged at the end of an
        # ablation period would then hold z_surf_combined above the ice for a
        # week): the sonic rangers are kept only within 3 days of a reading
        for v in ["z_surf_1", "z_surf_2"]:
            near = _interpolate_within(df[v], "3D").notnull().values
            df[v + "_adj"] = df[v + "_adj"].where(near)
        df["z_ice_surf_adj"] = _interpolate_within(z, "2D").values

        # making a summary of the surface height
        df["z_surf_combined"] = np.nan

        # by default the stake (used in the ablation periods without ice surface)
        df["z_surf_combined"] = _interpolate_within(df["z_surf_2_adj"], "3D").values

        # outside the ablation periods: mean of z_surf_1 and z_surf_2
        data_update = df[["z_surf_1_adj", "z_surf_2_adj"]].mean(axis=1).values
        ind_update = ~ind_ablation
        df.loc[ind_update,"z_surf_combined"] = data_update[ind_update]

        # in ablation season the ice surface from the pressure transducer
        ice = _interpolate_within(df["z_ice_surf_adj"], "3D")
        # gaps of the pressure transducer within the ablation periods: the
        # stake continues the ice surface, or if there is no stake, the ice
        # surface is interpolated linearly between the valid values.
        # The successive interpolations above reach up to ~10 days into the
        # gaps (towards the value after the gap): within the ablation periods
        # only the gaps of up to 3 days are interpolated, the others are filled
        # below
        ice = ice.where(~in_ablation | z_measured)
        df["z_ice_surf_adj"] = df["z_ice_surf_adj"].where(~in_ablation | z_measured)
        ice = _fill_from_stake(ice, stake, within=in_ablation)
        runs = np.argwhere(np.diff(np.r_[False, in_ablation.values, False])).reshape(-1, 2)
        for a, b in runs:
            ice.iloc[a:b] = ice.iloc[a:b].interpolate(method="time", limit_area="inside").values
        # no pressure transducer during the whole period: the stake
        ice = ice.where(ice.notnull() | ~in_ablation, df["z_surf_2_adj"])
        gap_filled = in_ablation & df["z_ice_surf_adj"].isnull() & ice.notnull()
        df.loc[gap_filled, "z_ice_surf_adj"] = ice[gap_filled]

        ind_update = in_ablation.values & ice.notnull().values
        df.loc[ind_update, "z_surf_combined"] = ice.values[ind_update]

        # the pressure transducer is only used during the ablation periods:
        # outside of them its data (frozen in, drifting, re-installed...) do not
        # reach the ice surface height
        df["z_ice_surf_adj"] = df["z_ice_surf_adj"].where(ind_ablation)

    logger.info('surface height combination finished')
    return df['z_surf_combined'], df["z_ice_surf_adj"], df["z_surf_1_adj"], df["z_surf_2_adj"]

def hampel(vals_orig, k=7*24, t0=15):
    '''
    Hampel filter removing the outliers of a time series.
    vals_orig: pandas series (with a DatetimeIndex) of values from which to remove outliers
    k: length of the centered window, in hours. The window is defined in time
       so that it does not depend on the time step: it requires at least k valid
       samples, i.e. a complete window for hourly data. The window is centered
       so that a step in the series (e.g. an "add" adjustment) is preserved:
       a trailing window would flag the k/2 hours after the step as outliers.
    t0: number of scaled median absolute deviations above which a value is an outlier
    '''
    #Make copy so original not edited
    vals=vals_orig.copy()
    if len(vals) == 0:
        return vals
    window = pd.Timedelta(hours=k)
    #Hampel Filter
    L= 1.4826
    rolling_median=vals.rolling(window, min_periods=k, center=True).median()
    difference=np.abs(rolling_median-vals)
    median_abs_deviation=difference.rolling(window, min_periods=k, center=True).median()
    threshold= t0 *L * median_abs_deviation
    outlier_idx=difference>threshold
    outlier_idx[vals.index < vals.index[0] + window/2]=False
    vals.loc[outlier_idx]=np.nan
    return(vals)


def post_processing_z_ice_surf(z_ice_surf, z_surf_combined, z_surf_2_adj,
                               z_available=None):
    '''Smooth ice surface height (z_ice_surf) with a rolling median and fill
    short gaps, for ablation-type sites. z_surf_combined is used as a fallback
    where z_ice_surf is missing, and its time axis is the target grid the
    result is reindexed onto (so this can be re-run on a merged, multi-station
    series, not just a single station's own dataset).

    Outside the ablation periods z_ice_surf is missing (the pressure transducer
    is only used while the ice melts): the ice surface is then the lowest level
    the surface has reached, which keeps the level it had at the end of the
    ablation period for as long as there is snow on it.

    Parameters
    ----------
    z_ice_surf : xr.DataArray
        Ice surface height
    z_surf_combined : xr.DataArray
        Combined surface height, used as fallback and as the target time axis
    z_surf_2_adj : xr.DataArray
        Adjusted pressure-transducer-derived surface height, used to determine
        where z_ice_surf should remain missing rather than being gap-filled
    z_available : xr.DataArray of bool, optional
        Where there are pressure transducer data, also outside the ablation
        periods, where z_ice_surf is missing on purpose. By default
        z_ice_surf itself is used.

    Returns
    -------
    pandas.Series
        Smoothed and gap-filled ice surface height, indexed on z_surf_combined.time
    '''
    # here we make sure that the periods where both z_stake_best and z_pt are
    # missing are also missing in z_ice_surf
    if z_available is None:
        z_available = z_ice_surf.notnull()
    msk = z_available | z_surf_2_adj.notnull()

    # Calculate rolling minimum for ice surface height and snow height
    ts_interpolated = np.minimum(
        xr.where(z_ice_surf.notnull(),
                 z_ice_surf, z_surf_combined),
        z_surf_combined).to_series().resample('h').mean().interpolate(limit=72)

    if len(ts_interpolated)>24*7:
        # Apply the rolling window with median calculation
        z_ice_surf = (ts_interpolated
                      .rolling('14D', center=True, min_periods=1)
                      .median())
        # Overprint the first and last 7 days with interpolated values
        # because of edge effect of rolling windows
        z_ice_surf.iloc[:24*7] = (ts_interpolated.iloc[:24*7]
                                  .rolling('1D', center=True, min_periods=1)
                                  .median().values)
        z_ice_surf.iloc[-24*7:] = (ts_interpolated.iloc[-24*7:]
                                   .rolling('1D', center=True, min_periods=1)
                                   .median().values)
    else:
        z_ice_surf = (ts_interpolated
                                   .rolling('1D', center=True, min_periods=1)
                                   .median())

    z_ice_surf = z_ice_surf.reindex(z_surf_combined.time,
                                    method=None).interpolate(method='time')

    # removing from z_ice_surf the periods where both z_stake_best and z_pt are missing
    z_ice_surf = z_ice_surf.where(msk)

    # taking running minimum to get ice
    z_ice_surf = z_ice_surf.cummin()

    # filling gaps only if they are less than a year long and if values on both
    # sides are less than 0.01 m appart

    # Forward and backward fill to identify bounds of gaps
    df_filled = z_ice_surf.ffill().bfill()

    # Identify gaps and their start and end dates
    gaps = pd.DataFrame(index=z_ice_surf[z_ice_surf.isna()].index)
    gaps['prev_value'] = df_filled.shift(1)
    gaps['next_value'] = df_filled.shift(-1)
    gaps['gap_start'] = gaps.index.to_series().shift(1)
    gaps['gap_end'] = gaps.index.to_series().shift(-1)
    gaps['gap_duration'] = (gaps['gap_end'] - gaps['gap_start']).dt.days
    gaps['value_diff'] = (gaps['next_value'] - gaps['prev_value']).abs()

    # Determine which gaps to fill
    mask = (gaps['gap_duration'] < 365) & (gaps['value_diff'] < 0.01)
    gaps_to_fill = gaps[mask].index

    # Fill gaps in the original Series
    z_ice_surf.loc[gaps_to_fill] = df_filled.loc[gaps_to_fill]
    return z_ice_surf
