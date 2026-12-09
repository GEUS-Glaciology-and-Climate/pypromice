import logging

import numpy as np
import pandas as pd
import xarray as xr
from typing import Mapping, Optional, Union

from pypromice.core.qc.common import flag_qc, clean_view

__all__ = [
    "persistence_qc",
    "find_persistent_regions",
    "count_consecutive_persistent_values",
    "get_duration_consecutive_true",
]

logger = logging.getLogger(__name__)

# period is given in hours, 2 persistent 10 min values will be flagged if period < 0.333
DEFAULT_VARIABLE_THRESHOLDS = {
    "t_i": {"max_diff": 0.0001, "period": 2},
    "t_u": {"max_diff": 0.0001, "period": 2},
    "t_l": {"max_diff": 0.0001, "period": 2},

    "p_i": {"max_diff": 0.0001, "period": 3},
    "p_u": {"max_diff": 0.0001, "period": 150},
    "p_l": {"max_diff": 0.0001, "period": 150},

    # gets special handling to remove simultaneously constant gps_lat and gps_lon
    "gps_lat_lon": {"max_diff": 0.000001, "period": 6},

    "gps_alt": {"max_diff": 0.0001, "period": 6},
    "t_rad": {"max_diff": 0.0001, "period": 2},

    # gets special handling to allow constant 100%
    "rh_i": {"max_diff": 0.0001, "period": 2},
    "rh_u": {"max_diff": 0.0001, "period": 2},
    "rh_l": {"max_diff": 0.0001, "period": 2},

    "wspd_i": {"max_diff": 0.0001, "period": 6},
    "wspd_u": {"max_diff": 0.0001, "period": 6},
    "wspd_l": {"max_diff": 0.0001, "period": 6},
}


def persistence_qc(
    ds: xr.Dataset,
    variable_thresholds: Optional[Mapping] = None,
) -> xr.Dataset:
    """
    Detect and flag data points that seem to be persistent within a certain period.

    TODO: It could be nice to have a reference to the logger or description of the behaviour here.
    The AWS logger program is know to return the last successfully read value if it fails reading from the sensor.

    Parameters
    ----------
    ds : xr.Dataset
        Level 1 datset
    variable_thresholds : Mapping
        Define threshold dict to hold limit values, and the difference values.
        Limit values indicate how much a variable has to change to the previous value
        period is how many hours a value can stay the same without being set to NaN
        * are used to calculate and define all limits, which are then applied to *_u, *_l and *_i

    Returns
    -------
    ds : xr.Dataset
        Level 1 dataset with persistent outliers flagged "PERSISTENCE" in
        "<var>_qc" (data itself is unchanged; use finalize_qc to remove it)
    """

    # the differenceQC is not done on the Windspeed
    # Optionally examine flagged data by setting make_plots to True
    # This is best done by running aws.py directly and setting 'test_station'
    # Plots will be shown before and after flag removal for each var

    # Detect against a clean copy -- a sample already flagged by an earlier
    # QC step must not be seen as "unchanging" simply because it's stuck
    # (still present, unflagged-looking) in the raw data.
    df = clean_view(ds).to_dataframe()

    if variable_thresholds is None:
        variable_thresholds = DEFAULT_VARIABLE_THRESHOLDS
        logger.debug(f"Running persistence_qc using {variable_thresholds}")
    else:
        logger.info(f"Running persistence_qc using custom thresholds:\n {variable_thresholds}")

    for k in variable_thresholds.keys():
        if k in ["t", "p", "rh", "wspd", "wdir", "z_boom"]:
            var_all = [k + l for l in ["_u", "_l", "_i"]]  # apply to upper, lower boom, and instant
        else:
            var_all = [k]
        max_diff = variable_thresholds[k]["max_diff"]  # loading persistent limit
        period = variable_thresholds[k]["period"]  # loading diff period

        for v in var_all:
            if v in df:
                mask = find_persistent_regions(df[v], period, max_diff)
                if "rh" in v:
                    mask = mask & (df[v] < 99)
                n_masked = mask.sum()
                n_samples = len(mask)
                logger.debug(
                    f"Applying persistent QC in {v}. Flagging {n_masked}/{n_samples} samples"
                )
                if mask.any():
                    ds = flag_qc(ds, v, "PERSISTENCE", mask=True, index_slice={"time": df.index[mask]})
            elif v == "gps_lat_lon" and ("gps_lon" in df.columns) and ("gps_lat" in df.columns):
                mask = find_persistent_regions(
                    df["gps_lon"], period, max_diff
                ) & find_persistent_regions(df["gps_lat"], period, max_diff)

                n_masked = mask.sum()
                n_samples = len(mask)
                logger.debug(
                    f"Applying persistent QC in {v}. Flagging {n_masked}/{n_samples} samples"
                )
                if mask.any():
                    idx = {"time": df.index[mask]}
                    ds = flag_qc(ds, "gps_lon", "PERSISTENCE", mask=True, index_slice=idx)
                    ds = flag_qc(ds, "gps_lat", "PERSISTENCE", mask=True, index_slice=idx)

    return ds


def find_persistent_regions(
    data: pd.Series,
    min_repeats: int,
    max_diff: float,
) -> pd.Series:
    """
    Algorithm that ensures values can stay the same within the outliers_mask
    """
    consecutive_true_df  = count_consecutive_persistent_values(data, max_diff)
    persistent_regions = consecutive_true_df  >= min_repeats
    for i in range(1, min_repeats):
        persistent_regions |= persistent_regions.shift(-1, fill_value=False)
        # Ignore entries which already nan in the input data
        persistent_regions[data.isna()] = False
    return persistent_regions


def count_consecutive_persistent_values(
    data: pd.Series,
    max_diff: float,
) -> pd.Series:
    # Only measured values are compared. Rows without a value (e.g. a row of
    # averages only, or a row far away in time) must not count as a repeat of
    # the previous value, nor flag the last real value before them.
    valid = data.dropna()
    mask: pd.Series = valid.diff().abs() < max_diff
    return get_duration_consecutive_true(mask).reindex(data.index, fill_value=0)


def get_duration_consecutive_true(
    series: pd.Series,
) -> pd.Series:
    """
    From a boolean series, calculates the duration, in hours, of the periods with concecutive true values.

    The first value will be set to NaN, as it is not possible to calculate the duration of a single value.

    Examples
    --------
    >>> get_duration_consecutive_true(pd.Series([False, True, False, False, True, True, True, False, True]))
    pd.Series([np.nan, 1, 0, 0, 1, 2, 3, 0, 1])

    Parameters
    ----------
    pd.Series
        Boolean pandas Series or DataFrame

    Returns
    -------
    pd.Series
        Integer pandas Series or DataFrame with values representing the number of connective true values.

    """
    is_first = series.astype("int").diff() == 1
    delta_time = (series.index.to_series().diff().dt.total_seconds() / 3600)
    cumsum = delta_time.cumsum()
    offset = (is_first * (cumsum - delta_time)).replace(0, np.nan).ffill().fillna(0)

    return (cumsum - offset) * series
