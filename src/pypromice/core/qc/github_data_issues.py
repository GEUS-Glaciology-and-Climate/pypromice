import logging
import os

import numpy as np
import pandas as pd
import xarray as xr

from pypromice.core.qc.common import flag_qc

__all__ = [
    'flagNAN',
    'adjustTime',
    'adjustData',
    'get_dynamic_adjust_after',
]

# adjust_function values that are not applied by adjustData
DYNAMIC_ADJUST_AFTER = "dynamic_adjust_after"

logger = logging.getLogger(__name__)


def flagNAN(ds_in, flag_dir):
    '''Read flagged data from .csv file. For each variable, and downstream
    dependents, flag as invalid (or other) if set in the flag .csv

    Parameters
    ----------
    ds_in : xr.Dataset
        Level 0 dataset
    flag_dir : str
        File directory where .csv flag files can be found

    Returns
    -------
    ds : xr.Dataset
        Level 0 data with manually-flagged data flagged "MANUAL" in
        "<var>_qc" (data itself is unchanged; use finalize_qc to remove it)
    '''
    ds = ds_in.copy(deep=True)
    df = None

    df = _getDF(os.path.join(flag_dir, ds.attrs["station_id"] + ".csv"))

    if isinstance(df, pd.DataFrame):
        df.t0 = pd.to_datetime(df.t0).dt.tz_localize(None)
        df.t1 = pd.to_datetime(df.t1).dt.tz_localize(None)

        if df.shape[0] > 0:
            for i in df.index:
                t0, t1, avar = df.loc[i,['t0','t1','variable']]

                if avar == '*':
                    # Set to all vars if var is "*"
                    varlist = list(ds.keys())
                elif '*' in avar:
                    # Reads as regex if contains "*" and other characters (e.g. 't_i_.*($)')
                    varlist = list(pd.DataFrame(columns = list(ds.keys())).filter(regex=(avar)).columns)
                else:
                    varlist = avar.split()

                # Never flag the time coordinate or QC companion variables
                # themselves (relevant for the "*"/regex expansions above)
                varlist = [v for v in varlist if (v != 'time') and (not v.endswith('_qc'))]

                # Set to all times if times are "n/a"
                if pd.isnull(t0):
                    t0 = ds['time'].values[0]
                if pd.isnull(t1):
                    t1 = ds['time'].values[-1]

                for v in varlist:
                    if v in list(ds.keys()):
                        logger.debug(f'---> flagging {t0} {t1} {v}')
                        mask = (ds['time'] >= t0) & (ds['time'] <= t1)
                        ds = flag_qc(ds, v, "MANUAL", mask=mask)
                    else:
                        logger.debug(f'---> could not flag {v} not in dataset')

    return ds


def adjustTime(ds, adj_dir, var_list=[], skip_var=[]):
    '''Read adjustment data from .csv file. Only applies the "time_shift" adjustment

    Parameters
    ----------
    ds : xr.Dataset
        Level 0 dataset
    adj_dir : str
        File directory where .csv adjustment files can be found

    Returns
    -------
    ds : xr.Dataset
        Level 0 data with flagged data
    '''
    ds_out = ds.copy(deep=True)
    adj_info=None

    adj_info = _getDF(os.path.join(adj_dir, ds.attrs["station_id"] + ".csv"))

    if isinstance(adj_info, pd.DataFrame):


        if "time_shift" in adj_info.adjust_function.values:
            time_shifts = adj_info.loc[adj_info.adjust_function == "time_shift", :].copy()
            # if t1 is left empty, then adjustment is applied until the end of the file
            time_shifts.loc[time_shifts.t1.isnull(), "t1"] = pd.to_datetime(ds_out.time.values[-1]).isoformat()
            time_shifts.t0 = pd.to_datetime(time_shifts.t0).dt.tz_localize(None)
            time_shifts.t1 = pd.to_datetime(time_shifts.t1).dt.tz_localize(None)

            for t0, t1, val in zip(
                time_shifts.t0,
                time_shifts.t1,
                time_shifts.adjust_value,
            ):
                ds_shifted = ds_out.sel(time=slice(t0,t1))
                ds_shifted['time'] = ds_shifted.time.values + pd.Timedelta(days = val)

                # here we concatenate what was before the shifted part, the shifted
                # part and what was after the shifted part
                # note that if any data was already present in the target period
                # (where the data lands after the shift), it is overwritten

                ds_out = xr.concat(
                                        (
                                            ds_out.sel(time=slice(pd.to_datetime(ds_out.time.values[0]),
                                                                  t0 + pd.Timedelta(days = val))),
                                            ds_shifted,
                                            ds_out.sel(time=slice(t1 + pd.Timedelta(days = val),
                                                                  pd.to_datetime(ds_out.time.values[-1])))
                                        ),
                                        dim = 'time',
                                       )
                if t0 > pd.Timestamp.now():
                    ds_out = ds_out.sel(time=slice(pd.to_datetime(ds_out.time.values[0]),
                                                   t0))
    return ds_out


def adjustData(ds, adj_dir, var_list=[], skip_var=[], skip_comment=None):
    '''Read adjustment data from .csv file. For each variable, and downstream
    dependents, adjust data accordingly if set in the adjustment .csv

    Parameters
    ----------
    ds : xr.Dataset
        Level 0 dataset
    adj_dir : str
        File directory where .csv adjustment files can be found

    Returns
    -------
    ds : xr.Dataset
        Level 0 data with flagged data
    '''
    ds_out = ds.copy(deep=True)
    adj_info=None
    adj_info = _getDF(os.path.join(adj_dir, ds.attrs["station_id"] + ".csv"))

    if isinstance(adj_info, pd.DataFrame):
        adj_info = adj_info.loc[~adj_info.adjust_function.isin(
            ["time_shift", DYNAMIC_ADJUST_AFTER]), :].copy()
        if skip_comment:
            skipped = adj_info.comment.astype(str).str.strip().str.startswith(skip_comment)
            adj_info = adj_info.loc[~skipped, :]

        # making sure that t0 and t1 columns are object dtype then replaceing nan with None
        adj_info[['t0','t1']] = adj_info[['t0','t1']].astype(object)
        adj_info.loc[adj_info.t1.isnull()|(adj_info.t1==''), "t1"] = None
        adj_info.loc[adj_info.t0.isnull()|(adj_info.t0==''), "t0"] = None

        # if "*" is in the variable name then we interpret it as regex
        # (excluding "<var>_qc" companions: they must never be adjusted like
        # a physical variable, even if the regex would otherwise match them)
        adjustable_vars = [v for v in ds.keys() if not v.endswith('_qc')]
        selec = adj_info['variable'].str.contains(r'\*') & (adj_info['variable'] != "*")
        for ind in adj_info.loc[selec, :].index:
            line_template = adj_info.loc[ind, :].copy()
            regex = adj_info.loc[ind, 'variable']
            for var in pd.DataFrame(columns = adjustable_vars).filter(regex=regex).columns:
                line_template.variable = var
                line_template.name = adj_info.index.max() + 1
                adj_info = pd.concat((adj_info, line_template.to_frame().transpose()),axis=0)
            adj_info = adj_info.drop(labels=ind, axis=0)

        adj_info = adj_info.sort_values(by=["variable", "t0"])
        adj_info.set_index(["variable", "t0"], drop=False, inplace=True)

        if len(var_list) == 0:
            var_list = np.unique(adj_info.variable)
        else:
            adj_info = adj_info.loc[np.isin(adj_info.variable, var_list), :]
            var_list = np.unique(adj_info.variable)

        if len(skip_var) > 0:
            adj_info = adj_info.loc[~np.isin(adj_info.variable, skip_var), :]
            var_list = np.unique(adj_info.variable)

        for var in var_list:
            if var not in list(ds_out.keys()):
                logger.info(f'could not adjust {var } not in dataset')
                continue
            for t0, t1, func, val in zip(
                adj_info.loc[var].t0,
                adj_info.loc[var].t1,
                adj_info.loc[var].adjust_function,
                adj_info.loc[var].adjust_value,
            ):
                # making all timestamps timezone naive (compatibility with xarray)
                if isinstance(t0, str):
                    t0 = pd.to_datetime(t0, utc=True).tz_localize(None)
                if isinstance(t1, str):
                    t1 = pd.to_datetime(t1, utc=True).tz_localize(None)

                index_slice = dict(time=slice(t0, t1))
                if len(ds_out[var].loc[index_slice].time.time) == 0:
                    logger.info(f'---> {t0} {t1} {var} {func} {val}')
                    logger.info("Time range does not intersect with dataset")
                    continue

                else:
                    logger.debug(f'---> {t0} {t1} {var} {func} {val}')

                if func == "add":
                    ds_out[var].loc[index_slice] = ds_out[var].loc[index_slice].values + val

                if func == "add_linear":
                    if t0 is None or t1 is None:
                        logger.warning(f"add_linear on {var} needs both t0 and t1: row skipped")
                    else:
                        sel = ds_out[var].loc[index_slice]
                        ds_out[var].loc[index_slice] = sel.values + add_linear(
                            sel.time.values, t0, t1, val)

                if func == "multiply":
                    ds_out[var].loc[index_slice] = ds_out[var].loc[index_slice].values * val
                    if "DW" in var:
                        ds_out[var].loc[index_slice] = ds_out[var].loc[index_slice] % 360

                if func == "min_filter":
                    tmp = ds_out[var].loc[index_slice].values
                    tmp[tmp < val] = np.nan
                    ds_out[var].loc[index_slice] = tmp

                if func == "max_filter":
                    tmp = ds_out[var].loc[index_slice].values
                    tmp[tmp > val] = np.nan
                    ds_out[var].loc[index_slice] = tmp

                if func == "upper_perc_filter":
                    tmp = ds_out[var].loc[index_slice].copy()
                    df_w = ds_out[var].loc[index_slice].resample(time="14D").quantile(1 - val / 100)
                    df_w = ds_out[var].loc[index_slice].resample(time="14D").var()
                    for m_start, m_end in zip(df_w.time[:-2], df_w.time[1:]):
                        msk = (tmp.time >= m_start) & (tmp.time < m_end)
                        values_month = tmp.loc[msk].values
                        values_month[values_month < df_w.loc[m_start]] = np.nan
                        tmp.loc[msk] = values_month

                    ds_out[var].loc[index_slice] = tmp.values

                if func == "biweekly_upper_range_filter":
                    df_max = (
                        ds_out[var].loc[index_slice].copy(deep=True)
                        .resample(time="14D",offset='7D').max()
                        .sel(time=ds_out[var].loc[index_slice].time.values, method='ffill')
                        )
                    df_max['time'] = ds_out[var].loc[index_slice].time
                    # updating original pandas
                    ds_out[var].loc[index_slice] = ds_out[var].loc[index_slice].where(ds_out[var].loc[index_slice] > df_max-val)


                if func == "hampel_filter":
                    tmp = ds_out[var].loc[index_slice]
                    tmp = _hampel(tmp, k=7 * 24, t0=val)
                    ds_out[var].loc[index_slice] = tmp.values

                if func == "rolling_median_filter":
                    tmp = ds_out[var].loc[index_slice].to_series()
                    ds_out[var].loc[index_slice] = rolling_median_filter(tmp, val).values

                if func == "rolling_median_smooth":
                    tmp = ds_out[var].loc[index_slice].to_series()
                    ds_out[var].loc[index_slice] = rolling_median_smooth(tmp, val).values

                if func == "grad_filter":
                    tmp = ds_out[var].loc[index_slice].copy()
                    msk = ds_out[var].loc[index_slice].copy().diff()
                    tmp[np.roll(msk.abs() > val, -1)] = np.nan
                    ds_out[var].loc[index_slice] = tmp

                if "swap_with_" in func:
                    var2 = func[10:]
                    val_var = ds_out[var].loc[index_slice].values.copy()
                    val_var2 = ds_out[var2].loc[index_slice].values.copy()
                    ds_out[var2].loc[index_slice] = val_var
                    ds_out[var].loc[index_slice] = val_var2

                if "delete_when_same_as_" in func:
                    var2 = func.replace('delete_when_same_as_','')
                    tmp = ds_out[var].loc[index_slice]
                    msk = np.abs(tmp - ds_out[var2].loc[index_slice]) < val
                    tmp = tmp.where(~msk)
                    # remove isolated singletons and pairs surrounded by NaNs
                    m1 = tmp.notnull() & tmp.shift(time=1).isnull() & tmp.shift(time=-1).isnull()

                    m2_first  = (tmp.notnull()
                                 & tmp.shift(time=1).isnull()     # left is NaN
                                 & tmp.shift(time=-1).notnull()   # right is value
                                 & tmp.shift(time=-2).isnull())   # right+1 is NaN

                    m2_second = (tmp.notnull()
                                 & tmp.shift(time=-1).isnull()    # right is NaN
                                 & tmp.shift(time=1).notnull()    # left is value
                                 & tmp.shift(time=2).isnull())    # left-1 is NaN

                    tmp = tmp.where(~(m1 | m2_first | m2_second))
                    ds_out[var].loc[index_slice] = tmp.values

                if func == "rotate":
                    ds_out[var].loc[index_slice] = (ds_out[var].loc[index_slice].values + val) % 360

        # specific dependency for boom/stake heights
        # the corrected variables are computed in L0toL1, before the
        # adjustments: a value removed from one of the pair (filter on the
        # corrected or on the raw variable) is removed from the other, so that
        # a filter written on z_stake, z_boom_u or z_pt also reaches the
        # surface height, which uses the corrected variables
        var_dep = {
            "z_boom_cor_u": "z_boom_u",
            "z_boom_cor_l": "z_boom_l",
            "z_stake_cor": "z_stake",
            "z_pt_cor": "z_pt",
        }

        for var, dep in var_dep.items():
            if var in ds_out and dep in ds_out:
                flagged = ((ds_out[var].isnull() & ds[var].notnull())
                           | (ds_out[dep].isnull() & ds[dep].notnull()))
                ds_out[var] = ds_out[var].where(~flagged)
                ds_out[dep] = ds_out[dep].where(~flagged)
    return ds_out


def get_dynamic_adjust_after(adj_dir, station_id):
    '''Read the time after which the surface height is adjusted automatically.

    The adjustment file of a station can contain a row with the function
    "dynamic_adjust_after" (e.g. on variable z_surf_combined). Its t0 is the
    time T up to which the surface height has been reviewed: the adjustments
    needed before T are expected to be listed in the file, and only the
    adjustments starting at or after T are left to the automated procedure.
    The row itself is not applied by adjustData.

    Parameters
    ----------
    adj_dir : str or pathlib.Path
        File directory where .csv adjustment files can be found
    station_id : str
        Station ID, the adjustment file is <station_id>.csv

    Returns
    -------
    pandas.Timestamp or None
        Time T (timezone naive) or None if the station has no such row, in
        which case the surface height is adjusted automatically over the
        whole record. If there are several rows, the latest is used.
    '''
    adj_info = _getDF(os.path.join(adj_dir, station_id + ".csv"))
    if not isinstance(adj_info, pd.DataFrame):
        return None

    rows = adj_info.loc[adj_info.adjust_function == DYNAMIC_ADJUST_AFTER, :]
    t0 = pd.to_datetime(rows.t0, utc=True).dt.tz_localize(None).dropna()
    if len(t0) == 0:
        return None
    if len(t0) > 1:
        logger.warning(f'{station_id}: several {DYNAMIC_ADJUST_AFTER} rows, '
                       f'using the latest ({t0.max()})')
    return t0.max()


def _getDF(flag_file):
    '''Get dataframe from flag or adjust file. First attempt to retrieve from
    URL. If this fails then attempt to retrieve from local file

    Parameters
    ----------
    flag_file : str
        Local path to file

    Returns
    -------
    df : pd.DataFrame
        Flag or adjustment dataframe
    '''

    logger.info(f"Using file: {flag_file}")

    if os.path.isfile(flag_file):
        df = pd.read_csv(
                        flag_file,
                        comment="#",
                        skipinitialspace=True,
                        ).dropna(how='all', axis='rows')
    else:
        df=None
        logger.info(f"No {flag_file} file to read.")
    return df


def rolling_median_filter(vals, max_dev, window="24h"):
    '''Remove values farther than max_dev from the centered rolling median.

    Meant for the wrong reflections of sonic rangers, at the native sampling
    of the logger: the window is a duration, so that it does not depend on
    the sampling, and it is centered, so that a real step (snowfall, station
    visit) is kept from the moment it happens.

    Parameters
    ----------
    vals : pd.Series
        Series with a DatetimeIndex
    max_dev : float
        Largest distance to the rolling median that is kept, in the unit of
        vals
    window : str
        Width of the rolling window. The default is "24h".

    Returns
    -------
    pd.Series
        vals, with the outliers set to NaN
    '''
    med = vals.rolling(window, center=True, min_periods=1).median()
    return vals.where(~((vals - med).abs() > max_dev))


def add_linear(time, t0, t1, val):
    '''Offset growing linearly from 0 at t0 to val at t1.

    Meant for a sensor that drifts slowly, e.g. a sonic ranger whose surface
    ends a winter above the ice surface given by the pressure transducer when
    the ice starts melting: the offset is taken out progressively over the
    period rather than as a step. Only the times within [t0, t1] are changed.

    Parameters
    ----------
    time : array of datetime64
        Times of the values to adjust, within [t0, t1]
    t0, t1 : pd.Timestamp
        Start (offset 0) and end (offset val) of the period
    val : float
        Offset at t1

    Returns
    -------
    np.ndarray
        The offset at each time
    '''
    t0, t1 = np.datetime64(pd.Timestamp(t0)), np.datetime64(pd.Timestamp(t1))
    frac = (np.asarray(time, dtype="datetime64[ns]") - t0) / (t1 - t0)
    return float(val) * np.clip(frac.astype(float), 0, 1)


def rolling_median_smooth(vals, window_hours):
    '''Replace each value by the centered rolling median around it.

    Meant for records that are noisy but usable, e.g. a pressure transducer
    whose readings spread over a metre within a day while their daily median
    follows the melt: the median keeps the melt and removes the scatter. The
    window is a duration (it does not depend on the sampling) and is
    centered, so that a real step is kept at the moment it happens (smoothed
    over half the window). Gaps are not filled.

    Parameters
    ----------
    vals : pd.Series
        Series with a DatetimeIndex
    window_hours : float
        Width of the rolling window, in hours

    Returns
    -------
    pd.Series
        The smoothed series, NaN where vals is NaN
    '''
    window = pd.Timedelta(hours=float(window_hours))
    med = vals.rolling(window, center=True, min_periods=1).median()
    return med.where(vals.notnull())


def _hampel(vals_orig, k=7*24, t0=3):
    '''Hampel filter

    Parameters
    ----------
    vals : pd.DataSeries
        Series of values from which to remove outliers
    k : int
        Size of window, including the sample. For example, 7 is equal to 3 on
        either side of value. The default is 7*24.
    t0 : int
        Threshold value. The default is 3.
    '''
    #Make copy so original not edited
    vals=vals_orig.copy()

    #Hampel Filter
    L= 1.4826
    rolling_median=vals.rolling(k).median()
    difference=np.abs(rolling_median-vals)
    median_abs_deviation=difference.rolling(k).median()
    threshold= t0 *L * median_abs_deviation
    outlier_idx=difference>threshold
    outlier_idx[0:round(k/2)]=False
    vals.loc[outlier_idx]=np.nan
    return(vals)
