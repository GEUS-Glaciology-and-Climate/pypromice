__all__ = ["adjust", "convert", "calculate_specific_humidity",
           "fit_envelope", "recalibrate"]

import xarray as xr
import numpy as np
from scipy.interpolate import PchipInterpolator

# Define constants
T_0 = 273.15                # Ice point temperature (Kelvins)
T_100 = T_0+100             # Steam point temperature (Kelvins)
ews = 1013.246              # Saturation vapour pressure at steam point temperature (normal atmosphere) (hPa)
ei0 = 6.1071                # Saturation vapour pressure at ice melting point temperature (normal atmosphere) (hPa)
eps=0.622                   # Ratio of molar masses of vapor and dry air
factor_min = 0.70           # Smallest factor of the humidity recalibration
factor_max = 1.35           # Largest factor of the humidity recalibration

def adjust(rh: xr.DataArray,
           t: xr.DataArray
) -> xr.DataArray:
    """Correct relative humidity so that values are given with respect to
    saturation over ice in subfreezing conditions, and with respect to
    saturation over water (as given by the instrument) above the melting
    point temperature. Saturation water vapors are calculated after
    Groff & Gratch method.

    Parameters
    ----------
    rh : xr.DataArray
        Relative humidity
    t : xr.DataArray
        Air temperature

    Returns
    -------
    rh_wrt_ice_or_water : xr.DataArray
        CAdjusted relative humidity
    """
    # Convert to hPa (Groff & Gratch)
    e_s_wtr = 10**(-7.90298 * (T_100 / (t + T_0) - 1)
                   + 5.02808 * np.log10(T_100 / (t + T_0))
                   - 1.3816E-7 * (10**(11.344 * (1 - (t + T_0) / T_100)) - 1)
                   + 8.1328E-3 * (10**(-3.49149 * (T_100/(t + T_0) - 1)) -1)
                   + np.log10(ews))
    e_s_ice = 10**(-9.09718 * (T_0 / (t + T_0) - 1)
                   - 3.56654 * np.log10(T_0 / (t + T_0))
                   + 0.876793 * (1 - (t + T_0) / T_0)
                   + np.log10(ei0))

    # Define freezing point. Why > -100?
    nan_mask = t.notnull()
    freezing = (t < 0) & (t > -100) & nan_mask

    # Set to Groff & Gratch values when freezing, otherwise just rh
    rh_wrt_ice_or_water = rh.where(~freezing & nan_mask,
                                   other=rh*(e_s_wtr/e_s_ice))
    return rh_wrt_ice_or_water


def calculate_specific_humidity(t, p, rh_wrt_ice_or_water):
    """Calculate specific humidity.

    Parameters
    ----------
    t : xr.DataArray
        Air temperature
    p : xr.DataArray
        Air pressure
    rh_wrt_ice_or_water : xr.DataArray
        Adjusted relative humidity

    Returns
    -------
    xr.DataArray
        Specific humidity (kg/kg)
    """
    # Saturation vapour pressure above 0 C (hPa)
    es_wtr = 10**(-7.90298 * (T_100 / (t + T_0) - 1) + 5.02808 * np.log10(T_100 / (t + T_0))
                  - 1.3816E-7 * (10**(11.344 * (1 - (t + T_0) / T_100)) - 1)
                  + 8.1328E-3 * (10**(-3.49149 * (T_100 / (t + T_0) -1)) - 1) + np.log10(ews))

    # Saturation vapour pressure below 0 C (hPa)
    es_ice = 10**(-9.09718 * (T_0 / (t + T_0) - 1) - 3.56654
                  * np.log10(T_0 / (t + T_0)) + 0.876793
                  * (1 - (t + T_0) / T_0)
                  + np.log10(ei0))

    # Specific humidity at saturation (incorrect below melting point)
    q_sat = eps * es_wtr / (p - (1 - eps) * es_wtr)

    # Replace saturation specific humidity values below melting point
    freezing = t < 0
    q_sat[freezing] = eps * es_ice[freezing] / (p[freezing] - (1 - eps) * es_ice[freezing])

    # Mask where temperature or pressure are null values
    q_nan = np.isnan(t) | np.isnan(p)
    q_sat[q_nan] = np.nan

    # Convert to kg/kg
    return rh_wrt_ice_or_water * q_sat / 100

def convert(qh: xr.DataArray
) -> xr.DataArray:
    """Convert specific humidity from kg/kg to g/kg units

    Parameters
    ----------
    qh : xr.DataArray
        Specific humidity (kg/kg)

    Returns
    -------
    xr.DataArray
        Specific humidity (g/kg)
    """
    return 1000 * qh


def fit_envelope(t, rh_wrt_ice_or_water,
                 bin_width=2.0,
                 percentile=0.95,
                 min_bin_samples=40,
                 min_samples=2000,
                 min_bins=5,
                 envelope_range=(75.0, 125.0),
                 max_spread=5.0,
                 smoothing=4.0,
                 tail_range=10.0,
                 cold_dip=20.0,
                 edge_gap=3.0,
                 edge_scatter=4.0,
):
    """Fit the upper envelope of the sub-freezing relative humidity of one
    sensor over one instrument period. Over snow and ice the highest
    humidities are assumed to be at saturation with respect to ice, so the
    departure of the envelope from 100 % is the bias of the sensor. This is
    not valid over land: do not use it for bedrock stations.

    The envelope is the given percentile of the humidity in air temperature
    bins, whether it lies above or below 100 %: over an instrument period the
    air is expected to reach saturation, so the upper edge of the data is
    brought to 100 % in both directions.

    Where many values gather at the top, the percentile is a good measure of the
    edge. Where the humidities below it are spread out it is noisy, so the
    envelope is smoothed, the more so the further apart the 95th and 75th
    percentiles of a bin are. Colder than the first bin, where there are too
    few samples, the envelope is extrapolated linearly with the slope of its
    coldest part, as far as the factor limits of recalibrate allow.

    Two exceptions keep the envelope on the real upper edge. Where the 99th
    percentile of the bins makes a smooth line at or above saturation while the
    95th lies far below it (a thin band of saturated values above a dense
    cloud), the 99th percentile is the envelope. A coldest bin that falls far
    below the line of the bins next to it (a few samples of a separate cluster)
    is dropped, so that the tail continues the line instead of the dip.

    Parameters
    ----------
    t : array-like
        Air temperature (degrees C) of the instrument period
    rh_wrt_ice_or_water : array-like
        Relative humidity of the same period, before recalibration
    bin_width : float
        Air temperature bin width (degrees C)
    percentile : float
        Percentile (0-1) of the humidity that defines the envelope
    min_bin_samples : int
        Bins with fewer samples are not used
    min_samples : int
        Minimum number of sub-freezing samples needed for a fit
    min_bins : int
        Minimum number of bins needed for a fit
    envelope_range : tuple
        A fit with a median envelope outside this range is rejected, because
        it is a faulty sensor rather than a calibration bias. The lower limit
        is about what the factor limits of recalibrate (1.35) can correct
    max_spread : float
        Spread between the 95th and 75th percentiles of a bin at which the bin
        has a weight of 1 in the smoothing; the weight falls with the square
        of the spread
    smoothing : float
        Penalty on the curvature of the envelope. 0 keeps the percentiles
    tail_range : float
        The bins within this many degrees C of the coldest give the slope used
        colder than it
    cold_dip : float
        A coldest bin this many RH points below the line through the next four
        bins is dropped (at most twice)
    edge_gap : float
        The 99th percentile is the envelope if on average it is this many RH
        points above the 95th, ...
    edge_scatter : float
        ... if it scatters less than this (RH points) about a parabola of the
        air temperature, and if its median is at least 100 %

    Returns
    -------
    tuple of np.ndarray, or None
        Air temperatures and envelope, coldest first: two points of the cold
        extrapolation followed by the bins. None if the data do not support a
        fit
    """
    t = np.asarray(t, dtype=float)
    rh = np.asarray(rh_wrt_ice_or_water, dtype=float)
    keep = (t >= -70) & (t < 0) & (rh >= 20) & (rh <= 130)
    t, rh = t[keep], rh[keep]
    if len(t) < min_samples:
        return None

    # Bins are counted from 0 degC downwards
    bins = np.floor(t / bin_width)
    t_points, rh_points, spread, rh_top = [], [], [], []
    for b in np.unique(bins):
        in_bin = bins == b
        if in_bin.sum() < min_bin_samples:
            continue
        t_points.append(np.median(t[in_bin]))
        rh_points.append(np.quantile(rh[in_bin], percentile))
        spread.append(np.quantile(rh[in_bin], 0.95) - np.quantile(rh[in_bin], 0.75))
        rh_top.append(np.quantile(rh[in_bin], 0.99))
    if len(t_points) < min_bins:
        return None
    if not envelope_range[0] <= np.median(rh_points) <= envelope_range[1]:
        return None
    t_points, rh_points = np.array(t_points), np.array(rh_points)
    spread, rh_top = np.array(spread), np.array(rh_top)

    # A thin band of saturated values above the dense cloud: the 99th percentile
    # is the upper edge
    scatter = np.std(rh_top - np.polyval(np.polyfit(t_points, rh_top, 2), t_points))
    if (np.mean(rh_top - rh_points) >= edge_gap and scatter < edge_scatter
            and np.median(rh_top) >= 100.0):
        rh_points = rh_top

    # A coldest bin far below the line of the next ones is not the edge
    for _ in range(2):
        if len(t_points) <= min_bins:
            break
        line = np.polyfit(t_points[1:5], rh_points[1:5], 1)
        if rh_points[0] - np.polyval(line, t_points[0]) >= -cold_dip:
            break
        t_points, rh_points, spread = t_points[1:], rh_points[1:], spread[1:]

    # Smoothing that penalizes curvature (second derivative) and follows the
    # bins with a small spread
    weight = np.minimum((max_spread / np.maximum(spread, 1.0)) ** 2, 25.0)
    step = np.diff(t_points)
    curvature = np.zeros((len(t_points) - 2, len(t_points)))
    for i in range(len(t_points) - 2):
        curvature[i, i:i + 3] = 2 * np.array([1 / step[i],
                                              -1 / step[i] - 1 / step[i + 1],
                                              1 / step[i + 1]])
    rh_points = np.linalg.solve(np.diag(weight) + smoothing * curvature.T @ curvature,
                                weight * rh_points)

    # Linear extrapolation toward the coldest temperatures, down to -70 degC or
    # until the factor reaches its limit
    coldest = t_points <= t_points[0] + tail_range
    slope = np.polyfit(t_points[coldest], rh_points[coldest], 1)[0]
    limit = 100 / factor_min if slope < 0 else 100 / factor_max
    t_end = -70.0
    if slope != 0:
        t_end = max(t_end, t_points[0] + (limit - rh_points[0]) / slope)
    if t_end < t_points[0] - 0.1:
        t_tail = np.array([t_end, (t_end + t_points[0]) / 2])
        rh_points = np.append(rh_points[0] + slope * (t_tail - t_points[0]), rh_points)
        t_points = np.append(t_tail, t_points)

    return t_points, rh_points


def recalibrate(rh: xr.DataArray,
                t: xr.DataArray,
                calibrations: list,
                boom: str
) -> xr.DataArray:
    """Recalibrate sub-freezing relative humidity with the envelope of its
    instrument period (see fit_envelope). Within the period the humidity is
    multiplied by 100 / envelope(t), bounded to factor_min - factor_max. The
    envelope is interpolated with a shape-preserving cubic (PCHIP) and held
    constant colder than its first point. Warmer than the last point of the
    envelope the factor changes linearly to 1 at 0 degC, so that there is no jump
    between the humidities that are corrected and those that are not. The
    humidity is unchanged at or above 0 degC and outside all periods.

    Parameters
    ----------
    rh : xr.DataArray
        Relative humidity
    t : xr.DataArray
        Air temperature
    calibrations : list of dict
        Calibrations of the station configuration file. Each has the "boom"
        ("u" or "l"), the "start" and "end" dates of the instrument period
        ("" if open ended) and the air temperatures "t" and "envelope" of the
        envelope, coldest first
    boom : str
        Boom of the humidity, only its calibrations are used

    Returns
    -------
    xr.DataArray
        Recalibrated relative humidity (not capped at 100 %)
    """
    time = rh["time"].values
    factor = np.ones(len(time))
    for c in calibrations:
        if c["boom"] != boom:
            continue
        in_period = np.ones(len(time), dtype=bool)
        if c["start"]:
            in_period &= time >= np.datetime64(c["start"])
        if c["end"]:
            in_period &= time < np.datetime64(c["end"])
        apply = in_period & (t.values < 0) & (t.values <= c["t"][-1])
        envelope = PchipInterpolator(c["t"], c["envelope"])(
            np.maximum(t.values[apply], c["t"][0]))
        factor[apply] = np.clip(100 / envelope, factor_min, factor_max)

        # warmer than the last point the factor goes linearly to 1 at 0 degC
        last = np.clip(100 / c["envelope"][-1], factor_min, factor_max)
        warm = in_period & (t.values > c["t"][-1]) & (t.values < 0)
        factor[warm] = last + (1 - last) * (t.values[warm] - c["t"][-1]) / (0 - c["t"][-1])

    return rh * xr.DataArray(factor, coords={"time": rh["time"]}, dims="time")
