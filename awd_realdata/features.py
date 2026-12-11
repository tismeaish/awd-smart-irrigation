"""Feature construction for 24-hour-ahead soil-moisture forecasting.

Forecast set-up (direct multi-horizon):
    at origin t, predict  y(t+k) - y(t)  for k = 1..24
from
    * the sensor state up to t           (what the field looks like now)
    * a weather forecast for t+1..t+k    (rain, temperature, humidity, ETc)
    * the planned pump minutes t+1..t+k  (the control input -- set to 0 to get
                                           the "if we do nothing" dry-down curve
                                           the decision layer needs)

Two feature sets are built so the "do we need 100+ features?" question is
answered by experiment, not opinion:
    LEAN   -- ~20 physically motivated features
    KITCHEN_SINK -- ~190 generic lags/rolling stats (the old-notebook style)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

H = C.FORECAST_HORIZON_H


# --------------------------------------------------------------------------
# Weather forecast generation
# --------------------------------------------------------------------------
def make_weather_forecast(h: pd.DataFrame, mode: str = "noisy", seed: int = C.SEED) -> dict:
    """Return forecast arrays of shape (n_hours, H) for every possible origin.

    mode="oracle": the actual future weather (upper bound on forecast value).
    mode="noisy":  actual future + realistic NWP-like errors. There is no
        archived forecast for this plot, so errors are simulated: temperature
        sd grows 0.6->1.5 C over 24 h, RH sd 4->8 %, ETc +/-12 %, and rain gets
        timing shifts (+/-3 h), amount error (log-normal sd 0.6), 20 % missed
        events and 8 % false alarms. In deployment this function is replaced
        by an API pull (e.g. Open-Meteo / IMD) with the same output shape.
    """
    n = len(h)
    idx = np.arange(n)[:, None] + np.arange(1, H + 1)[None, :]
    valid = idx < n
    idx_c = np.minimum(idx, n - 1)

    out = {}
    for col in ["temp", "rh", "etc", "rain", "vpd"]:
        out[col] = np.where(valid, h[col].values[idx_c], np.nan)

    if mode == "oracle":
        return out
    rng = np.random.default_rng(seed)
    lead = np.arange(1, H + 1)[None, :] / H
    out["temp"] = out["temp"] + rng.normal(0, 1, (n, H)) * (0.6 + 0.9 * lead)
    out["rh"] = np.clip(out["rh"] + rng.normal(0, 1, (n, H)) * (4 + 4 * lead), 5, 100)
    out["etc"] = out["etc"] * rng.lognormal(0, 0.12, (n, H))
    es = 0.6108 * np.exp(17.27 * out["temp"] / (out["temp"] + 237.3))
    out["vpd"] = es * (1 - out["rh"] / 100)

    rain = out["rain"].copy()
    shifts = rng.integers(-3, 4, n)
    for i in range(n):
        if shifts[i]:
            rain[i] = np.roll(rain[i], shifts[i])
    rain = rain * rng.lognormal(0, 0.6, (n, 1))
    has_rain = np.nansum(rain, axis=1) > 0
    miss = has_rain & (rng.random(n) < 0.20)
    rain[miss] = 0.0
    false_alarm = (~has_rain) & (rng.random(n) < 0.08)
    for i in np.where(false_alarm)[0]:
        start = rng.integers(0, H - 3)
        rain[i, start:start + 3] = rng.gamma(2.0, 1.2, 3)
    out["rain"] = np.where(valid, rain, np.nan)
    return out


# --------------------------------------------------------------------------
# Origin-time (state) features
# --------------------------------------------------------------------------
def state_features(h: pd.DataFrame) -> pd.DataFrame:
    sm = h["sm"]
    f = pd.DataFrame(index=h.index)
    f["sm"] = sm
    for lag in (1, 3, 6, 24):
        f[f"sm_d{lag}"] = sm - sm.shift(lag)
    f["sm_min24"] = sm.rolling(24, min_periods=1).min()
    f["rain_last24"] = h["rain"].rolling(24, min_periods=1).sum()
    f["rain_last72"] = h["rain"].rolling(72, min_periods=1).sum()
    f["etc_last24"] = h["etc"].rolling(24, min_periods=1).sum()
    f["pump_last24"] = h["pump_min"].rolling(24, min_periods=1).sum()
    irr_time = pd.Series(np.where(h["pump_min"] > 0, np.arange(len(h)), np.nan), index=h.index).ffill()
    f["hrs_since_irrig"] = (np.arange(len(h)) - irr_time).fillna(999).clip(upper=240)
    f["temp"] = h["temp"]
    f["vpd"] = h["vpd"]
    hr = h.index.hour
    f["sin_hour"] = np.sin(2 * np.pi * hr / 24)
    f["cos_hour"] = np.cos(2 * np.pi * hr / 24)
    return f.bfill()


def kitchen_sink_state_features(h: pd.DataFrame) -> pd.DataFrame:
    """~190 generic features: the 'engineer everything' approach."""
    cols = {}
    for lag in range(1, 25):
        cols[f"sm_lag{lag}"] = h["sm"].shift(lag)
    for col in ["sm", "temp", "rh", "rain", "light", "etc", "vpd"]:
        for w in (3, 6, 12, 24, 48, 72):
            r = h[col].rolling(w, min_periods=1)
            cols[f"{col}_mean{w}"] = r.mean()
            cols[f"{col}_std{w}"] = r.std()
            cols[f"{col}_min{w}"] = r.min()
            cols[f"{col}_max{w}"] = r.max()
    cols["heat_load"] = (h["temp"] - 30).clip(lower=0)
    cols["stress_index"] = (1 - h["sm"] / 100) * h["et0"] * 24
    doy = h.index.dayofyear
    cols["sin_doy"] = pd.Series(np.sin(2 * np.pi * doy / 365), index=h.index)
    cols["cos_doy"] = pd.Series(np.cos(2 * np.pi * doy / 365), index=h.index)
    f = pd.concat([state_features(h), pd.DataFrame(cols)], axis=1)
    f = f.loc[:, ~f.columns.duplicated()]
    return f.bfill().fillna(0)


# --------------------------------------------------------------------------
# Direct multi-horizon design matrix
# --------------------------------------------------------------------------
HORIZON_FEATURES = ["k", "fc_rain_cum", "fc_rain_24h", "fc_etc_cum", "fc_temp_mean",
                    "fc_rh_mean", "fc_vpd_max", "plan_pump_cum", "sin_target_hour",
                    "cos_target_hour"]


def future_pump_matrix(h: pd.DataFrame) -> np.ndarray:
    n = len(h)
    idx = np.minimum(np.arange(n)[:, None] + np.arange(1, H + 1)[None, :], n - 1)
    return h["pump_min"].values[idx]


def build_direct(h: pd.DataFrame, origins: np.ndarray, state: pd.DataFrame,
                 fc: dict, pump_plan: np.ndarray | None = None,
                 with_target: bool = True) -> pd.DataFrame:
    """Stack (origin, k) rows. pump_plan: (n_hours, H) planned pump minutes;
    defaults to what actually happened (for training/evaluation)."""
    if pump_plan is None:
        pump_plan = future_pump_matrix(h)
    origins = np.asarray(origins)
    no = len(origins)
    ks = np.arange(1, H + 1)

    def cum(a):
        return np.nancumsum(a[origins], axis=1)

    k_grid = np.broadcast_to(ks, (no, H))
    rain_cum = cum(fc["rain"])
    etc_cum = cum(fc["etc"])
    temp_mean = cum(fc["temp"]) / k_grid
    rh_mean = cum(fc["rh"]) / k_grid
    vpd_max = np.maximum.accumulate(np.nan_to_num(fc["vpd"][origins]), axis=1)
    pump_cum = np.cumsum(pump_plan[origins], axis=1)
    target_hour = (h.index.hour.values[origins][:, None] + ks[None, :]) % 24

    hz = pd.DataFrame({
        "k": k_grid.ravel(),
        "fc_rain_cum": rain_cum.ravel(),
        "fc_rain_24h": np.repeat(rain_cum[:, -1], H),
        "fc_etc_cum": etc_cum.ravel(),
        "fc_temp_mean": temp_mean.ravel(),
        "fc_rh_mean": rh_mean.ravel(),
        "fc_vpd_max": vpd_max.ravel(),
        "plan_pump_cum": pump_cum.ravel(),
        "sin_target_hour": np.sin(2 * np.pi * target_hour / 24).ravel(),
        "cos_target_hour": np.cos(2 * np.pi * target_hour / 24).ravel(),
    })
    st = state.iloc[np.repeat(origins, H)].reset_index(drop=True)
    X = pd.concat([st, hz], axis=1)
    X["origin"] = np.repeat(origins, H)
    if with_target:
        tgt_idx = np.minimum(origins[:, None] + ks[None, :], len(h) - 1)
        y = h["sm"].values[tgt_idx] - h["sm"].values[origins][:, None]
        X["y_delta"] = y.ravel()
    return X
