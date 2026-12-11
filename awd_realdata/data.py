"""Load, clean and resample the Thiruvallur smart-irrigation dataset.

Design choices (each one answers a specific property of THIS dataset):

* We rebuild the hourly table from the raw 15-min file instead of using the
  authors' 02_hourly file, so every cleaning step is ours and auditable.
* Soil moisture = median of the valid probes. Probes 2 and 3 are clean; probe 1
  carries the injected SM_Disconnection / SM_Saturation faults. With three
  probes the median is the "majority-consistent" reading (one bad probe can't
  move it), which mirrors the majority-vote pump logic of the original system.
* Temp_Spike records are blanked and interpolated rather than dropped, so the
  hourly grid stays complete (forecast models need a regular grid).
* The dataset's et0_mm_per_day column averages ~0.8 mm/day over Jan-Mar, which
  is 4-6x below Hargreaves-Samani for Tamil Nadu's dry season, so ET0 is
  recomputed from daily Tmax/Tmin + latitude (FAO-56 eq. 21 + 52) and spread
  over the day in proportion to measured light.
* Crop stage is not in the data; it is derived from an assumed transplant date
  (config.TRANSPLANT_DATE) and enters the forecast only as ETc = Kc * ET0.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(C.RAW_15MIN, parse_dates=["timestamp"])
    return df.sort_values("timestamp").reset_index(drop=True)


def clean_15min(raw: pd.DataFrame) -> pd.DataFrame:
    df = raw.copy()
    fault = df["sensor_fault_type"].fillna("None")

    p1 = df["soil_moisture_probe1_pct"].where(
        ~fault.isin(["SM_Disconnection", "SM_Saturation"])
    )
    p1 = p1.where(p1.between(5, 60))
    probes = pd.concat(
        [p1, df["soil_moisture_probe2_pct"], df["soil_moisture_probe3_pct"]], axis=1
    )
    df["sm"] = probes.median(axis=1, skipna=True)
    df["n_valid_probes"] = probes.notna().sum(axis=1)

    t = df["temperature_C"].where(fault != "Temp_Spike")
    t = t.where(t.between(10, 45))
    df["temp"] = t.interpolate(limit_direction="both")
    df["rh"] = df["relative_humidity_pct"]
    df["light"] = df["light_intensity_lux"]
    df["rain"] = df["rainfall_mm"]
    df["pump_min"] = df["pump_runtime_min"]
    df["irrig"] = df["irrigation_label"]
    df["was_flagged"] = (df["data_quality_flag"] != "GOOD").astype(int)
    return df[
        ["timestamp", "sm", "n_valid_probes", "temp", "rh", "light", "rain",
         "pump_min", "irrig", "was_flagged"]
    ]


def _extraterrestrial_radiation_mm(doy: np.ndarray, lat_deg: float) -> np.ndarray:
    """FAO-56 eq. 21, returned as mm/day equivalent evaporation (x 0.408)."""
    phi = np.deg2rad(lat_deg)
    dr = 1 + 0.033 * np.cos(2 * np.pi * doy / 365)
    delta = 0.409 * np.sin(2 * np.pi * doy / 365 - 1.39)
    ws = np.arccos(-np.tan(phi) * np.tan(delta))
    ra = (24 * 60 / np.pi) * 0.0820 * dr * (
        ws * np.sin(phi) * np.sin(delta) + np.cos(phi) * np.cos(delta) * np.sin(ws)
    )
    return 0.408 * ra


def stage_for_dat(dat: int) -> tuple[str, bool]:
    for lo, hi, name, awd in C.STAGE_WINDOWS:
        if lo <= dat < hi:
            return name, awd
    return C.STAGE_WINDOWS[-1][2], C.STAGE_WINDOWS[-1][3]


def to_hourly(clean: pd.DataFrame) -> pd.DataFrame:
    g = clean.set_index("timestamp").resample("1h")
    h = pd.DataFrame({
        "sm": g["sm"].mean(),
        "temp": g["temp"].mean(),
        "rh": g["rh"].mean(),
        "light": g["light"].mean(),
        "rain": g["rain"].sum(),
        "pump_min": g["pump_min"].sum(),
        "irrig": g["irrig"].max(),
        "flagged_frac": g["was_flagged"].mean(),
    })
    h["sm"] = h["sm"].interpolate(limit_direction="both")

    # VPD (kPa) from hourly means
    es = 0.6108 * np.exp(17.27 * h["temp"] / (h["temp"] + 237.3))
    h["vpd"] = es * (1 - h["rh"] / 100)

    # Hargreaves-Samani daily ET0, distributed by light
    day = h.index.normalize()
    daily = h.groupby(day)["temp"].agg(["max", "min", "mean"])
    ra = _extraterrestrial_radiation_mm(daily.index.dayofyear.values, C.LATITUDE_DEG)
    daily["et0_day"] = 0.0023 * (daily["mean"] + 17.8) * np.sqrt(
        (daily["max"] - daily["min"]).clip(lower=0)
    ) * ra
    light_share = h["light"] / h.groupby(day)["light"].transform("sum").replace(0, np.nan)
    light_share = light_share.fillna(1 / 24)
    h["et0"] = daily["et0_day"].reindex(day).values * light_share.values  # mm/h

    # Crop stage -> Kc -> ETc
    dat = (h.index.normalize() - pd.Timestamp(C.TRANSPLANT_DATE)).days + 1
    stages = [stage_for_dat(d) for d in dat]
    h["dat"] = dat
    h["stage"] = [s for s, _ in stages]
    h["awd_allowed"] = [a for _, a in stages]
    h["kc"] = h["stage"].map(C.KC_BY_STAGE)
    h["etc"] = h["kc"] * h["et0"]
    h.index.name = "timestamp"
    return h


def load_hourly() -> pd.DataFrame:
    return to_hourly(clean_15min(load_raw()))


def data_audit(h: pd.DataFrame, raw: pd.DataFrame | None = None) -> dict:
    """Facts about the dataset that shape every later modelling decision."""
    raw = load_raw() if raw is None else raw
    daily = h.resample("D").agg({"rain": "sum", "pump_min": "sum", "et0": "sum"})
    ev = h["irrig"].astype(int)
    gaps = ev.index[ev == 1].to_series().diff().dt.total_seconds().div(3600)
    sm_before = h["sm"].shift(1)[(ev == 1)]
    return {
        "hours": len(h),
        "days": int(len(h) / 24),
        "flagged_15min_records": int((raw["data_quality_flag"] != "GOOD").sum()),
        "total_rain_mm": round(float(h["rain"].sum()), 1),
        "rain_days_gt1mm": int((daily["rain"] > 1).sum()),
        "mean_pump_min_per_day": round(float(daily["pump_min"].mean()), 1),
        "median_gap_between_irrigations_h": float(gaps.median()),
        "sm_at_irrigation_median": round(float(sm_before.median()), 2),
        "sm_overall_median": round(float(h["sm"].median()), 2),
        "et0_recomputed_mean_mm_day": round(float(daily["et0"].mean()), 2),
        "et0_dataset_mean_mm_day": round(float(raw["et0_mm_per_day"].mean()), 2),
    }
