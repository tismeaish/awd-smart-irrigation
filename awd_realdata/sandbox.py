"""Physics-informed paddy-field sandbox: manufactures a field-tube WATER LEVEL
series (and the sensor's view of it) from the REAL Ponneri weather drivers.

What is real and what is manufactured
-------------------------------------
REAL (from the Ponneri dataset): hourly rain, temperature, RH, light/VPD, the
recomputed ET0 -> ETc, the diurnal and day-to-day weather sequence, the crop
calendar position of each day.
MANUFACTURED (physics + assumptions): field water level, irrigation, overflow,
percolation, the ultrasonic reading, and a soil-moisture proxy. Soil/bund
parameters are sampled from literature ranges for South-Indian paddy soils, so
the sandbox is a family of plausible fields, not a model of the Ponneri plot.

Everything trained here learns the simulator. Use it to (1) test the pipeline
end to end before field data exists, (2) compare model CLASSES under controlled
noise, soil shift and irrigation patterns, (3) estimate how much field data a
new site needs, (4) bound the decision-level value of forecasts. Never report
sandbox numbers as field performance.

Water balance (hourly, mm of water; level h in cm, + = ponded):
    storage S(h) = 10*h            if h >= 0      (free water)
                 = 10*Sy*h         if h <  0      (drainable pore space)
    S' = S + rain + irrigation - ETc*f(h) - losses(h)
    losses(h) = (perc*(1 + h/40) + seep*h/5)/24 * (1 + d_t)   if h >= 0
                (Darcy: deeper ponding = more head = more seepage through
                 bunds and more percolation; seep is the rate at 5 cm)
              = perc/24 * exp(h/lam) * (1 + d_t)   if h <  0   (drains slower as it dries)
    overflow  = max(0, h' - bund)  -> h' capped at bund (rain on a full field is lost)
    d_t: AR(1) unmodelled loss variability (cracks, rat holes, neighbour seepage)
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from . import config as C

AREA_M2 = C.PLOT_AREA_M2
FLOW_L_MIN = C.PUMP_FLOW_L_PER_MIN
MM_PER_PUMP_MIN = FLOW_L_MIN / AREA_M2          # 90 L/min on 500 m2 = 0.18 mm/min
H_MIN = -60.0


# --------------------------------------------------------------------------
@dataclass
class Soil:
    perc: float      # percolation when ponded, mm/day
    seep: float      # bund seepage when ponded, mm/day
    sy: float        # specific yield of the puddled layer (-)
    lam: float       # cm scale over which percolation decays below the surface
    bund: float      # bund height above soil surface, cm
    et_dry: float    # level (cm) below which ET starts to fall (root-zone drying)

    def as_dict(self):
        return asdict(self)


def sample_soils(n, rng, shift=False):
    """Literature-ish ranges for puddled paddy (clay loam .. sandy loam).
    shift=True draws from a sandier/leakier range than training: the
    'Chengalpattu is not Ponneri' stress test."""
    out = []
    for _ in range(n):
        if shift:
            perc, seep, sy = rng.uniform(9, 14), rng.uniform(3, 6), rng.uniform(0.14, 0.22)
        else:
            perc, seep, sy = rng.uniform(2, 8), rng.uniform(0.5, 3), rng.uniform(0.05, 0.14)
        out.append(Soil(perc=perc, seep=seep, sy=sy, lam=rng.uniform(10, 25),
                        bund=rng.uniform(12, 18), et_dry=rng.uniform(-25, -15)))
    return out


def bootstrap_weather(h, rng, block_days=3, rain_scale=1.0, no_awd_windows=None):
    """New pseudo-season from the real Ponneri hours: moving-block bootstrap of
    whole days (keeps diurnal cycles and multi-day rain spells), stitched onto
    the original calendar so crop stages stay in place."""
    days = len(h) // 24
    order = []
    while len(order) < days:
        s = rng.integers(0, days - block_days + 1)
        order.extend(range(s, s + block_days))
    order = order[:days]
    idx = np.concatenate([np.arange(d * 24, d * 24 + 24) for d in order])
    w = h.iloc[idx].copy()
    w.index = h.index
    for col in ["dat", "stage", "awd_allowed", "kc"]:
        w[col] = h[col].values
    if no_awd_windows is not None:   # e.g. IRRI: flood DAT<15 and 1 wk either side of flowering
        dat = w["dat"].values
        w["awd_allowed"] = ~np.any([(dat >= a) & (dat < b) for a, b in no_awd_windows], axis=0)
    w["rain"] = w["rain"] * rain_scale
    w["etc"] = w["kc"] * w["et0"]
    return w


# --------------------------------------------------------------------------
def storage(h, sy):
    return np.where(h >= 0, 10 * h, 10 * sy * h)


def level_from_storage(s, sy):
    return np.where(s >= 0, s / 10, s / (10 * sy))


def et_factor(h, et_dry):
    return np.clip(1 + (h - et_dry) / 30, 0.4, 1.0)


def step_physics(h, rain, etc, irr_mm, soil: Soil, d=0.0):
    """One hour. Vectorised over arrays of h. Returns (h_new, overflow_mm, loss_mm)."""
    h = np.asarray(h, float)
    hp = np.maximum(h, 0)
    loss = np.where(h >= 0, (soil.perc * (1 + hp / 40) + soil.seep * hp / 5) / 24,
                    soil.perc / 24 * np.exp(np.minimum(h, 0) / soil.lam)) * (1 + d)
    et = etc * et_factor(h, soil.et_dry)
    s = storage(h, soil.sy) + rain + irr_mm - et - loss
    hn = level_from_storage(s, soil.sy)
    over = np.maximum(hn - soil.bund, 0) * 10
    hn = np.clip(hn, H_MIN, soil.bund)
    return hn, over, loss + et


# --------------------------------------------------------------------------
@dataclass
class SensorModel:
    """Ultrasonic in a perforated field tube.
    mount: sensor height above soil surface (cm). Must clear the blind zone
    (~20-25 cm for JSN-SR04T-type modules) above the highest water (bund).
    tube_bottom: tube depth below surface; below it the sensor sees the tube
    bottom / residual water, so readings floor there."""
    mount: float = 45.0
    tube_bottom: float = -20.0
    noise_cm: float = 0.3            # after median-of-pings
    temp_compensated: bool = True
    t_cal: float = 25.0
    dropout_p: float = 0.01
    spike_p: float = 0.003

    def reading(self, h_true, temp, noise):
        dist = self.mount - max(h_true, self.tube_bottom)
        if not self.temp_compensated:   # speed of sound changes ~0.17 % per C
            dist *= 1 + 0.0017 * (temp - self.t_cal)
        return self.mount - dist + noise


def clean_level(obs, tube_bottom=-20.0, bund=20.0, jump=3.0, inflow_mm=None):
    """Causal cleaning with jump CONFIRMATION (usable live, 1-h delay on jumps).
    A reading that jumps > `jump` cm from the last accepted value is held; it is
    accepted if the next reading confirms it (within `jump` of the held one),
    otherwise discarded as a spike.

    A plain "reject jumps > 3 cm" filter is WRONG for paddy: below the surface
    (Sy ~0.1) pumping 10 mm/h raises the tube level ~10 cm/h, so real refill
    readings get thrown away and the controller sees a stale level for hours.
    Physics-informed allowance: an upward jump that the measured rain + pump
    inflow of that hour can explain (inflow / (10 * Sy_min)) is accepted at once.
    (In the field, sampling every few minutes while the pump runs does the same.)"""
    c = LiveCleaner(np.nan, tube_bottom, bund, jump)
    inflow = np.zeros(len(obs)) if inflow_mm is None else np.asarray(inflow_mm, float)
    return pd.Series([c(o, f) for o, f in zip(np.asarray(obs, float), inflow)]).bfill().values


class LiveCleaner:
    """The cleaning rule, one reading at a time (what runs in the control loop)."""

    def __init__(self, init, lo, hi, jump=3.0):
        self.acc, self.pending, self.lo, self.hi, self.jump = init, np.nan, lo, hi, jump

    SY_MIN = 0.05

    def __call__(self, o, inflow_mm=0.0):
        if not np.isnan(o):
            up_ok = inflow_mm / (10 * self.SY_MIN) + self.jump
            if np.isnan(self.acc) or -self.jump <= o - self.acc <= up_ok:
                self.acc, self.pending = o, np.nan
            elif not np.isnan(self.pending) and abs(o - self.pending) <= self.jump:
                self.acc, self.pending = o, np.nan      # confirmed jump
            else:
                self.pending = o                        # hold for confirmation
        if np.isnan(self.acc):
            return np.nan
        return float(min(max(self.acc, self.lo - 1), self.hi + 1))


# --------------------------------------------------------------------------
# Irrigation policies (see the controllers below for the rules)
FLOOD_LOW, FLOOD_TARGET = 2.0, 5.0          # AWD's own "keep flooded" stages
FARMER_LOW, FARMER_TARGET = 3.0, 8.0        # conventional continuous flooding (5-10 cm)
AWD_TRIGGER, AWD_TARGET = -15.0, 5.0
STRESS_LEVEL = -25.0     # true level below this ~ root-zone water stress (proxy)


class _Refill:
    def __init__(self):
        self.on, self.target = False, AWD_TARGET

    def pump_minutes(self, obs, sy_guess=0.1):
        need_mm = max(0.0, float(storage(self.target, sy_guess) - storage(obs, sy_guess)))
        return float(min(60.0, need_mm / MM_PER_PUMP_MIN))


def simulate_field(w: pd.DataFrame, soil: Soil, policy: str, seed: int, sensor=None,
                   predictor=None, fc=None, defer_rain_mm=10.0, rain_trust=0.7,
                   excitation=None):
    """Simulate one season hour by hour under a controller.

    policy: 'flood' | 'awd' | 'awd_random' (excitation for learning) | 'predictive'
    predictor(t, clean_obs_history, rain, etc, pump, fc_rain, fc_etc, plan) -> 24-h
    level forecast; only used by 'predictive'.
    Returns a frame with the weather drivers plus level_true, level_obs, pump_min,
    irr_mm, overflow_mm, loss_mm, vwc (proxy)."""
    rng = np.random.default_rng(seed)
    sensor = sensor or SensorModel()
    n = len(w)
    rain, etc, temp = w["rain"].values, w["etc"].values, w["temp"].values
    awd_ok = w["awd_allowed"].values
    d = np.zeros(n)
    for i in range(1, n):
        d[i] = 0.97 * d[i - 1] + rng.normal(0, 0.06)
    h_true = np.zeros(n)
    h_true[0] = FLOOD_TARGET
    obs = np.full(n, np.nan)
    pump = np.zeros(n)
    over = np.zeros(n)
    loss = np.zeros(n)
    ref = _Refill()
    noise = rng.normal(0, sensor.noise_cm, n)
    spike = np.where(rng.random(n) < sensor.spike_p,
                     rng.choice([-1, 1], n) * rng.uniform(5, 15, n), 0.0)
    drop = rng.random(n) < sensor.dropout_p
    exc = excitation or {}
    cyc_trigger = rng.uniform(*exc.get("trigger", (-20, -8)))
    cyc_target = rng.uniform(*exc.get("target", (2, 7)))
    cleaner = LiveCleaner(FLOOD_TARGET, sensor.tube_bottom, soil.bund + 5)
    clean_hist = np.zeros(n)

    for t in range(n - 1):
        o = sensor.reading(h_true[t], temp[t], noise[t]) + spike[t]
        obs[t] = np.nan if drop[t] else o
        o_clean = cleaner(obs[t], rain[t] + pump[t] * MM_PER_PUMP_MIN)
        clean_hist[t] = o_clean

        flood_stage = not awd_ok[t]
        u = 0.0
        if policy == "flood":
            if o_clean < FARMER_LOW:
                ref.on, ref.target = True, FARMER_TARGET
        elif flood_stage and policy in ("awd", "awd_random"):
            if o_clean < FLOOD_LOW:
                ref.on, ref.target = True, FLOOD_TARGET
        elif policy == "awd":
            if o_clean <= AWD_TRIGGER:
                ref.on, ref.target = True, AWD_TARGET
        elif policy == "awd_random":
            if o_clean <= cyc_trigger:
                ref.on, ref.target = True, cyc_target
                cyc_trigger = rng.uniform(*exc.get("trigger", (-20, -8)))
                cyc_target = rng.uniform(*exc.get("target", (2, 7)))
            if not ref.on and rng.random() < exc.get("pulse_p", 0.01):
                u = float(rng.uniform(10, 60))        # random extra pulse
        elif policy == "predictive":
            k = min(24, n - 1 - t)
            f_rain = np.nan_to_num(fc["rain"][t][:k])
            f_etc = np.nan_to_num(fc["etc"][t][:k])
            rain24 = float(f_rain.sum()) * rain_trust
            dry = predictor(t, clean_hist, rain, etc, pump, f_rain * rain_trust, f_etc, np.zeros(k)) \
                if k > 0 else np.array([o_clean])
            trig = FLOOD_LOW if flood_stage else AWD_TRIGGER
            target = FLOOD_TARGET if flood_stage else AWD_TARGET
            need = o_clean <= trig or (k > 0 and dry[0] <= trig)
            if need and not ref.on:
                # defer if enough trusted rain is coming and the forecast stays safe
                safe_floor = 0.0 if flood_stage else STRESS_LEVEL + 3
                if rain24 >= defer_rain_mm and dry.min() > safe_floor:
                    need = False
            if need and not ref.on:
                ref.on = True
                # leave bund storage for forecast rain: smaller refill
                ref.target = (min(target, 1.0) if rain24 >= defer_rain_mm else target)
        if ref.on:
            if o_clean >= ref.target - 0.2:
                ref.on = False
            else:
                u = ref.pump_minutes(o_clean)
        pump[t + 1] = u
        hn, ov, ls = step_physics(h_true[t], rain[t + 1], etc[t + 1], u * MM_PER_PUMP_MIN, soil, d[t + 1])
        h_true[t + 1], over[t + 1], loss[t + 1] = float(hn), float(ov), float(ls)
    t = n - 1
    obs[t] = sensor.reading(h_true[t], temp[t], noise[t])
    obs_raw = obs

    out = w.copy()
    out["level_true"] = h_true
    out["level_obs_raw"] = obs_raw
    out["level_obs"] = clean_level(obs_raw, sensor.tube_bottom, soil.bund + 5,
                                   inflow_mm=rain + pump * MM_PER_PUMP_MIN)
    out["pump_min"] = pump
    out["irr_mm"] = pump * MM_PER_PUMP_MIN
    out["overflow_mm"] = over
    out["loss_mm"] = loss
    theta_s, theta_r = 45.0, 22.0
    out["vwc_proxy"] = np.where(h_true >= 0, theta_s,
                                theta_r + (theta_s - theta_r) * np.exp(h_true / 25)) \
        + rng.normal(0, 0.5, n)
    out["sm"] = out["level_obs"]          # models in models.py forecast column 'sm'
    return out


def season_kpis(sim: pd.DataFrame, start=0):
    s = sim.iloc[start:]
    flood_stage = ~s["awd_allowed"].values
    return {
        "irrigation_mm": round(float(s["irr_mm"].sum()), 0),
        "rain_mm": round(float(s["rain"].sum()), 0),
        "overflow_mm": round(float(s["overflow_mm"].sum()), 0),
        "losses_mm": round(float(s["loss_mm"].sum()), 0),
        "pump_starts": int(((s["pump_min"].values[1:] > 0) & (s["pump_min"].values[:-1] == 0)).sum()),
        "hrs_stress": int((s["level_true"] < STRESS_LEVEL).sum()),
        "hrs_dry_in_flood_stage": int(((s["level_true"] < 0) & flood_stage).sum()),
        "hrs_ponded_%": round(100 * float((s["level_true"] > 0).mean()), 1),
    }


# --------------------------------------------------------------------------
class PhysicsLevelModel:
    """Grey-box forecaster: the sandbox's equations with UNKNOWN soil parameters,
    fitted by least squares on multi-step (12 h) rollouts, plus a STATE FILTER.

    Why a filter: storage per cm is 10 mm when ponded but only 10*Sy mm below
    the surface, so 0.3 cm of sensor noise around 0 cm flips the model between
    "ponded" and "draining 10x faster". Forecasts therefore start from a
    filtered state  x_t = f(x_{t-1}, inputs);  x_t += K (obs_t - x_t), not from
    the raw reading. When the tube is dry (reading at the tube bottom) the
    filter does not update, so the model keeps tracking the level BELOW the
    tube where the sensor is blind. Bund height is assumed measured.
    This is the model class proposed for the real field
    (prior -> fit after 2-3 dry-downs -> periodic refits)."""

    name = "8_Physics_greybox"
    names = ["perc", "seep", "sy", "lam", "et_dry"]

    def __init__(self, bund=15.0, fit_h=12, origin_step=6, floor=-20.0, gain=0.3):
        self.bund, self.fit_h, self.step, self.floor, self.gain = bund, fit_h, origin_step, floor, gain
        self.p = np.array([5.0, 1.5, 0.1, 15.0, -20.0])

    def _soil(self, p):
        return Soil(perc=p[0], seep=p[1], sy=p[2], lam=p[3], bund=self.bund, et_dry=p[4])

    def _update(self, x, o, floor):
        if np.isnan(o):
            return x
        if o <= floor + 0.5:             # dry tube: only know the level is at/below the floor
            return min(x, floor + 0.5)
        return x + self.gain * (o - x)

    def filter_states(self, sm, rain, etc, irr_mm, p=None, t0=0, x0=None, t1=None):
        soil = self._soil(self.p if p is None else p)
        t1 = len(sm) if t1 is None else t1
        x = np.empty(t1)
        xs = float(sm[t0]) if x0 is None else x0
        for t in range(t0, t1):
            if t > t0:
                xs = float(step_physics(np.array([xs]), rain[t], etc[t], irr_mm[t], soil)[0][0])
            xs = self._update(xs, sm[t], self.floor)
            x[t] = xs
        return x

    def filter_at(self, sm, rain, etc, irr_mm, origins, p=None, window=48):
        """Filtered state at each origin, running the filter over only the
        previous `window` hours -- vectorised across origins (fast)."""
        soil = self._soil(self.p if p is None else p)
        o = np.asarray(origins)
        s0 = np.maximum(o - window, 0)
        x = sm[s0].astype(float)
        fl = self.floor + 0.5
        for j in range(1, window + 1):
            t = np.minimum(s0 + j, o)
            active = (s0 + j) <= o
            xn, _, _ = step_physics(x, rain[t], etc[t], irr_mm[t], soil)
            ob = sm[t]
            upd = np.where(np.isnan(ob), xn,
                           np.where(ob <= fl, np.minimum(xn, fl), xn + self.gain * (ob - xn)))
            x = np.where(active, upd, x)
        return x

    def rollout(self, h0, rain, etc, irr_mm, p=None):
        soil = self._soil(self.p if p is None else p)
        h = np.asarray(h0, float).copy()
        out = np.empty((len(h), rain.shape[1]))
        for k in range(rain.shape[1]):
            h, _, _ = step_physics(h, rain[:, k], etc[:, k], irr_mm[:, k], soil)
            out[:, k] = np.maximum(h, self.floor)
        return out

    def fit_series(self, sm, rain, etc, pump_min, origins, surface_band=1.5):
        """Regime-separated identification: rollouts that START within
        +/-surface_band cm of the soil surface are skipped -- there 0.3 cm of
        noise decides which regime the model is in, and fitting through it
        biases Sy upward. Windows that start clearly ponded or clearly drained
        still cross the surface during the rollout, so both regimes and the
        transition are learned."""
        from scipy.optimize import least_squares

        irr = pump_min * MM_PER_PUMP_MIN
        o = np.asarray(origins)[:: self.step]
        o = o[np.abs(sm[o]) >= surface_band]
        idx = o[:, None] + np.arange(1, self.fit_h + 1)
        R, E_, I_ = rain[idx], etc[idx], irr[idx]
        Y = sm[idx]

        def resid(p):
            x0 = self.filter_at(sm, rain, etc, irr, o, p)
            return (self.rollout(x0, R, E_, I_, p) - Y).ravel()

        res = least_squares(resid, self.p, bounds=([0.2, 0.0, 0.02, 3, -40], [25, 10, 0.35, 60, -5]),
                            max_nfev=60, diff_step=0.02)
        self.p = res.x
        return self

    # interface used by evaluate.run_cv
    def fit(self, ctx, train_origins):
        h = ctx.h
        tr = np.asarray(train_origins)
        tr = tr[tr < len(h) - self.fit_h - 1]
        return self.fit_series(h["sm"].values, h["rain"].values, h["etc"].values,
                               h["pump_min"].values, tr)

    def predict(self, ctx, origins, fc, pump_plan=None):
        from .features import future_pump_matrix

        h = ctx.h
        plan = future_pump_matrix(h) if pump_plan is None else pump_plan
        o = np.asarray(origins)
        sm, irr = h["sm"].values, h["pump_min"].values * MM_PER_PUMP_MIN
        x0 = self.filter_at(sm, h["rain"].values, h["etc"].values, irr, o)
        return self.rollout(x0, np.nan_to_num(fc["rain"][o]), np.nan_to_num(fc["etc"][o]),
                            plan[o] * MM_PER_PUMP_MIN)

    def predictor(self):
        """Callable for simulate_field(policy='predictive'); keeps its own
        filter state and advances it incrementally each hour."""
        st = {"t": None, "x": None}
        soil = self._soil(self.p)

        def f(t, obs, rain, etc, pump, f_rain, f_etc, plan):
            if st["t"] is None:
                st["t"], st["x"] = t, self._update(float(obs[t]), obs[t], self.floor)
            while st["t"] < t:
                k = st["t"] + 1
                xs = float(step_physics(np.array([st["x"]]), rain[k], etc[k], pump[k] * MM_PER_PUMP_MIN, soil)[0][0])
                st["x"], st["t"] = self._update(xs, obs[k], self.floor), k
            return self.rollout(np.array([st["x"]]), f_rain[None, :], f_etc[None, :],
                                plan[None, :] * MM_PER_PUMP_MIN)[0]
        return f

    @property
    def params(self):
        return dict(zip(self.names, np.round(self.p, 3)))
