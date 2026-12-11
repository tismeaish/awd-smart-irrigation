"""Closed-loop simulation, online learning and the water-savings ledger.

PLANT (the "field"): the water-balance model fitted on all 90 days plus AR(1)
noise drawn from its own residuals -- a digital twin driven by the real
Jan-Mar 2024 weather. Every policy sees identical weather and identical noise
(common random numbers), so differences come from the policy alone.

POLICIES
  A manual_schedule   the pump log actually recorded in the dataset (~180 min/day,
                      a pulse every 3 h regardless of soil moisture)
  B basic_threshold   "if VWC < 17 % irrigate, refill to 22 %" -- the farmer rule
  C stage_threshold   B + stage-aware triggers (no AWD at establishment/flowering)
  D predictive_awd    C + 24-h forecast + heat bump + rain deferral (noisy forecasts)
  E predictive_oracle D with perfect weather forecasts (upper bound)

FEEDBACK LOOP (inside D/E, runs every hour)
  1. Recursive least squares re-estimates the controller's water-balance
     coefficients (drainage, ET, rain and pump response) from what the sensor
     actually did -- the model drifts toward this field's behaviour.
  2. Rain trust: every rain deferral is audited 24 h later against the rain
     the gauge actually recorded. If less than half the forecast rain fell,
     trust is cut (x0.85); otherwise it recovers (+0.05, max 1). Forecast rain
     is scaled by this trust before it enters the dry-down forecast, so a
     forecast source that over-promises rain gets discounted automatically.
  3. Savings ledger: a shadow copy of the basic threshold rule runs alongside
     the real controller on the learned model, driven by the measured weather.
     Its pump-minutes are the counterfactual water the farmer rule would have
     used; ledger saving = counterfactual - actual. Because this is a simulation, the ledger can be
     checked against the TRUE counterfactual (policy B run on the plant).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .decision import DecisionParams, decide, effective_trigger
from .features import make_weather_forecast
from .models import WaterBalanceOLS

H = C.FORECAST_HORIZON_H


# --------------------------------------------------------------------------
@dataclass
class Plant:
    """Deterministic water balance (OLS on all 90 days) + an AR(1) output
    disturbance fitted to the gap between the real sensor series and the
    model's free-run replay of the real pump log. The disturbance stands for
    everything the water balance does not see (seepage, probe drift, bund
    leaks); it is what the controller's sensor reading wanders by."""
    theta: np.ndarray          # [b0, b_sm, b_etc_n, b_rain_n, b_rain, b_pump_n, b_pump]
    phi: float
    innov_sd: float

    @classmethod
    def from_data(cls, h, ctx):
        wb = WaterBalanceOLS().fit(ctx, np.arange(len(h) - H - 1))
        theta = np.r_[wb.lr.intercept_, wb.lr.coef_]
        plant = cls(theta, 0.0, 0.0)
        det = plant.replay(h)
        r = (h["sm"].values - det)[24:]
        plant.phi = float(np.corrcoef(r[:-1], r[1:])[0, 1])
        plant.innov_sd = float(np.std(r[1:] - plant.phi * r[:-1]))
        return plant

    def replay(self, h):
        """Free-run of the deterministic model under the recorded pump log."""
        etc, rain, pump = h["etc"].values, h["rain"].values, h["pump_min"].values
        out = np.empty(len(h))
        s = h["sm"].values[0]
        for t in range(len(h)):
            out[t] = s
            if t < len(h) - 1:
                s = self.step(s, etc[t + 1], rain[t + 1], rain[t], pump[t + 1], pump[t])
        return out

    def noise(self, n, seed):
        rng = np.random.default_rng(seed)
        e = np.zeros(n)
        for i in range(1, n):
            e[i] = self.phi * e[i - 1] + rng.normal(0, self.innov_sd)
        return e

    def step(self, s, etc_n, rain_n, rain, pump_n, pump):
        x = np.array([1, s, etc_n, rain_n, rain, pump_n, pump])
        return float(np.clip(s + x @ self.theta, 5, C.VWC_SATURATION + 3))


class RLSModel:
    """Controller's own water-balance model, updated online."""

    def __init__(self, theta0, P0_scale=1e-2, lam=0.999):
        self.theta = np.array(theta0, float)
        self.P = np.eye(len(theta0)) * P0_scale
        self.lam = lam

    def update(self, x, y):
        Px = self.P @ x
        k = Px / (self.lam + x @ Px)
        self.theta = self.theta + k * (y - x @ self.theta)
        self.P = (self.P - np.outer(k, Px)) / self.lam

    @property
    def pump_gain(self):
        return max(self.theta[5] + self.theta[6], 1e-3)

    def rollout(self, sm0, rain_prev, pump_prev, etc, rain, pump):
        b = self.theta
        sm, rp, pp = sm0, rain_prev, pump_prev
        out = np.empty(len(etc))
        for k in range(len(etc)):
            sm = sm + b[0] + b[1] * sm + b[2] * etc[k] + b[3] * rain[k] + b[4] * rp \
                + b[5] * pump[k] + b[6] * pp
            out[k] = sm
            rp, pp = rain[k], pump[k]
        return out


# --------------------------------------------------------------------------
@dataclass
class SimResult:
    name: str
    sm: np.ndarray
    pump: np.ndarray
    log: pd.DataFrame = field(default=None)
    ledger: pd.DataFrame = field(default=None)
    rain_trust: np.ndarray = field(default=None)


def _pump_minutes(sm, target, gain):
    return float(np.clip((target - sm) / gain, 10, 60))


class _BasicRuleController:
    """The 'if below threshold, irrigate' rule with refill hysteresis."""

    def __init__(self, trigger, target):
        self.trigger, self.target, self.refilling = trigger, target, False

    def __call__(self, sm, gain, trigger=None):
        trig = self.trigger if trigger is None else trigger
        if sm < trig:
            self.refilling = True
        if self.refilling and sm >= self.target:
            self.refilling = False
        return _pump_minutes(sm, self.target, gain) if self.refilling else 0.0


def simulate(h, plant, policy, noise, controller_theta=None, fc=None,
             params: DecisionParams | None = None, start=0, learn=True):
    """Run one policy hour-by-hour from hour `start` to the end of the data.

    Plant state x (deterministic water balance) + disturbance -> sensor sm.
    Controllers only ever see sm (and weather forecasts)."""
    p = params or DecisionParams()
    n = len(h)
    etc, rain = h["etc"].values, h["rain"].values
    awd = h["awd_allowed"].values
    flowering = (h["stage"] == "flowering").values
    x = np.full(n, np.nan)
    sm = np.full(n, np.nan)
    pump = np.zeros(n)
    pump[:start + 1] = h["pump_min"].values[:start + 1]
    x[start] = h["sm"].values[start] - noise[start]
    sm[start] = h["sm"].values[start]
    rls = RLSModel(controller_theta) if controller_theta is not None else None
    basic = _BasicRuleController(p.trigger_awd, p.refill_target)
    refilling, refill_to = False, p.refill_target
    logs, trust_hist = [], np.full(n, np.nan)
    open_deferral = None
    # shadow controller for the savings ledger (runs on the learned model)
    shadow = _BasicRuleController(p.trigger_awd, p.refill_target)
    sh_sm, sh_pump_prev, sh_total = sm[start], pump[start], 0.0
    ledger = []
    hours = h.index.hour.values
    power = (np.ones(n, bool) if p.power_hours is None
             else np.isin(hours, np.asarray(p.power_hours)))

    def outage_lead(t):
        """Hours from t until power is back, if it is about to go off."""
        if p.power_hours is None or not power[t]:
            return 0
        j = t + 1
        while j < n and power[j]:
            j += 1
        if j - t > 1:          # power stays on next hour too: no outage imminent
            return 0
        while j < n and not power[j]:
            j += 1
        return min(j - t, H)

    for t in range(start, n - 1):
        cur = sm[t]
        # ---------------- choose pump minutes for hour t -> t+1 ----------------
        if policy == "manual_schedule":
            u = h["pump_min"].values[t + 1]
        elif policy == "basic_threshold":
            u = basic(cur, rls.pump_gain)
        elif policy == "stage_threshold":
            u = basic(cur, rls.pump_gain, p.trigger_awd if awd[t] else p.trigger_no_awd)
        else:  # predictive
            k = min(H, n - 1 - t)
            f_etc = np.nan_to_num(fc["etc"][t][:k])
            f_rain = np.nan_to_num(fc["rain"][t][:k])
            f_temp = np.nan_to_num(fc["temp"][t][:k])
            f_vpd = np.nan_to_num(fc["vpd"][t][:k])
            dry = rls.rollout(cur, rain[t], pump[t], f_etc, f_rain * p.rain_trust, np.zeros(k))
            dry = dry if len(dry) else np.array([cur])
            rain24 = float(f_rain.sum())
            dec = decide(cur, dry, rain24, float(f_temp.max(initial=0)),
                         float(f_vpd.max(initial=0)), bool(awd[t]), p,
                         heat_sensitive=bool(flowering[t]), outage_lead=outage_lead(t))
            if dec.irrigate and not refilling:
                refilling = True
                # rain-aware refill: leave storage for forecast rain
                wet_soon = rain24 * p.rain_trust >= p.rain_defer_mm
                refill_to = (min(p.refill_target, dec.trigger + p.partial_refill) if wet_soon
                             else p.refill_target)
            if refilling and (cur >= refill_to or dec.deferred_for_rain):
                refilling = False
            u = _pump_minutes(cur, refill_to, rls.pump_gain) if refilling else 0.0
            logs.append({"t": t, "sm": cur, "reason": dec.reason, "trigger": dec.trigger,
                         "pump": u, "rain_trust": p.rain_trust, "refill_to": refill_to,
                         **dec.detail})
            # rain-trust audit: did the rain we waited for actually fall?
            if dec.deferred_for_rain and open_deferral is None:
                open_deferral = (t, rain24)
            if open_deferral is not None and t - open_deferral[0] >= H:
                t0, promised = open_deferral
                observed = rain[t0 + 1:t + 1].sum()
                if observed < 0.5 * promised:
                    p.rain_trust = max(0.2, p.rain_trust * 0.85)
                else:
                    p.rain_trust = min(1.0, p.rain_trust + 0.05)
                open_deferral = None
            trust_hist[t] = p.rain_trust

        if not power[t] and policy != "manual_schedule":
            u = 0.0            # no three-phase supply this hour (A is the recorded log)
        pump[t + 1] = u
        x[t + 1] = plant.step(x[t], etc[t + 1], rain[t + 1], rain[t], u, pump[t])
        sm[t + 1] = x[t + 1] + noise[t + 1]

        if rls is None:
            continue
        # ---------------- online learning ----------------
        if learn:
            z = np.array([1, cur, etc[t + 1], rain[t + 1], rain[t], u, pump[t]])
            rls.update(z, sm[t + 1] - cur)
        # ---------------- savings ledger: shadow basic-rule controller --------
        # (a free-running twin of the farmer rule, driven by measured weather
        #  and the controller's current learned model)
        su = shadow(sh_sm, rls.pump_gain)
        b = rls.theta
        sh_sm = (sh_sm + b[0] + b[1] * sh_sm + b[2] * etc[t + 1] + b[3] * rain[t + 1]
                 + b[4] * rain[t] + b[5] * su + b[6] * sh_pump_prev)
        sh_pump_prev = su
        sh_total += su
        if (t + 1 - start) % 24 == 0 or t + 1 == n - 1:
            ledger.append({"day_end": h.index[t + 1],
                           "actual_min_cum": pump[start + 1:t + 2].sum(),
                           "basic_rule_est_min_cum": sh_total})

    res = SimResult(policy, sm, pump, pd.DataFrame(logs) if logs else None,
                    pd.DataFrame(ledger) if ledger else None, trust_hist)
    res.state = x
    if rls is not None:
        res.final_theta = rls.theta.copy()
    return res


# --------------------------------------------------------------------------
def kpis(res: SimResult, h, start=0, p: DecisionParams | None = None):
    p = p or DecisionParams()
    sl = slice(start + 1, len(h))
    sm, pump = res.sm[sl], res.pump[sl]
    awd = h["awd_allowed"].values[sl]
    starts = np.sum((pump[1:] > 0) & (pump[:-1] == 0)) + int(pump[0] > 0)
    litres = pump.sum() * C.PUMP_FLOW_L_PER_MIN
    return {
        "policy": res.name,
        "pump_min": round(float(pump.sum()), 0),
        "water_m3": round(litres / 1000, 1),
        "water_mm": round(litres / C.PLOT_AREA_M2, 0),
        "pump_starts": int(starts),
        "hrs_below_critical": int(np.sum(sm < p.critical)),
        "hrs_dry_in_no_awd_stage": int(np.sum((sm < p.trigger_no_awd - 1) & ~awd)),
        "mean_vwc": round(float(np.mean(sm)), 2),
    }


def run_policies(h, ctx, start, seed=C.SEED, params_kw=None, fc_noisy=None, fc_oracle=None):
    """Run A-E with common random numbers; returns (kpi table, results dict)."""
    params_kw = params_kw or {}
    plant = Plant.from_data(h, ctx)
    noise = plant.noise(len(h), seed)
    # controller's initial model: fitted only on data BEFORE `start`
    theta0 = plant.theta if start == 0 else np.r_[
        (wb := WaterBalanceOLS().fit(ctx, np.arange(48, start - H))).lr.intercept_, wb.lr.coef_]
    fc_noisy = fc_noisy if fc_noisy is not None else make_weather_forecast(h, "noisy", seed)
    fc_oracle = fc_oracle if fc_oracle is not None else ctx.fc_oracle
    out = {}
    for name, kw in [
        ("A_manual_schedule", dict(policy="manual_schedule")),
        ("B_basic_threshold", dict(policy="basic_threshold", controller_theta=theta0)),
        ("C_stage_threshold", dict(policy="stage_threshold", controller_theta=theta0)),
        ("D_predictive_awd", dict(policy="predictive", controller_theta=theta0, fc=fc_noisy)),
        ("E_predictive_oracle", dict(policy="predictive", controller_theta=theta0, fc=fc_oracle)),
    ]:
        r = simulate(h, plant, noise=noise, start=start, params=DecisionParams(**params_kw), **kw)
        r.name = name
        out[name] = r
    table = pd.DataFrame([kpis(r, h, start) for r in out.values()]).set_index("policy")
    for ref in ("A_manual_schedule", "B_basic_threshold", "C_stage_threshold"):
        table[f"saving_vs_{ref[0]}_%"] = (
            100 * (1 - table["pump_min"] / table.loc[ref, "pump_min"])).round(1)
    return table, out, plant
