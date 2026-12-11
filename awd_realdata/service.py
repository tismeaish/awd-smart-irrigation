"""Cloud-side decision cycle: what the deployed service runs every hour.

    ESP8266 --(15-min readings via ThingSpeak/MQTT)--> cloud
    cloud: clean -> hourly -> pull 24-h weather forecast -> forecast -> decide
           -> learn -> push {irrigate, minutes, trigger} back to the edge
    edge:  executes the command; if no command arrives within 2 h it falls
           back to EDGE_FALLBACK (the basic threshold rule), so a cloud or
           internet outage can never leave the crop unirrigated.

Which forecaster runs here, and why:
  * Water balance + RLS produces both the "if we do NOT irrigate" dry-down
    (input to the decision rule) and the "if the command is executed" path.
    It is the only model with an identified pump response.
  * Ridge-direct is the most accurate PASSIVE forecaster in walk-forward CV,
    but only under the pump schedule it was trained on (fixed 3-hourly
    pulses). Once AWD control changes the pumping pattern its pump
    coefficients are invalid (results/counterfactual_pump_response.csv), so it
    is retrained in the cloud on AWD-era data before it is used for decisions.
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from . import config as C
from .closed_loop import RLSModel
from .data import stage_for_dat
from .decision import DecisionParams, decide

EDGE_FALLBACK = {
    "rule": "pump ON when >=2 of 3 probes < trigger; OFF at refill target",
    "trigger_vwc": C.VWC_AWD_TRIGGER,
    "refill_vwc": C.VWC_REFILL_TARGET,
    "critical_vwc": C.VWC_CRITICAL,
    "max_minutes_per_hour": 60,
}


@dataclass
class ControllerState:
    """Everything the cloud persists between cycles (one row per field)."""
    theta: list
    P: list
    rain_trust: float = 1.0
    open_deferral: list | None = None        # [timestamp_iso, promised_mm]
    shadow_sm: float | None = None
    shadow_refilling: bool = False
    shadow_pump_prev: float = 0.0
    ledger_actual_min: float = 0.0
    ledger_baseline_min: float = 0.0
    last_sm: float | None = None
    last_x: list | None = None
    history: list = field(default_factory=list)

    @classmethod
    def from_water_balance(cls, wb_model):
        theta = [wb_model.lr.intercept_, *wb_model.lr.coef_]
        return cls(theta=list(map(float, theta)), P=(np.eye(7) * 1e-2).tolist())

    def to_json(self):
        return json.dumps(asdict(self), default=float)


def run_cycle(now: pd.Timestamp, hourly: pd.DataFrame, weather_fc: dict,
              state: ControllerState, params: DecisionParams | None = None
              ) -> tuple[dict, ControllerState]:
    """One hourly cycle.

    hourly: cleaned hourly history up to `now` (columns sm, rain, etc, pump_min).
    weather_fc: arrays of length 24 for 'rain' (mm/h), 'etc' (mm/h), 'temp', 'vpd'.
    """
    p = params or DecisionParams(rain_trust=state.rain_trust)
    p.rain_trust = state.rain_trust
    rls = RLSModel(state.theta)
    rls.P = np.array(state.P)

    sm_now = float(hourly["sm"].iloc[-1])
    rain_now, pump_now = float(hourly["rain"].iloc[-1]), float(hourly["pump_min"].iloc[-1])

    # 1. learn from what happened since the last cycle
    if state.last_x is not None:
        rls.update(np.array(state.last_x), sm_now - state.last_sm)

    # 2. audit an open rain deferral (did the promised rain fall?)
    if state.open_deferral is not None:
        t0, promised = pd.Timestamp(state.open_deferral[0]), state.open_deferral[1]
        if now - t0 >= pd.Timedelta(hours=C.FORECAST_HORIZON_H):
            observed = hourly.loc[hourly.index > t0, "rain"].sum()
            state.rain_trust = (max(0.2, state.rain_trust * 0.85) if observed < 0.5 * promised
                                else min(1.0, state.rain_trust + 0.05))
            p.rain_trust = state.rain_trust
            state.open_deferral = None

    # 3. forecast the no-irrigation dry-down and decide
    f_rain, f_etc = np.asarray(weather_fc["rain"]), np.asarray(weather_fc["etc"])
    dry = rls.rollout(sm_now, rain_now, pump_now, f_etc, f_rain * p.rain_trust, np.zeros(len(f_etc)))
    dat = (now.normalize() - pd.Timestamp(C.TRANSPLANT_DATE)).days + 1
    stage, awd_ok = stage_for_dat(dat)
    dec = decide(sm_now, dry, float(f_rain.sum()), float(np.max(weather_fc["temp"])),
                 float(np.max(weather_fc["vpd"])), awd_ok, p, heat_sensitive=stage == "flowering")
    minutes = float(np.clip((p.refill_target - sm_now) / rls.pump_gain, 10, 60)) if dec.irrigate else 0.0
    if dec.deferred_for_rain and state.open_deferral is None:
        state.open_deferral = [now.isoformat(), float(f_rain.sum())]

    # 4. savings ledger: shadow basic-threshold rule on the learned model
    if state.shadow_sm is None:
        state.shadow_sm = sm_now
    if state.shadow_sm < p.trigger_awd:
        state.shadow_refilling = True
    if state.shadow_refilling and state.shadow_sm >= p.refill_target:
        state.shadow_refilling = False
    su = float(np.clip((p.refill_target - state.shadow_sm) / rls.pump_gain, 10, 60)) \
        if state.shadow_refilling else 0.0
    # step the shadow with the MEASURED weather of the hour just elapsed
    b = rls.theta
    etc_now = float(hourly["etc"].iloc[-1])
    rain_prev = float(hourly["rain"].iloc[-2]) if len(hourly) > 1 else 0.0
    state.shadow_sm = float(state.shadow_sm + b[0] + b[1] * state.shadow_sm + b[2] * etc_now
                            + b[3] * rain_now + b[4] * rain_prev + b[5] * su
                            + b[6] * state.shadow_pump_prev)
    state.shadow_pump_prev = su
    state.ledger_baseline_min += su
    state.ledger_actual_min += minutes

    # 5. expected trajectory if the command is executed (for the dashboard)
    plan = np.zeros(len(f_etc))
    plan[0] = minutes
    expected = rls.rollout(sm_now, rain_now, pump_now, f_etc, f_rain * p.rain_trust, plan)

    state.theta, state.P = rls.theta.tolist(), rls.P.tolist()
    state.last_sm = sm_now
    state.last_x = [1, sm_now, float(f_etc[0]), float(f_rain[0]), rain_now, minutes, pump_now]
    saved = state.ledger_baseline_min - state.ledger_actual_min
    command = {
        "timestamp": now.isoformat(),
        "irrigate": bool(dec.irrigate),
        "minutes": round(minutes, 1),
        "reason": dec.reason,
        "trigger_vwc": round(dec.trigger, 2),
        "stage": stage,
        "sm_now": round(sm_now, 2),
        "dry_down_forecast_24h": np.round(dry, 2).tolist(),
        "expected_forecast_24h": np.round(expected, 2).tolist(),
        "rain_trust": round(state.rain_trust, 3),
        "ledger": {"actual_min": round(state.ledger_actual_min),
                   "basic_rule_min": round(state.ledger_baseline_min),
                   "saved_min": round(saved),
                   "saved_m3": round(saved * C.PUMP_FLOW_L_PER_MIN / 1000, 2)},
        "edge_fallback": EDGE_FALLBACK,
    }
    return command, state
