"""AWD decision layer: a small, auditable rule set on top of the forecast.

Why rules and not another ML model (see docs/DESIGN_JUSTIFICATION.md):
* AWD is itself a threshold protocol (IRRI "safe AWD": let the field dry to a
  set level, then re-flood). The agronomy is already a rule; learning it
  would just re-learn the rule with extra error.
* The only labels available (irrigation_label) record the old controller and
  a fixed 3-hourly pump schedule, so a classifier would copy that schedule,
  not crop need.
* A rule can be checked by an agronomist, has a guaranteed fail-safe
  (critical-level reflex), and can run on the ESP8266 when the cloud is down.

All the intelligence sits in the 24-h forecast that feeds the rules.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config as C


@dataclass
class DecisionParams:
    trigger_awd: float = C.VWC_AWD_TRIGGER
    trigger_no_awd: float = C.VWC_NO_AWD_TRIGGER
    refill_target: float = C.VWC_REFILL_TARGET
    critical: float = C.VWC_CRITICAL
    lead_h: int = 1                    # look this far ahead for a trigger crossing
    rain_defer_mm: float = C.RAIN_DEFER_MM_24H
    defer_margin: float = 1.0          # forecast must stay this far above critical to defer
    heat_t: float = C.HEAT_T_C
    heat_vpd: float = C.HEAT_VPD_KPA
    heat_bump: float = C.HEAT_TRIGGER_BUMP
    rain_trust: float = 1.0            # learned by the feedback loop (0..1)
    partial_refill: float = 1.5        # refill only to trigger + this when rain is due
    power_hours: tuple | None = None   # hours of day the pump has 3-phase power (None = always)


@dataclass
class Decision:
    irrigate: bool
    reason: str
    trigger: float
    deferred_for_rain: bool = False
    detail: dict = field(default_factory=dict)


def effective_trigger(p: DecisionParams, awd_allowed: bool, temp_max_fc: float,
                      vpd_max_fc: float, heat_sensitive: bool = True) -> float:
    """Stage sets the base trigger; heat raises it only in heat-sensitive stages
    (flowering: spikelet sterility above ~35 C), where a cooler, wetter canopy
    is worth the extra water."""
    trig = p.trigger_awd if awd_allowed else p.trigger_no_awd
    if heat_sensitive and (temp_max_fc >= p.heat_t or vpd_max_fc >= p.heat_vpd):
        trig += p.heat_bump
    return trig


def decide(sm_now: float, dry_forecast: np.ndarray, rain_fc_24h: float, temp_max_fc: float,
           vpd_max_fc: float, awd_allowed: bool, p: DecisionParams,
           heat_sensitive: bool = True, outage_lead: int = 0) -> Decision:
    """dry_forecast: 24-h SM forecast assuming NO irrigation, with forecast rain
    already scaled by p.rain_trust. outage_lead: hours until the pump can next
    run after the current power window closes (0 = no outage ahead)."""
    trig = effective_trigger(p, awd_allowed, temp_max_fc, vpd_max_fc, heat_sensitive)
    det = {"sm_now": sm_now, "fc_min_lead": float(np.min(dry_forecast[:p.lead_h])),
           "fc_min_24h": float(np.min(dry_forecast)), "rain_fc_24h": rain_fc_24h}

    # 1. Safety reflex -- independent of any forecast (also runs on the edge)
    if sm_now < p.critical:
        return Decision(True, "critical_reflex", trig, detail=det)

    need = sm_now < trig or det["fc_min_lead"] < trig
    # Pre-outage top-up: the pump will be unavailable for `outage_lead` hours;
    # irrigate now if the dry-down would reach stress before power returns.
    pre_outage = outage_lead > 0 and float(np.min(dry_forecast[:outage_lead])) < p.critical + p.defer_margin
    if pre_outage and not need:
        return Decision(True, "pre_outage_topup", trig, detail=det)
    if not need:
        return Decision(False, "above_trigger", trig, detail=det)

    # 2. Rain deferral -- only if the trusted rain is enough AND the forecast
    #    says the crop stays clear of stress while waiting for it
    trusted_rain = rain_fc_24h * p.rain_trust
    if trusted_rain >= p.rain_defer_mm and det["fc_min_24h"] >= p.critical + p.defer_margin:
        return Decision(False, "deferred_rain_forecast", trig, deferred_for_rain=True, detail=det)

    return Decision(True, "forecast_trigger" if sm_now >= trig else "below_trigger", trig, detail=det)


def basic_threshold_rule(sm_now: float, p: DecisionParams) -> bool:
    """The farmer-style baseline: irrigate when below threshold, nothing else."""
    return sm_now < p.trigger_awd
