"""Physics sandbox experiments: manufactured field-tube water level driven by
the real Ponneri weather. Run:  python run_sandbox.py [--fast]

Writes results/sandbox/*.csv and results/sandbox/figures/*.png.
--fast skips LSTM/TCN.

Experiments
  S1  Sanity check: does the simulator reproduce published AWD savings?
  S2  Forecast benchmark by horizon (1-24 h), on unseen soils (A) and on a
      shifted, leakier soil family (B, "Chengalpattu is not Ponneri")
  S3  Learning curve: how many days of field data does a new site need?
  S4  Identifiability: can each model answer "what if I do not irrigate?"
      when trained on fixed-rule vs deliberately varied irrigation data?
  S5  Closed loop: flooding vs threshold AWD vs predictive AWD
"""
from __future__ import annotations

import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from awd_realdata import config as C
from awd_realdata import data as D
from awd_realdata import evaluate as E
from awd_realdata import models as M
from awd_realdata import sandbox as S
from awd_realdata.features import future_pump_matrix, make_weather_forecast

warnings.filterwarnings("ignore")
FAST = "--fast" in sys.argv
OUT = C.RESULTS_DIR / "sandbox"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
INK, BLUE, ORANGE, GREEN, RED, GREY, PURPLE = "#1f2937", "#2563eb", "#ea580c", "#16a34a", "#dc2626", "#9ca3af", "#7c3aed"
IRRI = ((0, 15), (60, 75))          # keep flooded: establishment, +/-1 week around flowering
START = 15 * 24                     # KPIs from DAT 15 (AWD can begin)
T0 = time.time()


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)


class WBLevel(M.WaterBalanceOLS):
    """The linear water balance, re-ranged for water level (cm)."""
    clip_lo, clip_hi = -60.0, 25.0


h = D.load_hourly()
rng = np.random.default_rng(2026)

# --------------------------------------------------------------------------
step("S0. Generate scenarios (real Ponneri weather, manufactured water level)")
REGIMES = {"recorded_rain": 1.0, "dry_season_rain_x0.1": 0.1}


def make_set(soils, policy, seed0, excitation=None):
    sims, meta = [], []
    for i, soil in enumerate(soils):
        regime = list(REGIMES)[i % 2]
        w = S.bootstrap_weather(h, rng, rain_scale=REGIMES[regime], no_awd_windows=IRRI)
        sims.append(S.simulate_field(w, soil, policy, seed=seed0 + i, excitation=excitation))
        meta.append({"regime": regime, **soil.as_dict()})
    return sims, meta


train_soils = S.sample_soils(8, rng)
testA_soils = S.sample_soils(4, rng)
testB_soils = S.sample_soils(4, rng, shift=True)
train_var, train_meta = make_set(train_soils, "awd_random", 100)
train_fix, _ = make_set(train_soils, "awd", 100)
testA, testA_meta = make_set(testA_soils, "awd", 200)
testB, testB_meta = make_set(testB_soils, "awd", 300)
pd.DataFrame(train_meta).to_csv(OUT / "soils_train.csv", index=False)
pd.DataFrame(testA_meta).to_csv(OUT / "soils_testA.csv", index=False)
pd.DataFrame(testB_meta).to_csv(OUT / "soils_testB_shifted.csv", index=False)
sens_err = np.mean([np.abs(s["level_obs"] - np.maximum(s["level_true"], -20)).mean() for s in testA])
print(f"train 8 x 90 d (varied irrigation), test A 4 soils, test B 4 shifted soils; "
      f"cleaned-sensor MAE vs true level {sens_err:.2f} cm")

# uncompensated ultrasonic: how big is the temperature error?
w0 = S.bootstrap_weather(h, rng, no_awd_windows=IRRI)
s_unc = S.simulate_field(w0, testA_soils[0], "awd", 7, sensor=S.SensorModel(temp_compensated=False))
unc_err = float(np.abs(s_unc["level_obs"] - np.maximum(s_unc["level_true"], -20)).mean())
print(f"same sensor WITHOUT temperature compensation: MAE {unc_err:.2f} cm")

fig, ax = plt.subplots(3, 1, figsize=(10, 6.5), sharex=True)
s0 = testA[0]
ax[0].plot(s0.index, s0["level_true"], color=INK, lw=1, label="true level")
ax[0].plot(s0.index, s0["level_obs"], color=BLUE, lw=0.6, alpha=0.8, label="ultrasonic (cleaned)")
ax[0].axhline(-15, color=ORANGE, ls="--", lw=0.8, label="AWD trigger -15 cm")
ax[0].axhline(-20, color=GREY, ls=":", lw=0.8, label="tube bottom")
ax[0].set_ylabel("water level (cm)"); ax[0].legend(fontsize=7, frameon=False, ncol=4)
ax[1].bar(s0.index, s0["rain"], width=0.04, color=BLUE, label="rain (real Ponneri sequence)")
ax[1].bar(s0.index, s0["irr_mm"], width=0.04, color=ORANGE, label="irrigation")
ax[1].set_ylabel("mm/h"); ax[1].legend(fontsize=7, frameon=False)
ax[2].plot(s0.index, s0["vwc_proxy"], color=GREEN, lw=0.6); ax[2].set_ylabel("VWC proxy (%)")
ax[0].set_title(f"Sandbox field (test soil A1, {testA_meta[0]['regime']}), threshold AWD", loc="left")
save(fig, "S0_example_field.png")

# --------------------------------------------------------------------------
step("S1. Sanity check: AWD vs continuous flooding savings")
s1 = []
for name, soils in [("normal soils", train_soils + testA_soils), ("shifted soils", testB_soils)]:
    for i, soil in enumerate(soils):
        for regime, rs in REGIMES.items():
            w = S.bootstrap_weather(h, np.random.default_rng(i), rain_scale=rs, no_awd_windows=IRRI)
            kf = S.season_kpis(S.simulate_field(w, soil, "flood", 11), START)
            ka = S.season_kpis(S.simulate_field(w, soil, "awd", 11), START)
            s1.append({"soil_family": name, "regime": regime, "flood_irr_mm": kf["irrigation_mm"],
                       "awd_irr_mm": ka["irrigation_mm"],
                       "saving_%": 100 * (1 - ka["irrigation_mm"] / max(kf["irrigation_mm"], 1)),
                       "awd_hrs_stress": ka["hrs_stress"], "awd_ponded_%": ka["hrs_ponded_%"]})
s1 = pd.DataFrame(s1)
s1.to_csv(OUT / "S1_awd_vs_flood_raw.csv", index=False)
s1s = s1.groupby(["soil_family", "regime"])[["flood_irr_mm", "awd_irr_mm", "saving_%", "awd_hrs_stress",
                                            "awd_ponded_%"]].agg(["mean", "min", "max"]).round(1)
s1s.to_csv(OUT / "S1_awd_vs_flood.csv")
print(s1.groupby(["soil_family", "regime"])[["flood_irr_mm", "awd_irr_mm", "saving_%", "awd_hrs_stress"]]
      .mean().round(1).to_string())

# --------------------------------------------------------------------------
step("S2. Forecast benchmark by horizon (target: cleaned ultrasonic level, cm)")


def concat(frames):
    big = pd.concat(frames)
    big.index = pd.date_range("2024-01-01", periods=len(big), freq="h")
    for c in ["stage"]:
        big[c] = big[c].values
    bounds, pos = [], 0
    for f in frames:
        bounds.append((pos, pos + len(f)))
        pos += len(f)
    return big, bounds


def origins(bounds, step_h, start_off=72):
    return np.concatenate([np.arange(a + max(start_off, START), b - 25, step_h) for a, b in bounds])


big, bounds = concat(train_var + testA + testB)
ntr, nA = len(train_var), len(testA)
tr_o = origins(bounds[:ntr], 1)
A_o = origins(bounds[ntr:ntr + nA], 3)
B_o = origins(bounds[ntr + nA:], 3)
ctx = E.make_context(big)
fc = make_weather_forecast(big, "noisy", seed=7)

factories = {
    "1_Persistence": M.Persistence,
    "3_WaterBalance_linear": WBLevel,
    "4_Ridge_direct": M.RidgeDirect,
    "5_XGBoost_direct": M.XGBDirect,
    "6_LSTM": M.LSTMSeq,
    "7_TCN": M.TCNSeq,
    "8_Physics_greybox": lambda: S.PhysicsLevelModel(bund=15.0),
}
if FAST:
    factories.pop("6_LSTM"); factories.pop("7_TCN")
fdA, hzA, _ = E.run_cv(ctx, factories, fc, [(tr_o, A_o)], trigger=-15.0)
fdB, hzB, _ = E.run_cv(ctx, factories, fc, [(tr_o, B_o)], trigger=-15.0)
cols = ["MAE_h1", "MAE_h3", "MAE_h6", "MAE_h12", "MAE_h24", "MAE", "trigger_F1"]
tabA = fdA.set_index("model")[cols]
tabB = fdB.set_index("model")[cols]
tab = pd.concat({"A_unseen_soils": tabA, "B_shifted_soils": tabB}, axis=1).round(3)
tab.to_csv(OUT / "S2_forecast_by_horizon.csv")
print(tab.to_string())
fig, axs = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
pal = {"1_Persistence": RED, "3_WaterBalance_linear": "#0891b2", "4_Ridge_direct": ORANGE,
       "5_XGBoost_direct": PURPLE, "6_LSTM": BLUE, "7_TCN": GREY, "8_Physics_greybox": GREEN}
for ax, hz, title in [(axs[0], hzA, "A: unseen soils, same family"), (axs[1], hzB, "B: shifted (leakier) soils")]:
    for n in hz.columns:
        ax.plot(hz.index, hz[n], label=n, color=pal.get(n, INK), lw=2 if "Physics" in n else 1.1,
                ls="--" if "Persistence" in n else "-")
    ax.set_title(title, loc="left"); ax.set_xlabel("forecast horizon (h)")
axs[0].set_ylabel("MAE (cm of water level)"); axs[0].legend(fontsize=7, frameon=False)
save(fig, "S2_forecast_by_horizon.png")

# --------------------------------------------------------------------------
step("S3. Learning curve: days of data from a NEW field vs 24-h error (physics model)")
pooled = S.PhysicsLevelModel(bund=15.0).fit(ctx, tr_o)
lc = []
for i, sim in enumerate(testA + testB):
    fam = "A" if i < nA else "B"
    sm, rn, et, pm = (sim[c].values for c in ["sm", "rain", "etc", "pump_min"])
    fcl = make_weather_forecast(sim, "noisy", seed=50 + i)
    eval_o = np.arange(50 * 24, len(sim) - 25, 3)
    act = sm[eval_o[:, None] + np.arange(1, 25)]
    fpl = future_pump_matrix(sim)
    for days in (0, 2, 5, 10, 20, 30):
        if days == 0:
            mdl = pooled
        else:
            mdl = S.PhysicsLevelModel(bund=15.0)
            mdl.p = pooled.p.copy()          # start from the pooled prior
            mdl.fit_series(sm, rn, et, pm, np.arange(START, START + days * 24 - 13))
        pr = mdl.rollout(sm[eval_o], np.nan_to_num(fcl["rain"][eval_o]), np.nan_to_num(fcl["etc"][eval_o]),
                         fpl[eval_o] * S.MM_PER_PUMP_MIN)
        lc.append({"family": fam, "soil": i, "days": days,
                   "MAE_h6": np.abs(pr[:, 5] - act[:, 5]).mean(), "MAE_h24": np.abs(pr[:, 23] - act[:, 23]).mean()})
lc = pd.DataFrame(lc)
lcs = lc.groupby(["family", "days"])[["MAE_h6", "MAE_h24"]].mean().round(3)
lcs.to_csv(OUT / "S3_learning_curve.csv")
print(lcs.to_string())
print("pooled prior params:", pooled.params)
fig, ax = plt.subplots(figsize=(6, 3.5))
for fam, col in [("A", BLUE), ("B", ORANGE)]:
    s = lc[lc.family == fam].groupby("days")["MAE_h24"].mean()
    ax.plot(s.index, s.values, "o-", color=col, label=f"test {fam}")
ax.set_xlabel("days of local AWD data used to fit (0 = pooled prior only)")
ax.set_ylabel("24-h MAE (cm)"); ax.legend(frameon=False)
ax.set_title("How fast a new field becomes forecastable", loc="left")
save(fig, "S3_learning_curve.png")

# --------------------------------------------------------------------------
step("S4. Identifiability: effect of removing planned irrigation from the forecast")
big_fix, bounds_fix = concat(train_fix + testA)
ctx_fix = E.make_context(big_fix)
tr_fix = origins(bounds_fix[:ntr], 1)
A_fix = origins(bounds_fix[ntr:], 3)
ctx_A, A_only = ctx, A_o
fpA = future_pump_matrix(big)
sel = A_only[fpA[A_only].sum(axis=1) > 0]            # origins with irrigation planned
# true effect: rollout of the TRUE soil with/without the plan, perfect weather
true_eff = []
for t in sel:
    seg = next(j for j, (a, b) in enumerate(bounds) if a <= t < b) - ntr
    soil = testA_soils[seg]
    lvl = big["level_true"].values[t]
    r = big["rain"].values[t + 1:t + 25][None]; e = big["etc"].values[t + 1:t + 25][None]
    pm = fpA[t][None] * S.MM_PER_PUMP_MIN
    hh1, hh0 = np.array([lvl]), np.array([lvl])
    for k in range(24):
        hh1, _, _ = S.step_physics(hh1, r[:, k], e[:, k], pm[:, k], soil)
        hh0, _, _ = S.step_physics(hh0, r[:, k], e[:, k], np.zeros(1), soil)
    true_eff.append(float(hh1[0] - hh0[0]))
true_eff = np.array(true_eff)
s4 = []
for train_name, cx, tro in [("varied irrigation (awd_random)", ctx, tr_o), ("fixed rule (awd)", ctx_fix, tr_fix)]:
    for n in ["3_WaterBalance_linear", "4_Ridge_direct", "5_XGBoost_direct", "8_Physics_greybox"]:
        mdl = factories[n]().fit(cx, tro)
        pa = mdl.predict(ctx_A, sel, ctx_A.fc_oracle, fpA)
        p0 = mdl.predict(ctx_A, sel, ctx_A.fc_oracle, np.zeros_like(fpA))
        eff = (pa - p0)[:, 23]
        s4.append({"trained_on": train_name, "model": n, "true_effect_cm": true_eff.mean(),
                   "model_effect_cm": eff.mean(), "corr_with_truth": np.corrcoef(eff, true_eff)[0, 1]
                   if eff.std() > 1e-9 else np.nan})
s4 = pd.DataFrame(s4).round(3)
s4.to_csv(OUT / "S4_counterfactual_identifiability.csv", index=False)
print(s4.to_string(index=False))

# --------------------------------------------------------------------------
step("S5. Closed loop on unseen soils: flooding vs threshold AWD vs predictive AWD")
s5 = []
for fam, soils in [("A", testA_soils), ("B", testB_soils)]:
    for i, soil in enumerate(soils):
        for regime, rs in REGIMES.items():
            w = S.bootstrap_weather(h, np.random.default_rng(1000 + i), rain_scale=rs, no_awd_windows=IRRI)
            fcn = make_weather_forecast(w, "noisy", seed=500 + i)
            ident = S.simulate_field(w, soil, "awd", 31)   # first 10 AWD days = identification data
            local = S.PhysicsLevelModel(bund=15.0)
            local.p = pooled.p.copy()
            local.fit_series(ident["sm"].values, ident["rain"].values, ident["etc"].values,
                             ident["pump_min"].values, np.arange(START, START + 10 * 24 - 13))
            runs = {
                "flood (farmer 3->8 cm)": dict(policy="flood"),
                "threshold AWD": dict(policy="awd"),
                "predictive AWD, pooled model": dict(policy="predictive", predictor=pooled.predictor(), fc=fcn),
                "predictive AWD, local model": dict(policy="predictive", predictor=local.predictor(), fc=fcn),
                "predictive AWD, local, perfect fc": dict(policy="predictive", predictor=local.predictor(),
                                                          fc=make_weather_forecast(w, "oracle"), rain_trust=1.0),
            }
            for pol, kw in runs.items():
                k = S.season_kpis(S.simulate_field(w, soil, seed=41, **kw), START)
                s5.append({"family": fam, "soil": i, "regime": regime, "policy": pol, **k})
s5 = pd.DataFrame(s5)
base = s5[s5.policy == "threshold AWD"].set_index(["family", "soil", "regime"])["irrigation_mm"]
flood = s5[s5.policy.str.startswith("flood")].set_index(["family", "soil", "regime"])["irrigation_mm"]
key = s5.set_index(["family", "soil", "regime"]).index
s5["saving_vs_flood_%"] = (100 * (1 - s5["irrigation_mm"].values / flood.loc[key].values)).round(1)
s5["saving_vs_threshold_AWD_%"] = (100 * (1 - s5["irrigation_mm"].values / base.loc[key].values)).round(1)
s5.to_csv(OUT / "S5_closed_loop_raw.csv", index=False)
s5s = s5.groupby(["regime", "policy"])[["irrigation_mm", "overflow_mm", "pump_starts", "hrs_stress",
                                        "hrs_dry_in_flood_stage", "saving_vs_flood_%",
                                        "saving_vs_threshold_AWD_%"]].mean().round(1)
s5s.to_csv(OUT / "S5_closed_loop.csv")
print(s5s.to_string())

fig, ax = plt.subplots(figsize=(8, 3.8))
order = list(runs)
x = np.arange(len(order))
for j, (regime, col) in enumerate([("recorded_rain", BLUE), ("dry_season_rain_x0.1", ORANGE)]):
    v = s5[s5.regime == regime].groupby("policy")["saving_vs_flood_%"].mean().reindex(order)
    ax.bar(x + (j - 0.5) * 0.38, v.values, width=0.38, color=col, label=regime)
ax.set_xticks(x); ax.set_xticklabels([o.replace(", ", ",\n") for o in order], fontsize=7)
ax.set_ylabel("irrigation saved vs flooding (%)"); ax.legend(frameon=False, fontsize=7)
ax.set_title("Closed loop on 8 unseen soils (sandbox)", loc="left")
save(fig, "S5_closed_loop_savings.png")

print(f"\nDone in {time.time() - T0:.0f}s -> {OUT}")
