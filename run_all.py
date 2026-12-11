"""End-to-end real-data AWD pipeline. Run:  python run_all.py  [--fast]

Writes every table to results/ and every figure to results/figures/.
--fast skips the LSTM/TCN/ARIMAX models (minutes instead of tens of minutes).
"""
from __future__ import annotations

import json
import sys
import time
import warnings

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from awd_realdata import closed_loop as CL
from awd_realdata import config as C
from awd_realdata import data as D
from awd_realdata import evaluate as E
from awd_realdata import models as M
from awd_realdata.features import HORIZON_FEATURES, make_weather_forecast

warnings.filterwarnings("ignore")
FAST = "--fast" in sys.argv
C.RESULTS_DIR.mkdir(exist_ok=True)
C.FIG_DIR.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
INK, BLUE, ORANGE, GREEN, RED, GREY = "#1f2937", "#2563eb", "#ea580c", "#16a34a", "#dc2626", "#9ca3af"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(C.FIG_DIR / name, dpi=150)
    plt.close(fig)


def step(msg):
    print(f"\n=== {msg} ===", flush=True)


T0 = time.time()
# --------------------------------------------------------------------------
step("1. Load + clean + audit")
raw = D.load_raw()
h = D.load_hourly()
audit = D.data_audit(h, raw)
(C.RESULTS_DIR / "data_audit.json").write_text(json.dumps(audit, indent=2))
print(json.dumps(audit, indent=2))
ctx = E.make_context(h)
print(f"lean state features: {ctx.state_lean.shape[1]} + {len(HORIZON_FEATURES)} horizon features")
print(f"kitchen-sink state features: {ctx.state_sink.shape[1]} + {len(HORIZON_FEATURES)} horizon features")

fig, ax = plt.subplots(4, 1, figsize=(10, 8), sharex=True)
ax[0].plot(h.index, h["sm"], color=BLUE, lw=0.8)
ax[0].axhline(C.VWC_AWD_TRIGGER, color=ORANGE, ls="--", lw=1, label="AWD trigger")
ax[0].axhline(C.VWC_CRITICAL, color=RED, ls=":", lw=1, label="critical")
ax[0].set_ylabel("VWC (%)"); ax[0].legend(loc="upper right", frameon=False)
ax[1].bar(h.index, h["rain"], width=0.04, color=BLUE); ax[1].set_ylabel("rain (mm/h)")
ax[2].plot(h.index, h["temp"], color=ORANGE, lw=0.6); ax[2].set_ylabel("temp (C)")
ax[3].plot(h.resample("D")["pump_min"].sum(), color=INK, lw=1); ax[3].set_ylabel("pump min/day")
for lo, hi, name, awd in C.STAGE_WINDOWS:
    a = pd.Timestamp(C.TRANSPLANT_DATE) + pd.Timedelta(days=lo)
    if a < h.index[-1]:
        ax[0].text(a, 36, name.split("_")[0], fontsize=7, color=GREY)
        ax[0].axvline(a, color=GREY, lw=0.5)
ax[0].set_title("Thiruvallur paddy plot, Jan-Mar 2024 (cleaned hourly)", loc="left")
save(fig, "01_data_overview.png")

# --------------------------------------------------------------------------
step("2. Do the irrigation labels reflect crop need or a schedule?")
st = ctx.state_lean
y_lab = (h["pump_min"] > 0).astype(int).values
X_sched = np.column_stack([st["hrs_since_irrig"].shift(1).fillna(0).clip(upper=6)])
X_need = np.column_stack([st["sm"].shift(1).bfill(), st["sm_d3"].shift(1).bfill()])
split = 45 * 24
label_check = {}
for nm, X in [("hours_since_last_pump_only", X_sched), ("soil_moisture_only", X_need)]:
    clf = LogisticRegression(max_iter=1000).fit(X[:split], y_lab[:split])
    label_check[nm] = round(float(roc_auc_score(y_lab[split:], clf.predict_proba(X[split:])[:, 1])), 3)
print("AUC predicting the pump label (test = days 46-90):", label_check)
(C.RESULTS_DIR / "label_check_auc.json").write_text(json.dumps(label_check, indent=2))

# --------------------------------------------------------------------------
step("3. Walk-forward CV of 24-h forecasters (noisy weather forecasts)")
folds = E.walk_forward_folds(h)
fc_noisy = make_weather_forecast(h, "noisy")
factories = {
    "1_Persistence": M.Persistence,
    "2_ARIMAX": M.ARIMAX,
    "3_WaterBalance_OLS": M.WaterBalanceOLS,
    "4_Ridge_direct": M.RidgeDirect,
    "5_XGBoost_direct": M.XGBDirect,
    "5b_XGBoost_kitchen_sink": lambda: M.XGBDirect(feature_set="sink"),
    "6_LSTM": M.LSTMSeq,
    "7_TCN": M.TCNSeq,
}
if FAST:
    for k in ("2_ARIMAX", "6_LSTM", "7_TCN"):
        factories.pop(k)
fold_df, horizon_df, preds = E.run_cv(ctx, factories, fc_noisy, folds)
summary = E.summarise(fold_df)
pers = summary.loc["1_Persistence", "MAE_mean"]
summary["skill_vs_persistence_%"] = (100 * (1 - summary["MAE_mean"] / pers)).round(1)
summary.round(4).to_csv(C.RESULTS_DIR / "forecast_cv_summary.csv")
fold_df.round(4).to_csv(C.RESULTS_DIR / "forecast_cv_folds.csv", index=False)
horizon_df.round(4).to_csv(C.RESULTS_DIR / "forecast_mae_by_horizon.csv")
cols = ["MAE_mean", "MAE_std", "RMSE_mean", "WMAPE_%_mean", "MAE_h1_mean", "MAE_h6_mean",
        "MAE_h12_mean", "MAE_h24_mean", "trigger_F1_mean", "skill_vs_persistence_%"]
print(summary[cols].round(3).to_string())

fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
order = summary.index.tolist()
palette = {n: c for n, c in zip(order, [GREEN, BLUE, ORANGE, "#7c3aed", "#0891b2", INK, GREY, RED])}
for n in horizon_df.columns:
    ax[0].plot(horizon_df.index, horizon_df[n], label=n, lw=1.8 if n == order[0] else 1,
               color=palette.get(n, GREY), ls="--" if n == "1_Persistence" else "-")
ax[0].set_xlabel("forecast horizon (h)"); ax[0].set_ylabel("MAE (VWC %)")
ax[0].set_title("Error grows with horizon", loc="left"); ax[0].legend(fontsize=7, frameon=False)
ax[1].barh(order[::-1], summary["MAE_mean"][::-1], xerr=summary["MAE_std"][::-1],
           color=[palette.get(n, GREY) for n in order[::-1]])
ax[1].set_xlabel("MAE over 1-24 h, mean +/- sd across 5 folds")
ax[1].set_title("Walk-forward ranking", loc="left")
save(fig, "02_forecast_comparison.png")

# --------------------------------------------------------------------------
step("4. Value of better weather forecasts (perfect vs noisy)")
ctx_oracle = E.make_context(h, train_on="oracle")
oracle_rows = []
for n in ["3_WaterBalance_OLS", "4_Ridge_direct", "5_XGBoost_direct"]:
    fd, _, _ = E.run_cv(ctx_oracle, {n: factories[n]}, ctx.fc_oracle, folds, verbose=False)
    s = E.summarise(fd)
    oracle_rows.append({"model": n, "MAE_noisy_fc": summary.loc[n, "MAE_mean"],
                        "MAE_oracle_fc": s["MAE_mean"].iloc[0],
                        "MAE_h24_noisy_fc": summary.loc[n, "MAE_h24_mean"],
                        "MAE_h24_oracle_fc": s["MAE_h24_mean"].iloc[0]})
oracle_df = pd.DataFrame(oracle_rows).set_index("model").round(4)
oracle_df.to_csv(C.RESULTS_DIR / "forecast_oracle_vs_noisy.csv")
print(oracle_df.to_string())

# --------------------------------------------------------------------------
step("5. Which features matter? (grouped permutation importance, last fold, noisy forecasts)")
tr, te = folds[-1]
groups = {
    "current VWC level": ["sm"],
    "recent VWC trend (d1,d3,d6,d24,min24)": ["sm_d1", "sm_d3", "sm_d6", "sm_d24", "sm_min24"],
    "past rain": ["rain_last24", "rain_last72"],
    "past ETc / temp / VPD": ["etc_last24", "temp", "vpd"],
    "irrigation history": ["pump_last24", "hrs_since_irrig"],
    "time of day": ["sin_hour", "cos_hour", "sin_target_hour", "cos_target_hour"],
    "FORECAST rain": ["fc_rain_cum", "fc_rain_24h"],
    "FORECAST ETc": ["fc_etc_cum"],
    "FORECAST temp / RH / VPD": ["fc_temp_mean", "fc_rh_mean", "fc_vpd_max"],
    "planned pump minutes": ["plan_pump_cum"],
}
imp_tab = {}
for nm, mdl in [("Ridge_direct", M.RidgeDirect()), ("XGBoost_direct", M.XGBDirect())]:
    mdl.fit(ctx, tr)
    imp, base_mae = E.permutation_importance_grouped(ctx, mdl, te, fc_noisy, groups)
    imp_tab[nm] = imp
    print(f"{nm}: base MAE {base_mae:.3f}")
imp_df = pd.DataFrame(imp_tab).sort_values("Ridge_direct", ascending=False)
imp_df.round(4).to_csv(C.RESULTS_DIR / "feature_group_importance.csv")
print(imp_df.round(4).to_string())
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, nm in zip(axs, imp_df.columns):
    v = imp_df[nm][::-1]
    ax.barh(v.index, v.values, color=[ORANGE if i.startswith("FORECAST") else BLUE for i in v.index])
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_title(nm, loc="left"); ax.set_xlabel("MAE increase when shuffled (VWC %, symlog)")
fig.suptitle("Feature-group importance (orange = weather-forecast inputs)", x=0.01, ha="left", fontsize=10)
save(fig, "03_feature_importance.png")

# --------------------------------------------------------------------------
step("6. Final models on all data + example 24-h forecasts")
all_origins = np.arange(M.LOOKBACK, len(h) - C.FORECAST_HORIZON_H)
final = {"water_balance": M.WaterBalanceOLS().fit(ctx, all_origins),
         "ridge_direct": M.RidgeDirect().fit(ctx, all_origins),
         "xgboost_direct": M.XGBDirect().fit(ctx, all_origins)}
(C.RESULTS_DIR / "models").mkdir(exist_ok=True)
for k, m in final.items():
    joblib.dump(m, C.RESULTS_DIR / "models" / f"{k}.joblib")
wb_coef = {k: round(float(v), 5) for k, v in final["water_balance"].coefficients.items()}
(C.RESULTS_DIR / "water_balance_coefficients.json").write_text(json.dumps(wb_coef, indent=2))
print("water-balance coefficients:", wb_coef)

# Which models can answer "what if we do NOT irrigate?" (the decision layer's question)
from awd_realdata.features import future_pump_matrix
fp = future_pump_matrix(h)
zero_plan = np.zeros_like(fp)
te_cf = np.arange(60 * 24, 88 * 24, 3)
cf_rows = {}
for k, mdl in final.items():
    a = mdl.predict(ctx, te_cf, ctx.fc_oracle, fp)
    b = mdl.predict(ctx, te_cf, ctx.fc_oracle, zero_plan)
    cf_rows[k] = dict(zip(["h6", "h12", "h24"], np.round((a - b)[:, [5, 11, 23]].mean(0), 2)))
cf_df = pd.DataFrame(cf_rows).T
cf_df.index.name = "VWC gained from the scheduled pumping (forecast with - without)"
cf_df.to_csv(C.RESULTS_DIR / "counterfactual_pump_response.csv")
print(cf_df.to_string())

best_name = summary.index[0]
A, P, O = preds[best_name]
ex = [np.argmin(np.abs(O - t)) for t in (50 * 24 + 6, 62 * 24 + 18, 80 * 24 + 6)]
fig, axs = plt.subplots(1, 3, figsize=(12, 3.2), sharey=True)
wb_all = final["water_balance"]
for ax, i in zip(axs, ex):
    t = O[i]
    hrs = np.arange(1, 25)
    ax.plot(hrs, A[i], color=INK, lw=1.6, label="actual")
    ax.plot(hrs, P[i], color=BLUE, lw=1.4, label=f"{best_name} (noisy fc)")
    dry = wb_all.predict(ctx, np.array([t]), fc_noisy, zero_plan)[0]
    ax.plot(hrs, dry, color=ORANGE, ls="--", lw=1.2, label="no-irrigation scenario")
    ax.axhline(C.VWC_AWD_TRIGGER, color=ORANGE, lw=0.6, ls=":")
    ax.set_title(f"origin {h.index[t]:%d %b %H:%M}, fc rain {np.nansum(fc_noisy['rain'][t]):.1f} mm",
                 loc="left", fontsize=8)
    ax.set_xlabel("hours ahead")
axs[0].set_ylabel("VWC (%)"); axs[0].legend(fontsize=7, frameon=False)
save(fig, "04_example_forecasts.png")

# --------------------------------------------------------------------------
step("7. Closed loop: policies A-E on the digital twin (days 46-90, out-of-sample)")
start = 45 * 24
tab, res, plant = CL.run_policies(h, ctx, start)
tab.to_csv(C.RESULTS_DIR / "closed_loop_default.csv")
print(f"plant disturbance AR(1): phi={plant.phi:.3f}, innov sd={plant.innov_sd:.3f}")
print(tab.to_string())

ledger_rows = []
for k in ["B_basic_threshold", "C_stage_threshold", "D_predictive_awd", "E_predictive_oracle"]:
    L = res[k].ledger.iloc[-1]
    true_saving = res["B_basic_threshold"].pump[start + 1:].sum() - res[k].pump[start + 1:].sum()
    ledger_rows.append({"policy": k,
                        "ledger_estimated_saving_min": round(L.basic_rule_est_min_cum - L.actual_min_cum),
                        "true_saving_min": round(true_saving),
                        "ledger_error_%_of_season_water":
                            round(100 * ((L.basic_rule_est_min_cum - L.actual_min_cum) - true_saving)
                                  / res["B_basic_threshold"].pump[start + 1:].sum(), 1)})
ledger_df = pd.DataFrame(ledger_rows).set_index("policy")
ledger_df.to_csv(C.RESULTS_DIR / "closed_loop_ledger_check.csv")
print(ledger_df.to_string())
dlog = res["D_predictive_awd"].log
reasons = dlog["reason"].value_counts()
reasons.to_csv(C.RESULTS_DIR / "decision_reasons.csv")
print(reasons.to_string())

fig, ax = plt.subplots(3, 1, figsize=(10, 7.5), sharex=True)
idx = h.index[start:]
for k, col in [("A_manual_schedule", GREY), ("B_basic_threshold", ORANGE), ("D_predictive_awd", BLUE)]:
    ax[0].plot(idx, res[k].sm[start:], lw=0.8, color=col, label=k)
    ax[1].plot(idx, np.cumsum(res[k].pump[start:]) * C.PUMP_FLOW_L_PER_MIN / 1000, color=col, label=k)
ax[0].axhline(C.VWC_CRITICAL, color=RED, ls=":", lw=1)
ax[0].set_ylabel("VWC (%)"); ax[0].legend(fontsize=7, frameon=False, ncol=3)
ax[1].set_ylabel("cumulative water (m3)")
Ld = res["D_predictive_awd"].ledger
ax[2].plot(Ld["day_end"], (Ld["basic_rule_est_min_cum"] - Ld["actual_min_cum"]) * C.PUMP_FLOW_L_PER_MIN / 1000,
           color=BLUE, label="ledger estimate (learned model)")
true_cum = (np.cumsum(res["B_basic_threshold"].pump[start + 1:]) - np.cumsum(res["D_predictive_awd"].pump[start + 1:]))
ax[2].plot(idx[1:], true_cum * C.PUMP_FLOW_L_PER_MIN / 1000, color=INK, lw=0.8, label="true (simulation only)")
ax2 = ax[2].twinx()
ax2.plot(idx, res["D_predictive_awd"].rain_trust[start:], color=ORANGE, lw=0.8)
ax2.set_ylabel("rain trust", color=ORANGE); ax2.set_ylim(0, 1.05); ax2.grid(False)
ax[2].set_ylabel("saving vs basic rule (m3)"); ax[2].legend(fontsize=7, frameon=False, loc="lower left")
ax[0].set_title("Closed loop on the digital twin, days 46-90", loc="left")
save(fig, "05_closed_loop.png")

step("8. Sensitivity: thresholds x 5 noise seeds")
sweep = []
for trig in (14.5, 15.5, 16.5, 17.5):
    for seed in range(5):
        kw = dict(trigger_awd=trig, refill_target=trig + 4, trigger_no_awd=trig + 3)
        t_, _, _ = CL.run_policies(h, ctx, start, seed=seed, params_kw=kw)
        for pol, r in t_.iterrows():
            sweep.append({"trigger": trig, "seed": seed, "policy": pol, **r.to_dict()})
sweep = pd.DataFrame(sweep)
sweep.to_csv(C.RESULTS_DIR / "closed_loop_sweep_raw.csv", index=False)
sw = sweep.groupby(["trigger", "policy"])[["pump_min", "water_mm", "hrs_below_critical", "mean_vwc",
                                            "saving_vs_A_%", "saving_vs_B_%", "saving_vs_C_%"]].agg(["mean", "std"]).round(1)
sw.to_csv(C.RESULTS_DIR / "closed_loop_sweep.csv")
print(sweep.groupby(["trigger", "policy"])[["water_mm", "hrs_below_critical", "mean_vwc", "saving_vs_A_%",
                                             "saving_vs_C_%"]].mean().round(1).to_string())
fig, ax = plt.subplots(figsize=(7, 4))
m = sweep.groupby(["trigger", "policy"])[["water_mm", "hrs_below_critical"]].mean().reset_index()
for pol, col in [("A_manual_schedule", GREY), ("B_basic_threshold", ORANGE), ("C_stage_threshold", GREEN),
                 ("D_predictive_awd", BLUE), ("E_predictive_oracle", INK)]:
    s = m[m.policy == pol]
    ax.plot(s["water_mm"], s["hrs_below_critical"], "o-", color=col, label=pol, ms=4)
ax.set_xlabel("water applied, days 46-90 (mm)"); ax.set_ylabel("hours below critical VWC")
ax.set_title("Water vs stress across trigger levels (mean of 5 seeds)", loc="left")
ax.legend(fontsize=7, frameon=False)
save(fig, "06_water_vs_stress.png")

step("9. Power-limited supply scenario (pump only 09:00-17:00)")
pw = []
for seed in range(5):
    t_, _, _ = CL.run_policies(h, ctx, start, seed=seed, params_kw=dict(power_hours=tuple(range(9, 17))))
    t_["seed"] = seed
    pw.append(t_.reset_index())
pw = pd.concat(pw)
pw_sum = pw.groupby("policy")[["water_mm", "hrs_below_critical", "pump_starts", "saving_vs_B_%",
                               "saving_vs_C_%"]].mean().round(1)
pw_sum.to_csv(C.RESULTS_DIR / "closed_loop_power_limited.csv")
print(pw_sum.to_string())

print(f"\nDone in {time.time() - T0:.0f}s. Results in {C.RESULTS_DIR}")
