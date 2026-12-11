"""Builds AWD_RealData_Pipeline.ipynb: a narrative notebook over run_all.py's outputs.

    python build_notebook.py            # writes the notebook
    jupyter nbconvert --execute --to notebook --inplace AWD_RealData_Pipeline.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [
    md("""# AWD paddy irrigation on real IoT data: 24-h forecast → decision → closed loop
**Data:** Rahul SG et al. (2026), *Sustainable agriculture through IoT-driven smart irrigation with
explainable AI*, Front. Sustain. Food Syst. 10:1847041 — Ponneri/Thiruvallur paddy plot, 1 Jan–31 Mar 2024,
15-min FC-28 soil moisture ×3, DHT11, LDR, rain gauge, pump log. *(Academic use only; do not redistribute.)*

This notebook replaces the synthetic-data notebook. All code lives in `awd_realdata/`; `run_all.py` runs
every step and writes `results/`. Run `python run_all.py` first (or uncomment the next cell)."""),
    code("""# %run run_all.py          # ~10-25 min with ARIMAX/LSTM/TCN;  `%run run_all.py --fast` ~1 min
import json, pandas as pd
from IPython.display import Image, display
pd.set_option("display.width", 200); pd.set_option("display.max_columns", 30)
R = "results/"
show = lambda f: display(Image(R + "figures/" + f))"""),
    md("""## 1. What the real data is (and isn't)
* The target is **root-zone volumetric water content (VWC, %)**, not ponded water depth. AWD thresholds are
  therefore expressed in VWC (config.py); a field-tube calibration would be needed to convert to cm.
* Cleaning: probe-1 faults removed, SM = median of valid probes (majority-consistent), Temp_Spike interpolated.
* ET0 recomputed with Hargreaves–Samani (the dataset's column averages 0.8 mm/day — implausible for TN Jan–Mar).
* Crop stage is not recorded → derived from an assumed transplant date (1 Jan 2024), enters the forecast as ETc = Kc·ET0."""),
    code("""print(json.dumps(json.load(open(R + "data_audit.json")), indent=1)); show("01_data_overview.png")"""),
    md("""## 2. Why the decision layer must not be "learned" from these labels
A classifier using only *hours since the last pump pulse* predicts the pump label almost perfectly, while soil
moisture predicts it at chance. The labels record a **fixed 3-hourly schedule**, not crop need — any model
trained to predict them would learn the schedule."""),
    code("""json.load(open(R + "label_check_auc.json"))  # ROC-AUC on days 46-90"""),
    md("""## 3. 24-h forecast: walk-forward comparison
Direct multi-horizon set-up: at origin *t* predict VWC(t+1…t+24) from the current sensor state, a 24-h weather
forecast (rain, temperature, RH, ETc) and the planned pump minutes. 5 expanding folds (train ≥45 days, test 9 days
each), 24-h embargo between train and test, origins every 3 h. Weather forecasts at test time carry realistic
errors (`features.make_weather_forecast`); direct models are trained on independently-noised forecasts."""),
    code("""s = pd.read_csv(R + "forecast_cv_summary.csv", index_col=0)
s[["MAE_mean","MAE_std","RMSE_mean","MAE_h1_mean","MAE_h6_mean","MAE_h12_mean","MAE_h24_mean","trigger_F1_mean","skill_vs_persistence_%"]].round(3)"""),
    code("""show("02_forecast_comparison.png")"""),
    md("""### Are 100+ engineered features necessary?
`5b_XGBoost_kitchen_sink` (≈220 lags/rolling stats) vs `5_XGBoost_direct` (25 lean features): no gain.
Grouped permutation importance shows which information actually carries skill."""),
    code("""display(pd.read_csv(R + "feature_group_importance.csv", index_col=0)); show("03_feature_importance.png")"""),
    md("""### How much does weather-forecast quality matter?"""),
    code("""pd.read_csv(R + "forecast_oracle_vs_noisy.csv", index_col=0)"""),
    md("""### Which model can answer "what if we do NOT irrigate?"
The decision layer needs a *counterfactual* forecast. Remove the scheduled pump pulses from the plan and compare:
only the water-balance model responds physically; the ML models learned the schedule, not the pump effect."""),
    code("""display(pd.read_csv(R + "counterfactual_pump_response.csv", index_col=0))
print(json.load(open(R + "water_balance_coefficients.json")))
show("04_example_forecasts.png")"""),
    md("""## 4. Closed loop on a data-calibrated digital twin (days 46–90, out-of-sample)
Plant = water balance fitted on all 90 days + AR(1) disturbance fitted to its replay error. Controllers start
from a model fitted on days 1–45 and learn online (RLS). Policies:
**A** recorded manual schedule · **B** basic threshold ("below trigger → irrigate") · **C** B + crop-stage triggers ·
**D** C + 24-h forecast, heat bump (flowering), rain deferral & rain-aware partial refill, learned rain trust ·
**E** D with perfect forecasts (upper bound)."""),
    code("""pd.read_csv(R + "closed_loop_default.csv", index_col=0)"""),
    code("""display(pd.read_csv(R + "closed_loop_ledger_check.csv", index_col=0)); show("05_closed_loop.png")"""),
    md("""### Sensitivity to the trigger level (5 noise seeds) and a power-limited supply"""),
    code("""sw = pd.read_csv(R + "closed_loop_sweep_raw.csv")
display(sw.groupby(["trigger","policy"])[["water_mm","hrs_below_critical","mean_vwc","saving_vs_A_%","saving_vs_B_%","saving_vs_C_%"]].mean().round(1))
show("06_water_vs_stress.png")
display(pd.read_csv(R + "closed_loop_power_limited.csv", index_col=0))"""),
    md("""## 5. Design justification
See `docs/DESIGN_JUSTIFICATION.md` for the argument (simple regression + rule decision layer, cloud layer,
closed loop) and the numbers behind it."""),
]
nb["cells"] = cells
nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
nbf.write(nb, "AWD_RealData_Pipeline.ipynb")
print("wrote AWD_RealData_Pipeline.ipynb")
