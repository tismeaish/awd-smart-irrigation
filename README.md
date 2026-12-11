# AWD paddy irrigation: forecasting, decision rules and a physics sandbox

Alternate Wetting and Drying (AWD) is a water-saving irrigation practice for paddy. This project asks whether a short-range forecast and sensor-triggered control can make AWD reliable and measurable.

> **Simulation disclaimer.** The water-level results come from a physics-based simulator driven by real weather. They compare model types and control rules under stated assumptions. They are **not** measured field performance. The soil-moisture results use real measurements from a published dataset.

## Headline results

**Real soil-moisture data** (published IoT dataset, 90 days, 15-min sensors; 5 chronological walk-forward folds with a 24-hour embargo)

| Model | MAE, 1–24 h (VWC %) | MAE at 24 h | Skill vs persistence |
|---|---|---|---|
| Persistence (baseline) | 0.89 | 1.20 | 0% |
| TCN | **0.72** | 0.96 | 19% |
| LSTM | 0.74 | 0.95 | 16% |
| Ridge (direct) | 0.75 | **0.88** | 15% |
| XGBoost (direct) | 0.85 | 1.12 | 4% |

Ridge is the best 24-hour model and the best at detecting trigger crossings. Using 25 features matched or beat a ~220-feature set.

**Simulated water level** (physics sandbox on real Ponneri weather; 8 training fields, 4 unseen test fields plus 4 leakier test fields)

- 24-hour MAE: **0.86 cm** (physics grey-box model); 6-hour MAE: **0.44 cm**.
- Working range is −15 to +5 cm, against 2.8 cm error for "no change".

**Simulated water savings** (8 unseen soils)

- Threshold AWD vs continuous flooding, dry season: **18–27%** less irrigation (depending on soil family).
- Forecast-driven AWD vs threshold AWD: **−0.3% to +1.0%** (simulation). Forecast value depends mainly on rain-forecast quality.

## Citation

Dataset: Rahul SG, Rithikkaa SJ, Amirthalakshmi TM, Gayathri M (2026). *Sustainable agriculture through IoT-driven smart irrigation with explainable AI.* Front. Sustain. Food Syst. 10:1847041. doi:10.3389/fsufs.2026.1847041

The dataset is not included in this repository. It is provided by its authors for non-commercial academic research and must not be redistributed. See `Irrigation_Dataset/README.txt`.

## Limitations

- **Water savings are simulated, not measured.** The soil ranges, disturbance size and forecast errors are assumptions. The physics model is scored against a simulator built on the same equations, which flatters it on familiar soils.
- **One site, one season** for the real soil-moisture data. Its rainfall record (765 mm in Jan–Mar) is far above the regional norm and needs verifying.
- **Irrigation labels in the dataset follow a fixed timer**, not crop need. Models trained on them learn the timer, so they can't predict the effect of changing irrigation.
- **The AWD thresholds are in soil-moisture % (VWC)**, not water depth. Calibration against a field water tube is needed before they can be used in the field.
- **Crop stage is assumed** from an assumed transplanting date.
- **No yield data.** "Stress hours" is a proxy, not a yield result.
- **No field validation yet** of the ultrasonic sensor or controller.

More detail: `docs/DESIGN_JUSTIFICATION.md` (real-data design choices) and `docs/SANDBOX.md` (simulator assumptions and findings).

## Run

```powershell
python -m pip install numpy pandas scikit-learn xgboost statsmodels torch matplotlib joblib nbformat nbconvert
python run_all.py            # full: all 7 forecasters + closed loop (ARIMAX dominates runtime)
python run_all.py --fast     # skips ARIMAX / LSTM / TCN (~1 min)
python build_notebook.py     # writes AWD_RealData_Pipeline.ipynb (reads results/)
python run_sandbox.py        # physics sandbox: simulated water level on real weather (~17 min, --fast ~5 min)
```

## Layout

| Path | What it does |
|---|---|
| `awd_realdata/config.py` | Site constants, crop calendar (assumed transplant date), VWC thresholds, pump flow |
| `awd_realdata/data.py` | Raw 15-min → cleaned hourly: probe-median soil moisture, fault handling, Hargreaves ET0, stage → Kc → ETc |
| `awd_realdata/features.py` | Lean (25) and kitchen-sink (~220) feature sets, direct 24-h design matrix, weather-forecast simulator |
| `awd_realdata/models.py` | Persistence, ARIMAX, water-balance OLS, Ridge-direct, XGBoost-direct, LSTM, TCN |
| `awd_realdata/evaluate.py` | Walk-forward folds with a 24-h embargo, metrics by horizon, grouped permutation importance |
| `awd_realdata/decision.py` | AWD rule layer: stage triggers, flowering heat bump, rain deferral, critical reflex, power-window top-up |
| `awd_realdata/closed_loop.py` | Digital twin, policies A–E, RLS online learning, rain-trust audit, savings ledger |
| `awd_realdata/service.py` | The hourly cloud cycle (forecast → decide → learn → ledger) and the edge fallback rule |
| `awd_realdata/sandbox.py` | Physics field simulator (water level, Darcy losses, bund overflow), ultrasonic sensor model, live cleaner, grey-box physics forecaster with state filter |
| `run_sandbox.py` | Sandbox experiments S1–S5 → `results/sandbox/` |
| `run_all.py` | Runs everything; writes `results/*.csv|json` and `results/figures/*.png` |
| `docs/DESIGN_JUSTIFICATION.md` | Why each design choice was made, with the numbers |
| `docs/SANDBOX.md` | What the sandbox manufactures, results, and field-prototype findings |
