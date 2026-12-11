# AWD on real IoT data: design justification

Every number below comes from `python run_all.py` (files in `results/`). The data is the Thiruvallur dataset of Rahul SG et al. (2026), *Front. Sustain. Food Syst.* 10:1847041: one 0.05 ha paddy plot, 1 Jan – 31 Mar 2024, 2,160 hourly records after cleaning.

---

## 0. Summary

| Question | Answer | Evidence |
|---|---|---|
| Do we need 100+ engineered features? | **No.** 25 lean features beat ~220. | XGBoost on lean features: MAE 0.850. Kitchen-sink: 0.887, the same as persistence (0.888). |
| Which 24-h forecaster? | **Ridge-direct**, a simple regression with one model per horizon | MAE 0.752 (15% better than persistence). Best 24-h error (0.877) and best trigger-detection F1 (0.80). TCN/LSTM are 1–4% better on mean MAE, but that comes from one of five folds, and they are about 100× slower. |
| Which model drives the irrigation decision? | **Water balance with online RLS** | It is the only model with a physically identified pump response (§3). |
| Why an if-else decision layer and not ML? | AWD is itself a threshold protocol. The only labels available encode a timer. Rules are auditable and fail-safe. | A pump label is predicted from *hours since last pulse* with AUC 0.999, and from soil moisture with AUC 0.52 (§4). |
| Why a cloud layer? | It ingests forecasts, retrains models, keeps the learning state and the savings ledger, and pushes parameters over the air. The edge keeps the safety rule. | The edge fallback means a cloud outage reverts to the basic rule, never to "no irrigation" (§5). |
| What does the closed loop learn? | Field response (RLS), how far to trust rain forecasts, and water saved versus the farmer rule | Ledger error is 1.7–3.8% of season water. Rain trust learned 1.0 → 0.51 (§6). |
| How much water does the forecast save? | **Little on this dataset: −0.5% to +1.6% versus the stage-aware threshold rule.** Say this plainly. | §6 table and sweep. The real lever is the trigger level, i.e. the AWD operating point. |

---

## 1. What the real data changes

| Fact about the dataset | Consequence for the design |
|---|---|
| The sensors measure **root-zone VWC (%)** with FC-28 probes at 10–15 cm. There is no field-tube water level. | Forecast target and AWD thresholds are in VWC. The "−15 cm" AWD rule needs a site calibration (field tube + probe) before it can be mapped to VWC. Defaults in `config.py` sit inside the observed range and are swept in §6. |
| Irrigation is a **pulse every 3 h** (~22 min, 180 min/day), whatever the soil moisture is. | The labels describe a timer, not crop need (§4). It also means no model can learn the pump effect from variation in the schedule (§3). |
| The `et0_mm_per_day` column averages 0.8 mm/day. | That is 4–6× too low for Tamil Nadu in Jan–Mar. ET0 is recomputed by Hargreaves–Samani: 4.66 mm/day. |
| The gauge recorded **765 mm of rain on 60 of 90 days** in Jan–Mar. | That is an order of magnitude above the usual dry-season total for the Chennai region. Check it against IMD records for Ponneri before you claim anything about rain deferral in general. |
| 3% of 15-min records are flagged. Some faults were deliberately injected on probe 1. | Soil moisture is taken as the **median of the valid probes**: one bad probe cannot move it, which mirrors the majority vote. Temp_Spike records are interpolated. |
| There is no crop-stage column. | Stage is derived from an assumed transplant date of 1 Jan 2024 (`config.TRANSPLANT_DATE`). It enters the forecast only as ETc = Kc·ET0. Over a single season a stage label is collinear with time, so as a raw feature it would leak trend. |
| One site, one season. | Every result is a single-site case study. A second season is needed for external validity. |

## 2. Feature engineering: lean beats kitchen-sink

The forecast is set up as **direct multi-horizon**: at origin *t*, predict VWC(t+k) − VWC(t) for k = 1…24. The lean set has 25 inputs, each with a physical reason to be there:

- **State (15):** current VWC; VWC change over 1/3/6/24 h; 24-h minimum; rain in the last 24/72 h; ETc in the last 24 h; pump minutes in the last 24 h; hours since last irrigation; temperature; VPD; hour of day (sin/cos).
- **Horizon (10):** k; forecast cumulative rain and 24-h rain total; forecast cumulative ETc; mean forecast temperature and RH; maximum forecast VPD; planned cumulative pump minutes; target hour (sin/cos).

Results:

- **Kitchen-sink (≈220 features: lags 1–24 plus rolling mean/std/min/max of 7 signals over 6 windows) adds nothing.** XGBoost MAE goes from 0.850 to 0.887, which is no better than persistence. With about 2,000 hourly rows, extra features add variance faster than they add signal.
- **Grouped permutation importance** (`results/feature_group_importance.csv`). The useful information is the current VWC level, the recent VWC trend, and the forecast temperature/RH/VPD and ETc (evaporative demand). The noisy rain forecast has *negative* importance in both models: as simulated (timing ±3 h, 20% missed events, 8% false alarms, amount error), it does not help predict VWC at 10–15 cm.
- **Train like you deploy.** Training Ridge on noisy forecasts instead of perfect weather cuts its MAE from 0.806 to 0.751, because it learns not to over-trust the forecast. Perfect forecasts would give 0.723 (`forecast_oracle_vs_noisy.csv`).

## 3. Forecast model selection, and why the decision uses a different model

Walk-forward CV: 5 expanding folds, at least 45 training days, 9 test days each, a 24-h embargo, and forecast origins every 3 h. Test weather forecasts carry realistic errors.

| Model | MAE 1–24 h | MAE @24 h | Trigger F1 | Skill vs persistence |
|---|---|---|---|---|
| 7 TCN | **0.722** ± 0.13 | 0.956 | 0.69 | 18.8% |
| 6 LSTM | 0.745 ± 0.10 | 0.948 | 0.65 | 16.1% |
| **4 Ridge-direct** | 0.752 ± 0.11 | **0.877** | **0.80** | 15.4% |
| 5 XGBoost-direct | 0.850 ± 0.15 | 1.118 | 0.61 | 4.3% |
| 3 Water-balance OLS | 0.859 ± 0.13 | 1.118 | 0.72 | 3.3% |
| 2 ARIMAX | 0.887 ± 0.14 | 1.199 | 0.63 | 0.2% |
| 1 Persistence | 0.888 ± 0.14 | 1.195 | 0.60 | 0 |

**Why Ridge and not TCN.**

- TCN minus Ridge MAE per fold is +0.010, +0.002, −0.022, **−0.163**, +0.023. TCN wins clearly in one fold and ties or loses in the other four.
- Ridge has the best 24-h error and the best trigger-crossing F1, which is the quantity the decision actually uses.
- Ridge trains in 2 s against 100 s for TCN, its coefficients can be read, and it is less likely to overfit 90 days of data.
- By the one-standard-error rule, pick the simplest model within noise of the best.

**About the old notebook's "ARIMAX winner" (WMAPE 5.5%).** Its walk-forward loop appended the true target value at each step while predicting 6 h ahead, so the model saw data it should not have. Without that leak, ARIMAX equals persistence here.

**Why the decision layer does not use Ridge.** A decision needs the answer to "what happens if I do **not** irrigate?". Take the scheduled pumping out of the plan and compare the 24-h forecasts (`counterfactual_pump_response.csv`):

| Model | VWC added by the scheduled pumping at 24 h |
|---|---|
| Water balance | **+3.6** (physically sensible) |
| Ridge-direct | −16.7 (absurd: it extrapolates) |
| XGBoost-direct | 0.0 (it learned no pump effect) |

The pump ran on a fixed timer, so for the ML models "planned pump minutes" is just a clock. In Ridge's permutation importance it is the top feature for that reason. Only the water balance has a separately identified pump term.

So the system runs **two forecasts**:

- **Ridge** gives the best *passive* forecast, for the dashboard and advisories.
- **Water balance + RLS** gives the *scenario* forecast that feeds the rules.

Once AWD control varies the pumping, the logged data gains the variation needed to identify the pump effect. Ridge and TCN can then be retrained in the cloud with pump effects they have actually learned.

**Water-balance coefficients** (`water_balance_coefficients.json`), in %VWC per hour:

```
dVWC = −0.0091·VWC − 0.158·ETc(mm) + 0.089·rain(t+1) + 0.048·rain(t) + 0.0118·pump(t+1) + 0.0085·pump(t)
```

Each term is physical: drainage proportional to wetness, crop ET, rain with one hour of lag, and pump response (0.020 %VWC per pump-minute). The drainage term is the loss AWD exists to cut. A wetter soil loses more water, so in this model **water use scales with the mean VWC you choose to hold**.

## 4. Why a simple regression plus if-else decision layer is the right design

1. **AWD is already a rule.** IRRI's "safe AWD" says: let the field dry to a set level, then re-flood. The agronomy is a threshold with hysteresis. A learned classifier would re-learn that threshold with extra error and lose the agronomic meaning.
2. **There are no labels of crop need.** A logistic model using only "hours since last pump pulse" predicts the pump label with **AUC 0.999**. Using soil moisture it gets **0.52**, which is chance. The dataset authors make the same point. Any supervised decision model trained on these labels would reproduce a 3-hourly timer.
3. **The hard part is the forecast, and that part is learned.** The rules consume a 24-h dry-down forecast. Weather (forecast temperature, RH, ETc and trusted rain), crop stage (trigger and Kc) and heat (flowering bump) all enter as explicit, named terms.
4. **Auditable and agronomist-tunable.** Every command carries its reason (`critical_reflex`, `forecast_trigger`, `deferred_rain_forecast`, `pre_outage_topup`, …) and the trigger it used. An extension officer can check a decision by hand.
5. **Fail-safe by construction.** The critical-level reflex ignores all forecasts. The same basic rule runs on the ESP8266 if the cloud is unreachable.
6. **Fits the data volume.** 90 days and one field cannot support learning a policy, for example by RL, without a simulator, and any simulator would itself be the water-balance model.
7. **Uncertainty is handled explicitly.** There are margins (`defer_margin`), a learned rain trust, and partial refill when rain is due, rather than being buried in a black box.

The decision rules (`awd_realdata/decision.py`), in order:

1. VWC < critical → irrigate now (reflex).
2. Trigger = stage trigger. AWD stages use 17%; establishment and flowering use 20% (no AWD). In flowering, add +1 if forecast Tmax ≥ 35 °C or VPD ≥ 2.5 kPa (spikelet sterility).
3. If VWC, or the 1-h dry-down forecast, is below the trigger, irrigation is needed.
4. If trusted 24-h forecast rain is at least 5 mm **and** the 24-h dry-down forecast stays at least 1 point above critical → defer.
5. If the pump will lose power before the forecast hits critical → top up now.
6. Refill to target, or only to trigger + 1.5 if rain is due (leave storage room for rain).

## 5. Why a cloud layer: what goes where

| Function | Where | Why |
|---|---|---|
| Probe reading, majority vote, critical reflex, fallback basic rule | **Edge** (Arduino + ESP8266) | Must work offline. Needs only a few bytes of state. |
| 24-h weather forecast ingestion (IMD / Open-Meteo API) | **Cloud** | Needs internet, parsing and storage. The forecast is an input the field cannot measure. |
| Cleaning, hourly resampling, Hargreaves ET0, fault detection (Isolation Forest) | **Cloud** | Needs history (days of 15-min data) and libraries the edge does not have. |
| Ridge/TCN training and periodic retraining on AWD-era data | **Cloud** | Training needs the full season history and a real CPU. |
| Water-balance RLS state, rain-trust audit, savings ledger | **Cloud** | Persistent per-field state, audited 24 h later. It must survive device resets. |
| Dashboard, explanations, season reports, multi-field comparison | **Cloud** | For farmers, extension officers and researchers. |
| Parameter push (thresholds, stage calendar) | **Cloud → edge** | Over-the-air updates without visiting the field. |

**Points to make honestly in a viva:**

- **The decision arithmetic itself is tiny.** A 7-coefficient rollout over 24 steps could run on the ESP8266. The cloud is justified by *data and learning* (forecast ingestion, history, retraining, the ledger, fleet learning), not by heavy inference.
- **The system already depends on the cloud.** The original hardware uploads to ThingSpeak every 15 min, so adding compute there adds no new dependency.
- **Latency is not an issue.** VWC changes about 0.1–0.2 points per hour, and decisions are hourly.
- **Outage behaviour is safe.** If no command arrives within 2 h, the edge runs `EDGE_FALLBACK` (basic threshold plus refill). The worst case is the farmer rule, never no irrigation.
- **Measured value of the forecast here: about 0 to 1.6% water** versus the stage-aware rule (§6). So the cloud's main contribution on *this* dataset is supervision and learning: the ledger, recalibration and retraining. The forecast's share of the savings is expected to grow with:
  - better forecasts (perfect forecasts already double the benefit),
  - larger, less frequent rain events,
  - rationed three-phase power,
  - manual or less frequent operation.

## 6. Closed-loop feedback and water savings

**Digital twin.** The water balance is fitted on all 90 days. Added to it is an AR(1) disturbance (φ = 0.984, innovation σ = 0.30) fitted to the gap between the real sensor series and the model's replay of the real pump log. A one-step "output-error" fit was tried and rejected: because the schedule is a fixed timer, the pump effect gets confounded with the intercept and comes out negative.

**Policies.** All are run on days 46–90 with common random numbers. Controllers start from a model fitted only on days 1–45.

| Policy | Water (mm) | Hours below critical | Mean VWC | Saving vs A | vs B | vs C |
|---|---|---|---|---|---|---|
| A recorded manual schedule (3-hourly timer) | 1,615 | 330 | 15.6 | 0 | +20.1% | +22.2% |
| B basic threshold (17% → refill 22%) | 2,022 | 0 | 19.8 | −25.1% | 0 | +2.6% |
| C B + crop-stage triggers | 2,076 | 0 | 20.8 | −28.5% | −2.7% | 0 |
| D C + 24-h forecast, heat, rain deferral, learning | 2,084 | 0 | 20.9 | −29.0% | −3.1% | −0.4% |
| E D with perfect forecasts | 2,056 | 0 | 20.6 | −27.2% | −1.7% | +1.0% |

**How to read this.**

- With the default thresholds, every controlled policy holds the field **wetter** than the recorded timer did. They use more water, and remove the 330 hours the timer spent below critical.
- The trigger sweep (5 seeds, `closed_loop_sweep.csv`, `06_water_vs_stress.png`) gives the fair comparison. At a trigger of 14.5%, the basic rule uses **1% less water than the timer**, holds about the same mean VWC (16.9 vs 17.2), and has **3.8 instead of 130 hours below critical**.
- That is the strongest result here: **sensor-triggered irrigation moves the same water to the hours when the crop needs it.**
- Saving water on top of that means choosing a drier operating point, and that is an agronomic decision.
- Stage-aware triggers (C) cost about 3–4% more water than B. In exchange the crop is never dried during flowering: 1 hour versus 272 below the no-AWD level.
- Relative to C, the forecast layer (D) changes water use by between −0.5% and +0.3% across trigger levels with noisy forecasts. With perfect forecasts (E) it saves +0.5% to +1.6%. Under a 09:00–17:00 power window the outcome is the same, because dry-down is slow enough (about 0.1–0.2 points per hour) that reactive control copes.

**What the loop learns (D and E).**

1. **RLS** re-estimates the 7 water-balance coefficients every hour from what the sensor does next.
2. **Rain trust.** Every deferral is checked 24 h later against the rain gauge. Trust is cut ×0.85 if less than half the promised rain fell, and raised +0.05 otherwise. Over the test period it went from 1.0 to **0.51**: the loop discovered that the (simulated) rain forecasts over-promise.
3. **Savings ledger.** A shadow copy of the basic threshold rule runs on the learned model, driven by measured weather. "Water saved versus the farmer rule" is its pump-minutes minus ours. Against the true counterfactual (known only in simulation), the ledger's error is **1.7–3.8% of season water** (`closed_loop_ledger_check.csv`).
   - It errs in one direction: the shadow rule under-counts the water the farmer rule would really use, so the ledger **under-reports** savings. That makes it conservative. Report the deployed ledger as "saving ≥ ledger value, ±4% of season water".

## 7. Limitations and next steps

1. **Calibrate the thresholds.** Install a field water tube or tensiometer next to the probes for 2–3 dry-down cycles and map −15 cm or −10 kPa to VWC. Then rerun the sweep at the calibrated trigger.
2. **Use real forecast archives.** Pull Open-Meteo historical-forecast data (or IMD GFS) for Ponneri for Jan–Mar 2024 and replace `make_weather_forecast(mode="noisy")`.
3. **Verify the rainfall record.** Check the 765 mm Jan–Mar total with the authors or IMD. Ask the authors for their exact record selection (their paper quotes 5,000 ML-ready hourly records).
4. **Add excitation.** Once AWD control runs, the pump will no longer run on a timer. Retrain Ridge/TCN on that data so their pump response is learned rather than a clock.
5. **Get a second season and site** before any general claim. Measure pump flow (a meter on the delivery pipe) so litres no longer depend on the assumed 90 L/min.
6. **Measure yield and grain quality.** Water saved only counts if yield holds.
