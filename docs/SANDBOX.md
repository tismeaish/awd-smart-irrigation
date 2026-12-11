# Physics sandbox: manufactured water level on real Ponneri weather

`python run_sandbox.py` (about 17 min; add `--fast` to skip LSTM/TCN). Outputs go to `results/sandbox/`, code is in `awd_realdata/sandbox.py`.

> **Rule for every number below:** models trained in the sandbox learn the simulator. These results compare model *types*, sensor designs and control rules under stated assumptions, and estimate how much field data you will need. They are **not** field performance, and should never be reported or published as measured data.

## 1. Can we manufacture variables with physics? Yes, but know what is real

| Real (from the Ponneri dataset) | Manufactured (physics + literature ranges) |
|---|---|
| Hourly rain, temperature, RH, VPD, light | Field-tube water level (cm), true and as the sensor reads it |
| ET0 → ETc via the crop calendar | Irrigation, overflow, percolation, seepage |
| Day-to-day weather sequence (rain spells, heat), bootstrapped into new seasons in 3-day blocks | Soil parameters: percolation, seepage, Sy, bund height |
| Sensor-fault rates (dropouts, spikes) | Ultrasonic errors: noise, temperature drift, tube-bottom blind zone |

**Water balance.** Hourly, in mm, with level in cm (+ = ponded):

- **Storage:** 10 mm per cm when ponded, 10·Sy mm per cm below the surface.
- **Ponded losses:** percolation and seepage scale with water depth (Darcy).
- **Below-surface losses:** percolation decays as the soil drains.
- **Overflow:** anything above the bund height is lost.
- **Unmodelled variation:** an AR(1) disturbance on the losses.

**Two consequences worth knowing:**

- **The tube is blind below −20 cm.** Below its bottom the tube reads its floor.
- **The surface is a "kink".** Each cm holds about 10× less water below the surface than above it.

**Credibility check (S1).** Threshold AWD vs farmer continuous flooding (3 → 8 cm) saves:

| Weather | Normal soils | Leaky soils |
|---|---|---|
| Dry season (rain ×0.1) | **18%** | **27%** |
| Recorded Ponneri rain | 41% | 41% |

The dry-season figures fall inside the published 15–30% with no tuning toward that range. The 41% comes from the implausibly wet rainfall record, so don't quote it.

## 2. Is the Ponneri dataset useless? No: it is the weather engine

| Use | Value |
|---|---|
| Real hourly weather to drive the simulator: diurnal cycles, rain-spell structure, heat days | High: this is what makes sandbox forecasts non-trivial |
| ET0/ETc computation and the weather-forecast error model | High |
| Sensor fault rates and cleaning/fault-detection code | Medium |
| Soil-moisture dynamics for the dry phase below the tube, and probe fusion | Medium |
| A test-bed for the whole pipeline: forecast, decide, learn, ledger | High |
| Water-level parameters for Chengalpattu | **None.** It has no water level, and its soil isn't yours. |

## 3. Results

### S2. Forecast accuracy by horizon (MAE in cm of water level)

Trained on 8 simulated fields, each 90 days of deliberately varied irrigation. Tested on unseen fields.

**A: soils from the same range as training**

| Model | 1 h | 3 h | 6 h | 12 h | 24 h | Trigger F1 |
|---|---|---|---|---|---|---|
| Persistence | 0.43 | 0.66 | 0.99 | 1.64 | 2.79 | 0.00 |
| Water balance, linear | 0.43 | 0.61 | 0.85 | 1.27 | 1.89 | 0.00 |
| Ridge-direct | 0.40 | 0.56 | 0.75 | 1.08 | 1.68 | 0.01 |
| XGBoost-direct | 0.36 | 0.41 | 0.47 | 0.59 | **0.84** | 0.50 |
| LSTM | 0.34 | 0.40 | 0.50 | 0.67 | 0.92 | 0.56 |
| TCN | 0.38 | 0.43 | 0.52 | 0.67 | 0.91 | 0.68 |
| **Physics grey-box** | **0.30** | **0.38** | **0.44** | 0.60 | 0.86 | **0.72** |

**B: shifted, leakier soils ("Chengalpattu is not Ponneri")**

| Model | 6 h | 24 h |
|---|---|---|
| XGBoost | **0.68** | **1.44** |
| Physics, pooled parameters | 0.76 | 1.71 |
| Physics, after 5 days of local data (S3) | 0.55 | **1.00** |

**What this indicates:**

- **24 h is realistic for water level.** Error is about 0.85 cm against a 20 cm working range (−15 → +5) and a 2.8 cm persistence baseline. That is unlike soil moisture on the Ponneri data, where 24-h skill was marginal. You don't need to shorten the horizon. Use 6 h for control (≈0.45 cm) and 24 h for planning.
- **Linear models fail.** Ridge and the linear water balance have trigger F1 ≈ 0, because the surface kink makes the dynamics non-linear. This overturns the soil-moisture result where Ridge won: the right model depends on the variable.
- **Physics vs ML.**
  - On familiar soils the grey-box physics model is best up to 12 h, and has the best trigger detection, using 5 parameters.
  - XGBoost is better on soils it never saw.
  - Physics overtakes XGBoost again after **5 days of local calibration**.
  - Plan: deploy physics with local calibration, and keep XGBoost as a challenger model.
- **LSTM/TCN never beat XGBoost** and take 20× longer to train.

### S3. How much field data does a new field need?

Using the physics model, 24-h MAE by days of local AWD data:

| Days of local data | Similar soil | Leakier soil |
|---|---|---|
| 0 (pooled starting values) | 0.82 | 1.48 |
| 5 | 0.79 | 1.00 |
| 10 | 0.75 | 0.97 |
| 30 | 0.73 | 0.97 |

**About one dry-down cycle (≈5–10 days) is enough.** This supports the field protocol: identification dry-downs at the start of tillering. The best achievable with the exact true parameters is about 0.47–0.55 cm, so the remaining gap is soil parameters that one season can't fully pin down.

### S4. Can the model answer "what if I don't irrigate?"

Removing a planned irrigation; the true 24-h effect is +12.0 cm.

| Model | Predicted effect (cm) | Correlation with truth |
|---|---|---|
| Physics grey-box | 12.1 | **0.997** |
| XGBoost | 11.5 | 0.97 |
| Ridge | 10.5 | 0.85 |
| Linear water balance | 8.3 | 0.88 |

Training on ordinary threshold-AWD data instead of deliberately varied irrigation gives almost the same numbers. The Ponneri failure was caused by its *fixed timer*. Threshold control naturally varies irrigation timing against the weather, which makes the irrigation effect learnable. Deliberate variation helps the ML models only a little.

### S5. Does the forecast layer save water? (8 unseen soils)

| Weather | Policy | Irrigation saved vs flooding | vs threshold AWD |
|---|---|---|---|
| Dry season | Threshold AWD | 21.5% | 0 |
| Dry season | Predictive AWD (noisy forecast) | 21.3% | −0.3% |
| Dry season | Predictive AWD (perfect forecast) | 21.5% | −0.1% |
| Recorded rain | Threshold AWD | 40.9% | 0 |
| Recorded rain | Predictive AWD (noisy forecast) | 41.5% | **+1.0%** |
| Recorded rain | Predictive AWD (perfect forecast) | 46.4% | **+7.8%** |

**The same conclusion as the soil-moisture analysis, now with physics behind it:**

- AWD + automation carries the savings (18–27% vs flooding in a dry season).
- The forecast adds about 0 in a dry season, and 1–8% in a rainy season depending on forecast quality.
- **A better rain forecast is worth more than a better soil model.**
- Overflow was near zero because a 12–18 cm bund holds most storms above a 5 cm target. Low bunds or samba-season cyclones would raise the forecast's value. Re-run S5 with bunds of 8–10 cm and heavy NE-monsoon rain to test that.

## 4. Engineering findings for the field prototype (sensor and firmware)

| Finding | Measured in sandbox | Action |
|---|---|---|
| A "reject any jump > 3 cm" spike filter throws away real refill readings: below the surface, pumping raises the level ~10 cm/h | Error while pumping: **3.0 cm**. With confirm-then-accept plus an allowance for measured inflow: **0.29 cm** | Use `LiveCleaner` logic in firmware. Sample every 1–5 min while the pump runs. |
| Uncompensated speed of sound | MAE 0.41 vs 0.24 cm compensated | Put a temperature sensor in the tube |
| Sensor noise near 0 cm flips the model between regimes | Raw-reading starts: 24-h MAE 0.82 → filtered state: 0.47 (exact parameters) | Forecast from a **filtered state**, never the raw reading |
| Tube blind below −20 cm | Reading floors at −20 | Hold the filter there and track the level by model. Add soil-moisture probes for the dry phase. |
| Fitting parameters through the near-surface band biases Sy | Sy fitted as 0.25 instead of 0.10 | Fit on windows starting clearly ponded or clearly drained (identification dry-downs) |

## 5. Limits of the sandbox

- **Models are scored against a simulator they share structure with.** This flatters the physics model on familiar soils. Its stated advantage is only the sample efficiency and stability shown in S3/S4, not raw accuracy.
- **Soil ranges, disturbance size and forecast errors are assumptions.** Replace them with what the Chengalpattu prototype measures.
- **The Ponneri rain record is unusually wet.** Any rain-related result has to be confirmed with real Chengalpattu weather (NASA POWER or Open-Meteo archives for the field's coordinates).
- **No yield model.** "Stress hours" is a proxy.
