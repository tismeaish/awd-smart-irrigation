"""Central configuration for the real-data AWD pipeline.

Everything a reviewer might question (site constants, crop calendar,
thresholds, pump flow) lives here so it can be changed in one place.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "Irrigation_Dataset"
RAW_15MIN = DATA_DIR / "01_raw_15min_sensors.csv"
HOURLY_PROVIDED = DATA_DIR / "02_hourly_ml_features.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"

SEED = 42

# ---- Site (Ponneri taluk, Thiruvallur, Tamil Nadu) -------------------------
LATITUDE_DEG = 13.34          # used for extraterrestrial radiation (Hargreaves ET0)
PLOT_AREA_M2 = 500.0          # ~0.05 ha, from the dataset description

# Pump discharge is NOT in the dataset. 1.5 L/s is typical of a 0.5-1 hp
# mono-block pump on a smallholder bore well. Savings are reported in
# pump-minutes and in % (flow-independent); litres/mm use this constant.
PUMP_FLOW_L_PER_MIN = 90.0

# ---- Crop calendar ---------------------------------------------------------
# The dataset has NO crop-stage column. Dry-season (Navarai) paddy in
# Thiruvallur is transplanted late Dec / early Jan, so we ASSUME transplanting
# on 1 Jan 2024 (day_of_study 1 = DAT 1). Change TRANSPLANT_DATE if the
# authors confirm a different date.
TRANSPLANT_DATE = "2024-01-01"

# (start DAT, end DAT, name, awd_allowed) -- same windows as the synthetic phase
STAGE_WINDOWS = [
    (0, 15, "establishment", False),
    (15, 60, "tillering_vegetative", True),
    (60, 90, "flowering", False),
    (90, 105, "grain_filling", True),
    (105, 200, "maturity_drain", True),
]
# FAO-56 style crop coefficients per stage (rice, Table 12 ranges)
KC_BY_STAGE = {
    "establishment": 1.05,
    "tillering_vegetative": 1.10,
    "flowering": 1.20,
    "grain_filling": 1.00,
    "maturity_drain": 0.75,
}

# ---- AWD thresholds, expressed in root-zone volumetric water content (%) ---
# The dataset measures VWC with FC-28 probes at 10-15 cm, NOT ponded water
# depth. A field water tube reading (cm) cannot be recovered from VWC without
# an on-site calibration, so the decision layer works in VWC directly.
# Defaults sit inside the observed range (12-35 %, median 18.6 %) and are
# swept in the sensitivity analysis so no single value carries the result.
VWC_SATURATION = 35.0          # max reading right after flooding (day 1)
VWC_REFILL_TARGET = 22.0       # irrigate up to this ("re-flood")
VWC_AWD_TRIGGER = 17.0         # AWD-allowed stages: irrigate below this
VWC_NO_AWD_TRIGGER = 20.0      # establishment/flowering: keep wetter
VWC_CRITICAL = 14.0            # below this counts as crop water stress

# Heat stress: rice spikelet sterility rises above ~35 C at anthesis, so the
# trigger is raised (irrigate earlier) on hot / high-VPD days.
HEAT_T_C = 35.0
HEAT_VPD_KPA = 2.5
HEAT_TRIGGER_BUMP = 1.0        # VWC points added to the trigger under heat

# Rain deferral: skip/postpone irrigation if enough rain is forecast.
RAIN_DEFER_MM_24H = 5.0

FORECAST_HORIZON_H = 24
