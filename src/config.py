"""
Shared configuration for the TriageGeist pipeline.
Column groups here are used identically by train.py (fitting) and app.py (inference),
so the exact same feature contract is guaranteed on both sides.
"""

ID_COL = "patient_id"
TEXT_RAW_COL = "chief_complaint_raw"
TEXT_CLEAN_COL = "clean_complaint_text"
TARGET_COL = "triage_acuity"

# Columns that only exist post-visit (would leak the outcome) or are pure
# free-text identifiers with no generalizable signal -> always dropped.
LEAKAGE_COLS = ["disposition", "ed_los_hours"]
DROP_COLS = ["triage_nurse_id"]  # 50 near-unique IDs, no clinical signal, overfits

# Vitals / clinical numerics
VITAL_COLS = [
    "systolic_bp", "diastolic_bp", "mean_arterial_pressure", "pulse_pressure",
    "heart_rate", "respiratory_rate", "temperature_c", "spo2",
    "gcs_total", "pain_score", "shock_index", "news2_score",
]

# Demographic / body numerics
DEMO_NUM_COLS = ["age", "weight_kg", "height_cm", "bmi"]

# Utilization history (numeric counts)
UTIL_COLS = [
    "num_prior_ed_visits_12m", "num_prior_admissions_12m",
    "num_active_medications", "num_comorbidities",
]

# Binary comorbidity flags from patient_history.csv
HISTORY_COLS = [
    "hx_hypertension", "hx_diabetes_type2", "hx_diabetes_type1", "hx_asthma",
    "hx_copd", "hx_heart_failure", "hx_atrial_fibrillation", "hx_ckd",
    "hx_liver_disease", "hx_malignancy", "hx_obesity", "hx_depression",
    "hx_anxiety", "hx_dementia", "hx_epilepsy", "hx_hypothyroidism",
    "hx_hyperthyroidism", "hx_hiv", "hx_coagulopathy", "hx_immunosuppressed",
    "hx_pregnant", "hx_substance_use_disorder", "hx_coronary_artery_disease",
    "hx_stroke_prior", "hx_peripheral_vascular_disease",
]

NUMERIC_COLS = VITAL_COLS + DEMO_NUM_COLS + UTIL_COLS + HISTORY_COLS

# Categorical / contextual columns (arrival_month kept as categorical: it is
# cyclical, not ordinal, so one-hot beats treating it as a raw integer)
CATEGORICAL_COLS = [
    "site_id", "arrival_mode", "arrival_day", "arrival_month", "arrival_season",
    "shift", "age_group", "sex", "language", "insurance_type",
    "transport_origin", "pain_location", "mental_status_triage",
    "chief_complaint_system",
]

ALL_FEATURE_COLS = NUMERIC_COLS + CATEGORICAL_COLS + [TEXT_CLEAN_COL]

# Acuity 1 = resuscitation/most critical ... 5 = non-urgent (ESI-style scale)
ACUITY_LABELS = {
    1: "1 – Resuscitation (Immediate)",
    2: "2 – Emergent",
    3: "3 – Urgent",
    4: "4 – Less Urgent",
    5: "5 – Non-Urgent",
}
HIGH_RISK_CLASSES = [1, 2]  # the classes where a False Negative is most dangerous

MODEL_PATH = "models/triage_pipeline.joblib"
METRICS_PATH = "models/metrics.json"
UI_OPTIONS_PATH = "models/ui_options.json"
