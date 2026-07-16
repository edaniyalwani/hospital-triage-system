"""
TriageGeist — Holistic Healthcare Diagnostics & Triage System
==============================================================
Streamlit front-end for the SMOTE + TF-IDF + RandomForest triage-acuity
classification pipeline.

Run:
    streamlit run app.py
"""
import json
import os

import joblib
import numpy as np
import pandas as pd
import streamlit as st

from src import config
from src.data_utils import build_single_patient_frame

st.set_page_config(
    page_title="TriageGeist — Healthcare Triage System",
    page_icon="🩺",
    layout="wide",
)

RISK_COLORS = {1: "#7a0c0c", 2: "#c62828", 3: "#f9a825", 4: "#43a047", 5: "#1e88e5"}


# --------------------------------------------------------------------------
# Cached loaders
# --------------------------------------------------------------------------
@st.cache_resource
def load_model():
    if not os.path.exists(config.MODEL_PATH):
        return None
    return joblib.load(config.MODEL_PATH)


@st.cache_data
def load_ui_options():
    if not os.path.exists(config.UI_OPTIONS_PATH):
        return None
    with open(config.UI_OPTIONS_PATH) as f:
        return json.load(f)


@st.cache_data
def load_metrics():
    if not os.path.exists(config.METRICS_PATH):
        return None
    with open(config.METRICS_PATH) as f:
        return json.load(f)


model = load_model()
ui_options = load_ui_options()
metrics = load_metrics()

# --------------------------------------------------------------------------
# Sidebar
# --------------------------------------------------------------------------
st.sidebar.title("🩺 TriageGeist")
st.sidebar.caption("Holistic Healthcare Diagnostics & Triage System")
page = st.sidebar.radio("Navigate", ["Patient Triage", "Model Performance", "About"])

st.sidebar.markdown("---")
st.sidebar.warning(
    "**Educational / portfolio demo only.** Not a certified medical device "
    "and must not be used for real clinical decisions."
)

if model is None or ui_options is None:
    st.error(
        "No trained model found yet. Run `python train.py` first — it reads "
        "the CSVs in `data/`, trains the SMOTE + TF-IDF + RandomForest pipeline, "
        "and writes `models/triage_pipeline.joblib`, `models/metrics.json`, "
        "and `models/ui_options.json`."
    )
    st.stop()

HIST_LABELS = {
    "hx_hypertension": "Hypertension", "hx_diabetes_type2": "Type 2 diabetes",
    "hx_diabetes_type1": "Type 1 diabetes", "hx_asthma": "Asthma",
    "hx_copd": "COPD", "hx_heart_failure": "Heart failure",
    "hx_atrial_fibrillation": "Atrial fibrillation", "hx_ckd": "Chronic kidney disease",
    "hx_liver_disease": "Liver disease", "hx_malignancy": "Malignancy / cancer",
    "hx_obesity": "Obesity", "hx_depression": "Depression", "hx_anxiety": "Anxiety",
    "hx_dementia": "Dementia", "hx_epilepsy": "Epilepsy",
    "hx_hypothyroidism": "Hypothyroidism", "hx_hyperthyroidism": "Hyperthyroidism",
    "hx_hiv": "HIV", "hx_coagulopathy": "Coagulopathy",
    "hx_immunosuppressed": "Immunosuppressed", "hx_pregnant": "Pregnant",
    "hx_substance_use_disorder": "Substance use disorder",
    "hx_coronary_artery_disease": "Coronary artery disease",
    "hx_stroke_prior": "Prior stroke", "hx_peripheral_vascular_disease": "Peripheral vascular disease",
}


# --------------------------------------------------------------------------
# Page: Patient Triage
# --------------------------------------------------------------------------
def patient_triage_page():
    st.title("Patient Triage Assessment")
    st.write(
        "Enter presenting vitals, history, and chief complaint. The model fuses "
        "**structured clinical/vitals data**, **comorbidity history**, and "
        "**TF-IDF features from free-text symptoms** to predict ED triage acuity."
    )

    cat_opts = ui_options["categorical_options"]
    num_rng = ui_options["numeric_ranges"]

    def nslider(col, label, step=1.0, is_int=False):
        r = num_rng[col]
        lo, hi, med = r["min"], r["max"], r["median"]
        if is_int:
            return st.slider(label, int(lo), int(hi), int(round(med)))
        return st.slider(label, float(lo), float(hi), float(med), step=step)

    with st.form("triage_form"):
        st.subheader("Chief Complaint")
        complaint_text = st.text_area(
            "Describe the presenting complaint in the patient's / nurse's words",
            placeholder="e.g. thunderclap headache, worsening with movement",
            height=80,
        )

        st.subheader("Demographics & Arrival")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            age = nslider("age", "Age (years)", is_int=True)
            sex = st.selectbox("Sex", cat_opts["sex"])
        with c2:
            arrival_mode = st.selectbox("Arrival mode", cat_opts["arrival_mode"])
            transport_origin = st.selectbox("Transport origin", cat_opts["transport_origin"])
        with c3:
            site_id = st.selectbox("Site", cat_opts["site_id"])
            shift = st.selectbox("Shift", cat_opts["shift"])
        with c4:
            insurance_type = st.selectbox("Insurance type", cat_opts["insurance_type"])
            language = st.selectbox("Language", cat_opts["language"])

        c5, c6, c7 = st.columns(3)
        with c5:
            arrival_day = st.selectbox("Arrival day", cat_opts["arrival_day"])
        with c6:
            arrival_season = st.selectbox("Arrival season", cat_opts["arrival_season"])
        with c7:
            arrival_month = st.selectbox("Arrival month", cat_opts["arrival_month"])
        arrival_hour = st.slider("Arrival hour (0-23)", 0, 23, 12)

        age_group = (
            "pediatric" if age < 18 else
            "young_adult" if age < 40 else
            "middle_aged" if age < 65 else
            "elderly"
        )

        st.subheader("Presentation")
        c8, c9, c10 = st.columns(3)
        with c8:
            pain_location = st.selectbox("Pain location", cat_opts["pain_location"])
        with c9:
            mental_status_triage = st.selectbox("Mental status", cat_opts["mental_status_triage"])
        with c10:
            chief_complaint_system = st.selectbox("Complaint system", cat_opts["chief_complaint_system"])

        st.subheader("Vitals")
        v1, v2, v3, v4 = st.columns(4)
        with v1:
            systolic_bp = nslider("systolic_bp", "Systolic BP")
            diastolic_bp = nslider("diastolic_bp", "Diastolic BP")
        with v2:
            heart_rate = nslider("heart_rate", "Heart rate")
            respiratory_rate = nslider("respiratory_rate", "Respiratory rate")
        with v3:
            temperature_c = nslider("temperature_c", "Temperature (°C)", step=0.1)
            spo2 = nslider("spo2", "SpO2 (%)")
        with v4:
            gcs_total = nslider("gcs_total", "GCS total", is_int=True)
            pain_score = nslider("pain_score", "Pain score", is_int=True)

        mean_arterial_pressure = round(diastolic_bp + (systolic_bp - diastolic_bp) / 3, 1)
        pulse_pressure = round(systolic_bp - diastolic_bp, 1)
        shock_index = round(heart_rate / systolic_bp, 3) if systolic_bp else 0.0

        st.caption(
            f"Derived: MAP={mean_arterial_pressure}, Pulse pressure={pulse_pressure}, "
            f"Shock index={shock_index}"
        )
        news2_score = nslider("news2_score", "NEWS2 score", is_int=True)

        st.subheader("Body & Utilization History")
        b1, b2 = st.columns(2)
        with b1:
            weight_kg = nslider("weight_kg", "Weight (kg)")
            height_cm = nslider("height_cm", "Height (cm)")
        with b2:
            num_prior_ed_visits_12m = nslider("num_prior_ed_visits_12m", "Prior ED visits (12mo)", is_int=True)
            num_prior_admissions_12m = nslider("num_prior_admissions_12m", "Prior admissions (12mo)", is_int=True)
        bmi = round(weight_kg / ((height_cm / 100) ** 2), 1) if height_cm else 0.0
        st.caption(f"Derived BMI: {bmi}")

        num_active_medications = nslider("num_active_medications", "Number of active medications", is_int=True)

        st.subheader("Comorbidity History")
        hx_cols = st.columns(4)
        hx_values = {}
        for i, (col, label) in enumerate(HIST_LABELS.items()):
            with hx_cols[i % 4]:
                hx_values[col] = int(st.checkbox(label, key=col))
        num_comorbidities = int(sum(hx_values.values()))
        st.caption(f"Derived comorbidity count: {num_comorbidities}")

        submitted = st.form_submit_button("Predict Triage Acuity", use_container_width=True)

    if submitted:
        record = {
            config.TEXT_RAW_COL: complaint_text,
            "site_id": site_id, "arrival_mode": arrival_mode, "arrival_day": arrival_day,
            "arrival_month": arrival_month, "arrival_season": arrival_season, "shift": shift,
            "age": age, "age_group": age_group, "sex": sex, "language": language,
            "insurance_type": insurance_type, "transport_origin": transport_origin,
            "pain_location": pain_location, "mental_status_triage": mental_status_triage,
            "chief_complaint_system": chief_complaint_system,
            "arrival_hour": arrival_hour,
            "num_prior_ed_visits_12m": num_prior_ed_visits_12m,
            "num_prior_admissions_12m": num_prior_admissions_12m,
            "num_active_medications": num_active_medications,
            "num_comorbidities": num_comorbidities,
            "systolic_bp": systolic_bp, "diastolic_bp": diastolic_bp,
            "mean_arterial_pressure": mean_arterial_pressure, "pulse_pressure": pulse_pressure,
            "heart_rate": heart_rate, "respiratory_rate": respiratory_rate,
            "temperature_c": temperature_c, "spo2": spo2, "gcs_total": gcs_total,
            "pain_score": pain_score, "weight_kg": weight_kg, "height_cm": height_cm,
            "bmi": bmi, "shock_index": shock_index, "news2_score": news2_score,
            **hx_values,
        }
        X_row = build_single_patient_frame(record)[config.ALL_FEATURE_COLS]

        pred = int(model.predict(X_row)[0])
        proba = model.predict_proba(X_row)[0]
        classes = list(model.classes_)

        st.markdown("---")
        st.subheader("Prediction")
        color = RISK_COLORS.get(pred, "#333")
        st.markdown(
            f"""
            <div style="background-color:{color}22; border-left:6px solid {color};
                        padding:16px 20px; border-radius:6px;">
                <span style="font-size:1.4rem; font-weight:700; color:{color};">
                    {config.ACUITY_LABELS[pred]}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        high_risk_proba = sum(p for c, p in zip(classes, proba) if c in config.HIGH_RISK_CLASSES)
        if high_risk_proba > 0.25 and pred not in config.HIGH_RISK_CLASSES:
            st.warning(
                f"⚠️ Model assigns a {high_risk_proba:.0%} combined probability to "
                "high-acuity classes (1-2) even though the top prediction is lower. "
                "Given the clinical cost of a false negative here, consider manual review."
            )

        proba_df = pd.DataFrame({
            "Acuity": [config.ACUITY_LABELS[c] for c in classes],
            "Probability": proba,
        }).sort_values("Acuity")
        st.bar_chart(proba_df.set_index("Acuity"))

        with st.expander("Show engineered feature row sent to the model"):
            st.dataframe(X_row.T.rename(columns={0: "value"}))


# --------------------------------------------------------------------------
# Page: Model Performance
# --------------------------------------------------------------------------
def model_performance_page():
    st.title("Model Performance")

    if metrics is None:
        st.info("No metrics.json found. Run `python train.py` to generate evaluation metrics.")
        return

    selected_label = metrics.get("selected", "main")
    sel = metrics["main"] if selected_label == metrics["main"]["label"] else metrics["baseline"]
    base = metrics["baseline"]
    mainm = metrics["main"]

    st.caption(f"Deployed model: **{selected_label}**")

    c1, c2, c3 = st.columns(3)
    c1.metric("Macro F1-Score", f"{sel['macro_f1']:.3f}")
    c2.metric("Macro Recall", f"{sel['macro_recall']:.3f}")
    if sel.get("high_risk_recall") is not None:
        c3.metric("High-Risk (Acuity 1-2) Recall", f"{sel['high_risk_recall']:.3f}")

    st.markdown("### Baseline vs. SMOTE + RandomForest")
    comp_df = pd.DataFrame({
        "Model": [base["label"], mainm["label"]],
        "Macro F1": [base["macro_f1"], mainm["macro_f1"]],
        "Macro Recall": [base["macro_recall"], mainm["macro_recall"]],
        "High-Risk Recall (1&2)": [base["high_risk_recall"], mainm["high_risk_recall"]],
    })
    st.dataframe(comp_df, use_container_width=True)

    st.markdown("### Confusion Matrix (Selected Model)")
    st.caption(
        "Rows = true acuity, columns = predicted acuity. For patient safety, the most "
        "important cells are in the **lower-left**: true acuity 1-2 predicted as 3-5 "
        "(a dangerous false negative / under-triage)."
    )
    cm = np.array(sel["confusion_matrix"])
    labels = sel["labels"]
    cm_df = pd.DataFrame(cm, index=[f"True {l}" for l in labels], columns=[f"Pred {l}" for l in labels])
    st.dataframe(cm_df.style.background_gradient(cmap="Blues", axis=None), use_container_width=True)

    if os.path.exists("models/confusion_matrix.png"):
        st.image("models/confusion_matrix.png")

    st.markdown("### Per-Class Report (Selected Model)")
    report_df = pd.DataFrame(sel["report"]).T
    st.dataframe(report_df, use_container_width=True)


# --------------------------------------------------------------------------
# Page: About
# --------------------------------------------------------------------------
def about_page():
    st.title("About TriageGeist")
    st.markdown(
        """
This is a **Holistic Healthcare Diagnostics & Triage System** that predicts
Emergency-Department triage acuity (1 = most critical / resuscitation,
5 = non-urgent) by fusing:

- **Structured clinical & vitals data**: blood pressure, heart rate, SpO2,
  respiratory rate, GCS, NEWS2, shock index, etc.
- **Patient history**: 25 binary comorbidity flags (hypertension, COPD,
  heart failure, immunosuppression, pregnancy, etc.)
- **Free-text chief complaints**: cleaned with NLTK (stopword removal,
  lemmatization, negation-aware) and vectorized with **TF-IDF** (unigrams + bigrams).

**Tech stack**: Python, NLTK, scikit-learn (`ColumnTransformer`, `OneHotEncoder`,
`TfidfVectorizer`, `RandomForestClassifier`), imbalanced-learn (`SMOTE`), Streamlit.

**Why SMOTE?** Real triage data is severely imbalanced — critical (acuity 1)
patients are rare (~4% of visits here) compared to routine ones (acuity 3, ~36%).
A naive classifier can hit high accuracy by ignoring rare, critical cases entirely
— exactly the failure mode that matters most in healthcare. SMOTE oversamples the
minority classes in feature space during training so the model learns their
patterns instead of defaulting to the majority class.

**Why macro-F1 / macro-recall and not accuracy?** Accuracy is dominated by the
majority classes. Macro-averaging weights every acuity level equally, so
missing rare critical cases hurts the score as much as missing common ones —
which matches the actual clinical cost structure, where a **false negative on
a critical patient (predicting them as low-acuity) is far more dangerous than
the reverse**.

---
*This is a portfolio / educational project, not a validated clinical decision
support tool. It should never be used to make real triage decisions.*
        """
    )


# --------------------------------------------------------------------------
# Router
# --------------------------------------------------------------------------
if page == "Patient Triage":
    patient_triage_page()
elif page == "Model Performance":
    model_performance_page()
else:
    about_page()
