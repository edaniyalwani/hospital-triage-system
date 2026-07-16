"""
TriageGeist — training script
==============================
Builds a classification pipeline that assigns ED triage acuity (1=most
critical ... 5=least urgent) from a blend of tabular clinical/vitals data,
comorbidity history, and free-text chief complaints (TF-IDF).

Run:
    python train.py

Outputs:
    models/triage_pipeline.joblib   -> fitted end-to-end pipeline (preprocess+SMOTE+model)
    models/metrics.json             -> evaluation metrics for the Streamlit dashboard
    models/confusion_matrix.png
"""
import json
import time
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from src import config
from src.data_utils import load_merged
from src.pipeline import build_preprocessor

warnings.filterwarnings("ignore")


def evaluate(model, X_test, y_test, label):
    preds = model.predict(X_test)
    macro_f1 = f1_score(y_test, preds, average="macro")
    macro_recall = recall_score(y_test, preds, average="macro")
    report = classification_report(y_test, preds, output_dict=True, zero_division=0)
    labels_sorted = sorted(y_test.unique())
    cm = confusion_matrix(y_test, preds, labels=labels_sorted)

    # Recall on the two most dangerous classes (1 = resuscitation, 2 = emergent):
    # a False Negative here means a critical patient is under-triaged.
    high_risk_mask = y_test.isin(config.HIGH_RISK_CLASSES)
    high_risk_recall = recall_score(
        y_test[high_risk_mask], preds[high_risk_mask.values],
        labels=config.HIGH_RISK_CLASSES, average="macro", zero_division=0,
    ) if high_risk_mask.any() else None

    print(f"\n=== {label} ===")
    print(f"Macro F1:               {macro_f1:.4f}")
    print(f"Macro Recall:           {macro_recall:.4f}")
    if high_risk_recall is not None:
        print(f"High-risk (1&2) Recall: {high_risk_recall:.4f}")
    print(classification_report(y_test, preds, zero_division=0))
    print("Confusion matrix (rows=true, cols=pred):")
    print(cm)

    return {
        "label": label,
        "macro_f1": macro_f1,
        "macro_recall": macro_recall,
        "high_risk_recall": high_risk_recall,
        "report": report,
        "confusion_matrix": cm.tolist(),
        "labels": [int(c) for c in labels_sorted],
    }


def save_confusion_matrix_plot(cm, labels, path):
    plt.figure(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=labels, yticklabels=labels,
    )
    plt.xlabel("Predicted acuity")
    plt.ylabel("True acuity")
    plt.title("Confusion Matrix — Selected Model")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    t0 = time.time()
    print("Loading & merging data...")
    df = load_merged(data_dir="data", split="train")
    y = df[config.TARGET_COL]
    X = df[config.ALL_FEATURE_COLS]

    print("Class distribution (train.csv):")
    print(y.value_counts().sort_index())

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # --- Baseline: no SMOTE, class_weight balanced (for comparison) ---
    baseline = Pipeline([
        ("preprocess", build_preprocessor()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])
    print("\nFitting baseline (LogisticRegression, class_weight=balanced, no SMOTE)...")
    baseline.fit(X_train, y_train)
    baseline_metrics = evaluate(baseline, X_test, y_test, "Baseline: LogisticRegression + class_weight")

    # --- Main model: SMOTE oversampling + RandomForest ---
    main_pipeline = ImbPipeline([
        ("preprocess", build_preprocessor()),
        ("smote", SMOTE(random_state=42, k_neighbors=5)),
        ("clf", RandomForestClassifier(
            n_estimators=300,
            max_depth=None,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=42,
        )),
    ])
    print("\nFitting main model (TF-IDF + tabular + SMOTE + RandomForest)...")
    main_pipeline.fit(X_train, y_train)
    main_metrics = evaluate(main_pipeline, X_test, y_test, "Main: SMOTE + RandomForest")

    # Pick the better model by macro recall (the metric the brief cares about most)
    best_pipeline, best_metrics = (
        (main_pipeline, main_metrics)
        if main_metrics["macro_recall"] >= baseline_metrics["macro_recall"]
        else (baseline, baseline_metrics)
    )
    print(f"\nSelected model: {best_metrics['label']}")

    joblib.dump(best_pipeline, config.MODEL_PATH)
    save_confusion_matrix_plot(
        np.array(best_metrics["confusion_matrix"]),
        best_metrics["labels"],
        "models/confusion_matrix.png",
    )
    with open(config.METRICS_PATH, "w") as f:
        json.dump(
            {"baseline": baseline_metrics, "main": main_metrics, "selected": best_metrics["label"]},
            f, indent=2, default=float,
        )

    # Export dropdown options / numeric ranges so the Streamlit form always
    # matches what the model was actually trained on.
    categorical_options = {c: sorted(df[c].dropna().unique().tolist()) for c in config.CATEGORICAL_COLS}
    numeric_ranges = {
        c: {"min": float(df[c].min()), "max": float(df[c].max()), "median": float(df[c].median())}
        for c in config.NUMERIC_COLS
    }
    with open(config.UI_OPTIONS_PATH, "w") as f:
        json.dump({"categorical_options": categorical_options, "numeric_ranges": numeric_ranges}, f, indent=2)

    print(f"\nSaved model to {config.MODEL_PATH}")
    print(f"Saved metrics to {config.METRICS_PATH}")
    print(f"Saved UI options to {config.UI_OPTIONS_PATH}")
    print(f"Done in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
