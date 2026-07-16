# TriageGeist — Holistic Healthcare Diagnostics & Triage System

A classification pipeline that predicts Emergency Department **triage acuity**
(1 = most critical/resuscitation → 5 = non-urgent) by fusing structured
clinical/vitals data, comorbidity history, and free-text chief complaints —
deployed as an interactive Streamlit app.

## Tech stack
- **Python**, **NLTK** (stopword removal, lemmatization, negation-aware cleaning)
- **scikit-learn** (`ColumnTransformer`, `OneHotEncoder`, `TfidfVectorizer`, `RandomForestClassifier`)
- **imbalanced-learn** (`SMOTE`) for severe class imbalance
- **Streamlit** for the deployable UI

## Project structure
```
triagegeist_app/
├── app.py                  # Streamlit app (3 pages: Triage, Model Performance, About)
├── train.py                 # Training script: builds + evaluates + saves the pipeline
├── requirements.txt
├── data/                    # train.csv, test.csv, chief_complaints.csv, patient_history.csv
├── models/                  # created by train.py
│   ├── triage_pipeline.joblib
│   ├── metrics.json
│   ├── ui_options.json
│   └── confusion_matrix.png
└── src/
    ├── config.py             # single source of truth for column groups
    ├── text_utils.py         # NLTK cleaning (with a dependency-free fallback)
    ├── data_utils.py          # merges the 3 CSVs, builds single-patient rows for the app
    └── pipeline.py            # the ColumnTransformer (tabular + comorbidity + TF-IDF)
```

## How the pipeline works

1. **Merge**: `train.csv` (vitals + context) is joined with `chief_complaints.csv`
   (free text) and `patient_history.csv` (25 binary comorbidity flags) on `patient_id`.
2. **Leakage removal**: `disposition` and `ed_los_hours` only exist post-visit
   and aren't in `test.csv`, so they're dropped before modeling. `triage_nurse_id`
   (50 near-unique IDs) is dropped as it has no generalizable clinical signal.
3. **Feature engineering** (`src/pipeline.py`):
   - Numeric (vitals, body metrics, utilization history, comorbidity flags) →
     median imputation + standard scaling.
   - Categorical (arrival context, demographics, complaint system, etc.) →
     most-frequent imputation + one-hot encoding.
   - Free text (`chief_complaint_raw`) → NLTK-cleaned, then **TF-IDF**
     (unigrams + bigrams, 400 features).
4. **Class imbalance**: acuity 1 (critical) is ~4% of visits vs. acuity 3
   (~36%). `SMOTE` oversamples the minority classes *inside* the training
   fold (via an `imblearn.pipeline.Pipeline`, so no test-set leakage) before
   fitting a `RandomForestClassifier` (also `class_weight="balanced_subsample"`
   as a second line of defense).
5. **Baseline comparison**: a `LogisticRegression` with `class_weight="balanced"`
   (no SMOTE) is trained alongside as a sanity-check baseline; `train.py` keeps
   whichever model gets the higher macro recall.
6. **Evaluation focus**: macro F1, macro recall, full confusion matrix, and a
   dedicated **high-risk recall** metric for acuity classes {1, 2} — because a
   false negative there (a critical patient predicted as low-acuity) is the
   costliest possible error in a real triage system.

## Setup

```bash
pip install -r requirements.txt
```

## 1. Train the model

```bash
python train.py
```

This reads `data/*.csv`, trains + evaluates the pipeline, prints the
classification report and confusion matrix to the console, and writes:
- `models/triage_pipeline.joblib` — the fitted end-to-end pipeline
- `models/metrics.json` — metrics for the Streamlit dashboard
- `models/ui_options.json` — dropdown values / numeric ranges for the form
- `models/confusion_matrix.png`

## 2. Run the app locally

```bash
streamlit run app.py
```

## 3. Deploy on Streamlit Community Cloud

1. Push this folder to a GitHub repo (make sure `models/*.joblib` and the
   `data/*.csv` files are committed, or run `train.py` as a build step).
2. Go to [share.streamlit.io](https://share.streamlit.io), connect the repo,
   and set the main file to `app.py`.
3. Streamlit Cloud installs `requirements.txt` automatically. NLTK corpora
   (`punkt`, `stopwords`, `wordnet`) are downloaded automatically on first
   run via `nltk.download(...)` inside `src/text_utils.py`.
4. If your repo is large (the CSVs are tens of MB), consider training once
   locally and committing only the `models/` artifacts — the app only needs
   those three files to run, not the raw CSVs.

## Data note

`NOTE.md` in the original zip states this dataset is inspired by the
`triagegeist` Kaggle hackathon (no official ground-truth dataset provided);
the CSVs here are the hackathon's synthetic practice data.

## Disclaimer

This is an educational / portfolio project demonstrating NLP + tabular fusion
and class-imbalance handling. It is **not** a validated clinical decision
support tool and must never be used for real patient triage.
