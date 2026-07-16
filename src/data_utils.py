"""Load and merge the three TriageGeist source tables into one modeling frame."""
import pandas as pd
from src import config
from src.text_utils import clean_series


def load_merged(data_dir="data", split="train"):
    """split: 'train' or 'test'. Returns a merged DataFrame with clean text column added."""
    main = pd.read_csv(f"{data_dir}/{split}.csv")
    complaints = pd.read_csv(f"{data_dir}/chief_complaints.csv")[
        [config.ID_COL, config.TEXT_RAW_COL]
    ]
    history = pd.read_csv(f"{data_dir}/patient_history.csv")

    df = main.merge(complaints, on=config.ID_COL, how="left")
    df = df.merge(history, on=config.ID_COL, how="left")

    for col in config.LEAKAGE_COLS + config.DROP_COLS:
        if col in df.columns:
            df = df.drop(columns=col)

    df[config.TEXT_CLEAN_COL] = clean_series(df[config.TEXT_RAW_COL])
    return df


def build_single_patient_frame(record: dict) -> pd.DataFrame:
    """Turn a single dict of raw form inputs (from the Streamlit app) into a
    one-row DataFrame with the same columns/contract used at training time."""
    row = dict(record)
    raw_text = row.pop(config.TEXT_RAW_COL, "") or ""
    df = pd.DataFrame([row])
    df[config.TEXT_CLEAN_COL] = clean_series(pd.Series([raw_text]))
    for col in config.NUMERIC_COLS + config.CATEGORICAL_COLS:
        if col not in df.columns:
            df[col] = None
    return df
