"""Builds the ColumnTransformer that fuses tabular + comorbidity + TF-IDF text features."""
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src import config


def build_preprocessor():
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("ohe", OneHotEncoder(handle_unknown="ignore")),
    ])
    text_pipe = TfidfVectorizer(
        max_features=400,
        ngram_range=(1, 2),
        min_df=3,
        sublinear_tf=True,
    )
    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, config.NUMERIC_COLS),
            ("cat", categorical_pipe, config.CATEGORICAL_COLS),
            # a bare string (not a list) column selector -> ColumnTransformer
            # feeds a 1-D iterable into TfidfVectorizer, which it requires
            ("text", text_pipe, config.TEXT_CLEAN_COL),
        ],
        remainder="drop",
    )
