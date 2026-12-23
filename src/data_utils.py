"""Data loading, cleaning and preprocessing helpers."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

from config import (DATA_PATH, TARGET, NUMERIC_FEATURES, BINARY_FEATURES,
                    MULTI_FEATURES, FEATURES, VALID_RANGES, VALID_CHOICES)


def load_data(path=DATA_PATH) -> pd.DataFrame:
    return pd.read_csv(path)


def iqr_bounds(series: pd.Series, k: float = 1.5):
    q1, q3 = series.quantile([0.25, 0.75])
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def clean_data(df: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """Handle missing values, duplicates, invalid values and extreme outliers."""
    df = df.copy()
    n0 = len(df)

    # 1. Normalise text columns (strip spaces / lower-case)
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].astype(str).str.strip().str.lower()

    # 2. Missing values: median for numbers, mode for categories
    for col in df.columns:
        if df[col].isna().any():
            fill = df[col].median() if col in NUMERIC_FEATURES + [TARGET] else df[col].mode()[0]
            df[col] = df[col].fillna(fill)

    # 3. Duplicates
    df = df.drop_duplicates()
    n_dup = n0 - len(df)

    # 4. Invalid values (outside realistic ranges / unknown categories / price <= 0)
    valid = df[TARGET] > 0
    for col, (lo, hi) in VALID_RANGES.items():
        valid &= df[col].between(lo, hi)
    for col, choices in VALID_CHOICES.items():
        valid &= df[col].isin(choices)
    n_invalid = int((~valid).sum())
    df = df[valid]

    # 5. Extreme outliers only (3 x IQR) on price and area - milder ones are kept
    keep = pd.Series(True, index=df.index)
    for col in (TARGET, "area"):
        lo, hi = iqr_bounds(df[col], k=3.0)
        keep &= df[col].between(lo, hi)
    n_out = int((~keep).sum())
    df = df[keep].reset_index(drop=True)

    if verbose:
        print(f"Rows before cleaning      : {n0}")
        print(f"Duplicates removed        : {n_dup}")
        print(f"Invalid rows removed      : {n_invalid}")
        print(f"Extreme outliers removed  : {n_out}")
        print(f"Rows after cleaning       : {len(df)}")
    return df


def build_preprocessor() -> ColumnTransformer:
    """Convert categorical features to numbers (one-hot) and pass numbers through."""
    return ColumnTransformer(
        transformers=[
            ("num", "passthrough", NUMERIC_FEATURES),
            ("bin", OneHotEncoder(drop="if_binary", handle_unknown="ignore"), BINARY_FEATURES),
            ("multi", OneHotEncoder(handle_unknown="ignore"), MULTI_FEATURES),
        ]
    )


def split_xy(df: pd.DataFrame):
    """Separate input features (X) and target variable (y)."""
    return df[FEATURES], df[TARGET]
