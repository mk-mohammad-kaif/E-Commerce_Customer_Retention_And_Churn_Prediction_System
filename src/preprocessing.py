"""Data cleaning, input validation, preprocessing pipeline, and stratified splitting."""

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_CHOICES,
    CATEGORICAL_FEATURES,
    CATEGORY_STANDARDIZATION,
    FEATURE_COLS,
    ID_COL,
    NUMERIC_BOUNDS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    TARGET_COL,
    TEST_SIZE,
)


def standardize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Standardize synonymous categorical labels without mutating the input DataFrame."""
    cleaned = df.copy()
    for col, mapping in CATEGORY_STANDARDIZATION.items():
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].replace(mapping)
    return cleaned


def clean_customer_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw customer dataset for EDA, statistics, and modeling.

    - Standardizes synonymous category labels (e.g., 'CC' -> 'Credit Card').
    - Ensures numeric types for numeric columns and integer/binary types for discrete flags.
    - Preserves missing values so imputation happens strictly inside training/inference pipelines
      to prevent data leakage.
    """
    cleaned = standardize_categories(df)

    for col in NUMERIC_FEATURES:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    for col in ["CityTier", "Complain"]:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if TARGET_COL in cleaned.columns:
        cleaned[TARGET_COL] = pd.to_numeric(cleaned[TARGET_COL], errors="coerce").astype("Int64")

    return cleaned


def prepare_eda_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Return a display-friendly DataFrame with standardized labels and median-imputed copy for plotting/filtering."""
    cleaned = clean_customer_dataframe(df)
    for col in NUMERIC_FEATURES:
        if col in cleaned.columns and cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].median())
    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns and cleaned[col].isnull().any():
            cleaned[col] = cleaned[col].fillna(cleaned[col].mode().iloc[0])
    return cleaned


def build_preprocessor() -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with median/mode imputation, scaling, and one-hot encoding."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def split_features_and_target(
    df: pd.DataFrame,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Perform stratified train-test split while excluding CustomerID to prevent leakage."""
    cleaned = clean_customer_dataframe(df)
    if ID_COL in cleaned.columns:
        X = cleaned[FEATURE_COLS].copy()
    else:
        X = cleaned[FEATURE_COLS].copy()
    y = cleaned[TARGET_COL].astype(int).copy()

    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def validate_prediction_input(payload: Dict[str, Any]) -> Tuple[bool, List[str], pd.DataFrame]:
    """Validate all 18 SRS-specified prediction input fields (FR-2.1, FR-2.2, AC-4).

    Returns:
        (is_valid, error_messages, single_row_dataframe)
    """
    errors: List[str] = []
    normalized: Dict[str, Any] = {}

    for col in FEATURE_COLS:
        if col not in payload:
            errors.append(f"Missing required field: '{col}'.")
            continue

        val = payload[col]
        if val is None or (isinstance(val, float) and np.isnan(val)) or (isinstance(val, str) and val.strip() == ""):
            errors.append(f"Field '{col}' cannot be empty or missing.")
            continue

        if col in NUMERIC_FEATURES:
            try:
                num_val = float(val)
                if np.isnan(num_val) or np.isinf(num_val):
                    raise ValueError("Non-finite number")
            except (TypeError, ValueError):
                errors.append(f"Field '{col}' must be a valid number (got {val!r}).")
                continue

            low, high = NUMERIC_BOUNDS[col]
            if not (low <= num_val <= high):
                errors.append(f"Field '{col}' must be between {low} and {high} (got {num_val}).")
                continue
            normalized[col] = num_val
        else:
            # Categorical / discrete domain checks
            if col in ("CityTier", "Complain"):
                try:
                    int_val = int(val)
                except (TypeError, ValueError):
                    errors.append(f"Field '{col}' must be an integer in {CATEGORICAL_CHOICES[col]} (got {val!r}).")
                    continue
                if int_val not in CATEGORICAL_CHOICES[col]:
                    errors.append(f"Field '{col}' must be one of {CATEGORICAL_CHOICES[col]} (got {int_val}).")
                    continue
                normalized[col] = int_val
            else:
                str_val = str(val).strip()
                if col in CATEGORY_STANDARDIZATION and str_val in CATEGORY_STANDARDIZATION[col]:
                    str_val = CATEGORY_STANDARDIZATION[col][str_val]
                if str_val not in CATEGORICAL_CHOICES[col]:
                    errors.append(
                        f"Field '{col}' must be one of {CATEGORICAL_CHOICES[col]} (got {val!r})."
                    )
                    continue
                normalized[col] = str_val

    if errors:
        return False, errors, pd.DataFrame()

    return True, [], pd.DataFrame([normalized], columns=FEATURE_COLS)
