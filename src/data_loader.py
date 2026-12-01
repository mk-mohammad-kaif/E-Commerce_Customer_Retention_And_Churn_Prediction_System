"""Data loading utilities for the E-Commerce Customer Churn dataset."""

from pathlib import Path
from typing import Tuple

import pandas as pd

from src.config import DATA_FILE, DATA_SHEET, DICT_SHEET, FEATURE_COLS, ID_COL, TARGET_COL


EXPECTED_COLUMNS = [ID_COL, TARGET_COL] + FEATURE_COLS


def load_raw_dataset(filepath: Path = DATA_FILE) -> pd.DataFrame:
    """Load the primary customer churn sheet ('E Comm') from the Excel workbook.

    Raises:
        FileNotFoundError: If the Excel dataset cannot be found.
        ValueError: If required columns are missing.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    df = pd.read_excel(path, sheet_name=DATA_SHEET)
    missing_cols = [col for col in EXPECTED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    return df


def load_data_dictionary(filepath: Path = DATA_FILE) -> pd.DataFrame:
    """Load and clean the 'Data Dict' sheet from the Excel workbook."""
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {path}")

    raw_dict = pd.read_excel(path, sheet_name=DICT_SHEET)
    # First non-empty row contains header names ("Data", "Variable", "Discerption")
    cleaned = raw_dict.dropna(how="all").dropna(axis=1, how="all").reset_index(drop=True)
    if len(cleaned) > 1 and str(cleaned.iloc[0, 1]).strip().lower() == "variable":
        cleaned.columns = ["Dataset", "Variable", "Description"]
        cleaned = cleaned.iloc[1:].reset_index(drop=True)
    return cleaned


def load_dataset_bundle(filepath: Path = DATA_FILE) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Return both the customer records DataFrame and the cleaned data dictionary."""
    return load_raw_dataset(filepath), load_data_dictionary(filepath)


def get_dataset_quality_summary(df: pd.DataFrame) -> dict:
    """Summarize row/column counts, missing values, duplicates, and target distribution."""
    churn_counts = df[TARGET_COL].value_counts().to_dict()
    total = len(df)
    churned = int(churn_counts.get(1, 0))
    non_churned = int(churn_counts.get(0, 0))

    missing_series = df.isnull().sum()
    missing_table = (
        missing_series[missing_series > 0]
        .rename("MissingCount")
        .to_frame()
        .assign(MissingPct=lambda x: (x["MissingCount"] / total * 100).round(2))
    )

    return {
        "total_rows": total,
        "total_columns": df.shape[1],
        "churned_count": churned,
        "non_churned_count": non_churned,
        "churn_rate_pct": round(churned / total * 100, 2) if total else 0.0,
        "non_churn_rate_pct": round(non_churned / total * 100, 2) if total else 0.0,
        "duplicate_customer_ids": int(df[ID_COL].duplicated().sum()),
        "duplicate_feature_rows": int(df.drop(columns=[ID_COL]).duplicated().sum()),
        "missing_summary": missing_table,
    }
