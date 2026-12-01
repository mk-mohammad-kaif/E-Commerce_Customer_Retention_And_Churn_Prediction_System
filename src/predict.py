"""Prediction service with input validation, local factor explanations, and Level-0 fallback."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from src.config import (
    BEST_MODEL_PATH,
    CATEGORICAL_FEATURES,
    FEATURE_COLS,
    HIGH_RISK_THRESHOLD,
    LEVEL_0_MAJORITY_CLASS,
    METRICS_PATH,
    NUMERIC_FEATURES,
    TOP_K,
)
from src.data_loader import load_raw_dataset
from src.preprocessing import clean_customer_dataframe, validate_prediction_input


def load_saved_model(model_path: Path = BEST_MODEL_PATH) -> Tuple[Optional[Any], str]:
    """Load the persisted ML pipeline; return (None, 'level_0_fallback') if unavailable."""
    if not Path(model_path).exists():
        return None, "level_0_baseline_fallback"

    try:
        model = joblib.load(model_path)
        version = "saved_model_v1.0"
        if Path(METRICS_PATH).exists():
            with open(METRICS_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
                version = meta.get("model_version", version)
        return model, version
    except Exception:
        return None, "level_0_baseline_fallback"


def classify_risk_tier(probability: float) -> str:
    """Map probability [0, 1] to business risk tier."""
    if probability >= 0.75:
        return "Critical"
    if probability >= HIGH_RISK_THRESHOLD:
        return "High"
    if probability >= 0.30:
        return "Moderate"
    return "Low"


def get_reference_profile(df: Optional[pd.DataFrame] = None) -> Dict[str, Any]:
    """Compute median/mode baseline customer profile for local counterfactual explanations."""
    if df is None:
        df = load_raw_dataset()
    cleaned = clean_customer_dataframe(df)
    ref: Dict[str, Any] = {}
    for col in NUMERIC_FEATURES:
        ref[col] = float(cleaned[col].median())
    for col in CATEGORICAL_FEATURES:
        mode_s = cleaned[col].mode()
        ref[col] = mode_s.iloc[0] if not mode_s.empty else cleaned[col].dropna().iloc[0]
    return ref


def explain_individual_prediction(
    model: Any,
    input_df: pd.DataFrame,
    reference_profile: Optional[Dict[str, Any]] = None,
    top_n: int = 6,
) -> List[Dict[str, Any]]:
    """Compute per-feature local probability contribution relative to a median/mode baseline customer.

    Positive impact means this feature's value increases predicted churn risk relative to typical
    customers; negative impact means it lowers predicted churn risk.
    """
    if model is None or input_df.empty:
        return []

    if reference_profile is None:
        reference_profile = get_reference_profile()

    base_prob = float(model.predict_proba(input_df)[:, 1][0])

    # Build batch of 18 single-feature counterfactual rows for fast vectorized scoring
    rows = []
    for col in FEATURE_COLS:
        modified = input_df.iloc[0].to_dict()
        modified[col] = reference_profile[col]
        rows.append(modified)

    batch_df = pd.DataFrame(rows, columns=FEATURE_COLS)
    cf_probs = model.predict_proba(batch_df)[:, 1]

    explanations: List[Dict[str, Any]] = []
    for col, cf_prob in zip(FEATURE_COLS, cf_probs):
        impact = base_prob - float(cf_prob)
        val = input_df.iloc[0][col]
        ref_val = reference_profile[col]
        explanations.append(
            {
                "Feature": col,
                "CustomerValue": val,
                "TypicalValue": round(ref_val, 2) if isinstance(ref_val, float) else ref_val,
                "ProbabilityImpact": round(impact, 4),
                "ImpactPctPoints": round(impact * 100, 2),
                "Direction": "Increases Churn Risk" if impact > 0.0005 else (
                    "Reduces Churn Risk" if impact < -0.0005 else "Minimal Impact"
                ),
            }
        )

    explanations.sort(key=lambda x: abs(x["ProbabilityImpact"]), reverse=True)
    return explanations[:top_n]


def predict_single_customer(
    payload: Dict[str, Any],
    model_path: Path = BEST_MODEL_PATH,
    reference_profile: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Validate inputs and predict churn probability, label, risk tier, and local explanation.

    Falls back to Level 0 baseline (FR-2.7) if the saved model cannot be loaded.
    """
    is_valid, errors, input_df = validate_prediction_input(payload)
    if not is_valid:
        return {
            "success": False,
            "errors": errors,
        }

    model, model_version = load_saved_model(model_path)

    if model is None:
        # SRS FR-2.7 Level 0 majority-class fallback (historical churn rate 0.1684 -> Normal)
        fallback_prob = 0.1684
        return {
            "success": True,
            "fallback_used": True,
            "model_version": model_version,
            "churn_probability": fallback_prob,
            "predicted_class": LEVEL_0_MAJORITY_CLASS,
            "predicted_label": "Normal",
            "risk_tier": "Low",
            "factors": [],
            "disclaimer": (
                "Fallback Level-0 baseline used because the trained model file was unavailable. "
                "Predictions are decision-support estimates and do not guarantee actual churn."
            ),
        }

    prob = float(model.predict_proba(input_df)[:, 1][0])
    predicted_label = "High Risk" if prob >= HIGH_RISK_THRESHOLD else "Normal"
    predicted_class = 1 if prob >= HIGH_RISK_THRESHOLD else 0
    risk_tier = classify_risk_tier(prob)
    factors = explain_individual_prediction(model, input_df, reference_profile=reference_profile)

    return {
        "success": True,
        "fallback_used": False,
        "model_version": model_version,
        "churn_probability": round(prob, 4),
        "predicted_class": predicted_class,
        "predicted_label": predicted_label,
        "risk_tier": risk_tier,
        "factors": factors,
        "disclaimer": (
            "Predicted churn probability is a statistical risk indicator for retention decision support "
            "and does not guarantee that a customer will churn."
        ),
    }


def predict_top_high_risk_customers(
    df: pd.DataFrame,
    top_k: int = TOP_K,
    model_path: Path = BEST_MODEL_PATH,
) -> pd.DataFrame:
    """Rank customers descending by predicted churn probability and return top K records."""
    model, model_version = load_saved_model(model_path)
    cleaned = clean_customer_dataframe(df)

    if model is None:
        scored = cleaned.copy()
        scored["ChurnProbability"] = 0.1684
        scored["PredictedLabel"] = "Normal"
        scored["RiskTier"] = "Low"
        scored["ModelVersion"] = model_version
    else:
        probs = model.predict_proba(cleaned[FEATURE_COLS])[:, 1]
        scored = cleaned.copy()
        scored["ChurnProbability"] = np.round(probs, 4)
        scored["PredictedLabel"] = np.where(
            scored["ChurnProbability"] >= HIGH_RISK_THRESHOLD, "High Risk", "Normal"
        )
        scored["RiskTier"] = [classify_risk_tier(p) for p in scored["ChurnProbability"]]
        scored["ModelVersion"] = model_version

    ranked = scored.sort_values("ChurnProbability", ascending=False).reset_index(drop=True)
    ranked["RiskRank"] = np.arange(1, len(ranked) + 1)
    return ranked.head(top_k)
