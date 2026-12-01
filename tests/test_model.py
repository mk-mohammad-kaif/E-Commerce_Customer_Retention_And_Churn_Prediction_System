"""Tests for model training, evaluation metrics, determinism (NFR-4), and fallback (FR-2.7)."""

import json
from pathlib import Path

from src.config import BEST_MODEL_PATH, METRICS_PATH
from src.data_loader import load_raw_dataset
from src.predict import predict_single_customer, predict_top_high_risk_customers


SAMPLE_VALID_INPUT = {
    "Tenure": 2,
    "PreferredLoginDevice": "Mobile Phone",
    "CityTier": 1,
    "WarehouseToHome": 12,
    "PreferredPaymentMode": "Debit Card",
    "Gender": "Male",
    "HourSpendOnApp": 3,
    "NumberOfDeviceRegistered": 4,
    "PreferedOrderCat": "Mobile Phone",
    "SatisfactionScore": 1,
    "MaritalStatus": "Single",
    "NumberOfAddress": 3,
    "Complain": 1,
    "OrderAmountHikeFromlastYear": 14,
    "CouponUsed": 1,
    "OrderCount": 1,
    "DaySinceLastOrder": 2,
    "CashbackAmount": 135.0,
}


def test_saved_model_and_metrics_exist():
    assert BEST_MODEL_PATH.exists()
    assert METRICS_PATH.exists()
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    assert "Logistic Regression (Baseline)" in metrics["models"]
    assert "Random Forest" in metrics["models"]
    best_name = metrics["best_model_name"]
    assert metrics["models"][best_name]["roc_auc"] > 0.80
    assert metrics["models"][best_name]["precision_at_100"] >= 0.50


def test_prediction_determinism_and_threshold():
    res1 = predict_single_customer(SAMPLE_VALID_INPUT)
    res2 = predict_single_customer(SAMPLE_VALID_INPUT)
    assert res1["success"] is True
    assert res1["fallback_used"] is False
    assert res1["churn_probability"] == res2["churn_probability"]
    assert res1["predicted_label"] == res2["predicted_label"]
    expected_label = "High Risk" if res1["churn_probability"] >= 0.50 else "Normal"
    assert res1["predicted_label"] == expected_label
    assert len(res1["factors"]) > 0


def test_level_0_fallback_when_model_missing(tmp_path: Path):
    missing_path = tmp_path / "nonexistent_model.joblib"
    res = predict_single_customer(SAMPLE_VALID_INPUT, model_path=missing_path)
    assert res["success"] is True
    assert res["fallback_used"] is True
    assert res["predicted_label"] == "Normal"


def test_top_100_high_risk_ranking():
    df = load_raw_dataset()
    top_100 = predict_top_high_risk_customers(df, top_k=100)
    assert len(top_100) == 100
    assert top_100["ChurnProbability"].is_monotonic_decreasing
