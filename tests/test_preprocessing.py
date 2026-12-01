"""Unit tests for data loading, cleaning, preprocessing, and input validation."""

from src.config import FEATURE_COLS, ID_COL
from src.data_loader import get_dataset_quality_summary, load_dataset_bundle
from src.preprocessing import (
    clean_customer_dataframe,
    split_features_and_target,
    validate_prediction_input,
)


def test_dataset_bundle_loads_exact_shape():
    df, data_dict = load_dataset_bundle()
    assert df.shape == (5630, 20)
    assert len(data_dict) >= 20
    quality = get_dataset_quality_summary(df)
    assert quality["churned_count"] == 948
    assert quality["non_churned_count"] == 4682


def test_customer_id_excluded_and_stratified_split():
    df, _ = load_dataset_bundle()
    X_train, X_test, y_train, y_test = split_features_and_target(df)
    assert ID_COL not in X_train.columns
    assert list(X_train.columns) == FEATURE_COLS
    assert len(X_train) + len(X_test) == len(df)
    # Stratified split preserves ~16.84% churn rate in both splits
    assert abs(y_train.mean() - y_test.mean()) < 0.01


def test_category_standardization():
    df, _ = load_dataset_bundle()
    cleaned = clean_customer_dataframe(df)
    assert "CC" not in cleaned["PreferredPaymentMode"].unique()
    assert "COD" not in cleaned["PreferredPaymentMode"].unique()
    assert "Phone" not in cleaned["PreferredLoginDevice"].unique()
    assert "Mobile" not in cleaned["PreferedOrderCat"].unique()


def test_input_validation_accepts_srs_ac3_and_rejects_ac4():
    valid_payload = {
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
    ok, errs, row_df = validate_prediction_input(valid_payload)
    assert ok is True
    assert errs == []
    assert row_df.shape == (1, 18)

    # SRS AC-4: missing required field Tenure must be rejected
    invalid_payload = dict(valid_payload)
    invalid_payload["Tenure"] = ""
    ok2, errs2, _ = validate_prediction_input(invalid_payload)
    assert ok2 is False
    assert any("Tenure" in e for e in errs2)
