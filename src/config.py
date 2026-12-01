"""Central configuration, relative paths, feature schemas, and constants."""

from pathlib import Path

# Project root resolved dynamically so deployment on Streamlit Cloud works seamlessly
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_FILE = BASE_DIR / "E Commerce Dataset.xlsx"
DATA_SHEET = "E Comm"
DICT_SHEET = "Data Dict"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
EXPORTS_DIR = BASE_DIR / "exports"
SQL_DIR = BASE_DIR / "sql"

BEST_MODEL_PATH = ARTIFACTS_DIR / "best_model.joblib"
BASELINE_MODEL_PATH = ARTIFACTS_DIR / "baseline_logreg.joblib"
METRICS_PATH = ARTIFACTS_DIR / "model_metrics.json"
FEATURE_IMPORTANCE_PATH = ARTIFACTS_DIR / "feature_importance.csv"
STATS_SUMMARY_PATH = ARTIFACTS_DIR / "statistical_summary.json"
HIGH_RISK_PATH = ARTIFACTS_DIR / "high_risk_customers.csv"
POWERBI_EXPORT_PATH = EXPORTS_DIR / "powerbi_churn_export.csv"
LOCAL_SQLITE_DB = BASE_DIR / "artifacts" / "churn_records.db"

ID_COL = "CustomerID"
TARGET_COL = "Churn"

# SRS Section 1.3 & FR-2.5: 0.50 threshold for High Risk label
HIGH_RISK_THRESHOLD = 0.50
TOP_K = 100
RANDOM_STATE = 42
TEST_SIZE = 0.20

# Level 0 baseline from SRS Section 3
LEVEL_0_MAJORITY_CLASS = 0
LEVEL_0_ACCURACY = 0.8316

# Exact 18 prediction input features from SRS FR-2.1
FEATURE_COLS = [
    "Tenure",
    "PreferredLoginDevice",
    "CityTier",
    "WarehouseToHome",
    "PreferredPaymentMode",
    "Gender",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "PreferedOrderCat",
    "SatisfactionScore",
    "MaritalStatus",
    "NumberOfAddress",
    "Complain",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

NUMERIC_FEATURES = [
    "Tenure",
    "WarehouseToHome",
    "HourSpendOnApp",
    "NumberOfDeviceRegistered",
    "SatisfactionScore",
    "NumberOfAddress",
    "OrderAmountHikeFromlastYear",
    "CouponUsed",
    "OrderCount",
    "DaySinceLastOrder",
    "CashbackAmount",
]

CATEGORICAL_FEATURES = [
    "PreferredLoginDevice",
    "CityTier",
    "PreferredPaymentMode",
    "Gender",
    "PreferedOrderCat",
    "MaritalStatus",
    "Complain",
]

# SRS FR-1.3 filter attributes
FILTER_COLUMNS = [
    "Tenure",
    "CityTier",
    "Gender",
    "MaritalStatus",
    "PreferredLoginDevice",
    "PreferredPaymentMode",
    "PreferedOrderCat",
]

# Standardize synonymous category labels present in raw Excel dataset
CATEGORY_STANDARDIZATION = {
    "PreferredLoginDevice": {
        "Phone": "Mobile Phone",
    },
    "PreferredPaymentMode": {
        "CC": "Credit Card",
        "COD": "Cash on Delivery",
    },
    "PreferedOrderCat": {
        "Mobile": "Mobile Phone",
    },
}

# Allowed domain values and numeric bounds for input validation (FR-2.2)
NUMERIC_BOUNDS = {
    "Tenure": (0.0, 100.0),
    "WarehouseToHome": (1.0, 200.0),
    "HourSpendOnApp": (0.0, 24.0),
    "NumberOfDeviceRegistered": (1, 20),
    "SatisfactionScore": (1, 5),
    "NumberOfAddress": (1, 50),
    "OrderAmountHikeFromlastYear": (0.0, 100.0),
    "CouponUsed": (0, 100),
    "OrderCount": (1, 100),
    "DaySinceLastOrder": (0.0, 365.0),
    "CashbackAmount": (0.0, 5000.0),
}

CATEGORICAL_CHOICES = {
    "PreferredLoginDevice": ["Mobile Phone", "Computer"],
    "CityTier": [1, 2, 3],
    "PreferredPaymentMode": ["Debit Card", "Credit Card", "E wallet", "UPI", "Cash on Delivery"],
    "Gender": ["Male", "Female"],
    "PreferedOrderCat": ["Laptop & Accessory", "Mobile Phone", "Fashion", "Grocery", "Others"],
    "MaritalStatus": ["Married", "Single", "Divorced"],
    "Complain": [0, 1],
}

RETENTION_STATUSES = ["Pending", "Contacted", "Not Needed"]
