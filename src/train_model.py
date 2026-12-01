"""Model training pipeline: Logistic Regression baseline, Random Forest, and Gradient Boosting comparison."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from src.config import (
    ARTIFACTS_DIR,
    BASELINE_MODEL_PATH,
    BEST_MODEL_PATH,
    EXPORTS_DIR,
    FEATURE_COLS,
    FEATURE_IMPORTANCE_PATH,
    HIGH_RISK_PATH,
    HIGH_RISK_THRESHOLD,
    ID_COL,
    LEVEL_0_ACCURACY,
    METRICS_PATH,
    POWERBI_EXPORT_PATH,
    RANDOM_STATE,
    TARGET_COL,
    TOP_K,
)
from src.data_loader import load_raw_dataset
from src.evaluate_model import compute_precision_at_k, evaluate_classifier, extract_feature_importance
from src.preprocessing import build_preprocessor, clean_customer_dataframe, split_features_and_target
from src.statistics_analysis import generate_and_save_statistical_summary


def build_candidate_models() -> Dict[str, Pipeline]:
    """Define candidate scikit-learn pipelines with identical leak-free preprocessing."""
    candidates = {
        "Logistic Regression (Baseline)": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=None,
                        min_samples_split=4,
                        min_samples_leaf=2,
                        class_weight="balanced",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "Gradient Boosting": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "classifier",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.08,
                        max_depth=4,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }
    return candidates


def select_best_model(evaluations: Dict[str, Dict[str, Any]]) -> str:
    """Select best model using composite ranking across ROC-AUC, F1-score, and Precision@100."""
    def score_key(name: str) -> Tuple[float, float, float]:
        m = evaluations[name]
        return (m["roc_auc"], m["f1_score"], m["precision_at_100"])

    return max(evaluations.keys(), key=score_key)


def generate_batch_risk_exports(
    best_model: Pipeline,
    raw_df: pd.DataFrame,
    model_version: str,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Score all customers, rank descending by churn probability, and save high-risk & Power BI CSVs."""
    cleaned = clean_customer_dataframe(raw_df)
    X_all = cleaned[FEATURE_COLS]
    probs = best_model.predict_proba(X_all)[:, 1]

    scored = cleaned.copy()
    scored["ChurnProbability"] = np.round(probs, 4)
    scored["PredictedLabel"] = np.where(
        scored["ChurnProbability"] >= HIGH_RISK_THRESHOLD,
        "High Risk",
        "Normal",
    )
    scored["RiskTier"] = pd.cut(
        scored["ChurnProbability"],
        bins=[-0.01, 0.30, HIGH_RISK_THRESHOLD, 0.75, 1.01],
        labels=["Low", "Moderate", "High", "Critical"],
    ).astype(str)
    scored["ModelVersion"] = model_version
    scored["RetentionStatus"] = np.where(
        scored["PredictedLabel"] == "High Risk",
        "Pending",
        "Not Needed",
    )

    ranked = scored.sort_values("ChurnProbability", ascending=False).reset_index(drop=True)
    ranked["RiskRank"] = np.arange(1, len(ranked) + 1)

    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    ranked.to_csv(HIGH_RISK_PATH, index=False)
    ranked.to_csv(POWERBI_EXPORT_PATH, index=False)

    top_100 = ranked.head(TOP_K)
    return ranked, top_100


def run_training_pipeline() -> Dict[str, Any]:
    """End-to-end training, evaluation, statistical summary, and artifact generation."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    EXPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset()
    X_train, X_test, y_train, y_test = split_features_and_target(raw_df)

    candidates = build_candidate_models()
    fitted_models: Dict[str, Pipeline] = {}
    evaluations: Dict[str, Dict[str, Any]] = {}

    for name, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        fitted_models[name] = pipeline
        evaluations[name] = evaluate_classifier(pipeline, X_test, y_test, model_name=name)

    best_name = select_best_model(evaluations)
    best_model = fitted_models[best_name]
    baseline_model = fitted_models["Logistic Regression (Baseline)"]

    model_version = f"{best_name.lower().replace(' ', '_').replace('(', '').replace(')', '')}_v1.0"

    # Save models
    joblib.dump(best_model, BEST_MODEL_PATH)
    joblib.dump(baseline_model, BASELINE_MODEL_PATH)

    # Extract feature importances on held-out test set
    feat_imp_df = extract_feature_importance(best_model, X_test, y_test, top_n=len(FEATURE_COLS))
    feat_imp_df.to_csv(FEATURE_IMPORTANCE_PATH, index=False)

    # Batch scoring & Top-100 exports
    ranked_all, top_100 = generate_batch_risk_exports(best_model, raw_df, model_version=model_version)
    full_precision_at_100 = compute_precision_at_k(
        ranked_all[TARGET_COL].astype(int).to_numpy(),
        ranked_all["ChurnProbability"].to_numpy(),
        k=TOP_K,
    )

    # Level 0 baseline metrics on test set
    level_0_test_acc = float((y_test == 0).mean())

    metrics_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(len(raw_df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "high_risk_threshold": HIGH_RISK_THRESHOLD,
        "best_model_name": best_name,
        "model_version": model_version,
        "level_0_baseline": {
            "model_name": "Level 0 Majority Class (Churn = 0)",
            "srs_documented_accuracy": LEVEL_0_ACCURACY,
            "test_accuracy": round(level_0_test_acc, 4),
            "precision": 0.0,
            "recall": 0.0,
            "f1_score": 0.0,
            "roc_auc": 0.5,
            "precision_at_100": 0.0,
        },
        "models": evaluations,
        "batch_top_100_precision_full_dataset": round(full_precision_at_100, 4),
        "batch_high_risk_flagged_count": int((ranked_all["PredictedLabel"] == "High Risk").sum()),
    }

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    # Generate statistical summary JSON as well
    generate_and_save_statistical_summary(raw_df)

    return metrics_payload


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(f"Best model selected: {summary['best_model_name']} ({summary['model_version']})")
    for m_name, m_vals in summary["models"].items():
        print(
            f"  - {m_name}: Acc={m_vals['accuracy']:.4f}, Prec={m_vals['precision']:.4f}, "
            f"Rec={m_vals['recall']:.4f}, F1={m_vals['f1_score']:.4f}, "
            f"ROC-AUC={m_vals['roc_auc']:.4f}, P@100={m_vals['precision_at_100']:.4f}"
        )
