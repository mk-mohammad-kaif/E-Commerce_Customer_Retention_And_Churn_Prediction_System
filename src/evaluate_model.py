"""Model evaluation metrics, Precision@K, ROC/PR curves, and feature importance extraction."""

from typing import Any, Dict, List

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline

from src.config import FEATURE_COLS, HIGH_RISK_THRESHOLD, RANDOM_STATE, TOP_K


def compute_precision_at_k(y_true: np.ndarray, y_proba: np.ndarray, k: int = TOP_K) -> float:
    """Compute Precision@K: proportion of true churners among the top K highest-risk customers."""
    y_true_arr = np.asarray(y_true)
    y_proba_arr = np.asarray(y_proba)
    if len(y_true_arr) == 0:
        return 0.0
    k_eff = min(k, len(y_true_arr))
    top_k_idx = np.argsort(y_proba_arr)[::-1][:k_eff]
    return float(np.mean(y_true_arr[top_k_idx]))


def evaluate_classifier(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str,
    threshold: float = HIGH_RISK_THRESHOLD,
    k: int = TOP_K,
) -> Dict[str, Any]:
    """Evaluate a fitted classification pipeline on held-out test data."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = (y_proba >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y_test, y_pred, labels=[0, 1]).ravel()
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    pr_prec, pr_rec, _ = precision_recall_curve(y_test, y_proba)

    metrics = {
        "model_name": model_name,
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "pr_auc": round(float(average_precision_score(y_test, y_proba)), 4),
        "precision_at_100": round(compute_precision_at_k(y_test.to_numpy(), y_proba, k=k), 4),
        "high_risk_predicted_count": int(y_pred.sum()),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
        "roc_curve": {
            "fpr": [round(float(v), 5) for v in fpr],
            "tpr": [round(float(v), 5) for v in tpr],
        },
        "pr_curve": {
            "precision": [round(float(v), 5) for v in pr_prec[::max(1, len(pr_prec)//100)]],
            "recall": [round(float(v), 5) for v in pr_rec[::max(1, len(pr_rec)//100)]],
        },
    }
    return metrics


def extract_feature_importance(
    pipeline: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    top_n: int = 18,
) -> pd.DataFrame:
    """Compute permutation feature importance grouped by the 18 original business features."""
    perm = permutation_importance(
        pipeline,
        X_test,
        y_test,
        n_repeats=10,
        random_state=RANDOM_STATE,
        scoring="roc_auc",
        n_jobs=-1,
    )

    df_imp = pd.DataFrame(
        {
            "Feature": list(X_test.columns),
            "ImportanceMean": perm.importances_mean,
            "ImportanceStd": perm.importances_std,
        }
    )

    # Also attach native model importance / coefficient magnitude if available
    clf = pipeline.named_steps.get("classifier")
    preprocessor = pipeline.named_steps.get("preprocessor")
    if clf is not None and preprocessor is not None:
        try:
            transformed_names = preprocessor.get_feature_names_out()
            if hasattr(clf, "feature_importances_"):
                raw_weights = clf.feature_importances_
            elif hasattr(clf, "coef_"):
                raw_weights = np.abs(clf.coef_[0])
            else:
                raw_weights = None

            if raw_weights is not None and len(raw_weights) == len(transformed_names):
                agg_native: Dict[str, float] = {col: 0.0 for col in FEATURE_COLS}
                for name, weight in zip(transformed_names, raw_weights):
                    matched = next((col for col in FEATURE_COLS if name == col or name.startswith(f"{col}_")), None)
                    if matched:
                        agg_native[matched] += float(weight)
                total_w = sum(agg_native.values()) or 1.0
                df_imp["ModelNativeWeight"] = df_imp["Feature"].map(
                    lambda c: round(agg_native.get(c, 0.0) / total_w, 4)
                )
        except Exception:
            pass

    df_imp["ImportanceMean"] = df_imp["ImportanceMean"].round(5)
    df_imp["ImportanceStd"] = df_imp["ImportanceStd"].round(5)
    return df_imp.sort_values("ImportanceMean", ascending=False).head(top_n).reset_index(drop=True)
