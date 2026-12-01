"""Statistical analysis, probability metrics, correlation analysis, and hypothesis testing."""

import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import stats

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, STATS_SUMMARY_PATH, TARGET_COL
from src.preprocessing import clean_customer_dataframe


def compute_descriptive_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Compute mean, median, mode, std dev, variance, quartiles, IQR, min, and max for numeric features."""
    cleaned = clean_customer_dataframe(df)
    rows: List[Dict[str, Any]] = []

    for col in NUMERIC_FEATURES:
        series = cleaned[col].dropna()
        mode_vals = series.mode()
        mode_val = float(mode_vals.iloc[0]) if not mode_vals.empty else np.nan
        q1 = float(series.quantile(0.25))
        q3 = float(series.quantile(0.75))

        rows.append(
            {
                "Feature": col,
                "Count": int(series.count()),
                "Missing": int(cleaned[col].isnull().sum()),
                "Mean": round(float(series.mean()), 4),
                "Median": round(float(series.median()), 4),
                "Mode": round(mode_val, 4) if not np.isnan(mode_val) else np.nan,
                "StdDev": round(float(series.std(ddof=1)), 4),
                "Variance": round(float(series.var(ddof=1)), 4),
                "Q1 (25%)": round(q1, 4),
                "Q3 (75%)": round(q3, 4),
                "IQR": round(q3 - q1, 4),
                "Min": round(float(series.min()), 4),
                "Max": round(float(series.max()), 4),
            }
        )

    return pd.DataFrame(rows)


def compute_frequency_distributions(df: pd.DataFrame) -> Dict[str, pd.DataFrame]:
    """Compute frequency count and percentage distributions for each categorical feature."""
    cleaned = clean_customer_dataframe(df)
    distributions: Dict[str, pd.DataFrame] = {}

    for col in CATEGORICAL_FEATURES:
        counts = cleaned[col].value_counts(dropna=False)
        pcts = (counts / len(cleaned) * 100).round(2)
        dist_df = pd.DataFrame(
            {
                col: counts.index.astype(str),
                "Count": counts.values,
                "Percentage (%)": pcts.values,
            }
        )
        distributions[col] = dist_df

    return distributions


def compute_churn_probabilities(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute marginal churn probability, class distribution, and imbalance ratio."""
    cleaned = clean_customer_dataframe(df)
    total = len(cleaned)
    churn_counts = cleaned[TARGET_COL].value_counts().to_dict()
    churn_1 = int(churn_counts.get(1, 0))
    churn_0 = int(churn_counts.get(0, 0))

    p_churn = churn_1 / total if total else 0.0
    p_non_churn = churn_0 / total if total else 0.0
    imbalance_ratio = churn_0 / churn_1 if churn_1 else float("inf")

    return {
        "total_customers": total,
        "churned_count": churn_1,
        "non_churned_count": churn_0,
        "p_churn": round(p_churn, 4),
        "p_non_churn": round(p_non_churn, 4),
        "churn_pct": round(p_churn * 100, 2),
        "non_churn_pct": round(p_non_churn * 100, 2),
        "imbalance_ratio_non_churn_to_churn": round(imbalance_ratio, 2),
    }


def compute_conditional_churn_probabilities(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Compute P(Churn=1 | Segment) and lift over overall churn probability for a segment column."""
    cleaned = clean_customer_dataframe(df)
    overall_p = float(cleaned[TARGET_COL].mean())

    grouped = (
        cleaned.groupby(group_col, dropna=False)[TARGET_COL]
        .agg(Total="count", Churned="sum", ChurnProbability="mean")
        .reset_index()
    )
    grouped["NonChurned"] = grouped["Total"] - grouped["Churned"]
    grouped["ChurnRate (%)"] = (grouped["ChurnProbability"] * 100).round(2)
    grouped["ChurnProbability"] = grouped["ChurnProbability"].round(4)
    grouped["RelativeRiskVsBaseline"] = (
        (grouped["ChurnProbability"] / overall_p).round(2) if overall_p > 0 else np.nan
    )
    return grouped.sort_values("ChurnProbability", ascending=False).reset_index(drop=True)


def compute_tenure_bucket_probabilities(df: pd.DataFrame) -> pd.DataFrame:
    """Compute conditional churn probabilities across customer tenure buckets."""
    cleaned = clean_customer_dataframe(df).dropna(subset=["Tenure"]).copy()
    bins = [-0.1, 0.5, 3, 6, 12, 24, 100]
    labels = ["0 (New)", "1-3 months", "4-6 months", "7-12 months", "13-24 months", "25+ months"]
    cleaned["TenureBucket"] = pd.cut(cleaned["Tenure"], bins=bins, labels=labels)
    return compute_conditional_churn_probabilities(cleaned, "TenureBucket")


def compute_correlation_analysis(df: pd.DataFrame) -> Dict[str, Any]:
    """Compute full correlation matrix and feature-vs-Churn Pearson & Spearman correlations."""
    cleaned = clean_customer_dataframe(df)
    corr_cols = NUMERIC_FEATURES + ["CityTier", "Complain", TARGET_COL]
    numeric_df = cleaned[corr_cols].astype(float)

    pearson_matrix = numeric_df.corr(method="pearson")
    spearman_matrix = numeric_df.corr(method="spearman")

    target_rows = []
    for col in NUMERIC_FEATURES + ["CityTier", "Complain"]:
        valid = numeric_df[[col, TARGET_COL]].dropna()
        r_p, p_p = stats.pearsonr(valid[col], valid[TARGET_COL])
        r_s, p_s = stats.spearmanr(valid[col], valid[TARGET_COL])
        target_rows.append(
            {
                "Feature": col,
                "Pearson_r": round(float(r_p), 4),
                "Pearson_p": float(p_p),
                "Spearman_rho": round(float(r_s), 4),
                "Spearman_p": float(p_s),
                "Direction": "Higher value -> Higher churn" if r_p > 0 else "Higher value -> Lower churn",
            }
        )

    target_df = pd.DataFrame(target_rows).sort_values(
        by="Pearson_r", key=lambda s: s.abs(), ascending=False
    ).reset_index(drop=True)

    return {
        "pearson_matrix": pearson_matrix,
        "spearman_matrix": spearman_matrix,
        "target_correlations": target_df,
    }


def run_numerical_hypothesis_tests(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Run Welch's t-test and Mann-Whitney U test comparing churned vs non-churned numerical distributions."""
    cleaned = clean_customer_dataframe(df)
    results: List[Dict[str, Any]] = []

    for col in NUMERIC_FEATURES:
        g0 = cleaned.loc[cleaned[TARGET_COL] == 0, col].dropna().astype(float)
        g1 = cleaned.loc[cleaned[TARGET_COL] == 1, col].dropna().astype(float)

        t_stat, t_pval = stats.ttest_ind(g1, g0, equal_var=False)
        u_stat, u_pval = stats.mannwhitneyu(g1, g0, alternative="two-sided")

        pooled_sd = np.sqrt(((g0.var(ddof=1) + g1.var(ddof=1)) / 2.0))
        cohens_d = (g1.mean() - g0.mean()) / pooled_sd if pooled_sd > 0 else 0.0

        significant = bool(u_pval < alpha)
        direction = "higher" if g1.mean() > g0.mean() else "lower"
        interpretation = (
            f"Statistically significant difference (p < {alpha}): churned customers have a {direction} "
            f"average {col} ({g1.mean():.2f} vs {g0.mean():.2f}). Association does not imply causation."
            if significant
            else f"No statistically significant difference at alpha={alpha} (p={u_pval:.4f})."
        )

        results.append(
            {
                "Feature": col,
                "Mean_NonChurn": round(float(g0.mean()), 3),
                "Mean_Churn": round(float(g1.mean()), 3),
                "Median_NonChurn": round(float(g0.median()), 3),
                "Median_Churn": round(float(g1.median()), 3),
                "Welch_t_stat": round(float(t_stat), 4),
                "Welch_p_value": float(t_pval),
                "MannWhitney_U": round(float(u_stat), 1),
                "MannWhitney_p_value": float(u_pval),
                "Cohens_d": round(float(cohens_d), 4),
                "Significant_0.05": significant,
                "BusinessInterpretation": interpretation,
            }
        )

    return pd.DataFrame(results).sort_values("MannWhitney_p_value").reset_index(drop=True)


def run_categorical_hypothesis_tests(df: pd.DataFrame, alpha: float = 0.05) -> pd.DataFrame:
    """Run Chi-Square test of independence and Cramér's V between categorical features and Churn."""
    cleaned = clean_customer_dataframe(df)
    results: List[Dict[str, Any]] = []

    for col in CATEGORICAL_FEATURES:
        contingency = pd.crosstab(cleaned[col], cleaned[TARGET_COL])
        chi2, p_val, dof, _ = stats.chi2_contingency(contingency)
        n = contingency.to_numpy().sum()
        min_dim = min(contingency.shape) - 1
        cramers_v = np.sqrt(chi2 / (n * min_dim)) if n > 0 and min_dim > 0 else 0.0

        seg_rates = cleaned.groupby(col)[TARGET_COL].mean()
        highest_seg = str(seg_rates.idxmax())
        highest_rate = float(seg_rates.max()) * 100
        lowest_seg = str(seg_rates.idxmin())
        lowest_rate = float(seg_rates.min()) * 100

        significant = bool(p_val < alpha)
        interpretation = (
            f"Significant association with Churn (p={p_val:.4e}, Cramer's V={cramers_v:.3f}): "
            f"'{highest_seg}' shows the highest churn rate ({highest_rate:.1f}%) vs '{lowest_seg}' "
            f"({lowest_rate:.1f}%). Association does not prove causation."
            if significant
            else f"No statistically significant association with Churn at alpha={alpha} (p={p_val:.4f})."
        )

        results.append(
            {
                "Feature": col,
                "Chi2_Stat": round(float(chi2), 4),
                "DoF": int(dof),
                "p_value": float(p_val),
                "Cramers_V": round(float(cramers_v), 4),
                "HighestChurnSegment": highest_seg,
                "HighestChurnRate (%)": round(highest_rate, 2),
                "LowestChurnSegment": lowest_seg,
                "LowestChurnRate (%)": round(lowest_rate, 2),
                "Significant_0.05": significant,
                "BusinessInterpretation": interpretation,
            }
        )

    return pd.DataFrame(results).sort_values("p_value").reset_index(drop=True)


def generate_and_save_statistical_summary(
    df: pd.DataFrame, output_path: Path = STATS_SUMMARY_PATH
) -> Dict[str, Any]:
    """Run the full statistical analysis suite and save a JSON summary for fast reporting."""
    prob_summary = compute_churn_probabilities(df)
    desc_df = compute_descriptive_statistics(df)
    corr_res = compute_correlation_analysis(df)
    num_tests = run_numerical_hypothesis_tests(df)
    cat_tests = run_categorical_hypothesis_tests(df)

    summary = {
        "churn_probabilities": prob_summary,
        "descriptive_statistics": desc_df.to_dict(orient="records"),
        "target_correlations": corr_res["target_correlations"].to_dict(orient="records"),
        "numerical_hypothesis_tests": num_tests.to_dict(orient="records"),
        "categorical_hypothesis_tests": cat_tests.to_dict(orient="records"),
        "methodology_note": (
            "Statistical tests measure association, not causation. Welch's t-test and Mann-Whitney U "
            "compare distributions across churned vs non-churned customers; Chi-square and Cramer's V "
            "evaluate categorical independence."
        ),
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    return summary
