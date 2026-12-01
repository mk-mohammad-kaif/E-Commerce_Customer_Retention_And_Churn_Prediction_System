"""Exploratory Data Analysis, customer filtering, and interactive/static visualizations."""

from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.config import NUMERIC_FEATURES, TARGET_COL
from src.preprocessing import clean_customer_dataframe


CHURN_COLOR_MAP = {"Retained (0)": "#2563EB", "Churned (1)": "#DC2626"}


def apply_customer_filters(df: pd.DataFrame, filters: Dict[str, Any]) -> pd.DataFrame:
    """Filter customer DataFrame using the SRS FR-1.3 attributes."""
    filtered = clean_customer_dataframe(df)

    if "tenure_range" in filters and filters["tenure_range"] is not None:
        t_min, t_max = filters["tenure_range"]
        # Keep rows within tenure range (exclude NaN when range is narrowed)
        full_min = filtered["Tenure"].min()
        full_max = filtered["Tenure"].max()
        if pd.notna(full_min) and pd.notna(full_max) and (t_min > full_min or t_max < full_max):
            filtered = filtered[filtered["Tenure"].between(t_min, t_max)]

    for col in [
        "CityTier",
        "Gender",
        "MaritalStatus",
        "PreferredLoginDevice",
        "PreferredPaymentMode",
        "PreferedOrderCat",
    ]:
        selected = filters.get(col)
        if selected:
            filtered = filtered[filtered[col].isin(selected)]

    return filtered


def _add_churn_label(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["ChurnStatus"] = out[TARGET_COL].map({0: "Retained (0)", 1: "Churned (1)"})
    return out


def plot_churn_distribution(df: pd.DataFrame) -> go.Figure:
    """Interactive bar and percentage chart of Churn vs Non-Churn distribution."""
    labeled = _add_churn_label(df)
    counts = labeled["ChurnStatus"].value_counts().reset_index()
    counts.columns = ["ChurnStatus", "CustomerCount"]
    total = counts["CustomerCount"].sum() or 1
    counts["Percentage"] = (counts["CustomerCount"] / total * 100).round(2)
    counts["Label"] = counts.apply(
        lambda r: f"{int(r['CustomerCount']):,} ({r['Percentage']:.2f}%)", axis=1
    )

    fig = px.bar(
        counts,
        x="ChurnStatus",
        y="CustomerCount",
        color="ChurnStatus",
        text="Label",
        color_discrete_map=CHURN_COLOR_MAP,
        title="Customer Churn vs Non-Churn Distribution",
        labels={"ChurnStatus": "Customer Status", "CustomerCount": "Number of Customers"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(showlegend=True, legend_title_text="Status", yaxis_range=[0, counts["CustomerCount"].max() * 1.15])
    return fig


def plot_churn_by_category(df: pd.DataFrame, col: str, title: str, xlabel: str) -> go.Figure:
    """Grouped bar + churn rate annotation chart for any categorical attribute."""
    cleaned = df.dropna(subset=[col]).copy()
    cleaned[col] = cleaned[col].astype(str)

    summary = (
        cleaned.groupby(col)[TARGET_COL]
        .agg(Total="count", Churned="sum")
        .reset_index()
    )
    summary["Retained"] = summary["Total"] - summary["Churned"]
    summary["ChurnRatePct"] = (summary["Churned"] / summary["Total"] * 100).round(2)
    summary = summary.sort_values("ChurnRatePct", ascending=False)

    melted = summary.melt(
        id_vars=[col, "ChurnRatePct", "Total"],
        value_vars=["Retained", "Churned"],
        var_name="Status",
        value_name="Customers",
    )
    melted["Status"] = melted["Status"].map({"Retained": "Retained (0)", "Churned": "Churned (1)"})

    fig = px.bar(
        melted,
        x=col,
        y="Customers",
        color="Status",
        barmode="group",
        color_discrete_map=CHURN_COLOR_MAP,
        hover_data={"ChurnRatePct": True, "Total": True},
        title=title,
        labels={col: xlabel, "Customers": "Customer Count", "ChurnRatePct": "Segment Churn Rate (%)"},
    )
    fig.update_layout(legend_title_text="Churn Status")
    return fig


def plot_churn_rate_by_category(df: pd.DataFrame, col: str, title: str, xlabel: str) -> go.Figure:
    """Horizontal/vertical bar chart explicitly showing segment churn rate (%) and sample size."""
    cleaned = df.dropna(subset=[col]).copy()
    cleaned[col] = cleaned[col].astype(str)

    summary = (
        cleaned.groupby(col)[TARGET_COL]
        .agg(Total="count", Churned="sum", ChurnRate="mean")
        .reset_index()
    )
    summary["ChurnRatePct"] = (summary["ChurnRate"] * 100).round(2)
    summary["Text"] = summary.apply(lambda r: f"{r['ChurnRatePct']:.1f}% (n={int(r['Total'])})", axis=1)
    summary = summary.sort_values("ChurnRatePct", ascending=False)

    fig = px.bar(
        summary,
        x=col,
        y="ChurnRatePct",
        text="Text",
        color="ChurnRatePct",
        color_continuous_scale="Reds",
        title=title,
        labels={col: xlabel, "ChurnRatePct": "Churn Rate (%)"},
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, max(summary["ChurnRatePct"].max() * 1.2, 5)])
    return fig


def plot_demographics_overview(df: pd.DataFrame) -> go.Figure:
    """Sunburst visualization of Gender -> MaritalStatus -> CityTier customer demographics."""
    cleaned = df.dropna(subset=["Gender", "MaritalStatus", "CityTier"]).copy()
    cleaned["CityTierLabel"] = "Tier " + cleaned["CityTier"].astype(int).astype(str)
    grouped = (
        cleaned.groupby(["Gender", "MaritalStatus", "CityTierLabel"])[TARGET_COL]
        .agg(Count="count", ChurnRate="mean")
        .reset_index()
    )
    grouped["ChurnRatePct"] = (grouped["ChurnRate"] * 100).round(2)

    fig = px.sunburst(
        grouped,
        path=["Gender", "MaritalStatus", "CityTierLabel"],
        values="Count",
        color="ChurnRatePct",
        color_continuous_scale="RdYlBu_r",
        title="Customer Demographics Breakdown (Gender, Marital Status, City Tier) Colored by Churn Rate (%)",
        labels={"ChurnRatePct": "Churn Rate (%)"},
    )
    return fig


def plot_churn_by_tenure(df: pd.DataFrame) -> go.Figure:
    """Histogram of customer tenure split by churn status."""
    labeled = _add_churn_label(df.dropna(subset=["Tenure"]))
    fig = px.histogram(
        labeled,
        x="Tenure",
        color="ChurnStatus",
        nbins=30,
        barmode="overlay",
        opacity=0.7,
        color_discrete_map=CHURN_COLOR_MAP,
        title="Customer Churn Distribution by Tenure (Months)",
        labels={"Tenure": "Tenure (Months)", "count": "Customer Count"},
    )
    fig.update_layout(yaxis_title="Number of Customers", legend_title_text="Churn Status")
    return fig


def plot_correlation_heatmap_plotly(df: pd.DataFrame) -> go.Figure:
    """Interactive correlation heatmap across numerical attributes and Churn."""
    cols = NUMERIC_FEATURES + ["CityTier", "Complain", TARGET_COL]
    corr = df[cols].astype(float).corr(method="pearson").round(2)

    fig = px.imshow(
        corr,
        text_auto=True,
        aspect="auto",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title="Pearson Correlation Heatmap (Numerical Features & Churn)",
    )
    fig.update_layout(xaxis_title="Features", yaxis_title="Features")
    return fig


def plot_correlation_heatmap_seaborn(df: pd.DataFrame):
    """Static Seaborn correlation heatmap (Subject B Matplotlib/Seaborn requirement)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cols = NUMERIC_FEATURES + ["CityTier", "Complain", TARGET_COL]
    corr = df[cols].astype(float).corr(method="pearson")

    fig, ax = plt.subplots(figsize=(11, 8))
    sns.heatmap(
        corr,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        linewidths=0.5,
        ax=ax,
    )
    ax.set_title("Customer Behavior & Churn Correlation Matrix (Pearson r)", fontsize=13, pad=12)
    plt.tight_layout()
    return fig


def plot_feature_importance_chart(feat_imp_df: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top churn-related features from permutation importance."""
    plot_df = feat_imp_df.head(top_n).sort_values("ImportanceMean", ascending=True)
    fig = px.bar(
        plot_df,
        x="ImportanceMean",
        y="Feature",
        orientation="h",
        error_x="ImportanceStd" if "ImportanceStd" in plot_df.columns else None,
        color="ImportanceMean",
        color_continuous_scale="Blues",
        title=f"Top {min(top_n, len(plot_df))} Important Features Driving Churn Prediction (Permutation ROC-AUC Impact)",
        labels={"ImportanceMean": "Mean Decrease in ROC-AUC When Permuted", "Feature": "Customer Feature"},
    )
    fig.update_layout(coloraxis_showscale=False)
    return fig
