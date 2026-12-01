"""Streamlit Decision-Support Dashboard for E-Commerce Customer Retention & Churn Prediction."""

import json
from typing import Any, Dict

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import (
    CATEGORICAL_CHOICES,
    FEATURE_COLS,
    FEATURE_IMPORTANCE_PATH,
    HIGH_RISK_PATH,
    HIGH_RISK_THRESHOLD,
    METRICS_PATH,
    NUMERIC_BOUNDS,
    POWERBI_EXPORT_PATH,
    RETENTION_STATUSES,
    TOP_K,
)
from src.data_loader import get_dataset_quality_summary, load_data_dictionary, load_raw_dataset
from src.database import ChurnDatabase
from src.eda import (
    apply_customer_filters,
    plot_churn_by_category,
    plot_churn_by_tenure,
    plot_churn_distribution,
    plot_churn_rate_by_category,
    plot_correlation_heatmap_plotly,
    plot_correlation_heatmap_seaborn,
    plot_demographics_overview,
    plot_feature_importance_chart,
)
from src.predict import get_reference_profile, predict_single_customer, predict_top_high_risk_customers
from src.preprocessing import clean_customer_dataframe, prepare_eda_dataframe
from src.statistics_analysis import (
    compute_churn_probabilities,
    compute_conditional_churn_probabilities,
    compute_correlation_analysis,
    compute_descriptive_statistics,
    compute_frequency_distributions,
    compute_tenure_bucket_probabilities,
    run_categorical_hypothesis_tests,
    run_numerical_hypothesis_tests,
)

st.set_page_config(
    page_title="E-Commerce Customer Retention & Churn Prediction",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_cached_data():
    raw_df = load_raw_dataset()
    cleaned_df = clean_customer_dataframe(raw_df)
    eda_df = prepare_eda_dataframe(raw_df)
    data_dict = load_data_dictionary()
    quality = get_dataset_quality_summary(raw_df)
    ref_profile = get_reference_profile(raw_df)
    return raw_df, cleaned_df, eda_df, data_dict, quality, ref_profile


@st.cache_data(show_spinner=False)
def get_cached_model_artifacts():
    metrics = None
    feat_imp = pd.DataFrame()
    ranked_df = pd.DataFrame()

    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    if FEATURE_IMPORTANCE_PATH.exists():
        feat_imp = pd.read_csv(FEATURE_IMPORTANCE_PATH)
    if HIGH_RISK_PATH.exists():
        ranked_df = pd.read_csv(HIGH_RISK_PATH)

    return metrics, feat_imp, ranked_df


@st.cache_resource(show_spinner=False)
def get_database() -> ChurnDatabase:
    return ChurnDatabase()


def render_overview_page(
    raw_df: pd.DataFrame,
    eda_df: pd.DataFrame,
    data_dict: pd.DataFrame,
    quality: Dict[str, Any],
    metrics: Dict[str, Any],
    feat_imp: pd.DataFrame,
    db: ChurnDatabase,
) -> None:
    st.title("E-Commerce Customer Retention & Churn Prediction System")
    st.caption(
        "Decision-Support System | Academic Project (Machine Learning, Data Visualization, "
        "Probability & Statistics, Software Engineering)"
    )

    st.info(
        "**Decision-Support Notice:** Predicted probabilities identify churn risk patterns to guide "
        "retention outreach. Predictions are statistical estimates and do **not** guarantee actual customer churn."
    )

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total Customers", f"{quality['total_rows']:,}")
    c2.metric("Churned Customers", f"{quality['churned_count']:,}", f"{quality['churn_rate_pct']}%", delta_color="inverse")
    c3.metric("Non-Churned Customers", f"{quality['non_churned_count']:,}", f"{quality['non_churn_rate_pct']}%")

    if metrics:
        best_name = metrics["best_model_name"]
        best_m = metrics["models"][best_name]
        c4.metric(f"Best Model ROC-AUC", f"{best_m['roc_auc']:.4f}", best_name)
        c5.metric("Precision@100 (Test)", f"{best_m['precision_at_100']:.2%}", f"F1: {best_m['f1_score']:.4f}")
    else:
        c4.metric("Best Model ROC-AUC", "Not trained")
        c5.metric("Precision@100", "Not trained")

    st.markdown("---")

    col_left, col_right = st.columns(2)
    with col_left:
        st.plotly_chart(plot_churn_distribution(eda_df), use_container_width=True)
    with col_right:
        if not feat_imp.empty:
            st.plotly_chart(plot_feature_importance_chart(feat_imp, top_n=10), use_container_width=True)
        else:
            st.warning("Run `python -m src.train_model` to generate feature importance rankings.")

    st.subheader("Key Business Takeaways")
    b1, b2, b3 = st.columns(3)
    with b1:
        st.markdown(
            "**1. Early-Tenure Vulnerability**\n\n"
            "New customers (`Tenure = 0–1 months`) exhibit substantially higher churn rates than long-tenured "
            "customers, making onboarding engagement critical."
        )
    with b2:
        st.markdown(
            "**2. Complaints & Service Friction**\n\n"
            "Customers who raised a complaint (`Complain = 1`) churn at a markedly higher rate than those "
            "without complaints, highlighting fast complaint resolution as a primary retention lever."
        )
    with b3:
        st.markdown(
            "**3. Class Imbalance & Precision@100**\n\n"
            "Because only 16.84% of customers churn, a naive majority-class model scores 83.16% accuracy with "
            "0% recall. Using **ROC-AUC**, **F1**, and **Precision@100** focuses outreach on the top 100 at-risk accounts."
        )

    with st.expander("Dataset Quality Summary & Data Dictionary (Both Excel Sheets)"):
        q1, q2 = st.columns(2)
        with q1:
            st.markdown("**Missing Values Observed in Raw Dataset**")
            st.dataframe(quality["missing_summary"], use_container_width=True)
            st.caption(
                f"Unique CustomerIDs: {quality['total_rows'] - quality['duplicate_customer_ids']:,} | "
                f"Storage Backend: {db.backend_name}"
            )
        with q2:
            st.markdown("**Data Dictionary ('Data Dict' Sheet)**")
            st.dataframe(data_dict, use_container_width=True, height=300)

        st.markdown("**Sample Customer Records (First 20 Rows)**")
        st.dataframe(raw_df.head(20), use_container_width=True)


def render_analytics_page(eda_df: pd.DataFrame, feat_imp: pd.DataFrame) -> None:
    st.title("Customer Behavior & Churn Analytics")
    st.markdown("Filter customers dynamically by SRS attributes (FR-1.3) to explore behavioral and churn patterns.")

    with st.sidebar:
        st.subheader("Customer Filters (FR-1.3)")
        t_min = int(eda_df["Tenure"].min())
        t_max = int(eda_df["Tenure"].max())
        tenure_range = st.slider("Tenure (Months)", min_value=t_min, max_value=t_max, value=(t_min, t_max))
        city_tiers = st.multiselect("CityTier", sorted(eda_df["CityTier"].dropna().unique().astype(int).tolist()))
        genders = st.multiselect("Gender", sorted(eda_df["Gender"].dropna().unique().tolist()))
        marital = st.multiselect("MaritalStatus", sorted(eda_df["MaritalStatus"].dropna().unique().tolist()))
        devices = st.multiselect("PreferredLoginDevice", sorted(eda_df["PreferredLoginDevice"].dropna().unique().tolist()))
        payments = st.multiselect("PreferredPaymentMode", sorted(eda_df["PreferredPaymentMode"].dropna().unique().tolist()))
        categories = st.multiselect("PreferedOrderCat", sorted(eda_df["PreferedOrderCat"].dropna().unique().tolist()))

    filtered_df = apply_customer_filters(
        eda_df,
        {
            "tenure_range": tenure_range,
            "CityTier": city_tiers,
            "Gender": genders,
            "MaritalStatus": marital,
            "PreferredLoginDevice": devices,
            "PreferredPaymentMode": payments,
            "PreferedOrderCat": categories,
        },
    )

    total = len(filtered_df)
    churned = int(filtered_df["Churn"].sum()) if total else 0
    retained = total - churned
    churn_pct = round(churned / total * 100, 2) if total else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Customers", f"{total:,}")
    k2.metric("Churned", f"{churned:,}")
    k3.metric("Non-Churned", f"{retained:,}")
    k4.metric("Filtered Churn Rate", f"{churn_pct:.2f}%")

    if filtered_df.empty:
        st.warning("No customer records match the selected filters. Adjust sidebar filters to view charts.")
        return

    r1c1, r1c2 = st.columns(2)
    with r1c1:
        st.plotly_chart(plot_churn_distribution(filtered_df), use_container_width=True)
    with r1c2:
        st.plotly_chart(plot_demographics_overview(filtered_df), use_container_width=True)

    r2c1, r2c2 = st.columns(2)
    with r2c1:
        st.plotly_chart(plot_churn_by_tenure(filtered_df), use_container_width=True)
    with r2c2:
        st.plotly_chart(
            plot_churn_rate_by_category(filtered_df, "Complain", "Churn Rate by Customer Complaint Status (Complain vs Churn)", "Complaint Raised (0 = No, 1 = Yes)"),
            use_container_width=True,
        )

    r3c1, r3c2 = st.columns(2)
    with r3c1:
        st.plotly_chart(
            plot_churn_by_category(filtered_df, "Gender", "Customer Churn by Gender", "Gender"),
            use_container_width=True,
        )
    with r3c2:
        st.plotly_chart(
            plot_churn_rate_by_category(filtered_df, "CityTier", "Customer Churn Rate by City Tier", "City Tier"),
            use_container_width=True,
        )

    r4c1, r4c2 = st.columns(2)
    with r4c1:
        st.plotly_chart(
            plot_churn_rate_by_category(filtered_df, "PreferredPaymentMode", "Churn Rate by Preferred Payment Mode", "Preferred Payment Mode"),
            use_container_width=True,
        )
    with r4c2:
        st.plotly_chart(
            plot_churn_rate_by_category(filtered_df, "PreferredLoginDevice", "Churn Rate by Preferred Login Device", "Preferred Login Device"),
            use_container_width=True,
        )

    r5c1, r5c2 = st.columns(2)
    with r5c1:
        st.plotly_chart(
            plot_churn_rate_by_category(filtered_df, "PreferedOrderCat", "Churn Rate by Preferred Order Category", "Preferred Order Category"),
            use_container_width=True,
        )
    with r5c2:
        st.plotly_chart(
            plot_churn_rate_by_category(filtered_df, "SatisfactionScore", "Satisfaction Score vs Churn Rate", "Satisfaction Score (1 = Lowest, 5 = Highest)"),
            use_container_width=True,
        )

    st.subheader("Correlation Heatmap & Important Features")
    heatmap_mode = st.radio("Heatmap Renderer", ["Interactive Plotly", "Seaborn Static Figure"], horizontal=True)
    if heatmap_mode == "Interactive Plotly":
        st.plotly_chart(plot_correlation_heatmap_plotly(filtered_df), use_container_width=True)
    else:
        fig = plot_correlation_heatmap_seaborn(filtered_df)
        st.pyplot(fig, use_container_width=True)

    if not feat_imp.empty:
        st.plotly_chart(plot_feature_importance_chart(feat_imp, top_n=12), use_container_width=True)

    with st.expander("View Filtered Customer Records"):
        st.dataframe(filtered_df.head(500), use_container_width=True)
        st.download_button(
            "Download Filtered Customer Data (CSV)",
            data=filtered_df.to_csv(index=False).encode("utf-8"),
            file_name="filtered_ecommerce_customers.csv",
            mime="text/csv",
        )


def render_statistics_page(raw_df: pd.DataFrame) -> None:
    st.title("Probability & Statistical Analysis")
    st.caption(
        "Quantitative statistical summary, segment conditional probabilities, correlation analysis, "
        "and formal hypothesis testing. Note: Statistical association does NOT prove causation."
    )

    prob = compute_churn_probabilities(raw_df)
    p1, p2, p3, p4 = st.columns(4)
    p1.metric("P(Churn = 1)", f"{prob['p_churn']:.4f}", f"{prob['churn_pct']}%")
    p2.metric("P(Churn = 0)", f"{prob['p_non_churn']:.4f}", f"{prob['non_churn_pct']}%")
    p3.metric("Class Imbalance Ratio", f"{prob['imbalance_ratio_non_churn_to_churn']}:1", "Non-Churn : Churn")
    p4.metric("Sample Size (N)", f"{prob['total_customers']:,}")

    tab1, tab2, tab3, tab4 = st.tabs([
        "Descriptive Statistics & Frequencies",
        "Conditional Churn Probabilities",
        "Correlation Analysis",
        "Hypothesis Testing (t-test, Mann-Whitney, Chi-Square)",
    ])

    with tab1:
        st.subheader("Numerical Features: Central Tendency, Dispersion & Quartiles")
        desc_df = compute_descriptive_statistics(raw_df)
        st.dataframe(desc_df, use_container_width=True)

        st.subheader("Categorical Features: Frequency Distributions")
        dists = compute_frequency_distributions(raw_df)
        cat_choice = st.selectbox("Select Categorical Variable", list(dists.keys()))
        st.dataframe(dists[cat_choice], use_container_width=True)

    with tab2:
        st.subheader("Conditional Churn Probability P(Churn = 1 | Segment)")
        seg_col = st.selectbox(
            "Select Customer Segment Dimension",
            ["Complain", "SatisfactionScore", "TenureBucket", "CityTier", "MaritalStatus", "PreferredPaymentMode", "PreferredLoginDevice", "PreferedOrderCat", "Gender"],
        )
        if seg_col == "TenureBucket":
            cond_df = compute_tenure_bucket_probabilities(raw_df)
        else:
            cond_df = compute_conditional_churn_probabilities(raw_df, seg_col)

        st.dataframe(cond_df, use_container_width=True)
        fig_cond = px.bar(
            cond_df,
            x=cond_df.columns[0],
            y="ChurnRate (%)",
            text="ChurnRate (%)",
            color="RelativeRiskVsBaseline",
            color_continuous_scale="OrRd",
            title=f"Conditional Churn Rate (%) & Relative Risk Lift by {seg_col}",
            labels={cond_df.columns[0]: seg_col, "ChurnRate (%)": "P(Churn=1 | Segment) %", "RelativeRiskVsBaseline": "Relative Risk"},
        )
        fig_cond.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        st.plotly_chart(fig_cond, use_container_width=True)

    with tab3:
        st.subheader("Pearson & Spearman Correlation with Churn")
        corr_res = compute_correlation_analysis(raw_df)
        st.dataframe(corr_res["target_correlations"], use_container_width=True)
        st.warning("Important: Correlation indicates linear or monotonic statistical association, **not** causation.")

    with tab4:
        st.subheader("Numerical Variables: Welch's t-Test & Mann-Whitney U Test (alpha = 0.05)")
        num_tests = run_numerical_hypothesis_tests(raw_df)
        st.dataframe(num_tests, use_container_width=True)

        st.subheader("Categorical Variables: Chi-Square Test of Independence & Cramer's V (alpha = 0.05)")
        cat_tests = run_categorical_hypothesis_tests(raw_df)
        st.dataframe(cat_tests, use_container_width=True)


def render_prediction_page(ref_profile: Dict[str, Any], db: ChurnDatabase) -> None:
    st.title("Individual Customer Churn Prediction")
    st.markdown(
        "Enter all 18 customer attributes specified in SRS Section 5.2 (FR-2.1) to predict churn probability, "
        "classification (`High Risk` at >= 0.50 threshold), and key prediction drivers."
    )

    preset = st.radio(
        "Quick-Fill Profile (Optional for Demonstration)",
        ["Typical Customer (Median/Mode)", "High-Risk Profile (SRS AC-3 Example)", "Blank / Manual Validation Test"],
        horizontal=True,
    )

    if preset == "High-Risk Profile (SRS AC-3 Example)":
        defaults = {
            **ref_profile,
            "Tenure": 2.0,
            "SatisfactionScore": 1,
            "Complain": 1,
            "OrderCount": 1.0,
            "DaySinceLastOrder": 1.0,
            "MaritalStatus": "Single",
            "CityTier": 3,
            "PreferredPaymentMode": "Cash on Delivery",
            "PreferedOrderCat": "Mobile Phone",
        }
    else:
        defaults = ref_profile.copy()

    with st.form("churn_prediction_form"):
        st.subheader("Customer Profile & Behavioral Inputs (18 Features)")
        col1, col2, col3 = st.columns(3)

        with col1:
            customer_id_str = st.text_input("Customer ID (Optional for Logging)", value="99001")
            if preset == "Blank / Manual Validation Test":
                tenure_str = st.text_input("Tenure (Months) *", value="")
            else:
                tenure_str = st.number_input("Tenure (Months) *", min_value=0.0, max_value=100.0, value=float(defaults["Tenure"]), step=1.0)
            login_device = st.selectbox(
                "PreferredLoginDevice *",
                CATEGORICAL_CHOICES["PreferredLoginDevice"],
                index=CATEGORICAL_CHOICES["PreferredLoginDevice"].index(defaults["PreferredLoginDevice"]),
            )
            city_tier = st.selectbox(
                "CityTier *",
                CATEGORICAL_CHOICES["CityTier"],
                index=CATEGORICAL_CHOICES["CityTier"].index(int(defaults["CityTier"])),
            )
            warehouse_dist = st.number_input(
                "WarehouseToHome (km) *",
                min_value=NUMERIC_BOUNDS["WarehouseToHome"][0],
                max_value=NUMERIC_BOUNDS["WarehouseToHome"][1],
                value=float(defaults["WarehouseToHome"]),
                step=1.0,
            )
            payment_mode = st.selectbox(
                "PreferredPaymentMode *",
                CATEGORICAL_CHOICES["PreferredPaymentMode"],
                index=CATEGORICAL_CHOICES["PreferredPaymentMode"].index(defaults["PreferredPaymentMode"]),
            )
            gender = st.selectbox(
                "Gender *",
                CATEGORICAL_CHOICES["Gender"],
                index=CATEGORICAL_CHOICES["Gender"].index(defaults["Gender"]),
            )

        with col2:
            hours_app = st.number_input(
                "HourSpendOnApp *",
                min_value=NUMERIC_BOUNDS["HourSpendOnApp"][0],
                max_value=NUMERIC_BOUNDS["HourSpendOnApp"][1],
                value=float(defaults["HourSpendOnApp"]),
                step=0.5,
            )
            num_devices = st.number_input(
                "NumberOfDeviceRegistered *",
                min_value=int(NUMERIC_BOUNDS["NumberOfDeviceRegistered"][0]),
                max_value=int(NUMERIC_BOUNDS["NumberOfDeviceRegistered"][1]),
                value=int(defaults["NumberOfDeviceRegistered"]),
                step=1,
            )
            order_cat = st.selectbox(
                "PreferedOrderCat *",
                CATEGORICAL_CHOICES["PreferedOrderCat"],
                index=CATEGORICAL_CHOICES["PreferedOrderCat"].index(defaults["PreferedOrderCat"]),
            )
            satisfaction = st.slider(
                "SatisfactionScore (1-5) *",
                min_value=1,
                max_value=5,
                value=int(defaults["SatisfactionScore"]),
            )
            marital_status = st.selectbox(
                "MaritalStatus *",
                CATEGORICAL_CHOICES["MaritalStatus"],
                index=CATEGORICAL_CHOICES["MaritalStatus"].index(defaults["MaritalStatus"]),
            )
            num_address = st.number_input(
                "NumberOfAddress *",
                min_value=int(NUMERIC_BOUNDS["NumberOfAddress"][0]),
                max_value=int(NUMERIC_BOUNDS["NumberOfAddress"][1]),
                value=int(defaults["NumberOfAddress"]),
                step=1,
            )

        with col3:
            complain = st.selectbox(
                "Complain (0 = No, 1 = Yes) *",
                CATEGORICAL_CHOICES["Complain"],
                index=CATEGORICAL_CHOICES["Complain"].index(int(defaults["Complain"])),
            )
            order_hike = st.number_input(
                "OrderAmountHikeFromlastYear (%) *",
                min_value=NUMERIC_BOUNDS["OrderAmountHikeFromlastYear"][0],
                max_value=NUMERIC_BOUNDS["OrderAmountHikeFromlastYear"][1],
                value=float(defaults["OrderAmountHikeFromlastYear"]),
                step=1.0,
            )
            coupon_used = st.number_input(
                "CouponUsed *",
                min_value=int(NUMERIC_BOUNDS["CouponUsed"][0]),
                max_value=int(NUMERIC_BOUNDS["CouponUsed"][1]),
                value=int(defaults["CouponUsed"]),
                step=1,
            )
            order_count = st.number_input(
                "OrderCount *",
                min_value=int(NUMERIC_BOUNDS["OrderCount"][0]),
                max_value=int(NUMERIC_BOUNDS["OrderCount"][1]),
                value=int(defaults["OrderCount"]),
                step=1,
            )
            days_since_order = st.number_input(
                "DaySinceLastOrder *",
                min_value=NUMERIC_BOUNDS["DaySinceLastOrder"][0],
                max_value=NUMERIC_BOUNDS["DaySinceLastOrder"][1],
                value=float(defaults["DaySinceLastOrder"]),
                step=1.0,
            )
            cashback = st.number_input(
                "CashbackAmount *",
                min_value=NUMERIC_BOUNDS["CashbackAmount"][0],
                max_value=NUMERIC_BOUNDS["CashbackAmount"][1],
                value=float(defaults["CashbackAmount"]),
                step=5.0,
            )

        submitted = st.form_submit_button("Predict Customer Churn", type="primary")

    if submitted:
        payload = {
            "Tenure": tenure_str,
            "PreferredLoginDevice": login_device,
            "CityTier": city_tier,
            "WarehouseToHome": warehouse_dist,
            "PreferredPaymentMode": payment_mode,
            "Gender": gender,
            "HourSpendOnApp": hours_app,
            "NumberOfDeviceRegistered": num_devices,
            "PreferedOrderCat": order_cat,
            "SatisfactionScore": satisfaction,
            "MaritalStatus": marital_status,
            "NumberOfAddress": num_address,
            "Complain": complain,
            "OrderAmountHikeFromlastYear": order_hike,
            "CouponUsed": coupon_used,
            "OrderCount": order_count,
            "DaySinceLastOrder": days_since_order,
            "CashbackAmount": cashback,
        }

        result = predict_single_customer(payload, reference_profile=ref_profile)
        if not result["success"]:
            st.error("Input Validation Failed (FR-2.2 / AC-4):")
            for err in result["errors"]:
                st.write(f"- {err}")
        else:
            prob_pct = result["churn_probability"] * 100
            label = result["predicted_label"]
            tier = result["risk_tier"]

            cid_val = int(customer_id_str) if customer_id_str.strip().isdigit() else None
            pid = db.log_prediction(
                customer_id=cid_val,
                churn_probability=result["churn_probability"],
                predicted_label=label,
                model_version=result["model_version"],
            )

            st.markdown("---")
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Churn Probability", f"{prob_pct:.2f}%")
            m2.metric("Predicted Label", label)
            m3.metric("Risk Classification", tier)
            m4.metric("Logged Prediction ID", f"#{pid}")

            if label == "High Risk":
                st.error(f"Flagged as **High Risk** (probability {prob_pct:.2f}% >= {HIGH_RISK_THRESHOLD*100:.0f}% threshold). Recommended for retention outreach.")
            else:
                st.success(f"Classified as **Normal** (probability {prob_pct:.2f}% < {HIGH_RISK_THRESHOLD*100:.0f}% threshold).")

            st.caption(f"Model Version: `{result['model_version']}` | {result['disclaimer']}")

            if result["factors"]:
                st.subheader("Key Factors Influencing This Prediction (FR-2.6)")
                factors_df = pd.DataFrame(result["factors"])
                fig_f = px.bar(
                    factors_df.sort_values("ImpactPctPoints"),
                    x="ImpactPctPoints",
                    y="Feature",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={
                        "Increases Churn Risk": "#DC2626",
                        "Reduces Churn Risk": "#2563EB",
                        "Minimal Impact": "#64748B",
                    },
                    hover_data=["CustomerValue", "TypicalValue"],
                    title="Local Feature Contribution Relative to Typical Customer (Percentage Points)",
                    labels={"ImpactPctPoints": "Probability Impact (Percentage Points)", "Feature": "Customer Feature"},
                )
                st.plotly_chart(fig_f, use_container_width=True)
                st.dataframe(factors_df, use_container_width=True)

    st.markdown("---")
    st.subheader("Recent Prediction Audit Log (NFR-3)")
    st.caption(f"Storage Status: {db.status_message}")
    history_df = db.get_prediction_history(limit=25)
    if history_df.empty:
        st.info("No individual predictions logged yet. Submit the form above to record a prediction.")
    else:
        st.dataframe(history_df, use_container_width=True)


def render_high_risk_page(raw_df: pd.DataFrame, ranked_df: pd.DataFrame, db: ChurnDatabase) -> None:
    st.title("Top 100 High-Risk Customers")
    st.markdown(
        f"Customers ranked in descending order of predicted churn probability. "
        f"Customers with probability **>= {HIGH_RISK_THRESHOLD:.2f}** are flagged as **High Risk** (SRS FR-2.5)."
    )

    if ranked_df.empty:
        ranked_df = predict_top_high_risk_customers(raw_df, top_k=len(raw_df))

    top_100 = ranked_df.head(TOP_K).copy()
    flagged_total = int((ranked_df["ChurnProbability"] >= HIGH_RISK_THRESHOLD).sum())
    actual_churners_top100 = int(top_100["Churn"].sum()) if "Churn" in top_100.columns else 0
    precision_100 = actual_churners_top100 / len(top_100) if len(top_100) else 0.0

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Top K Evaluated", f"{len(top_100)}")
    k2.metric("Actual Churners in Top 100", f"{actual_churners_top100}")
    k3.metric("Top-100 Precision (Full Dataset)", f"{precision_100:.2%}")
    k4.metric("Total Flagged (>= 0.50)", f"{flagged_total:,}")

    display_cols = [
        "RiskRank",
        "CustomerID",
        "ChurnProbability",
        "PredictedLabel",
        "RiskTier",
        "Churn",
        "Tenure",
        "Complain",
        "SatisfactionScore",
        "DaySinceLastOrder",
        "OrderCount",
        "CashbackAmount",
        "PreferedOrderCat",
        "PreferredPaymentMode",
        "CityTier",
    ]
    available_cols = [c for c in display_cols if c in top_100.columns]
    st.dataframe(top_100[available_cols], use_container_width=True, height=450)

    c_dl1, c_dl2 = st.columns(2)
    with c_dl1:
        st.download_button(
            "Download Top 100 High-Risk Customers (CSV)",
            data=top_100.to_csv(index=False).encode("utf-8"),
            file_name="top_100_high_risk_customers.csv",
            mime="text/csv",
        )
    with c_dl2:
        if POWERBI_EXPORT_PATH.exists():
            st.download_button(
                "Download Full Power BI Export (CSV)",
                data=POWERBI_EXPORT_PATH.read_bytes(),
                file_name="powerbi_churn_export.csv",
                mime="text/csv",
            )

    st.markdown("---")
    st.subheader("Log Manager Retention Action (SRS FR-2.8)")
    with st.form("retention_action_form"):
        r_col1, r_col2 = st.columns(2)
        with r_col1:
            selected_cid = st.selectbox("Select High-Risk CustomerID", top_100["CustomerID"].tolist())
        with r_col2:
            action_status = st.selectbox("Retention Status", RETENTION_STATUSES, index=1)
        save_action = st.form_submit_button("Save Retention Action")

    if save_action:
        row = top_100[top_100["CustomerID"] == selected_cid].iloc[0]
        pid = db.log_prediction(
            customer_id=int(selected_cid),
            churn_probability=float(row["ChurnProbability"]),
            predicted_label=str(row["PredictedLabel"]),
            model_version=str(row.get("ModelVersion", "saved_model")),
            retention_status=action_status,
        )
        st.success(f"Logged Retention Status '{action_status}' for CustomerID {selected_cid} (Prediction #{pid}).")


def render_model_performance_page(metrics: Dict[str, Any], feat_imp: pd.DataFrame) -> None:
    st.title("Model Performance & Validation Report")
    st.markdown(
        "Evaluation on stratified 20% held-out test split (`random_state=42`, `CustomerID` excluded, "
        "imputation & scaling fitted strictly on training fold to prevent leakage)."
    )

    if not metrics:
        st.error("Model metrics file not found. Run `python -m src.train_model` first.")
        return

    st.success(f"**Selected Production Model:** `{metrics['best_model_name']}` (Version: `{metrics['model_version']}`)")

    rows = [
        {
            "Model": metrics["level_0_baseline"]["model_name"],
            "Accuracy": metrics["level_0_baseline"]["test_accuracy"],
            "Precision": metrics["level_0_baseline"]["precision"],
            "Recall": metrics["level_0_baseline"]["recall"],
            "F1-Score": metrics["level_0_baseline"]["f1_score"],
            "ROC-AUC": metrics["level_0_baseline"]["roc_auc"],
            "Precision@100": metrics["level_0_baseline"]["precision_at_100"],
        }
    ]
    for m_name, m_val in metrics["models"].items():
        rows.append(
            {
                "Model": m_name,
                "Accuracy": m_val["accuracy"],
                "Precision": m_val["precision"],
                "Recall": m_val["recall"],
                "F1-Score": m_val["f1_score"],
                "ROC-AUC": m_val["roc_auc"],
                "Precision@100": m_val["precision_at_100"],
            }
        )

    comp_df = pd.DataFrame(rows)
    st.subheader("Model Comparison Table (Including Level-0 & Level-1 Baselines)")
    st.dataframe(comp_df, use_container_width=True)

    melted = comp_df.melt(
        id_vars="Model",
        value_vars=["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC", "Precision@100"],
        var_name="Metric",
        value_name="Score",
    )
    fig_comp = px.bar(
        melted,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        title="Model Evaluation Metrics Comparison (Held-Out Stratified Test Set)",
        labels={"Score": "Metric Score (0 to 1)", "Metric": "Evaluation Metric"},
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    c_roc, c_cm = st.columns(2)
    with c_roc:
        fig_roc = go.Figure()
        for m_name, m_val in metrics["models"].items():
            fig_roc.add_trace(
                go.Scatter(
                    x=m_val["roc_curve"]["fpr"],
                    y=m_val["roc_curve"]["tpr"],
                    mode="lines",
                    name=f"{m_name} (AUC={m_val['roc_auc']:.4f})",
                )
            )
        fig_roc.add_trace(
            go.Scatter(
                x=[0, 1],
                y=[0, 1],
                mode="lines",
                line=dict(dash="dash", color="gray"),
                name="Random / Level-0 Baseline (AUC=0.50)",
            )
        )
        fig_roc.update_layout(
            title="ROC Curves Comparison",
            xaxis_title="False Positive Rate (1 - Specificity)",
            yaxis_title="True Positive Rate (Recall)",
        )
        st.plotly_chart(fig_roc, use_container_width=True)

    with c_cm:
        selected_cm_model = st.selectbox("Inspect Confusion Matrix For Model", list(metrics["models"].keys()))
        cm = metrics["models"][selected_cm_model]["confusion_matrix"]
        cm_matrix = [[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]]
        fig_cm = px.imshow(
            cm_matrix,
            text_auto=True,
            x=["Predicted: Normal (0)", "Predicted: High Risk (1)"],
            y=["Actual: Retained (0)", "Actual: Churned (1)"],
            color_continuous_scale="Blues",
            title=f"Confusion Matrix - {selected_cm_model} (Threshold = {metrics['high_risk_threshold']:.2f})",
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    if not feat_imp.empty:
        st.subheader("Global Churn Drivers (Best Validated Model)")
        st.plotly_chart(plot_feature_importance_chart(feat_imp, top_n=18), use_container_width=True)
        st.dataframe(feat_imp, use_container_width=True)


def main() -> None:
    raw_df, _cleaned_df, eda_df, data_dict, quality, ref_profile = get_cached_data()
    metrics, feat_imp, ranked_df = get_cached_model_artifacts()
    db = get_database()

    with st.sidebar:
        st.markdown("## Navigation")
        page = st.radio(
            "Select Dashboard Page",
            [
                "Home / Overview",
                "Customer Analytics",
                "Statistical Analysis",
                "Churn Prediction",
                "High-Risk Customers",
                "Model Performance",
            ],
        )
        st.markdown("---")
        st.caption(f"Database: **{db.backend_name}**")

    if page == "Home / Overview":
        render_overview_page(raw_df, eda_df, data_dict, quality, metrics, feat_imp, db)
    elif page == "Customer Analytics":
        render_analytics_page(eda_df, feat_imp)
    elif page == "Statistical Analysis":
        render_statistics_page(raw_df)
    elif page == "Churn Prediction":
        render_prediction_page(ref_profile, db)
    elif page == "High-Risk Customers":
        render_high_risk_page(raw_df, ranked_df, db)
    elif page == "Model Performance":
        render_model_performance_page(metrics, feat_imp)


if __name__ == "__main__":
    main()
