# E-Commerce Customer Retention & Churn Prediction System

An end-to-end decision-support web application built with **Python, Scikit-learn, SciPy, Plotly, Seaborn, SQLAlchemy/MySQL, and Streamlit** to analyze e-commerce customer behavior, run formal statistical hypothesis tests, predict churn probabilities, and rank the **Top 100 High-Risk Customers** for retention outreach.

> **Decision-Support Disclaimer:** Predicted probabilities estimate churn likelihood based on historical customer patterns. Predictions do **not** guarantee actual customer churn, and statistical associations do **not** prove causation.

---

## 1. Academic Alignment (Four Evaluated Subjects)

1. **Machine Learning:** Stratified 80/20 split, leak-free `ColumnTransformer` (median/mode imputation, `StandardScaler`, `OneHotEncoder`), `CustomerID` excluded, class-imbalance handling (`class_weight='balanced'`), Level 0 majority-class baseline, Level 1 Logistic Regression baseline, Random Forest & Gradient Boosting comparison, Confusion Matrix, Precision, Recall, F1-Score, ROC-AUC, **Precision@100**, and local counterfactual prediction explanations.
2. **Data Visualization:** Interactive **Plotly** charts + **Seaborn/Matplotlib** correlation heatmap with live sidebar filtering across SRS FR-1.3 attributes (`Tenure`, `CityTier`, `Gender`, `MaritalStatus`, `PreferredLoginDevice`, `PreferredPaymentMode`, `PreferedOrderCat`).
3. **Probability & Statistics:** Descriptive statistics (Mean, Median, Mode, StdDev, Variance, Q1, Q3, IQR), frequency distributions, marginal & conditional churn probabilities `P(Churn=1 | Segment)`, Pearson & Spearman correlation analysis, Welch's t-test, Mann-Whitney U test, and Chi-Square tests of independence with Cramér's V.
4. **Software Engineering:** Modular architecture (`src/`), strict input validation for all 18 SRS features, Level-0 fallback, automated `pytest` suite, MySQL schema + local SQLite fallback, and Streamlit Community Cloud readiness.

---

## 2. Project Structure

```text
├── app.py                          # Main 6-page Streamlit application entry point
├── requirements.txt                # Python dependencies
├── README.md                       # Documentation & deployment guide
├── E Commerce Dataset.xlsx         # Primary dataset ('E Comm' & 'Data Dict' sheets)
├── .streamlit/
│   └── config.toml                 # Streamlit theme & server config
├── sql/
│   └── schema.sql                  # MySQL DDL for Customer, Prediction, PredictionHistory
├── src/
│   ├── config.py                   # Relative paths, constants, 0.50 threshold, schemas
│   ├── data_loader.py              # Excel ingestion & quality checks
│   ├── preprocessing.py            # Cleaning, validation, ColumnTransformer, stratified split
│   ├── eda.py                      # Filtering & Plotly/Seaborn visualizations
│   ├── statistics_analysis.py      # Descriptive stats, conditional probabilities, hypothesis tests
│   ├── train_model.py              # Model training, selection, batch scoring, Power BI CSV export
│   ├── evaluate_model.py           # Classification metrics, Precision@100, feature importance
│   ├── predict.py                  # Single/batch inference, local explanations, Level-0 fallback
│   └── database.py                 # MySQL connector (env vars) + SQLite local fallback
├── artifacts/                      # Persisted ML pipelines, metrics JSON, ranked CSVs
├── exports/
│   └── powerbi_churn_export.csv    # Clean CSV ready for Power BI import
└── tests/                          # Pytest unit & integration tests
    ├── test_preprocessing.py
    ├── test_model.py
    └── test_database.py
```

---

## 3. Validated Model Results (Held-Out 20% Stratified Test Split, N = 1,126)

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC | Precision@100 |
|---|---:|---:|---:|---:|---:|---:|
| Level 0 Majority Class (`Churn = 0`) | 0.8313 | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.0000 |
| Logistic Regression (Level 1 Baseline) | 0.7931 | 0.4411 | 0.8474 | 0.5802 | 0.8855 | 0.8000 |
| **Random Forest (Selected Model)** | **0.9645** | **0.8409** | **0.9737** | **0.9024** | **0.9956** | **1.0000** |
| Gradient Boosting | 0.9591 | 0.9235 | 0.8263 | 0.8722 | 0.9810 | 0.9900 |

- **Top Predictive Features (Permutation ROC-AUC Impact):** `Tenure`, `Complain`, `PreferedOrderCat`, `MaritalStatus`, `NumberOfAddress`, `CityTier`, `SatisfactionScore`, `DaySinceLastOrder`.
- **Class Imbalance Note:** Only 16.84% (948 / 5,630) of customers churned (`4.94:1` ratio), so accuracy alone (83.13% for the Level 0 majority-class baseline) is misleading. Model selection uses ROC-AUC, F1-Score, and Precision@100.

---

## 4. Setup & Running Locally

```bash
pip install -r requirements.txt
python -m src.train_model
pytest -v
python -m streamlit run app.py
```

---

## 5. Database Configuration (MySQL & Local Fallback)

The MySQL relational schema (`Customer`, `Prediction`, `PredictionHistory`) is provided in `sql/schema.sql`.

- **To use MySQL:** Initialize the schema using `sql/schema.sql` and set environment variables (never hardcode credentials in source code):
  - `MYSQL_URL="mysql+pymysql://<user>:<password>@<host>:3306/ecommerce_churn"` (or `MYSQL_HOST`, `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_DATABASE`, `MYSQL_PORT`).
- **Automatic Local Fallback:** When a MySQL server or credentials are not configured (such as on Streamlit Community Cloud or offline local demos), `src/database.py` automatically uses a local SQLite database (`artifacts/churn_records.db`) with the identical table structure so prediction logging and retention-status updates continue working reliably.

---

## 6. Power BI Integration

Run `python -m src.train_model` to generate `exports/powerbi_churn_export.csv` (all 5,630 customers with standardized categories, `ChurnProbability`, `PredictedLabel`, `RiskTier`, `RiskRank`, `ModelVersion`, and `RetentionStatus`).

### Suggested Power BI Dashboard Structure
- **KPI Cards:** Total Customers, Churned Customers, Churn Rate (%), High-Risk Flagged (`>= 0.50`), Top-100 Actual Churn Capture.
- **Visuals:**
  1. Churn Rate by `Tenure` & `SatisfactionScore`
  2. Churn Rate by `Complain` & `PreferedOrderCat`
  3. CityTier & PreferredPaymentMode Risk Matrix
  4. Top 100 High-Risk Customers Action Table (filtered by `RiskRank <= 100`)

---

## 7. Deploying to Streamlit Community Cloud via GitHub

1. Ensure `artifacts/best_model.joblib`, `artifacts/model_metrics.json`, `artifacts/feature_importance.csv`, `artifacts/high_risk_customers.csv`, and `exports/powerbi_churn_export.csv` are generated and committed alongside `app.py` and `requirements.txt`.
2. Push your repository to GitHub (`git add . && git commit -m "Add churn prediction system" && git push origin main`).
3. Visit [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **New app**.
4. Select your repository, branch `main`, and main file path `app.py`.
5. Click **Deploy** (no local Windows paths are used anywhere in the codebase).
