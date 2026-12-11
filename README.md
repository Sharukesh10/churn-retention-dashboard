[readme.md](https://github.com/user-attachments/files/36209561/readme.md)
# Telco Customer Churn & Retention Dashboard

End-to-end customer churn prediction and revenue-at-risk retention platform built with **SQLite**, **XGBoost**, **SHAP**, **Power BI**, **Streamlit**, and a standalone interactive **HTML/React** dashboard.

## Project Highlights
- **Data Engineering (SQLite)**: Normalized 7,043 customer records (21 raw attributes) into `customers`, `services`, and `billing` tables in `data/churn.db`, with engineered behavioral features (`service_count`, `avg_monthly_spend`, `charge_ratio`, `is_auto_pay`, `tenure_group`).
- **Churn Modeling (XGBoost)**: Evaluated on a 20% holdout test set with **0.847 ROC-AUC** and **78.9% Recall** to prioritize catching at-risk customers before they leave.
- **Explainability (SHAP)**: Global beeswarm summary and per-customer feature attributions explaining *why* each customer is flagged.
- **Interactive Frontends**:
  - **Streamlit App (`app.py`)**: 4-tab dashboard (Overview, Retention List with CSV export, live What-if Retention Simulator with tenure curve, and Churn Drivers & Model Benchmarks).
  - **Standalone Web Dashboard (`churn-dashboard.html`)**: Zero-backend single-file React app running the 53-feature XGBoost tree ensemble directly in the browser, with a 7,043-dot customer explorer, cross-filtering, light/dark mode, and Power BI report reference.
  - **Power BI Report**: Two-page executive & ML retention report (`Executive Overview` and `ML Risk & Retention`).

## Model Comparison (20% Test Set)

| Model | ROC-AUC | Accuracy | Precision | Recall | F1 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Selected)** | **0.847** | **76.0%** | **53.2%** | **78.9%** | **63.6%** |
| Random Forest | 0.842 | 75.9% | 53.1% | 77.8% | 63.1% |
| Logistic Regression | 0.841 | 73.5% | 50.0% | 79.1% | 61.3% |

## Key Churn Drivers (SHAP) & Risk Tiering
- **Top global drivers**: `Contract: Month-to-month` (mean |SHAP| `0.680`), `tenure` (`0.370`), `OnlineSecurity: No` (`0.253`), and `avg_monthly_spend` (`0.173`).
- **Risk tiers**: **High Risk** (`>= 70%`), **Medium Risk** (`40%–69%`), **Low Risk** (`< 40%`).
- **Revenue at risk**: `churn_probability × MonthlyCharges`, ranking retention outreach by monthly financial impact.

## Repository Structure
```text
churn-retention-dashboard/
├── app.py                     # 4-tab Streamlit retention & What-if simulator
├── churn-dashboard.html       # Self-contained interactive React + XGBoost web app
├── requirements.txt           # Python dependencies for Streamlit & ML pipeline
├── data/
│   └── churn.db               # Normalized SQLite database
├── models/
│   └── xgb_pipeline.joblib    # Trained XGBoost preprocessing + classifier pipeline
└── reports/
    └── shap_summary.png       # Global SHAP beeswarm summary
```

## Quickstart (Local)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Or open `churn-dashboard.html` directly in any modern browser—no server required.
