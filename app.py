from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Customer Churn & Retention Suite", page_icon="📉", layout="wide")

MODEL_PATH = Path("models/churn_model.joblib")
DATA_PATH = Path("data/processed/churn_predictions.csv")
METRICS_PATH = Path("reports/model_comparison.csv")
SHAP_IMG = Path("reports/shap_summary.png")
PBI_PAGE1 = Path("reports/dashboard_overview.png")
PBI_PAGE2 = Path("reports/dashboard_risk_action.png")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Tenure Group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 100],
        labels=["0-12 Months", "13-24 Months", "25-48 Months", "49+ Months"],
    ).astype(str)
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    addon_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["service_count"] = df[addon_cols].apply(lambda r: sum(v == "Yes" for v in r), axis=1)
    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0, df["TotalCharges"] / df["tenure"], df["MonthlyCharges"]
    )
    df["charge_ratio"] = df["MonthlyCharges"] / (df["avg_monthly_spend"] + 1e-5)
    df["is_auto_pay"] = df["PaymentMethod"].str.contains("automatic", case=False).astype(int)
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 100],
        labels=["0-12m", "13-24m", "25-48m", "49m+"],
    ).astype(str)
    return df


st.title("📉 Telco Customer Churn & Retention Suite")
st.caption("End-to-End SQLite + XGBoost (0.845 ROC-AUC) + SHAP + Power BI Retention System")

model = load_model()
df_all = load_data()

tab1, tab2, tab3 = st.tabs([
    "🎯 Live Churn Predictor",
    "📊 Portfolio Analytics & Call List",
    "🧠 Model, SHAP & Power BI",
])

# ================= TAB 1: LIVE PREDICTOR =================
with tab1:
    c_left, c_right = st.columns([1, 1.3], gap="large")

    with c_left:
        st.subheader("Customer Profile")
        tenure = st.slider("Tenure (Months)", 0, 72, 6)
        contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
        internet = st.selectbox("Internet Service", ["Fiber optic", "DSL", "No"])
        payment = st.selectbox(
            "Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"],
        )
        monthly_charges = st.number_input("Monthly Charges ($)", 18.0, 120.0, 75.0, step=1.0)
        total_charges = st.number_input(
            "Total Charges ($)", 0.0, 10000.0, float(round(tenure * monthly_charges, 2)), step=10.0
        )

        with st.expander("Account & Add-on Services"):
            senior = st.selectbox("Senior Citizen", ["No", "Yes"])
            partner = st.selectbox("Partner", ["No", "Yes"])
            dependents = st.selectbox("Dependents", ["No", "Yes"])
            paperless = st.selectbox("Paperless Billing", ["Yes", "No"])
            phone = st.selectbox("Phone Service", ["Yes", "No"])
            multiple = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
            security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
            backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])
            protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
            support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
            tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
            movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])
            gender = st.selectbox("Gender", ["Female", "Male"])

    input_df = pd.DataFrame([{
        "gender": gender,
        "SeniorCitizen": 1 if senior == "Yes" else 0,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "PhoneService": phone,
        "MultipleLines": multiple,
        "InternetService": internet,
        "OnlineSecurity": security,
        "OnlineBackup": backup,
        "DeviceProtection": protection,
        "TechSupport": support,
        "StreamingTV": tv,
        "StreamingMovies": movies,
        "Contract": contract,
        "PaperlessBilling": paperless,
        "PaymentMethod": payment,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
    }])

    prob = float(model.predict_proba(engineer_features(input_df))[0, 1])
    rev_risk = monthly_charges * prob
    tier = "High Risk" if prob >= 0.70 else ("Medium Risk" if prob >= 0.40 else "Low Risk")

    with c_right:
        st.subheader("Prediction & Risk Assessment")
        k1, k2, k3 = st.columns(3)
        k1.metric("Churn Probability", f"{prob * 100:.1f}%")
        k2.metric("Risk Tier", tier)
        k3.metric("Revenue at Risk / mo", f"${rev_risk:.2f}")
        st.progress(min(max(prob, 0.0), 1.0))

        st.subheader("Recommended Retention Action")
        actions = []
        if contract == "Month-to-month":
            actions.append("Offer a 10–15% discount to migrate from **Month-to-month** to a **1-year contract**.")
        if payment == "Electronic check":
            actions.append("Incentivize switching from **Electronic check** to **automatic bank/card billing**.")
        if internet == "Fiber optic" and (security == "No" or support == "No"):
            actions.append("Bundle **Online Security** or **Tech Support** at a promotional rate to reduce early churn.")
        if not actions:
            actions.append("Customer profile is stable—include in standard loyalty check-ins.")
        for a in actions:
            st.write(f"- {a}")

# ================= TAB 2: PORTFOLIO ANALYTICS =================
with tab2:
    f1, f2, f3 = st.columns(3)
    sel_contract = f1.multiselect("Contract", sorted(df_all["Contract"].unique()), default=sorted(df_all["Contract"].unique()))
    sel_internet = f2.multiselect("Internet Service", sorted(df_all["InternetService"].unique()), default=sorted(df_all["InternetService"].unique()))
    sel_risk = f3.multiselect("Risk Tier", ["High Risk", "Medium Risk", "Low Risk"], default=["High Risk", "Medium Risk", "Low Risk"])

    dff = df_all[
        df_all["Contract"].isin(sel_contract)
        & df_all["InternetService"].isin(sel_internet)
        & df_all["risk_tier"].isin(sel_risk)
    ]

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Total Customers", f"{len(dff):,}")
    m2.metric("Churn Rate", f"{dff['ChurnFlag'].mean() * 100:.1f}%" if len(dff) else "0.0%")
    m3.metric("Monthly Revenue", f"${dff['MonthlyCharges'].sum() / 1000:.2f}K")
    m4.metric("Revenue at Risk", f"${dff['revenue_at_risk'].sum() / 1000:.2f}K")

    ch1, ch2 = st.columns(2)
    with ch1:
        st.markdown("**Churn Rate (%) by Contract**")
        by_contract = (dff.groupby("Contract")["ChurnFlag"].mean() * 100).round(1)
        st.bar_chart(by_contract)
    with ch2:
        st.markdown("**Churn Rate (%) by Tenure Group**")
        by_tenure = (dff.groupby("Tenure Group")["ChurnFlag"].mean() * 100).round(1)
        st.bar_chart(by_tenure)

    st.subheader("Top At-Risk Customers (Retention Call List)")
    call_list = dff[
        ["customer_id", "Contract", "tenure", "InternetService", "MonthlyCharges", "churn_probability", "risk_tier", "revenue_at_risk"]
    ].sort_values("revenue_at_risk", ascending=False).head(50)
    st.dataframe(call_list, use_container_width=True, hide_index=True)

# ================= TAB 3: MODEL, SHAP & POWER BI =================
with tab3:
    if METRICS_PATH.exists():
        st.subheader("Model Benchmark (Test Set)")
        st.dataframe(pd.read_csv(METRICS_PATH), use_container_width=True, hide_index=True)

    if SHAP_IMG.exists():
        st.subheader("Global Churn Drivers (XGBoost + SHAP)")
        st.image(str(SHAP_IMG), use_container_width=True)

    st.subheader("Power BI Executive Dashboard")
    p1, p2 = st.columns(2)
    with p1:
        if PBI_PAGE1.exists():
            st.image(str(PBI_PAGE1), caption="Power BI Page 1: Executive Overview", use_container_width=True)
        else:
            st.info("Save Page 1 screenshot as reports/dashboard_overview.png to display it here.")
    with p2:
        if PBI_PAGE2.exists():
            st.image(str(PBI_PAGE2), caption="Power BI Page 2: ML Risk & Retention", use_container_width=True)
        else:
            st.info("Save Page 2 screenshot as reports/dashboard_risk_action.png to display it here.")