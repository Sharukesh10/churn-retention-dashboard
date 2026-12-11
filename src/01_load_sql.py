import sqlite3
from pathlib import Path
import pandas as pd

RAW_CSV = Path("data/raw/WA_Fn-UseC_-Telco-Customer-Churn.csv")
DB_PATH = Path("data/churn.db")

def main():
    df = pd.read_csv(RAW_CSV)

    # Fix blank strings in TotalCharges (occurs for 11 customers with tenure == 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0.0)
    df["ChurnFlag"] = (df["Churn"] == "Yes").astype(int)

    # 1. Customers table
    customers = df[
        ["customerID", "gender", "SeniorCitizen", "Partner", "Dependents", "tenure"]
    ].rename(columns={"customerID": "customer_id"})

    # 2. Services table
    services = df[
        [
            "customerID", "PhoneService", "MultipleLines", "InternetService",
            "OnlineSecurity", "OnlineBackup", "DeviceProtection", "TechSupport",
            "StreamingTV", "StreamingMovies"
        ]
    ].rename(columns={"customerID": "customer_id"})

    # 3. Billing & Churn table
    billing = df[
        [
            "customerID", "Contract", "PaperlessBilling", "PaymentMethod",
            "MonthlyCharges", "TotalCharges", "Churn", "ChurnFlag"
        ]
    ].rename(columns={"customerID": "customer_id"})

    with sqlite3.connect(DB_PATH) as conn:
        customers.to_sql("customers", conn, if_exists="replace", index=False)
        services.to_sql("services", conn, if_exists="replace", index=False)
        billing.to_sql("billing", conn, if_exists="replace", index=False)

        # Quick verification
        count = conn.execute("SELECT COUNT(*) FROM customers").fetchone()[0]
        churn_rate = conn.execute("SELECT ROUND(AVG(ChurnFlag) * 100, 2) FROM billing").fetchone()[0]
        print(f"Loaded {count} customers into {DB_PATH}. Overall churn rate: {churn_rate}%")

if __name__ == "__main__":
    main()