import sqlite3
from pathlib import Path
import joblib
import matplotlib
matplotlib.use("Agg")  # Prevents GUI window hangs on Windows
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier

DB_PATH = Path("data/churn.db")
PROCESSED_DIR = Path("data/processed")
MODELS_DIR = Path("models")
REPORTS_DIR = Path("reports")

for d in (PROCESSED_DIR, MODELS_DIR, REPORTS_DIR):
    d.mkdir(parents=True, exist_ok=True)


def load_from_sql() -> pd.DataFrame:
    query = """
    SELECT
        c.customer_id,
        c.gender,
        c.SeniorCitizen,
        c.Partner,
        c.Dependents,
        c.tenure,
        s.PhoneService,
        s.MultipleLines,
        s.InternetService,
        s.OnlineSecurity,
        s.OnlineBackup,
        s.DeviceProtection,
        s.TechSupport,
        s.StreamingTV,
        s.StreamingMovies,
        b.Contract,
        b.PaperlessBilling,
        b.PaymentMethod,
        b.MonthlyCharges,
        b.TotalCharges,
        b.Churn,
        b.ChurnFlag
    FROM customers c
    JOIN services s ON c.customer_id = s.customer_id
    JOIN billing b ON c.customer_id = b.customer_id
    """
    with sqlite3.connect(DB_PATH) as conn:
        return pd.read_sql_query(query, conn)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Count active add-on services
    addon_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    df["service_count"] = df[addon_cols].apply(lambda r: sum(v == "Yes" for v in r), axis=1)

    # Spend & tenure features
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


def main():
    df = load_from_sql()
    df_feat = engineer_features(df)

    drop_cols = ["customer_id", "Churn", "ChurnFlag"]
    X = df_feat.drop(columns=drop_cols)
    y = df_feat["ChurnFlag"]

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(exclude=["object", "category"]).columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
        ]
    )

    pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

    models = {
        "LogisticRegression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=200, max_depth=8, class_weight="balanced", random_state=42
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=pos_weight,
            base_score=0.5,
            eval_metric="logloss",
            random_state=42,
        ),
    }

    results = []
    fitted_pipelines = {}

    for name, clf in models.items():
        pipe = Pipeline([("prep", preprocessor), ("clf", clf)])
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

        probs = pipe.predict_proba(X_test)[:, 1]
        preds = (probs >= 0.5).astype(int)

        results.append({
            "Model": name,
            "ROC_AUC": round(roc_auc_score(y_test, probs), 4),
            "Recall": round(recall_score(y_test, preds), 4),
            "Precision": round(precision_score(y_test, preds), 4),
            "F1_Score": round(f1_score(y_test, preds), 4),
            "Accuracy": round(accuracy_score(y_test, preds), 4),
        })

    results_df = pd.DataFrame(results).sort_values("ROC_AUC", ascending=False)
    print("\n=== Model Comparison (Test Set) ===")
    print(results_df.to_string(index=False))
    results_df.to_csv(REPORTS_DIR / "model_comparison.csv", index=False)

    best_name = results_df.iloc[0]["Model"]
    best_pipe = fitted_pipelines[best_name]
    joblib.dump(best_pipe, MODELS_DIR / "churn_model.joblib")
    print(f"\nSaved best model ({best_name}) -> models/churn_model.joblib")

    # --- SHAP Explainability ---
    prep = best_pipe.named_steps["prep"]
    clf = best_pipe.named_steps["clf"]
    feature_names = prep.get_feature_names_out()
    X_test_trans = prep.transform(X_test)
    X_test_df = pd.DataFrame(X_test_trans, columns=feature_names)

    try:
        if best_name in ("XGBoost", "RandomForest"):
            explainer = shap.TreeExplainer(clf)
            shap_vals = explainer.shap_values(X_test_df)
            if isinstance(shap_vals, list):
                shap_vals = shap_vals[1]
        else:
            explainer = shap.LinearExplainer(clf, prep.transform(X_train))
            shap_vals = explainer.shap_values(X_test_df)
    except Exception:
        # Version-safe fallback using model-agnostic SHAP
        bg = prep.transform(X_train.sample(100, random_state=42))
        explainer = shap.Explainer(lambda x: clf.predict_proba(x)[:, 1], bg)
        shap_vals = explainer(X_test_df.iloc[:300]).values
        X_test_df = X_test_df.iloc[:300]

    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_test_df, max_display=12, show=False)
    plt.title(f"Top Churn Drivers ({best_name} - SHAP)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "shap_summary.png", dpi=150)
    plt.close()
    print("Saved SHAP plot -> reports/shap_summary.png")

    # --- Score All Customers for Power BI ---
    all_probs = best_pipe.predict_proba(X)[:, 1]
    scored = df.copy()
    scored["churn_probability"] = np.round(all_probs, 4)
    scored["risk_tier"] = pd.cut(
        scored["churn_probability"],
        bins=[-0.01, 0.40, 0.70, 1.01],
        labels=["Low Risk", "Medium Risk", "High Risk"],
    ).astype(str)
    scored["revenue_at_risk"] = np.round(scored["MonthlyCharges"] * scored["churn_probability"], 2)

    out_csv = PROCESSED_DIR / "churn_predictions.csv"
    scored.to_csv(out_csv, index=False)

    with sqlite3.connect(DB_PATH) as conn:
        scored[
            ["customer_id", "churn_probability", "risk_tier", "revenue_at_risk"]
        ].to_sql("predictions", conn, if_exists="replace", index=False)

    print(f"Exported {len(scored)} scored customers -> {out_csv} and SQL table 'predictions'")


if __name__ == "__main__":
    main()