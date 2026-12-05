"""Shared reproducible Part B split, feature lists and preprocessing."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

ROOT = Path(__file__).resolve().parent
NUMERIC = ["tenure_months", "age", "add_on_count", "monthly_recharge_inr", "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week", "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m", "recency_days"]
CATEGORICAL = ["city", "plan_id", "payment_mode", "auto_renew"]
LEAKAGE = ["closure_request_logged", "next_cycle_recharge_inr"]

def load_data():
    df = pd.read_csv(ROOT / "data/clean/churn_features.csv")
    return df

def split_data(df=None):
    df = df if df is not None else load_data()
    X = df.drop(columns=["subscriber_id", "churned"])
    y = df["churned"].astype(int)
    X_rest, X_test, y_rest, y_test = train_test_split(X, y, test_size=.20, stratify=y, random_state=42)
    X_train, X_val, y_train, y_val = train_test_split(X_rest, y_rest, test_size=.25, stratify=y_rest, random_state=42)
    return X_train, X_val, X_test, y_train, y_val, y_test

def make_preprocessor(scale=True):
    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale: numeric_steps.append(("scaler", StandardScaler()))
    numeric = Pipeline(numeric_steps)
    categorical = Pipeline([("imputer", SimpleImputer(strategy="most_frequent")), ("encoder", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
