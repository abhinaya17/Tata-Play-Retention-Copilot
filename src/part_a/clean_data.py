
import pandas as pd
from pathlib import Path
import shutil

# File locations
RAW_PATH = Path("data/raw")
CLEAN_PATH = Path("data/clean")

CLEAN_PATH.mkdir(parents=True, exist_ok=True)

# Load original datasets
subscribers = pd.read_csv(RAW_PATH / "subscribers.csv")
recharges = pd.read_csv(RAW_PATH / "recharges.csv")

# ==========================================
# 1. CLEAN SUBSCRIBER DATA
# ==========================================

print("Cleaning subscriber data...")

# Remove exact duplicate rows
subscribers = subscribers.drop_duplicates().copy()

# Standardize city names
city_mapping = {
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "chennai": "Chennai",
    "madras": "Chennai",
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata",
    "calcutta": "Kolkata"
}

subscribers["city"] = (
    subscribers["city"]
    .str.strip()
    .str.lower()
    .map(city_mapping)
)

# Standardize auto-renew values
auto_mapping = {
    "yes": "Yes",
    "y": "Yes",
    "no": "No",
    "n": "No"
}

subscribers["auto_renew"] = (
    subscribers["auto_renew"]
    .str.strip()
    .str.lower()
    .map(auto_mapping)
)

# Convert invalid ages to missing values
subscribers.loc[
    (subscribers["age"] < 10) |
    (subscribers["age"] > 100),
    "age"
] = pd.NA

# Do not fill missing age, payment mode,
# or next cycle recharge values here.

# Save clean subscribers
subscribers.to_csv(
    CLEAN_PATH / "subscribers.csv",
    index=False
)

# ==========================================
# 2. CLEAN RECHARGE DATA
# ==========================================

print("Cleaning recharge data...")

# Remove exact duplicate rows
recharges = recharges.drop_duplicates().copy()

# Remove recharges belonging to unknown subscribers
valid_subscriber_ids = set(subscribers["subscriber_id"])

recharges = recharges[
    recharges["subscriber_id"].isin(valid_subscriber_ids)
].copy()

# Standardize status
recharges["status"] = (
    recharges["status"]
    .str.strip()
    .str.lower()
)

# Convert recharge amount to numeric
recharges["amount_inr"] = pd.to_numeric(
    recharges["amount_inr"],
    errors="coerce"
)

# Rebuild invalid amounts using subscriber monthly recharge
monthly_amounts = subscribers.set_index(
    "subscriber_id"
)["monthly_recharge_inr"]

invalid_amounts = recharges["amount_inr"].isna()

recharges.loc[invalid_amounts, "amount_inr"] = (
    recharges.loc[invalid_amounts, "subscriber_id"]
    .map(monthly_amounts)
)

rebuilt_count = invalid_amounts.sum()

# Convert recharge date to proper date format
recharges["recharge_date"] = pd.to_datetime(
    recharges["recharge_date"],
    errors="coerce"
)

# Save clean recharges
recharges.to_csv(
    CLEAN_PATH / "recharges.csv",
    index=False,
    date_format="%Y-%m-%d"
)

# ==========================================
# 3. COPY PLANS WITHOUT CHANGES
# ==========================================

shutil.copy(
    RAW_PATH / "plans.csv",
    CLEAN_PATH / "plans.csv"
)

# ==========================================
# 4. VALIDATION REPORT
# ==========================================

print("\n========== CLEANING REPORT ==========")

print("\nSubscribers:")
print("Rows:", len(subscribers))
print("Unique IDs:", subscribers["subscriber_id"].nunique())
print("Duplicates:", subscribers.duplicated().sum())
print("\nCity counts:")
print(subscribers["city"].value_counts())
print("\nAuto-renew counts:")
print(subscribers["auto_renew"].value_counts())
print("\nMissing ages:", subscribers["age"].isna().sum())
print("Missing payment modes:", subscribers["payment_mode"].isna().sum())
print("Missing next cycle recharge:",
      subscribers["next_cycle_recharge_inr"].isna().sum())
print("Churned subscribers:", subscribers["churned"].sum())

print("\nRecharges:")
print("Rows:", len(recharges))
print("Unique recharge IDs:", recharges["recharge_id"].nunique())
print("Duplicates:", recharges.duplicated().sum())
print("Rebuilt amounts:", rebuilt_count)
print("\nStatus counts:")
print(recharges["status"].value_counts())
print(
    "Successful recharge total:",
    recharges.loc[
        recharges["status"] == "success",
        "amount_inr"
    ].sum()
)

print("\nClean datasets saved successfully!")
