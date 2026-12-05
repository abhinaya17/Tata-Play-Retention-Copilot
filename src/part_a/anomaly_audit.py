
from pathlib import Path

import pandas as pd

DATA_PATH = Path("data/raw")

subscribers = pd.read_csv(DATA_PATH / "subscribers.csv")
recharges = pd.read_csv(DATA_PATH / "recharges.csv")

print("\n========== SUBSCRIBER ANOMALIES ==========")

# Check unique city spellings
print("\nCity values:")
print(subscribers["city"].value_counts(dropna=False))

# Check auto-renew spellings
print("\nAuto-renew values:")
print(subscribers["auto_renew"].value_counts(dropna=False))

# Check invalid ages
invalid_age = subscribers[
    (subscribers["age"].notna()) &
    ((subscribers["age"] < 10) | (subscribers["age"] > 100))
]
print("\nInvalid age records:", len(invalid_age))

# Check unique subscribers
print("\nUnique subscriber IDs:", subscribers["subscriber_id"].nunique())

print("\n========== RECHARGE ANOMALIES ==========")

# Check invalid recharge amounts
numeric_amounts = pd.to_numeric(
    recharges["amount_inr"], errors="coerce"
)
print("\nInvalid amount values:", numeric_amounts.isna().sum())

# Check recharge status spellings
print("\nRecharge status values:")
print(recharges["status"].value_counts(dropna=False))

# Check unique recharge IDs
print("\nUnique recharge IDs:", recharges["recharge_id"].nunique())

# Check orphan subscriber records
known_subscribers = set(subscribers["subscriber_id"])
orphan_recharges = recharges[
    ~recharges["subscriber_id"].isin(known_subscribers)
]
print("\nOrphan recharge records:", len(orphan_recharges))
