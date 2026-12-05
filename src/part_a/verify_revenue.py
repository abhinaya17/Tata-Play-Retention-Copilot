
import pandas as pd

subscribers = pd.read_csv("data/clean/subscribers.csv")
recharges = pd.read_csv("data/clean/recharges.csv")

successful = recharges[
    recharges["status"] == "success"
]

merged = successful.merge(
    subscribers[["subscriber_id", "plan_id"]],
    on="subscriber_id",
    how="inner"
)

revenue = merged.groupby("plan_id")["amount_inr"].sum()

print("Revenue by plan:")
print(revenue)

print("\nTotal revenue:", revenue.sum())
