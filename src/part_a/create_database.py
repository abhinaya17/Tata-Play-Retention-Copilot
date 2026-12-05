
import pandas as pd
import sqlite3
from pathlib import Path

# Paths
CLEAN_PATH = Path("data/clean")
DB_PATH = Path("data/tataplay.db")

# Load cleaned datasets
subscribers = pd.read_csv(CLEAN_PATH / "subscribers.csv")
recharges = pd.read_csv(CLEAN_PATH / "recharges.csv")
plans = pd.read_csv(CLEAN_PATH / "plans.csv")

# Connect to SQLite database
connection = sqlite3.connect(DB_PATH)

# Store datasets as database tables
subscribers.to_sql(
    "subscribers",
    connection,
    if_exists="replace",
    index=False
)

recharges.to_sql(
    "recharges",
    connection,
    if_exists="replace",
    index=False
)

plans.to_sql(
    "plans",
    connection,
    if_exists="replace",
    index=False
)

# Verify tables and row counts
print("========== DATABASE REPORT ==========")

tables = ["subscribers", "recharges", "plans"]

for table in tables:
    count = pd.read_sql_query(
        f"SELECT COUNT(*) AS total FROM {table}",
        connection
    )

    print(f"{table}: {count.iloc[0]['total']} rows")

connection.execute("CREATE INDEX IF NOT EXISTS idx_recharges_subscriber ON recharges(subscriber_id)")
connection.close()

print("\nDatabase created successfully!")
print("Location:", DB_PATH)
