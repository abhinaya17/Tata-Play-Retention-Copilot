
import sqlite3
import pandas as pd
from pathlib import Path

DB_PATH = "data/tataplay.db"
SQL_PATH = Path("sql/queries.sql")

connection = sqlite3.connect(DB_PATH)

# Read all SQL queries
sql_text = SQL_PATH.read_text(encoding="utf-8")

# Split queries using semicolon
queries = [
    q.strip()
    for q in sql_text.split(";")
    if q.strip()
]

for index, query in enumerate(queries, start=1):
    print("\n" + "=" * 50)
    print(f"QUERY {index} RESULT")
    print("=" * 50)

    result = pd.read_sql_query(query, connection)

    if index == 3:
        # Show the first four Kolkata subscribers
        print(
            result[result["city"] == "Kolkata"].head(4).to_string(index=False)
        )
    else:
        print(result.to_string(index=False))

connection.close()
