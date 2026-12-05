"""Shared subscriber feature construction used by churn scoring and Copilot."""
from __future__ import annotations

import sqlite3
import pandas as pd

CUTOFF_DATE = "2026-03-31"
FEATURE_COLUMNS = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
    "recency_days", "city", "plan_id", "payment_mode", "auto_renew",
]


def build_feature_row(connection: sqlite3.Connection, subscriber_id: str) -> pd.DataFrame:
    """Build one model-ready subscriber row using database values and recharge history."""
    query = """
        SELECT s.subscriber_id, s.tenure_months, s.age, s.add_on_count,
               s.monthly_recharge_inr, s.hours_watched_per_week,
               s.hd_hours_per_week, s.sports_hours_per_week,
               s.channels_watched, s.support_calls_90d,
               s.city, s.plan_id, s.payment_mode, s.auto_renew,
               COALESCE(SUM(CASE WHEN r.status='success'
                    AND date(r.recharge_date) >= date(:cutoff, '-6 months')
                    AND date(r.recharge_date) <= date(:cutoff) THEN 1 ELSE 0 END), 0) AS n_success_6m,
               COALESCE(SUM(CASE WHEN r.status='failed'
                    AND date(r.recharge_date) >= date(:cutoff, '-6 months')
                    AND date(r.recharge_date) <= date(:cutoff) THEN 1 ELSE 0 END), 0) AS n_failed_6m,
               CAST(julianday(:cutoff) - julianday(MAX(CASE
                    WHEN r.status='success' AND date(r.recharge_date) <= date(:cutoff)
                    THEN r.recharge_date END)) AS INTEGER) AS recency_days
        FROM subscribers s
        LEFT JOIN recharges r ON r.subscriber_id=s.subscriber_id
        WHERE s.subscriber_id=:subscriber_id
        GROUP BY s.subscriber_id
    """
    row = pd.read_sql_query(query, connection, params={
        "cutoff": CUTOFF_DATE, "subscriber_id": subscriber_id
    })
    if row.empty:
        raise ValueError(f"Subscriber {subscriber_id} was not found in the database.")
    row = row.astype(object).where(pd.notna(row), float("nan"))
    numeric = FEATURE_COLUMNS[:12]
    row[numeric] = row[numeric].apply(pd.to_numeric, errors="coerce")
    return row[FEATURE_COLUMNS]
