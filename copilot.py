"""Retention Copilot: score priority subscribers and create validated briefs."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import joblib
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

from features import build_feature_row
from llm_client import call_llm
from src.part_d.rag_policy_assistant import retrieve

ROOT = Path(__file__).resolve().parent


class RetentionBrief(BaseModel):
    """Validated response schema for an individual retention brief."""
    model_config = ConfigDict(extra="forbid")
    subscriber_id: str
    risk_band: Literal["High", "Medium", "Low"]
    recommended_action: str = Field(min_length=1)
    policy_source: str = Field(min_length=1)


def build_brief(subscriber_id: str) -> dict:
    """Build and validate a policy-grounded brief for one priority subscriber."""
    priority = pd.read_csv(ROOT / "outputs/retention_priority.csv")
    match = priority.loc[priority.subscriber_id == subscriber_id]
    if match.empty:
        raise ValueError(f"{subscriber_id} is not in retention_priority.csv")
    p = match.iloc[0]
    model = joblib.load(ROOT / "outputs/churn_model.joblib")
    with sqlite3.connect(ROOT / "data/tataplay.db") as conn:
        features = build_feature_row(conn, subscriber_id)
        tenure = int(features.iloc[0]["tenure_months"])
        failed = int(features.iloc[0]["n_failed_6m"] or 0)
    rescored = float(model.predict_proba(features)[0, 1])
    stored_probability = float(p["churn_probability"])
    if round(rescored, 4) != round(stored_probability, 4):
        raise AssertionError(
            f"Saved score mismatch for {subscriber_id}: {stored_probability:.4f} vs {rescored:.4f}"
        )
    risk_band = "High" if stored_probability >= 0.40 else (
        "Medium" if stored_probability >= 0.20 else "Low"
    )
    segments = pd.read_csv(ROOT / "outputs/segments.csv")
    segment_row = segments.loc[segments.subscriber_id == subscriber_id]
    if segment_row.empty:
        raise ValueError(f"No segment found for {subscriber_id}")
    segment_name = str(segment_row.iloc[0]["segment_name"])
    query = (f"retention offer for a {risk_band} risk subscriber with "
             f"{tenure} months tenure and {failed} failed recharges")
    chunks = retrieve(query, k=3)
    policy_context = "\n\n".join(
        f"[{item['source']}]\n{item['text']}" for item in chunks
    )
    system = (
        "RETENTION BRIEF\nReply with one JSON object only using keys "
        "subscriber_id, risk_band, recommended_action, policy_source. "
        "Use only the policy context. Do not invent offers or policy rules."
    )
    user = (
        f"FACTS:\nsubscriber_id: {subscriber_id}\n"
        f"risk_band: {risk_band}\ntenure_months: {tenure}\n"
        f"failed_recharges_6m: {failed}\n"
        f"segment: {segment_name}\n\nPOLICY CONTEXT:\n{policy_context}"
    )
    raw = call_llm([{"role": "system", "content": system},
                    {"role": "user", "content": user}], max_tokens=300)
    brief = None
    for attempt in range(3):
        try:
            brief = RetentionBrief.model_validate_json(raw)
            break
        except Exception as exc:
            if attempt == 2:
                raise
            raw = call_llm([
                {"role": "system", "content": system},
                {"role": "user", "content": user},
                {"role": "assistant", "content": raw},
                {"role": "user", "content": f"VALIDATION ERROR: {exc}"},
            ], max_tokens=300)
    if brief is None:
        raise RuntimeError("Retention brief could not be validated after retries.")
    if brief.subscriber_id != subscriber_id or brief.risk_band != risk_band:
        raise ValueError("Generated brief subscriber/risk does not match source facts.")
    valid_policy_files = {path.name for path in (ROOT / "data/policies").glob("*.txt")}
    if brief.policy_source not in valid_policy_files:
        raise ValueError("Generated brief cites a policy file that does not exist.")
    if brief.policy_source != "retention_offers_policy.txt":
        raise ValueError("Retention briefs must cite retention_offers_policy.txt.")
    if risk_band == "High" and failed >= 3:
        expected_action = "Offer an auto-renew setup call and a 7 day grace extension."
    elif risk_band == "High" and tenure >= 12:
        expected_action = "Offer a loyalty discount of 15 percent on the next three recharges."
    elif risk_band == "High":
        expected_action = "Offer a free add-on pack for 2 months."
    else:
        expected_action = "No retention offer applies; keep monitoring the account."
    if brief.recommended_action != expected_action:
        raise ValueError(f"Offer rule mismatch for {subscriber_id}: {brief.recommended_action!r} != {expected_action!r}")
    return {
        "subscriber_id": subscriber_id,
        "churn_probability": round(stored_probability, 4),
        "risk_band": risk_band,
        "tenure_months": tenure,
        "failed_recharges_6m": failed,
        "revenue_at_risk_inr": round(float(p["revenue_at_risk_inr"]), 2),
        "segment_name": segment_name,
        "retention_brief": brief.model_dump(),
        "status": "success",
    }


def main() -> None:
    """Generate one validated JSONL brief for each of the 15 priority subscribers."""
    priority = pd.read_csv(ROOT / "outputs/retention_priority.csv").head(15)
    output = ROOT / "outputs/retention_briefs.jsonl"
    output.parent.mkdir(parents=True, exist_ok=True)
    results = [build_brief(str(sid)) for sid in priority.subscriber_id]
    with output.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    print(f"Wrote {len(results)} validated briefs to {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
