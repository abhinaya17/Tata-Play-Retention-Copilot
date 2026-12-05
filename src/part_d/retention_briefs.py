
import os
import sys
import json
import time
import pandas as pd

# Allow importing mock_llm.py from the project root
ROOT_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..")
)
sys.path.insert(0, ROOT_DIR)

import mock_llm


# Project paths
PRIORITY_PATH = os.path.join(
    ROOT_DIR, "outputs", "retention_priority.csv"
)
FEATURE_PATH = os.path.join(
    ROOT_DIR, "data", "clean", "churn_features.csv"
)
POLICY_PATH = os.path.join(
    ROOT_DIR, "data", "policies", "retention_offers_policy.txt"
)
OUTPUT_PATH = os.path.join(
    ROOT_DIR, "outputs", "retention_briefs.jsonl"
)


def get_risk_band(probability):
    """Convert churn probability into a risk category."""
    if probability >= 0.60:
        return "High"
    elif probability >= 0.30:
        return "Medium"
    return "Low"


def call_mock_llm(system_prompt, user_message):
    """Call mock LLM and retry when it returns HTTP 429."""

    payload = {
        "model": "openai/gpt-4o-mini",
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message}
        ],
        "temperature": 0
    }

    for attempt in range(5):
        response = mock_llm.post(
            mock_llm.URL,
            headers={
                "Authorization": "Bearer local-test",
                "Content-Type": "application/json"
            },
            json=payload,
            timeout=30
        )

        if response.status_code == 200:
            result = response.json()
            return result["choices"][0]["message"]["content"]

        if response.status_code == 429:
            print("Rate limited. Retrying...")
            time.sleep(0.2)
            continue

        raise RuntimeError(
            f"Mock LLM error: HTTP {response.status_code}"
        )

    raise RuntimeError("Mock LLM failed after 5 attempts.")


def main():
    os.makedirs(os.path.dirname(OUTPUT_PATH), exist_ok=True)

    # Load existing project outputs
    priority_df = pd.read_csv(PRIORITY_PATH)
    features_df = pd.read_csv(FEATURE_PATH)

    # Keep the 15 highest-priority subscribers
    priority_df = priority_df.head(15).copy()

    # Select only the required feature columns
    feature_columns = [
        "subscriber_id",
        "tenure_months",
        "n_failed_6m"
    ]

    feature_df = features_df[feature_columns].copy()

    # Merge priority results with customer features
    merged_df = priority_df.merge(
        feature_df,
        on="subscriber_id",
        how="left",
        validate="one_to_one"
    )

    # Load retention policy
    with open(POLICY_PATH, "r", encoding="utf-8") as file:
        policy_text = file.read()

    system_prompt = """
You are a subscriber retention assistant.

RETENTION BRIEF

Create a short, personalized retention recommendation
using the subscriber details and the supplied policy.

Follow the policy exactly.
Do not invent offers or policy rules.
Mention the recommended action and its supporting policy.
If the subscriber is not High risk, recommend monitoring.
"""

    # Reset mock LLM call counter for a reproducible run
    mock_llm.reset()

    results = []

    for _, row in merged_df.iterrows():

        subscriber_id = row["subscriber_id"]
        probability = float(row["churn_probability"])
        risk_band = get_risk_band(probability)

        tenure = int(row["tenure_months"])
        failed_recharges = int(row["n_failed_6m"])

        user_message = f"""
subscriber_id: {subscriber_id}
risk_band: {risk_band}
tenure_months: {tenure}
failed_recharges_6m: {failed_recharges}
revenue_at_risk_inr: {float(row['revenue_at_risk_inr']):.2f}
segment_name: {row['segment_name']}

POLICY CONTEXT:

[retention_offers_policy.txt]
{policy_text}
"""

        brief = call_mock_llm(system_prompt, user_message)

        result = {
            "subscriber_id": subscriber_id,
            "churn_probability": round(probability, 4),
            "risk_band": risk_band,
            "tenure_months": tenure,
            "failed_recharges_6m": failed_recharges,
            "revenue_at_risk_inr": round(
                float(row["revenue_at_risk_inr"]), 2
            ),
            "segment_name": row["segment_name"],
            "retention_brief": brief,
            "status": "success"
        }

        results.append(result)

        print(
            f"{subscriber_id} | {risk_band} risk | "
            f"Failed recharges: {failed_recharges}"
        )

    # Save one JSON object per line
    with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result) + "\n")

    print("\n========== RETENTION BRIEF SUMMARY ==========")
    print("Total subscribers:", len(results))
    print(
        "High risk:",
        sum(r["risk_band"] == "High" for r in results)
    )
    print(
        "Medium risk:",
        sum(r["risk_band"] == "Medium" for r in results)
    )
    print(
        "Low risk:",
        sum(r["risk_band"] == "Low" for r in results)
    )
    print("Saved:", OUTPUT_PATH)


if __name__ == "__main__":
    main()
