"""Pydantic-validated ticket extraction with two correction attempts."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Literal

import pandas as pd
from pydantic import BaseModel, Field, ValidationError
from langchain_core.exceptions import OutputParserException
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from llm_client import call_llm
import mock_llm


class TicketRecord(BaseModel):
    """Schema for normalized ticket information."""
    subscriber_id: str | None = None
    category: Literal["billing", "signal", "plan_change", "cancellation", "other"]
    urgency: int = Field(ge=1, le=5)
    wants_refund: bool



def validation_demo() -> None:
    """Demonstrate Pydantic coercion and two schema validation failures."""
    base = {"subscriber_id": "TP00001", "category": "billing", "wants_refund": False}
    converted = TicketRecord.model_validate({**base, "urgency": "3"})
    print("urgency='3' converted to:", converted.urgency, type(converted.urgency).__name__)
    for label, payload in [("urgency=9", {**base, "urgency": 9}),
                           ('category="refund"', {**base, "urgency": 3, "category": "refund"})]:
        try:
            TicketRecord.model_validate(payload)
        except ValidationError as exc:
            first = exc.errors()[0]
            print(label, "ValidationError field:", ".".join(str(x) for x in first["loc"]),
                  "error type:", first["type"])


def _invoke(prompt_value):
    """Adapt a LangChain prompt value to the shared chat client."""
    messages = []
    for message in prompt_value.to_messages():
        role = "user" if message.type == "human" else message.type
        messages.append({"role": role, "content": message.content})
    return call_llm(messages, max_tokens=300)


def make_chain():
    """Build the required prompt -> model function -> Pydantic parser chain."""
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    prompt = ChatPromptTemplate.from_messages([
        ("system", "TICKET EXTRACTOR\nExtract the fields from the ticket. "
                   "Use category billing, signal, plan_change, cancellation or other. "
                   "Return only the structured object.\n{format_instructions}"),
        ("human", "{ticket_text}"),
    ]).partial(format_instructions=parser.get_format_instructions())
    return prompt | _invoke | parser


def main() -> None:
    """Extract all tickets in file order and preserve unresolved cases for review."""
    validation_demo()
    tickets = pd.read_csv(ROOT / "data/raw/tickets.csv").fillna("")
    output_path = ROOT / "outputs/ticket_extractions.jsonl"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    parser = PydanticOutputParser(pydantic_object=TicketRecord)
    chain = make_chain()
    mock_llm.reset()
    results = []
    first_attempt_failures = {"invalid_json": 0, "schema": 0}
    for ticket in tickets.itertuples(index=False):
        ticket_text = str(ticket.text)
        attempts = 1
        record = None
        status = "manual_review"
        messages = [
            {"role": "system", "content": "TICKET EXTRACTOR\n" + parser.get_format_instructions()},
            {"role": "user", "content": ticket_text},
        ]
        try:
            # The first attempt uses the required LangChain prompt/function/parser chain.
            record = chain.invoke({"ticket_text": ticket_text})
            status = "valid_first_attempt"
        except OutputParserException as exc:
            raw = exc.llm_output or ""
            try:
                json.loads(raw)
                first_attempt_failures["schema"] += 1
            except Exception:
                first_attempt_failures["invalid_json"] += 1
            messages.extend([
                {"role": "assistant", "content": raw},
                {"role": "user", "content": "VALIDATION ERROR: " + str(exc)},
            ])
            # Two additional attempts are allowed. Keep the failed assistant reply
            # and validation feedback in the conversation for the mock to repair.
            while attempts < 3:
                attempts += 1
                raw = call_llm(messages, max_tokens=300)
                try:
                    record = parser.parse(raw)
                    status = "valid_after_retry"
                    break
                except OutputParserException as retry_exc:
                    if attempts < 3:
                        messages.extend([
                            {"role": "assistant", "content": raw},
                            {"role": "user", "content": "VALIDATION ERROR: " + str(retry_exc)},
                        ])
        results.append({
            "ticket_id": ticket.ticket_id,
            "status": status,
            "attempts": attempts,
            "record": record.model_dump() if record else None,
        })
    with output_path.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, ensure_ascii=False) + "\n")
    print("first-attempt failures:", first_attempt_failures)
    print("valid first attempt:", sum(r["status"] == "valid_first_attempt" for r in results))
    print("valid after retry:", sum(r["status"] == "valid_after_retry" for r in results))
    print("manual review:", sum(r["status"] == "manual_review" for r in results))
    print("saved:", output_path.relative_to(ROOT))


if __name__ == "__main__":
    main()
