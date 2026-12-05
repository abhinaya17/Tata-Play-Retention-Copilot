"""Reliable chat-completion client for the offline mock and optional live API."""
from __future__ import annotations

import os
import time
from typing import Any

import mock_llm

BASE_DELAY = 0.05
RATE_LIMIT_RECOVERIES = 0
MODEL = "openai/gpt-4o-mini"
LIVE_URL = os.getenv("LLM_URL", "https://openrouter.ai/api/v1/chat/completions")


def reset_stats() -> None:
    """Reset per-run client counters, including recovered rate limits."""
    global RATE_LIMIT_RECOVERIES
    RATE_LIMIT_RECOVERIES = 0


def call_llm(messages: list[dict[str, str]], temperature: float = 0.0,
             max_tokens: int = 300) -> str:
    """Send messages to the configured chat API and return assistant text.

    Mock mode is the default and is fully offline. Live mode is opt-in via
    LLM_MODE=live and reads its bearer token from LLM_API_KEY.
    """
    payload: dict[str, Any] = {
        "model": MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    live = os.getenv("LLM_MODE", "mock").lower() == "live"
    if live:
        import requests
        api_key = os.getenv("LLM_API_KEY")
        if not api_key:
            raise RuntimeError("LLM_MODE=live requires LLM_API_KEY in the environment.")
        post = requests.post
        url = LIVE_URL
        token = api_key
    else:
        post = mock_llm.post
        url = mock_llm.URL
        token = os.getenv("LLM_API_KEY", "local-test")

    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    global RATE_LIMIT_RECOVERIES
    for retry_number in range(4):
        response = post(url, headers=headers, json=payload, timeout=30)
        if response.status_code == 200:
            body = response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                print("Warning: response was truncated because max_tokens was reached.")
            return choice["message"]["content"].strip()
        if response.status_code == 429:
            if retry_number == 3:
                raise RuntimeError("Chat API remained rate limited after 3 retries.")
            RATE_LIMIT_RECOVERIES += 1
            time.sleep(BASE_DELAY * (2 ** retry_number))
            continue
        if response.status_code in (400, 401, 404):
            raise RuntimeError(
                f"Chat API rejected the request (HTTP {response.status_code}): {response.text}"
            )
        raise RuntimeError(
            f"Unexpected chat API response (HTTP {response.status_code}): {response.text}"
        )
    raise RuntimeError("Chat API request failed unexpectedly.")
