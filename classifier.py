"""Claude-powered feedback classifier: sentiment, topic, urgency.

Uses the Anthropic Messages API and asks for strict JSON. Output is
validated against fixed label sets, so a malformed or off-taxonomy reply
never silently corrupts results. Text should be PII-redacted first
(see cleaner.py).
"""
import json
import os
import re
import time

SENTIMENTS = ["positive", "neutral", "negative"]
TOPICS = ["billing", "product_quality", "delivery", "customer_service",
          "app_bug", "pricing", "other"]
URGENCIES = ["low", "medium", "high"]

DEFAULT_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

SYSTEM_PROMPT = f"""You classify customer feedback for a business.
Return ONLY a JSON object with exactly these keys:
  "sentiment": one of {SENTIMENTS}
  "topic":     one of {TOPICS}
  "urgency":   one of {URGENCIES}
  "reason":    one short sentence explaining your choice

Urgency guide:
  high   = customer is blocked, has lost money, or is threatening to leave now
  medium = a real problem that needs a response but is not blocking
  low    = praise, suggestions, or general comments

Text may contain placeholders like [EMAIL] or [PHONE]; ignore them.
Do not include any text outside the JSON object."""


def _get_client(api_key: str | None = None):
    import anthropic  # imported lazily so the rest of the project works without it
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("No API key. Set ANTHROPIC_API_KEY or pass api_key.")
    return anthropic.Anthropic(api_key=key)


def _parse_and_validate(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in reply: {raw[:80]!r}")
    data = json.loads(match.group(0))
    out = {
        "sentiment": str(data.get("sentiment", "")).lower().strip(),
        "topic": str(data.get("topic", "")).lower().strip(),
        "urgency": str(data.get("urgency", "")).lower().strip(),
        "reason": str(data.get("reason", "")).strip(),
    }
    if out["sentiment"] not in SENTIMENTS:
        raise ValueError(f"Bad sentiment: {out['sentiment']!r}")
    if out["topic"] not in TOPICS:
        out["topic"] = "other"
    if out["urgency"] not in URGENCIES:
        raise ValueError(f"Bad urgency: {out['urgency']!r}")
    return out


def classify_one(text: str, client=None, model: str = DEFAULT_MODEL,
                 retries: int = 3) -> dict:
    """Classify a single piece of feedback, retrying on API/parse errors."""
    client = client or _get_client()
    last_err = None
    for attempt in range(retries):
        try:
            resp = client.messages.create(
                model=model,
                max_tokens=200,
                temperature=0,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": text}],
            )
            return _parse_and_validate(resp.content[0].text)
        except Exception as err:  # noqa: BLE001 - retry on anything transient
            last_err = err
            time.sleep(1.5 * (attempt + 1))
    return {"sentiment": "neutral", "topic": "other", "urgency": "low",
            "reason": f"CLASSIFICATION_FAILED: {last_err}"}


def classify_many(texts, api_key: str | None = None, model: str = DEFAULT_MODEL,
                  progress_callback=None) -> list[dict]:
    client = _get_client(api_key)
    results = []
    for i, text in enumerate(texts):
        results.append(classify_one(text, client=client, model=model))
        if progress_callback:
            progress_callback(i + 1, len(texts))
    return results
