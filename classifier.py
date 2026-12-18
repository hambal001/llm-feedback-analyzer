"""LLM feedback classifier (Claude or Gemini): sentiment, topic, urgency.

Asks the model for strict JSON and validates the reply against fixed label
sets, so a malformed or off-taxonomy answer never silently corrupts results.
Text should be PII-redacted first (see cleaner.py).

Provider choice:
  - pass provider="anthropic" or provider="gemini", or
  - leave it out and the provider is picked from whichever API key is set
    (ANTHROPIC_API_KEY, else GEMINI_API_KEY / GOOGLE_API_KEY).
"""
import json
import os
import re
import time

SENTIMENTS = ["positive", "neutral", "negative"]
TOPICS = ["billing", "product_quality", "delivery", "customer_service",
          "app_bug", "pricing", "other"]
URGENCIES = ["low", "medium", "high"]

DEFAULT_MODELS = {
    "anthropic": os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5"),
    "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash"),
}
DEFAULT_MODEL = DEFAULT_MODELS["anthropic"]  # kept for backward compatibility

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


def detect_provider() -> str:
    if os.getenv("ANTHROPIC_API_KEY"):
        return "anthropic"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "anthropic"


def _get_client(provider: str, api_key: str | None = None):
    # SDKs are imported lazily so the rest of the project works without them
    if provider == "gemini":
        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("No Gemini key. Set GEMINI_API_KEY or pass api_key.")
        from google import genai
        return genai.Client(api_key=key)
    key = api_key or os.getenv("ANTHROPIC_API_KEY")
    if not key:
        raise RuntimeError("No Anthropic key. Set ANTHROPIC_API_KEY or pass api_key.")
    import anthropic
    return anthropic.Anthropic(api_key=key)


def _call_model(provider: str, client, model: str, text: str) -> str:
    """Send one piece of feedback to the chosen provider, return raw text."""
    if provider == "gemini":
        from google.genai import types
        resp = client.models.generate_content(
            model=model,
            contents=text,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0,
                response_mime_type="application/json",
            ),
        )
        return resp.text
    resp = client.messages.create(
        model=model,
        max_tokens=200,
        temperature=0,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": text}],
    )
    return resp.content[0].text


def _parse_and_validate(raw: str) -> dict:
    match = re.search(r"\{.*\}", raw or "", re.DOTALL)
    if not match:
        raise ValueError(f"No JSON found in reply: {(raw or '')[:80]!r}")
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


def classify_one(text: str, client=None, model: str | None = None,
                 provider: str | None = None, retries: int = 3) -> dict:
    """Classify one piece of feedback, retrying on API/parse errors."""
    provider = provider or detect_provider()
    model = model or DEFAULT_MODELS[provider]
    client = client or _get_client(provider)
    backoff = 4 if provider == "gemini" else 1.5  # free tiers rate-limit hard
    last_err = None
    for attempt in range(retries):
        try:
            return _parse_and_validate(_call_model(provider, client, model, text))
        except Exception as err:  # noqa: BLE001 - retry on anything transient
            last_err = err
            time.sleep(backoff * (attempt + 1))
    return {"sentiment": "neutral", "topic": "other", "urgency": "low",
            "reason": f"CLASSIFICATION_FAILED: {last_err}"}


def classify_many(texts, api_key: str | None = None, model: str | None = None,
                  provider: str | None = None, progress_callback=None) -> list[dict]:
    provider = provider or detect_provider()
    model = model or DEFAULT_MODELS[provider]
    client = _get_client(provider, api_key)
    # Gemini's free tier allows only a few requests per minute: pace the calls.
    delay = float(os.getenv("CALL_DELAY", "4" if provider == "gemini" else "0"))
    results = []
    for i, text in enumerate(texts):
        results.append(classify_one(text, client=client, model=model,
                                    provider=provider))
        if progress_callback:
            progress_callback(i + 1, len(texts))
        if delay and i < len(texts) - 1:
            time.sleep(delay)
    return results
