"""Keyword-rule baseline. The LLM has to beat this to justify its cost."""

POSITIVE = ["love", "great", "excellent", "thank", "thanks", "satisfied",
            "helpful", "fast", "quickly", "recommend", "nice", "fair",
            "fixed", "patient", "well packed", "on time", "good"]
NEGATIVE = ["charged twice", "crash", "fails", "failed", "poor", "tore",
            "rude", "wrong", "damaged", "cracked", "unacceptable", "annoying",
            "disappointing", "expensive", "extra fee", "debited", "slow",
            "cancel", "too long", "kept me on hold", "nobody", "outside in the rain"]

TOPIC_KEYWORDS = {
    "billing": ["charged", "refund", "invoice", "fee", "debited", "payment",
                "billing", "statement", "subscription"],
    "delivery": ["delivery", "deliver", "package", "parcel", "courier",
                 "rider", "shipping", "tracking", "packaging", "arrived"],
    "customer_service": ["agent", "support", "customer service", "call centre",
                         "complaint", "reply", "replied", "hold", "transferred"],
    "app_bug": ["app", "login", "crash", "error", "update", "logging me out"],
    "pricing": ["price", "prices", "expensive", "cheap", "cost", "value",
                "competitors"],
    "product_quality": ["quality", "fabric", "screen", "product", "works",
                        "device", "dark mode", "design"],
}

HIGH_URGENCY = ["urgent", "refund", "charged twice", "debited", "cannot",
                "can't", "unacceptable", "two weeks", "crash", "error 500",
                "fails", "need my money"]
MEDIUM_URGENCY = ["rude", "wrong", "damaged", "extra fee", "annoying",
                  "expensive", "cancel", "poor", "cracked", "transferred",
                  "outside", "late", "days"]


def _count(text: str, words) -> int:
    return sum(1 for w in words if w in text)


def classify_baseline(text: str) -> dict:
    t = text.lower()

    pos, neg = _count(t, POSITIVE), _count(t, NEGATIVE)
    sentiment = "positive" if pos > neg else "negative" if neg > pos else "neutral"

    scores = {topic: _count(t, kws) for topic, kws in TOPIC_KEYWORDS.items()}
    best_topic, best_score = max(scores.items(), key=lambda kv: kv[1])
    topic = best_topic if best_score > 0 else "other"

    if sentiment != "negative":
        urgency = "low"
    elif _count(t, HIGH_URGENCY) > 0:
        urgency = "high"
    elif _count(t, MEDIUM_URGENCY) > 0:
        urgency = "medium"
    else:
        urgency = "low"

    return {"sentiment": sentiment, "topic": topic, "urgency": urgency,
            "reason": "keyword rules"}


def classify_many_baseline(texts) -> list[dict]:
    return [classify_baseline(t) for t in texts]
