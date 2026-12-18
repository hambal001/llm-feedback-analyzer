"""Data-cleaning module for customer feedback.

Steps (in order):
  1. Normalise whitespace and drop empty / too-short feedback
  2. Redact PII (emails, phone numbers, long ID numbers) BEFORE any text
     is sent to an external API
  3. Remove duplicates (case / punctuation / whitespace-insensitive)
  4. Standardise messy category labels to a fixed taxonomy

Returns the cleaned DataFrame plus a before/after report.

CLI:  python cleaner.py sample_feedback.csv cleaned_feedback.csv
"""
import json
import re
import sys

import pandas as pd

MIN_LENGTH = 8  # characters; shorter feedback carries no usable signal

# ---- PII patterns (order matters: phones before generic long numbers) ----
EMAIL_RE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Nigerian mobile numbers: 0803 123 4567, +234 803 123 4567, 234-803-123-4567
PHONE_RE = re.compile(r"(?:\+?234[\s-]?|0)[789][01]\d[\s-]?\d{3}[\s-]?\d{4}")
# Any other run of 10+ digits (BVN, NIN, account numbers, card numbers)
LONG_ID_RE = re.compile(r"\b\d{10,19}\b")

# ---- Category standardisation ----
CATEGORY_MAP = {
    "billing": "billing", "bills": "billing", "payment": "billing",
    "payments": "billing", "invoice": "billing",
    "product": "product_quality", "product quality": "product_quality",
    "quality": "product_quality", "feature request": "product_quality",
    "delivery": "delivery", "shipping": "delivery",
    "customer service": "customer_service", "support": "customer_service",
    "call centre": "customer_service",
    "app bug": "app_bug", "bug": "app_bug", "app": "app_bug",
    "pricing": "pricing", "price": "pricing",
    "other": "other", "unknown": "other", "": "other",
}


def redact_pii(text: str):
    """Return (redacted_text, number_of_redactions)."""
    count = 0
    for pattern, token in (
        (EMAIL_RE, "[EMAIL]"),
        (PHONE_RE, "[PHONE]"),
        (LONG_ID_RE, "[ID_NUMBER]"),
    ):
        text, n = pattern.subn(token, text)
        count += n
    return text, count


def normalise_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


def dedupe_key(text: str) -> str:
    """Lowercase, strip punctuation and extra spaces for duplicate detection."""
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def standardise_category(value) -> str:
    key = "" if pd.isna(value) else str(value).strip().lower()
    return CATEGORY_MAP.get(key, "other")


def clean_feedback(df: pd.DataFrame, text_col: str = "feedback",
                   category_col: str = "category"):
    """Clean a feedback DataFrame. Returns (cleaned_df, report_dict)."""
    report = {"rows_before": len(df)}
    out = df.copy()

    # 1. whitespace + empties
    out[text_col] = out[text_col].fillna("").map(normalise_whitespace)
    too_short = out[text_col].str.len() < MIN_LENGTH
    report["dropped_empty_or_too_short"] = int(too_short.sum())
    out = out[~too_short]

    # 2. PII redaction
    redacted = out[text_col].map(redact_pii)
    out[text_col] = redacted.map(lambda r: r[0])
    report["pii_redactions"] = int(redacted.map(lambda r: r[1]).sum())

    # 3. duplicates (after redaction, so identical complaints with the same
    #    contact details collapse too)
    key = out[text_col].map(dedupe_key)
    dupes = key.duplicated()
    report["duplicates_removed"] = int(dupes.sum())
    out = out[~dupes]

    # 4. category standardisation
    if category_col in out.columns:
        before = out[category_col].fillna("").astype(str).str.strip()
        report["category_labels_before"] = int(before.nunique())
        out[category_col] = out[category_col].map(standardise_category)
        report["category_labels_after"] = int(out[category_col].nunique())

    out = out.reset_index(drop=True)
    report["rows_after"] = len(out)
    return out, report


def format_report(report: dict) -> str:
    lines = [
        "CLEANING REPORT",
        "---------------",
        f"Rows before:                 {report['rows_before']}",
        f"Dropped (empty/too short):   {report['dropped_empty_or_too_short']}",
        f"PII items redacted:          {report['pii_redactions']}",
        f"Duplicates removed:          {report['duplicates_removed']}",
    ]
    if "category_labels_before" in report:
        lines.append(
            f"Category labels:             {report['category_labels_before']}"
            f" -> {report['category_labels_after']}"
        )
    lines.append(f"Rows after:                  {report['rows_after']}")
    return "\n".join(lines)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("usage: python cleaner.py <input.csv> <output.csv>")
    raw = pd.read_csv(sys.argv[1])
    cleaned, rep = clean_feedback(raw)
    cleaned.to_csv(sys.argv[2], index=False)
    print(format_report(rep))
    with open("cleaning_report.json", "w") as f:
        json.dump(rep, f, indent=2)
    print(f"\nSaved {sys.argv[2]} and cleaning_report.json")
