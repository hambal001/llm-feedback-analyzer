"""Evaluate the keyword baseline (and optionally Claude) on labelled data.

Usage:
  python evaluate.py                 # baseline only, no API key needed
  python evaluate.py --llm           # baseline vs Claude (needs ANTHROPIC_API_KEY)

Input is sample_feedback.csv, which has ground-truth columns:
true_sentiment, true_topic, true_urgency. Data is cleaned first, so the
evaluation reflects what the classifiers actually see in production.
"""
import argparse

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, f1_score

from baseline import classify_many_baseline
from cleaner import clean_feedback

TASKS = [("sentiment", "true_sentiment"),
         ("topic", "true_topic"),
         ("urgency", "true_urgency")]


def score(name: str, preds: list[dict], df: pd.DataFrame, verbose: bool):
    print(f"\n=== {name} ===")
    rows = []
    for key, truth_col in TASKS:
        y_true = df[truth_col].tolist()
        y_pred = [p[key] for p in preds]
        acc = accuracy_score(y_true, y_pred)
        f1 = f1_score(y_true, y_pred, average="macro", zero_division=0)
        rows.append((key, acc, f1))
        print(f"{key:<10} accuracy={acc:.2f}  macro-F1={f1:.2f}")
        if verbose:
            print(classification_report(y_true, y_pred, zero_division=0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="sample_feedback.csv")
    ap.add_argument("--llm", action="store_true", help="also evaluate the LLM")
    ap.add_argument("--provider", choices=["anthropic", "gemini"],
                    help="LLM provider (default: whichever API key is set)")
    ap.add_argument("--verbose", action="store_true",
                    help="print per-class precision/recall")
    args = ap.parse_args()

    raw = pd.read_csv(args.data)
    df, report = clean_feedback(raw)
    print(f"Evaluating on {len(df)} cleaned rows "
          f"({report['duplicates_removed']} duplicates and "
          f"{report['dropped_empty_or_too_short']} empty rows removed).")

    texts = df["feedback"].tolist()
    score("Keyword baseline", classify_many_baseline(texts), df, args.verbose)

    if args.llm:
        from classifier import classify_many
        preds = classify_many(texts, provider=args.provider,
            progress_callback=lambda i, n: print(
                f"\rLLM: {i}/{n}", end="", flush=True))
        print()
        score("LLM", preds, df, args.verbose)

        out = df.copy()
        for key, _ in TASKS:
            out[f"pred_{key}"] = [p[key] for p in preds]
        out["pred_reason"] = [p["reason"] for p in preds]
        out.to_csv("llm_predictions.csv", index=False)
        wrong = out[(out["pred_sentiment"] != out["true_sentiment"]) |
                    (out["pred_topic"] != out["true_topic"]) |
                    (out["pred_urgency"] != out["true_urgency"])]
        print(f"\nSaved llm_predictions.csv. {len(wrong)} rows have at least "
              "one wrong label; read them to find failure patterns.")


if __name__ == "__main__":
    main()
