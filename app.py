"""Streamlit app: upload feedback -> clean -> classify -> explore -> download.

Run:  streamlit run app.py
"""
import os

import pandas as pd
import streamlit as st

from baseline import classify_many_baseline
from cleaner import clean_feedback, format_report

st.set_page_config(page_title="LLM Feedback Analyzer", layout="wide")
st.title("LLM Feedback Analyzer")
st.caption("Clean, redact, and classify customer feedback by sentiment, "
           "topic and urgency, using Claude or a keyword baseline.")

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("Settings")
    engine = st.radio("Classifier",
                      ["Keyword baseline", "Claude (LLM)", "Gemini (LLM)"])
    api_key = ""
    provider = "gemini" if engine.startswith("Gemini") else "anthropic"
    if engine != "Keyword baseline":
        env_name = "GEMINI_API_KEY" if provider == "gemini" else "ANTHROPIC_API_KEY"
        label = "Gemini API key" if provider == "gemini" else "Anthropic API key"
        api_key = st.text_input(label, type="password",
                                value=os.getenv(env_name, ""))
        st.caption("Only PII-redacted text is sent to the API.")
    uploaded = st.file_uploader("Feedback CSV (needs a 'feedback' column)",
                                type="csv")
    use_sample = st.checkbox("Use sample data", value=uploaded is None)

if uploaded is not None and not use_sample:
    raw = pd.read_csv(uploaded)
elif use_sample:
    raw = pd.read_csv("sample_feedback.csv")
else:
    st.info("Upload a CSV or tick 'Use sample data'.")
    st.stop()

if "feedback" not in raw.columns:
    st.error("Your CSV needs a column named 'feedback'.")
    st.stop()

# ---------------- cleaning ----------------
cleaned, report = clean_feedback(raw)

st.subheader("1. Data cleaning")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Rows in", report["rows_before"])
c2.metric("Rows out", report["rows_after"])
c3.metric("Duplicates removed", report["duplicates_removed"])
c4.metric("PII items redacted", report["pii_redactions"])
with st.expander("Full cleaning report and cleaned data"):
    st.code(format_report(report))
    st.dataframe(cleaned, use_container_width=True)

# ---------------- classification ----------------
st.subheader("2. Classification")
if st.button("Run classification", type="primary"):
    texts = cleaned["feedback"].tolist()
    if engine == "Keyword baseline":
        preds = classify_many_baseline(texts)
    else:
        if not api_key:
            st.error("Enter your API key in the sidebar.")
            st.stop()
        from classifier import classify_many
        bar = st.progress(0.0, text="Classifying with the LLM...")
        preds = classify_many(
            texts, api_key=api_key, provider=provider,
            progress_callback=lambda i, n: bar.progress(i / n, text=f"{i}/{n}"))
        bar.empty()
    result = cleaned.copy()
    for key in ("sentiment", "topic", "urgency", "reason"):
        result[key] = [p[key] for p in preds]
    st.session_state["result"] = result

if "result" in st.session_state:
    result = st.session_state["result"]

    st.subheader("3. Insights")
    a, b, c = st.columns(3)
    a.markdown("**Sentiment**")
    a.bar_chart(result["sentiment"].value_counts())
    b.markdown("**Topic**")
    b.bar_chart(result["topic"].value_counts())
    c.markdown("**Urgency**")
    c.bar_chart(result["urgency"].value_counts())

    st.markdown("**High-urgency items, handle these first**")
    st.dataframe(result[result["urgency"] == "high"][
        ["feedback", "topic", "sentiment", "reason"]],
        use_container_width=True)

    st.markdown("**All results**")
    st.dataframe(result, use_container_width=True)
    st.download_button("Download results CSV",
                       result.to_csv(index=False).encode("utf-8"),
                       "classified_feedback.csv", "text/csv")
