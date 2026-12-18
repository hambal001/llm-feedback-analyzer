# LLM Feedback Analyzer

Turns messy free-text customer feedback into structured insight: **sentiment, topic and urgency**, using the Anthropic Claude API, with a data-cleaning pipeline in front and a keyword baseline to benchmark against.

## Pipeline

```
raw CSV -> cleaner.py -> classifier.py (Claude) or baseline.py -> Streamlit app / evaluate.py
```

| File | Role |
|---|---|
| `cleaner.py` | Drops empty/too-short rows, **redacts PII** (emails, Nigerian phone numbers, long ID numbers like BVN), removes duplicates, standardises messy category labels. Produces a before/after report. |
| `classifier.py` | Calls Claude with a strict-JSON prompt; validates every reply against fixed label sets; retries on failure. |
| `baseline.py` | Keyword-rule classifier. The LLM has to beat this to be worth its cost. |
| `evaluate.py` | Accuracy and macro-F1 for baseline vs Claude on labelled data. |
| `app.py` | Streamlit UI: upload, clean, classify, charts, urgent-items view, CSV download. |
| `sample_feedback.csv` | 36 synthetic labelled rows (includes duplicates, PII and messy labels on purpose). |

## Design decisions

- **PII is stripped before any text reaches the API** (data-protection by design, relevant to the NDPA).
- **Strict JSON plus validation**: off-taxonomy labels are caught instead of silently polluting results.
- **temperature=0** for repeatable classifications.
- **Baseline first**: gives an honest answer to "is the LLM actually better?".
- Failed classifications are flagged (`CLASSIFICATION_FAILED`) rather than hidden.

## Run it

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# set your key (Windows PowerShell: $env:ANTHROPIC_API_KEY="...")
export ANTHROPIC_API_KEY=your_key_here

python cleaner.py sample_feedback.csv cleaned_feedback.csv   # cleaning only
python evaluate.py                                           # baseline only
python evaluate.py --llm --verbose                           # baseline vs Claude
streamlit run app.py                                         # the app
```

The model defaults to `claude-sonnet-5-5`; override with `ANTHROPIC_MODEL`.

## Known limitations / next steps

- The sample set is small and synthetic; evaluate on real labelled data before trusting the numbers.
- Classification is one API call per row; batch it or use the Batch API for large volumes.
- Regex PII redaction misses names and addresses; a NER step would help.
- Add confidence scores and route low-confidence rows to human review.
