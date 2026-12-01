# Master build prompt (the spec this project was built from)

**Goal:** Build the best portfolio-grade *Fake Job Posting Detection System* for a final-year CSE student targeting
Python Developer roles (secondary: ML/AI, Data Science). It must run reliably on a **Windows laptop**.

## Hard requirements
1. **Never crash / never overload the laptop** - single-process by default (`n_jobs=1`), capped TF-IDF vocabulary,
   input-size limits, chunked batch prediction, atomic file writes, every user-facing failure is a clear message.
2. **Windows-safe** - pathlib everywhere, UTF-8 file I/O, ASCII-only console output, no gunicorn (waitress instead), `.bat` helpers.
3. **Truthful** - no fake metrics. Synthetic demo data is always labelled; real metrics come only from the real dataset.
4. **Tested** - pytest for every module + API + CLI; GitHub Actions CI.

## Features
- Robust data loader (encoding fallback, validation, dedup, class-count guard) for the EMSCAD / Kaggle dataset
- NLP preprocessing: HTML/URL/email/phone/money normalisation, stop-words, lemmatisation
- Features: TF-IDF 1-2 grams + engineered signals + rule-based red-flag count
- 3 models + optional RF, stratified CV comparison, optional small grid-search tuning, F1-optimal threshold
- Reports: metrics.json, report.md, confusion matrix / PR / ROC plots, top features, error analysis (FP/FN)
- Explainability: red flags with evidence, highlighted suspicious phrases, top words, contact analysis, safety advice
- Reliability warnings: too-short text, non-English text, model/library version mismatch
- Flask REST API: predict, batch, history, stats, feedback, health, model info; optional API key; size limits; JSON errors
- Streamlit app: check (with highlighting + feedback), batch CSV, history & analytics, model report, help
- SQLite history + user feedback; CSV export
- CLI: `python -m fakejob doctor | train | predict | api | app`
- `doctor` command that diagnoses the environment (versions, NLTK data, dataset, model, write access)
- Docker + CI

## Quality bar
Small readable modules, type hints, docstrings, no global mutable state beyond cached loaders, deterministic seeds.
