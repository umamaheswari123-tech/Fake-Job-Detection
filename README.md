# Fake Job Posting Detection System

An end-to-end NLP project that scores job postings as **legitimate or fraudulent**, explains *why* (red flags with
evidence, influential words, contact analysis, safety advice), and serves results through a **Streamlit web app**,
a **Flask REST API** and a **CLI**, with SQLite history and user feedback.

## Results (real data)

Measured on a public GitHub copy of the EMSCAD / Kaggle *"Real / Fake Job Posting Prediction"* file: 17,880 postings,
866 fraudulent. After removing duplicate postings: **16,066 rows, 4.47 % fraud**. Model: calibrated Linear SVM
(TF-IDF 1-2 grams + engineered signals), F1-optimal threshold chosen on out-of-fold predictions.

| Evaluation | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Random 80/20 hold-out (3,214 rows, 144 fraud) | 0.869 | 0.785 | 0.825 | 0.868 |
| **Unseen-company hold-out** (whole companies held out) | 0.883 | 0.576 | 0.698 | 0.815 |

The unseen-company number is the stricter, more honest one: EMSCAD contains many near-duplicate postings from the
same employers, so a random split lets a company's wording leak from train to test. These numbers come from my own
training run (`train.bat`) and can differ slightly with other library versions.

## Features
- **Robust data loader** - encoding fallback, validation, de-duplication, class-count guard
- **NLP preprocessing** - HTML / URL / e-mail / phone / money normalisation, stop-words, lemmatisation (works offline)
- **Models** - Logistic Regression, Naive Bayes, calibrated Linear SVM (+ optional Random Forest), 5-fold stratified CV,
  optional grid-search (`--tune`), F1-optimal decision threshold
- **Reports** - `report.md`, `metrics.json`, confusion matrix / PR / ROC plots, top features, error analysis (FP/FN),
  bootstrap confidence intervals, unseen-company check
- **Explainability** - red flags with evidence (fees, bank details, WhatsApp/Telegram, free e-mail, URL shorteners,
  crypto, unrealistic pay ...), highlighted phrases, top words, contact analysis, safety advice
- **Reliability warnings** - too little text, non-English text, library-version mismatch
- **REST API** - `/predict`, `/predict/batch`, `/feedback`, `/history`, `/stats`, `/health`, `/model/info`;
  optional API key (`FJD_API_KEY`), size limits, JSON errors
- **Streamlit app** - check a posting (with feedback buttons), batch CSV, history & analytics, model report, help
- **Safety for your laptop** - single process by default, capped vocabulary, input limits, chunked batches, atomic file writes
- **`doctor` command** - diagnoses Python / packages / NLTK data / dataset / model / write access
- **Tests, Docker, CI** - 50 pytest tests; GitHub Actions on Ubuntu + Windows, Python 3.11 + 3.12

## Quick start (Windows)
1. Install **Python 3.11** (3.12 also works; very new Python versions may lack scikit-learn wheels).
2. Double-click **`setup.bat`** (creates `.venv`, installs packages, downloads NLTK data, runs the doctor).
3. Download `fake_job_postings.csv` from Kaggle ("Real / Fake Job Posting Prediction") into the **`data`** folder.
4. Double-click **`train.bat`** (about 11 minutes on my laptop; the first run builds a feature cache, later runs are faster).
5. Double-click **`app.bat`** (web app) and/or **`api.bat`** (REST API on port 8000).
6. Something wrong? Double-click **`doctor.bat`**. Run the tests with **`test.bat`**.

No dataset yet? `python -m fakejob train --synthetic --quick` builds a **demo** model (metrics are NOT real).

## Manual commands (any OS)
```bash
python -m venv .venv && .venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m nltk.downloader stopwords wordnet
python -m fakejob doctor
python -m fakejob train --data data/fake_job_postings.csv      # add --tune for a small grid search
python -m fakejob predict --title "Data Entry" --description "Earn 5000 per week, pay a registration fee"
python -m fakejob app                                          # http://localhost:8501
python -m fakejob api                                          # http://127.0.0.1:8000
python -m pytest -q
```

## REST API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/model/info`, `/stats` | status, model details, usage statistics |
| POST | `/predict` | score one posting |
| POST | `/predict/batch` | `{"jobs": [...]}`, up to 100 postings |
| POST | `/feedback` | tell the system whether a prediction was right |
| GET | `/history?limit=50` | recent predictions |

```bash
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" ^
  -d "{\"title\":\"Online Typing Job\",\"description\":\"URGENT! Earn $3000 per week. Pay a refundable registration fee.\"}"
```
A ready-made Python client is in `examples/call_api.py`; `examples/sample_jobs.csv` works in the Batch tab.
Environment variables: `FJD_API_KEY`, `FJD_MODEL_DIR`, `FJD_DB_PATH`, `FJD_N_JOBS` (default 1 = lowest CPU/RAM).

## Project structure
```
fakejob/   config, data, preprocessing, features, rules, explain, train, predict, db, api, doctor, __main__
app/       streamlit_app.py
tests/     pytest suite        examples/  API client + sample CSV        docs/  build spec, interview notes
*.bat      Windows helpers     Dockerfile, .github/workflows/ci.yml
```

## Deploying
The trained model is small (about 1.3 MB). `models/` is git-ignored by default, so to deploy (e.g. Streamlit Community
Cloud) commit the files explicitly: `git add -f models/model.joblib models/metrics.json models/report.md models/*.png models/*.csv`.
A saved model only loads reliably with the same scikit-learn version, so pin your version
(`pip show scikit-learn`) in `requirements.txt` before deploying. Docker: see the header of `Dockerfile`.

## Known limitations (read before quoting this project)
- **Dataset style.** EMSCAD (2012-2014, English) contains mostly "missing profile / templated" fraud. In my check on the
  real file only 3 of 718 fraudulent postings mention a fee and none mention WhatsApp or Telegram. The keyword rules
  (fees, WhatsApp, free e-mail ...) come from common real-world scam patterns and are **not validated on EMSCAD**; the
  ML model has seen few such examples. Treat the rules as an explanation / safety layer, not as measured accuracy.
- **Memorised employers.** Some top "fake" words in the model are company names from the dataset. This is why the
  unseen-company number is lower than the random-split number.
- Recall on unseen companies is about 0.58: roughly 4 in 10 fraudulent postings are missed at the chosen threshold.
- English only. This is decision support: verify the employer yourself and never pay to get a job.
- Setup and training have been run on Linux and on a Windows laptop. The GitHub Actions workflow (Ubuntu + Windows) is included and runs after the first push.

