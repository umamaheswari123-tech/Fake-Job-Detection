# Job Offer Scam Checker

An end-to-end NLP + rules project that analyses a job or internship offer and gives a **clear verdict, the evidence behind it,
and what to do next**. It combines an ML model, context-aware scam-pattern detection, offline contact checks and an
information-completeness score into one consistent result, served through a **Streamlit app**, a **Flask REST API** and a
**CLI**, with SQLite history and user feedback.

## What the user sees
- **Verdict:** Likely legitimate / Suspicious / High risk / **Insufficient information** (never forced into fake-vs-real)
- **Four separate indicators:** scam risk (evidence-based), ML model score, information completeness, company / contact checks
- **What to do next:** concrete steps that depend on the evidence found
- **Evidence explorer:** the posting text with the suspicious phrases highlighted, why each matters, and the phrases that were
  deliberately *not* counted (for example "we never ask for a registration fee")
- **Verification links** (Google / LinkedIn searches) and a downloadable report; upload PDF / DOCX / TXT offer letters
- **Compare** two postings, **batch CSV** scanning (sortable, filterable, downloadable)

How the score is built is documented in [docs/SCORING_METHOD.md](docs/SCORING_METHOD.md).

```mermaid
flowchart LR
    A[Offer text / PDF / DOCX] --> B[Scam patterns<br/>context-aware rules]
    A --> C[ML model score<br/>TF-IDF + Linear SVM]
    A --> D[Contact & domain checks<br/>offline]
    A --> E[Information completeness]
    B --> F{Verdict engine<br/>one scoring function}
    C --> F
    D --> F
    E --> F
    F --> G[Verdict + evidence + next steps]
```

## Results (real data: EMSCAD, 16,066 postings after removing duplicates, 4.47 % fraud)

**ML model** (calibrated Linear SVM, TF-IDF 1-2 grams + engineered signals, F1-optimal threshold):

| Evaluation | Precision | Recall | F1 | PR-AUC |
|---|---|---|---|---|
| Random 80/20 hold-out (3,214 rows, 144 fraud) | 0.869 | 0.785 | 0.825 | 0.868 |
| **Unseen-company hold-out** (whole companies held out) | 0.883 | 0.576 | 0.698 | 0.815 |

The unseen-company number is the stricter, more honest one: EMSCAD contains many near-duplicate postings from the same
employers, so a random split lets a company's wording leak from train to test.

**Final verdicts** on the held-out test postings (one training run; reproduce with `python -m fakejob evaluate`):

| Dataset label | High risk | Suspicious | Insufficient info | Likely legitimate |
|---|---|---|---|---|
| Fraud (144) | 48.6 % | 30.6 % | 4.9 % | 16.0 % |
| Legitimate (3,070) | 0.1 % | 0.7 % | 1.9 % | 97.4 % |

"High risk + Suspicious" as an alert: precision 0.83, recall 0.79. "High risk" alone: precision 0.96, recall 0.49.
The explicit-evidence rules were refined after inspecting false alarms on these test postings, so treat the legitimate-row
numbers as slightly optimistic. On the training split, which I had not inspected, only 0.08 % of legitimate postings (10 of
12,278) carried any high-severity pattern.

## Quick start (Windows)
1. Install **Python 3.11** (3.12 also works).
2. Double-click **`setup.bat`** (creates `.venv`, installs packages, downloads NLTK data, runs the doctor).
3. Put `fake_job_postings.csv` (EMSCAD, Kaggle "Real / Fake Job Posting Prediction") into the **`data`** folder.
4. Double-click **`train.bat`** (several minutes; the first run builds a feature cache).
5. Double-click **`app.bat`** (web app) and/or **`api.bat`** (REST API on port 8000).
6. **`evaluate.bat`** shows how the final verdicts behave on the real held-out postings. **`doctor.bat`** diagnoses problems.
   **`test.bat`** runs the 149 tests.

No dataset yet? `python -m fakejob train --synthetic --quick` builds a **demo** model (its metrics are NOT real).

## Manual commands (any OS)
```bash
python -m venv .venv && .venv\Scripts\activate        # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m fakejob doctor
python -m fakejob train --data data/fake_job_postings.csv      # add --tune for a small grid search
python -m fakejob evaluate --data data/fake_job_postings.csv
python -m fakejob predict --title "Intern" --description "Registration fee Rs 1500 for internship certificate"
python -m fakejob app                                          # http://localhost:8501
python -m fakejob api                                          # http://127.0.0.1:8000
python -m pytest -q
```

## REST API
| Method | Path | Purpose |
|---|---|---|
| GET | `/health`, `/model/info`, `/stats` | status, model details, usage statistics |
| POST | `/predict` | full analysis of one posting (verdict, evidence, scam risk, completeness, company checks, next steps) |
| POST | `/predict/batch` | `{"jobs": [...]}`, up to 100 postings, compact analysis |
| POST | `/feedback` | tell the system whether a result was right |
| GET | `/history?limit=50` | recent analyses |

Fields: `title`, `company_name`, `company_profile`, `description`, `requirements`, `benefits`, `salary_range`, `telecommuting`,
`has_company_logo`, `has_questions`. Environment variables: `FJD_API_KEY`, `FJD_MODEL_DIR`, `FJD_DB_PATH`, `FJD_N_JOBS`, `FJD_RATE_LIMIT` (requests per minute per IP, default 120, 0 = off).

## Project structure
```
fakejob/   analysis (verdict engine) · patterns (context-aware rules) · contacts · schema · explain · docs (PDF/DOCX) · report
           features · preprocessing · train · evaluate · predict · db · api · doctor · config · __main__
app/       streamlit_app.py            tests/   pytest suite (149)        docs/   SCORING_METHOD, INTERVIEW_NOTES
*.bat      Windows helpers             Dockerfile, .github/workflows/ci.yml
```

## Security and robustness
- **Untrusted text is never rendered as markup.** Posting text is escaped before it reaches Streamlit markdown, so a posting cannot
  inject links, images, math or HTML into the page (`tests/test_security.py`, plus a hostile-posting UI test).
- **API:** optional API key (constant-time comparison), input validation and size limits, per-IP rate limit, JSON errors.
- **Database:** SQLite with parameterised queries only.
- **Privacy on a public deployment:** each visitor sees only their own checks in the History tab (totals are anonymous) and nobody can delete
  other people's history. The first 200 characters of each checked posting are stored on the server, so do not paste personal data.
  `app.bat` sets `FJD_SHARED_HISTORY=1` for single-user local use, which shows the full local history.
- **Hostile input** (100 000-character texts, repeated trigger words) is analysed in well under a second; this is tested.
- Only load model files you trained yourself: `joblib` model files can execute code when loaded.
- CI runs the tests on Ubuntu and Windows and a `ruff` lint job (not verified by me on GitHub's runners).

## Deploying
The model is small (about 1.3 MB). `models/` is git-ignored, so commit the model files explicitly:
`git add -f models/model.joblib models/metrics.json models/report.md models/model_comparison.csv models/top_features.csv models/errors.csv models/*.png`.
Pin your scikit-learn version in `requirements.txt` (`pip show scikit-learn`); a saved model only loads reliably with the same version.

## Known limitations
- **Generic name, specific purpose.** The name is descriptive; similar tools exist. What this project adds is the explainable,
  evidence-first verdict and the honest evaluation.
- **Text analysis only.** The app does not browse the internet: it cannot confirm a company exists, and a company is never shown
  as "verified". It gives search links instead. There is no LLM layer.
- **Dataset style.** EMSCAD (2012-2014, English) contains mostly templated "missing profile" fraud. In my check only 3 of 718
  fraudulent training postings mention a fee and none mention WhatsApp or Telegram. The fee / WhatsApp / OTP rules come from
  common real-world scam patterns; their **recall on real scams is not measured**, and the ML model has seen few such scams
  (it can even rate a posting with a registration fee as harmless), which is why explicit evidence outweighs the model score.
- **Missed scams.** About 16 % of the dataset's fraudulent test postings are rated "Likely legitimate"; recall on unseen
  companies is about 0.58. Memorised employer names appear among the model's top words.
- Scanned (image-only) PDFs are not read (no OCR). English only. "Likely legitimate" means "no indicators found", not "safe".
- Tested on Linux. An earlier version of setup, training and the web app was also run on a Windows laptop. The Docker image and
  the GitHub Actions workflow are included but have not been verified.
