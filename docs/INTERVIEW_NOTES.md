# Interview notes - Job Offer Scam Checker

## 30-second pitch
"I built Job Offer Scam Checker, an end-to-end tool for job and internship offers. A TF-IDF + Linear SVM model, trained on EMSCAD with an
honest evaluation, is only one of four independent layers: context-aware scam-pattern rules, offline contact checks and an
information-completeness score are the others. They feed one consistent verdict - Likely legitimate, Suspicious, High risk or
Insufficient information - with the evidence, the reasons and concrete next steps. It is served through Streamlit and a Flask
API, with SQLite history, user feedback, PDF/DOCX upload and 149 pytest tests."

## What is different from typical fake-job projects (say only what you can defend)
- The model is a standard approach (TF-IDF + linear SVM); I do not claim better accuracy than other projects.
- **Honest evaluation:** random split F1 0.825, but 0.698 when whole companies are held out, because EMSCAD has near-duplicate postings.
- **Consistent output by design:** one scoring function; the score, flags, verdict and advice come from the same factor list, and
  invariants are tested. Earlier prototypes showed "60 % risk" next to "no red flags"; that cannot happen now.
- **Context awareness:** "we never ask for a registration fee" is not flagged; "paid internship" is not a fee.
- **"Insufficient information"** instead of a false "low risk" for thin postings.
- **Evidence-first:** every flag shows the exact text, why it matters and what to do; ignored phrases are shown too.
- **Engineering:** REST API, tests including hostile-input timing tests, CI workflow, Docker, a `doctor` command.

## Numbers you may quote (from my training run - use YOUR printed numbers if they differ)
- 16,066 postings after de-duplication, 4.47 % fraud; 3,214 test postings (144 fraud)
- Model, random split: precision 0.869, recall 0.785, F1 0.825, PR-AUC 0.868
- Model, unseen-company split: precision 0.883, recall 0.576, F1 0.698, PR-AUC 0.815
- Final verdicts on the held-out test (`python -m fakejob evaluate`): fraud -> 48.6 % High risk, 30.6 % Suspicious, 16.0 % Likely
  legitimate; legitimate -> 0.1 % High risk, 0.7 % Suspicious, 97.4 % Likely legitimate

## Likely questions
1. **Why not accuracy?** About 95 % of postings are legitimate; I use precision, recall, F1, PR-AUC.
2. **How did you handle imbalance and leakage?** Class weights, a threshold tuned on out-of-fold predictions, the vectoriser inside the Pipeline, and a group-aware split by company.
3. **Why do you need rules if you have a model?** The model was trained on a dataset with almost no fee or WhatsApp scams (3 of 718 fraudulent training postings mention a fee), so it can miss them. Explicit, explainable evidence covers that gap.
4. **How do you know the rules work?** Honestly: their false-alarm rate on real legitimate postings is measured (0.08 % high-severity hits on 12,278 unseen training rows); their recall on real-world scams is not, because no public dataset I used contains them.
5. **How is the score computed?** Noisy-OR over distinct evidence families (high 0.60, medium 0.25, low 0.07) plus one capped ML factor; thresholds 0.60 and 0.24. Documented in docs/SCORING_METHOD.md.
6. **How do you avoid false positives from negation?** Clause-level negation, employer-pays and warning-sentence detection; ignored phrases are displayed. (I found "paid internship" and "weekly pay" false alarms by evaluating on real data and fixed them.)
7. **Why no live company verification or LLM?** It needs API keys and internet, can hallucinate, and a website that opens does not prove an employer is real. I chose honest offline checks plus search links, and I say so in the UI.
8. **What did testing find?** A quadratic slowdown on hostile inputs (35 s on 8,000 repeated words) which I fixed with bounded context windows; it is now covered by tests.
9. **How would you improve it?** Collect India-specific scam data to measure rule recall, add character n-grams or a transformer, drift monitoring, retraining from the feedback table.
10. **What security issues did you find?** In my own review I found that text from a posting could be rendered as a clickable markdown link or image inside the app. I reproduced it, escaped all untrusted text before rendering, and added tests (including a hostile-posting UI test). I also added an API rate limit and an API key check with constant-time comparison.
11. **Limitations?** Text analysis only, English only, about 16 % of the dataset's fraud rated Likely legitimate, rule recall unmeasured.

## Resume bullets (use your own printed numbers)
- Built an end-to-end job and internship scam checker (Python, scikit-learn, NLTK, Streamlit, Flask): TF-IDF + Linear SVM (F1 0.825 random split, 0.698 on unseen companies) combined with context-aware scam-pattern detection, offline contact checks and an information-completeness score into one explainable verdict.
- Designed a transparent scoring method (noisy-OR over evidence families) with negation handling and an "Insufficient information" outcome; on the held-out EMSCAD test postings only 0.1 % of legitimate postings were rated High risk.
- Delivered a REST API, PDF/DOCX upload, batch scanning and downloadable reports, backed by 149 pytest tests, Docker and CI (tests + lint).
