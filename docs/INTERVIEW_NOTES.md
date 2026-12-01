# Interview notes - Fake Job Detection

## 30-second pitch
"I built an end-to-end system that detects fraudulent job postings. Text is cleaned and lemmatised, converted to TF-IDF
and combined with a few engineered signals. I compared Logistic Regression, Naive Bayes and a calibrated Linear SVM with
stratified cross-validation, and tuned the decision threshold for F1 because only about 4.5 % of postings are fraud.
It is served through a Flask REST API and a Streamlit app, with SQLite history, user feedback, 50 pytest tests,
Docker and CI. I also evaluated generalisation to unseen companies, which gave a lower and more honest F1."

## Numbers (from my own training run on the real EMSCAD data)
- 16,066 postings after de-duplication, 4.47 % fraud; 3,214 test postings (144 fraud)
- Random split: precision 0.869, recall 0.785, F1 0.825, PR-AUC 0.868
- Unseen-company split: precision 0.883, recall 0.576, F1 0.698, PR-AUC 0.815
- Best CV model: calibrated Linear SVM (CV F1 0.808) vs Logistic Regression 0.789 and Naive Bayes 0.735
- Re-run `train.bat` after any change and update these numbers from what it prints.

## Likely questions
1. **Why not accuracy?** About 95 % of postings are legitimate; predicting "legit" always gives about 95 %. I use precision, recall, F1, PR-AUC.
2. **How did you handle imbalance?** Class weights plus a decision threshold tuned on out-of-fold probabilities (not on the test set).
3. **Data leakage?** The vectoriser lives inside the sklearn Pipeline (fitted on training folds only). EMSCAD also has near-duplicate postings from the same employer, so I added a group-aware split; F1 dropped from 0.825 to 0.698.
4. **Why is recall only about 0.58 on unseen companies?** The dataset's fraud is often templated per employer and the model partly learns those templates (even company names). Next steps: more diverse data, character n-grams, transformer embeddings.
5. **Are your red-flag rules accurate?** They explain general scam patterns. On EMSCAD almost none fire on the fraud class (0 of 718 mention WhatsApp/Telegram), so they are not validated by this dataset. I say so openly.
6. **Why a calibrated SVM?** Best CV F1; calibration gives usable probabilities for thresholding.
7. **How is it explainable?** Linear weights x TF-IDF give per-word impact; regex rules give human-readable evidence.
8. **API design?** Validation, size limits, optional API key, JSON error handlers, model loaded once, feedback endpoint.
9. **How do you keep it from crashing?** Single process by default, capped vocabulary, input and upload limits, atomic file writes, `doctor` command, tests for edge cases (empty, huge, non-English text).
10. **How would you improve it?** More data (multilingual, India-specific scams), DistilBERT, SHAP, drift monitoring and retraining from the feedback table.

## Resume bullets (use your own printed numbers)
- Built an end-to-end fake job posting detector (Python, scikit-learn, NLTK): TF-IDF + engineered features, compared 3 models with 5-fold stratified CV, tuned the threshold for the imbalanced fraud class (about 4.5 %), reaching **F1 = 0.825 (random split) / 0.698 (unseen-company split)**.
- Developed a Flask REST API (batch prediction, validation, API key, feedback, SQLite history) and a Streamlit app with red-flag explanations and error analysis.
- Wrote 50 pytest tests, Docker packaging and GitHub Actions CI (Ubuntu + Windows).
