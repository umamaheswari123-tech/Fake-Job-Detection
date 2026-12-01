# Interview notes - Fake Job Detection

## 30-second pitch
"I built an end-to-end system that detects fraudulent job postings. Text is cleaned and lemmatised, converted to TF-IDF
and combined with a few engineered signals. I compared Logistic Regression, Naive Bayes and a calibrated Linear SVM with
stratified cross-validation, and tuned the decision threshold for F1 because only about 4.5 % of postings are fraud.
It is served through a Flask REST API and a Streamlit app, with SQLite history, user feedback, pytest tests,
Docker and CI. I also evaluated generalisation to unseen companies, which gave a lower and more honest F1."

## My numbers (from my own training run)
- 16,066 postings after de-duplication, 4.47 % fraud; 12,852 train / 3,214 test (144 fraud)
- Random split: precision 0.869, recall 0.785, F1 0.825, PR-AUC 0.868
- Unseen-company split: precision 0.883, recall 0.576, F1 0.698, PR-AUC 0.815
- Cross-validation F1: Linear SVM 0.808 (selected), Logistic Regression 0.789, Naive Bayes 0.735
- Decision threshold tuned to 0.372 on out-of-fold predictions (not on the test set)

## Likely questions
1. **Why not accuracy?** About 95 % of postings are legitimate; predicting "legit" always gives about 95 %. I use precision, recall, F1 and PR-AUC.
2. **How did you handle imbalance?** Class weights plus a decision threshold tuned on out-of-fold probabilities.
3. **Data leakage?** The vectoriser lives inside the sklearn Pipeline (fitted on training folds only). EMSCAD also has near-duplicate postings from the same employer, so I added a group-aware split; F1 dropped from 0.825 to 0.698.
4. **Why is recall only about 0.58 on unseen companies?** The dataset's fraud is often templated per employer and the model partly learns those templates (even company names). Next steps: more diverse data, character n-grams, transformer embeddings.
5. **Are your red-flag rules accurate?** They explain general scam patterns. On EMSCAD almost none fire on the fraud class (none of the 718 fraudulent postings mention WhatsApp/Telegram), so they are not validated by this dataset. I say so openly.
6. **Why a calibrated SVM?** Best cross-validation F1; calibration gives usable probabilities for thresholding.
7. **How is it explainable?** Linear weights x TF-IDF give per-word impact; regex rules give human-readable evidence.
8. **API design?** Validation, size limits, optional API key, JSON error handlers, model loaded once, feedback endpoint.
9. **How do you keep it from crashing?** Single process by default, capped vocabulary, input and upload limits, atomic file writes, a `doctor` command, tests for edge cases (empty, huge, non-English text).
10. **How would you improve it?** More data (multilingual, India-specific scams), DistilBERT, SHAP, drift monitoring and retraining from the feedback table.

## Resume bullets
- Built an end-to-end fake job posting detector (Python, scikit-learn, NLTK): TF-IDF + engineered features, compared 3 models with 5-fold stratified CV and tuned the threshold for the imbalanced fraud class (about 4.5 %), reaching F1 = 0.825 on a random hold-out and 0.698 on an unseen-company hold-out.
- Developed a Flask REST API (batch prediction, validation, API key, feedback, SQLite history) and a Streamlit app with red-flag explanations and error analysis.
- Wrote pytest unit/API tests, Docker packaging and a GitHub Actions CI workflow.