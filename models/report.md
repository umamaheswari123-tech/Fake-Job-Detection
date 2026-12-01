# Training report

- Trained at: 2026-12-01T03:01:00+00:00
- Data source: **real** (16066 rows, fraud rate 4.47%)
- Train / test rows: 12852 / 3214
- Selected model: **Linear SVM (calibrated)**
- Decision threshold (F1-optimal on out-of-fold predictions): 0.3721

## Held-out test metrics (fraud = positive class)

| precision | recall | F1 | ROC-AUC | PR-AUC | accuracy |
|---|---|---|---|---|---|
| 0.8692 | 0.7847 | 0.8248 | 0.9783 | 0.868 | 0.9851 |

Confusion matrix: TN=3053 FP=17 FN=31 TP=113

95% bootstrap confidence intervals (test set): precision 0.808-0.9292, recall 0.7105-0.8494, f1 0.772-0.8741

## Unseen-company check (group-aware hold-out) - the stricter number

Whole companies are held out, so a scammer's repeated wording cannot leak from train to test.

| precision | recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|
| 0.883 | 0.5764 | 0.6975 | 0.9709 | 0.8151 |

Test fraud postings in this check: 144 (small, so expect wide uncertainty). Postings with an empty company profile are not grouped.

## Cross-validation comparison (training set)

| model | F1 | precision | recall | ROC-AUC |
|---|---|---|---|---|
| Logistic Regression | 0.7891 | 0.7256 | 0.8659 | 0.9898 |
| Naive Bayes | 0.7353 | 0.82 | 0.6673 | 0.9779 |
| Linear SVM (calibrated) | 0.808 | 0.8898 | 0.7404 | 0.9898 |

Files: model.joblib, metrics.json, model_comparison.csv, top_features.csv, errors.csv, confusion_matrix.png, pr_curve.png, roc_curve.png