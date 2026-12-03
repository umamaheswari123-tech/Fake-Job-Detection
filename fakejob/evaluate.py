"""`python -m fakejob evaluate` - how do the final verdicts behave on the real held-out test postings?

Re-creates the exact train/test split used by `train` (same seed, same de-duplication) and scores only the
held-out rows. Needs the real dataset and a model trained on it.
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import train_test_split

from . import config
from .data import TARGET, load_dataset
from .predict import FakeJobDetector

ORDER = ["HIGH_RISK", "SUSPICIOUS", "INSUFFICIENT", "LIKELY_LEGITIMATE"]


def summarise(labels, verdicts) -> dict:
    """labels: 1 = fraudulent in the dataset. Returns counts, row rates and alert-level precision / recall."""
    labels, verdicts = np.asarray(labels), np.asarray(verdicts)
    out = {"counts": {}, "rates": {}}
    for lab, name in ((1, "fraud"), (0, "legit")):
        mask = labels == lab
        n = int(mask.sum())
        out["counts"][name] = {v: int((verdicts[mask] == v).sum()) for v in ORDER} | {"total": n}
        out["rates"][name] = {v: (round(100 * out["counts"][name][v] / n, 1) if n else 0.0) for v in ORDER}
    for key, kinds in (("alert", {"HIGH_RISK", "SUSPICIOUS"}), ("high_only", {"HIGH_RISK"})):
        flagged = np.isin(verdicts, list(kinds))
        tp, fp = int((flagged & (labels == 1)).sum()), int((flagged & (labels == 0)).sum())
        fn = int((~flagged & (labels == 1)).sum())
        out[key] = {"tp": tp, "fp": fp, "fn": fn,
                    "precision": round(tp / (tp + fp), 3) if tp + fp else None,
                    "recall": round(tp / (tp + fn), 3) if tp + fn else None}
    return out


def format_summary(s: dict) -> str:
    lines = ["Final verdicts on the held-out test postings (row %):", "",
             f"{'':8s}" + "".join(f"{v:>20s}" for v in ORDER) + f"{'n':>8s}"]
    for name in ("fraud", "legit"):
        lines.append(f"{name:8s}" + "".join(f"{s['rates'][name][v]:>19.1f}%" for v in ORDER) + f"{s['counts'][name]['total']:>8d}")
    for key, title in (("alert", "HIGH RISK + SUSPICIOUS counted as an alert"), ("high_only", "HIGH RISK only")):
        k = s[key]
        lines.append(f"\n{title}: precision={k['precision']} recall={k['recall']} (TP={k['tp']}, FP={k['fp']}, FN={k['fn']})")
    lines.append("\nNote: 'fraud' rated LIKELY_LEGITIMATE are missed scams. EMSCAD fraud rarely uses fee/WhatsApp wording, "
                 "so the explicit-evidence rules are not validated by this dataset.")
    return "\n".join(lines)


def run(data=None) -> str:
    detector = FakeJobDetector()
    if detector.bundle.get("data_source") != "real":
        raise ValueError("The current model was not trained on the real dataset, so this evaluation would be meaningless. "
                         "Train first: python -m fakejob train --data data/fake_job_postings.csv")
    df = load_dataset(data or config.DATASET_PATH)
    y = df[TARGET].values
    _, test_idx = train_test_split(np.arange(len(df)), test_size=config.TEST_SIZE, stratify=y,
                                   random_state=config.RANDOM_STATE)
    test = df.iloc[test_idx].reset_index(drop=True)
    results = detector.predict_many(test.to_dict("records"))
    summary = summarise(test[TARGET].values, [r["verdict"] for r in results])
    text = format_summary(summary)
    (config.MODEL_DIR / "verdict_evaluation.txt").write_text(text, encoding="utf-8")
    return text
