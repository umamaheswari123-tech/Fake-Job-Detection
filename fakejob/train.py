"""Train, compare, (optionally) tune, calibrate the threshold, evaluate and save the classifier.

    python -m fakejob train --data data/fake_job_postings.csv
    python -m fakejob train --synthetic --quick        # fast demo (metrics are NOT real)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import time
from datetime import datetime, timezone
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, StratifiedGroupKFold, StratifiedKFold, cross_val_predict,
                                     cross_validate, train_test_split)
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler
from sklearn.svm import LinearSVC

from . import config
from .data import TARGET, generate_synthetic, load_dataset
from .explain import linear_weights
from .features import FEATURE_VERSION, NUMERIC_COLS, build_frame

RS = config.RANDOM_STATE


# ------------------------------------------------------------------ model building
def make_pipeline(estimator) -> Pipeline:
    features = ColumnTransformer([
        ("text", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_df=0.9, max_features=20_000,
                                 sublinear_tf=True), "clean_text"),
        ("num", MinMaxScaler(), NUMERIC_COLS),
    ])
    return Pipeline([("features", features), ("clf", estimator)])


def model_registry() -> dict:
    """key -> (display name, estimator factory, tuning grid)."""
    return {
        "lr": ("Logistic Regression",
               lambda: LogisticRegression(C=5.0, class_weight="balanced", max_iter=2000, random_state=RS),
               {"clf__C": [1.0, 5.0, 20.0]}),
        "nb": ("Naive Bayes", lambda: MultinomialNB(alpha=0.1), {"clf__alpha": [0.03, 0.1, 0.3, 1.0]}),
        "svm": ("Linear SVM (calibrated)",
                lambda: CalibratedClassifierCV(LinearSVC(C=0.5, class_weight="balanced", random_state=RS), cv=3),
                {"clf__estimator__C": [0.1, 0.5, 2.0]}),
        "rf": ("Random Forest",
               lambda: RandomForestClassifier(n_estimators=100, min_samples_leaf=2, class_weight="balanced_subsample",
                                              n_jobs=config.N_JOBS, random_state=RS),
               {"clf__max_depth": [None, 40]}),
    }


def best_threshold(y_true, proba) -> float:
    """Probability threshold that maximises F1 for the fraud class."""
    prec, rec, thr = precision_recall_curve(y_true, proba)
    if len(thr) == 0:
        return 0.5
    f1 = 2 * prec[:-1] * rec[:-1] / np.clip(prec[:-1] + rec[:-1], 1e-9, None)
    return float(thr[int(np.argmax(f1))])


def evaluate(y_true, proba, threshold) -> dict:
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": round(float(threshold), 4),
        "accuracy": round(accuracy_score(y_true, pred), 4),
        "precision": round(precision_score(y_true, pred, zero_division=0), 4),
        "recall": round(recall_score(y_true, pred, zero_division=0), 4),
        "f1": round(f1_score(y_true, pred, zero_division=0), 4),
        "roc_auc": round(roc_auc_score(y_true, proba), 4),
        "pr_auc": round(average_precision_score(y_true, proba), 4),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }


def bootstrap_ci(y_true, proba, threshold, n_boot: int = 1000, seed: int = RS) -> dict:
    """95% bootstrap confidence intervals for precision / recall / F1 (the fraud class is small, so say how sure we are)."""
    y_true = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    rng = np.random.default_rng(seed)
    vals = {"precision": [], "recall": [], "f1": []}
    n = len(y_true)
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        yt, yp = y_true[i], pred[i]
        tp = int(((yt == 1) & (yp == 1)).sum())
        fp = int(((yt == 0) & (yp == 1)).sum())
        fn = int(((yt == 1) & (yp == 0)).sum())
        if tp + fn == 0:
            continue
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn)
        vals["precision"].append(p)
        vals["recall"].append(r)
        vals["f1"].append(2 * p * r / (p + r) if p + r else 0.0)
    return {k: [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if v else [0.0, 0.0]
            for k, v in vals.items()}


def grouped_holdout(X, y, df, estimator, log=print) -> dict | None:
    """Honest generalisation check: hold out WHOLE companies.

    EMSCAD contains many near-duplicate postings from the same employer (often the same fraudster), so a random
    split can leak a company's wording from train into test and look better than reality. Here rows that share a
    company profile always stay on the same side of the split. Returns None if the data cannot support it.
    """
    try:
        profile = df["company_profile"].fillna("").astype(str).str.strip().str.slice(0, 200)
        groups = np.where(profile.eq(""), "row_" + df.index.astype(str), profile)
        if len(set(groups)) < 20 or int(np.sum(y)) < 20:
            return None
        sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS)
        tr, te = next(iter(sgkf.split(X, y, groups)))
        X_tr, X_te, y_tr, y_te = X.iloc[tr], X.iloc[te], y[tr], y[te]
        inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=RS + 1)
        oof = cross_val_predict(make_pipeline(clone(estimator)), X_tr, y_tr, cv=inner.split(X_tr, y_tr, groups[tr]),
                                method="predict_proba", n_jobs=config.N_JOBS)[:, 1]
        thr = best_threshold(y_tr, oof)
        fitted = make_pipeline(clone(estimator)).fit(X_tr, y_tr)
        proba = fitted.predict_proba(X_te)[:, 1]
        out = evaluate(y_te, proba, thr)
        out["ci95"] = bootstrap_ci(y_te, proba, thr)
        out["n_test"] = int(len(te))
        out["n_test_fraud"] = int(np.sum(y_te))
        return out
    except Exception as exc:  # an extra check must never break training
        log(f"[grouped] skipped ({type(exc).__name__}: {exc})")
        return None


# ------------------------------------------------------------------ helpers
def _atomic_dump(obj, path: Path) -> None:
    tmp = Path(str(path) + ".tmp")
    joblib.dump(obj, tmp)
    os.replace(tmp, path)


def _atomic_text(path: Path, text: str) -> None:
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _frame_with_cache(df, data_path, out_dir: Path, use_cache: bool, log) -> pd.DataFrame:
    """build_frame() is the slow step on 17k rows - cache it per dataset file (real data only)."""
    if not (use_cache and data_path):
        return build_frame(df)
    p = Path(data_path)
    stat = p.stat()
    key = hashlib.sha1(f"{p.resolve()}|{stat.st_size}|{stat.st_mtime_ns}|{FEATURE_VERSION}|{len(df)}".encode()).hexdigest()[:16]
    cache = out_dir / ".cache" / f"frame_{key}.joblib"
    if cache.exists():
        try:
            frame = joblib.load(cache)
            if len(frame) == len(df):
                log("[cache] Re-using processed features (delete models/.cache to rebuild).")
                return frame
        except Exception:
            pass
    frame = build_frame(df)
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        _atomic_dump(frame, cache)
    except OSError:
        pass
    return frame


def _plots(y_test, proba, threshold, out_dir: Path) -> None:
    pred = (proba >= threshold).astype(int)
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4, 3.5))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], ["Legit", "Fake"])
    ax.set_yticks([0, 1], ["Legit", "Fake"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, str(v), ha="center", va="center")
    ax.set_title("Confusion matrix (test set)")
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    prec, rec, _ = precision_recall_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot(rec, prec)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-Recall curve")
    fig.tight_layout()
    fig.savefig(out_dir / "pr_curve.png", dpi=130)
    plt.close(fig)

    fpr, tpr, _ = roc_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(4.5, 3.5))
    ax.plot(fpr, tpr)
    ax.plot([0, 1], [0, 1], linestyle="--")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    fig.tight_layout()
    fig.savefig(out_dir / "roc_curve.png", dpi=130)
    plt.close(fig)


def _top_features(pipe: Pipeline, out_dir: Path, k: int = 25) -> None:
    weights = linear_weights(pipe.named_steps["clf"])
    if weights is None:
        return
    names = pipe.named_steps["features"].get_feature_names_out()
    order = np.argsort(weights)
    rows = [("fake", names[i], float(weights[i])) for i in order[::-1][:k]]
    rows += [("legit", names[i], float(weights[i])) for i in order[:k]]
    pd.DataFrame(rows, columns=["pushes_towards", "feature", "weight"]).to_csv(
        out_dir / "top_features.csv", index=False, encoding="utf-8-sig")


def _error_analysis(df_test: pd.DataFrame, y_test, proba, threshold, out_dir: Path, k: int = 50) -> None:
    pred = (proba >= threshold).astype(int)
    d = pd.DataFrame({
        "title": df_test["title"].fillna("").astype(str).values,
        "snippet": df_test["description"].fillna("").astype(str).str.slice(0, 200).values,
        "actual": y_test, "predicted": pred, "fraud_probability": np.round(proba, 4),
    })
    d["error_type"] = np.where((d.actual == 0) & (d.predicted == 1), "false_positive",
                               np.where((d.actual == 1) & (d.predicted == 0), "false_negative", ""))
    err = d[d.error_type != ""].copy()
    err["confidence"] = (err.fraud_probability - threshold).abs()
    err = err.sort_values("confidence", ascending=False).head(k).drop(columns="confidence")
    err.to_csv(out_dir / "errors.csv", index=False, encoding="utf-8-sig")


def _write_report(out_dir: Path, summary: dict) -> None:
    m = summary["metrics"]
    cm = m["confusion_matrix"]
    lines = [f"# Training report", "",
             f"- Trained at: {summary['trained_at']}",
             f"- Data source: **{summary['data_source']}** ({summary['n_rows']} rows, fraud rate {summary['fraud_rate']:.2%})",
             f"- Train / test rows: {summary['n_train']} / {summary['n_test']}",
             f"- Selected model: **{summary['model_name']}**" + (f" (tuned: {summary['best_params']})" if summary.get("best_params") else ""),
             f"- Decision threshold (F1-optimal on out-of-fold predictions): {m['threshold']}", ""]
    if summary["data_source"] == "synthetic":
        lines += ["> WARNING: trained on SYNTHETIC demo data. These numbers are NOT real results - do not put them on a resume.", ""]
    lines += ["## Held-out test metrics (fraud = positive class)", "",
              "| precision | recall | F1 | ROC-AUC | PR-AUC | accuracy |", "|---|---|---|---|---|---|",
              f"| {m['precision']} | {m['recall']} | {m['f1']} | {m['roc_auc']} | {m['pr_auc']} | {m['accuracy']} |", "",
              f"Confusion matrix: TN={cm['tn']} FP={cm['fp']} FN={cm['fn']} TP={cm['tp']}", "",
              "95% bootstrap confidence intervals (test set): " + ", ".join(
                  f"{k} {lo}-{hi}" for k, (lo, hi) in m.get("ci95", {}).items()), "",
              ] + ([
                  "## Unseen-company check (group-aware hold-out) - the stricter number", "",
                  "Whole companies are held out, so a scammer's repeated wording cannot leak from train to test.", "",
                  "| precision | recall | F1 | ROC-AUC | PR-AUC |", "|---|---|---|---|---|",
                  f"| {summary['grouped_holdout']['precision']} | {summary['grouped_holdout']['recall']} | "
                  f"{summary['grouped_holdout']['f1']} | {summary['grouped_holdout']['roc_auc']} | {summary['grouped_holdout']['pr_auc']} |", "",
                  f"Test fraud postings in this check: {summary['grouped_holdout']['n_test_fraud']} "
                  "(small, so expect wide uncertainty). Postings with an empty company profile are not grouped.", "",
              ] if summary.get("grouped_holdout") else []) + [
              "## Cross-validation comparison (training set)", "",
              "| model | F1 | precision | recall | ROC-AUC |", "|---|---|---|---|---|"]
    for r in summary["cv_comparison"]:
        lines.append(f"| {r['model']} | {r['f1']} | {r['precision']} | {r['recall']} | {r['roc_auc']} |")
    lines += ["", "Files: model.joblib, metrics.json, model_comparison.csv, top_features.csv, errors.csv, "
                  "confusion_matrix.png, pr_curve.png, roc_curve.png"]
    _atomic_text(out_dir / "report.md", "\n".join(lines))


# ------------------------------------------------------------------ main entry
def run(data=None, synthetic: bool = False, n_synthetic: int = 4000, models=("lr", "nb", "svm"),
        out_dir=None, tune: bool = False, folds: int = 5, use_cache: bool = True, verbose: bool = True) -> dict:
    t0 = time.time()
    out_dir = Path(out_dir or config.MODEL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    log = print if verbose else (lambda *a, **k: None)
    registry = model_registry()
    unknown = [m for m in models if m not in registry]
    if unknown:
        raise ValueError(f"Unknown model key(s) {unknown}. Choose from {list(registry)}.")

    data_path = None
    if synthetic:
        df, source = generate_synthetic(n_synthetic), "synthetic"
        log(f"[data] Using SYNTHETIC data ({len(df)} rows) - metrics are for demo only, NOT real results.")
    else:
        data_path = data or config.DATASET_PATH
        df, source = load_dataset(data_path), "real"
        log(f"[data] Loaded {len(df)} real postings, fraud rate = {df[TARGET].mean():.2%}")

    log("[features] Cleaning text and building features (first run takes a while, later runs use a cache) ...")
    X = _frame_with_cache(df, data_path, out_dir, use_cache, log)
    y = df[TARGET].values
    idx_tr, idx_te = train_test_split(np.arange(len(df)), test_size=config.TEST_SIZE, stratify=y, random_state=RS)
    X_tr, X_te, y_tr, y_te = X.iloc[idx_tr], X.iloc[idx_te], y[idx_tr], y[idx_te]

    n_splits = int(min(folds, np.bincount(y_tr).min()))
    if n_splits < 2:
        raise ValueError("Too few fraud examples in the training split for cross-validation.")
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RS)
    scoring = {"f1": "f1", "precision": "precision", "recall": "recall", "roc_auc": "roc_auc"}

    comparison, factories = [], {}
    for key in models:
        name, factory, _grid = registry[key]
        try:
            res = cross_validate(make_pipeline(factory()), X_tr, y_tr, cv=cv, scoring=scoring, n_jobs=config.N_JOBS)
        except Exception as exc:  # one bad model must not kill the run
            log(f"[cv] {name}: SKIPPED ({type(exc).__name__}: {exc})")
            continue
        row = {"model": name, **{m: round(float(res[f"test_{m}"].mean()), 4) for m in scoring}}
        comparison.append(row)
        factories[name] = key
        log(f"[cv] {name:<26} F1={row['f1']:.3f}  P={row['precision']:.3f}  R={row['recall']:.3f}  AUC={row['roc_auc']:.3f}")
    if not comparison:
        raise RuntimeError("All candidate models failed during cross-validation.")
    comp_df = pd.DataFrame(comparison).sort_values("f1", ascending=False)
    comp_df.to_csv(out_dir / "model_comparison.csv", index=False, encoding="utf-8-sig")

    best_name = comp_df.iloc[0]["model"]
    best_key = factories[best_name]
    _n, factory, grid = registry[best_key]
    log(f"[select] Best model by CV F1: {best_name}")

    best_params = None
    estimator = factory()
    if tune:
        log("[tune] Small grid search on the selected model ...")
        gs = GridSearchCV(make_pipeline(factory()), grid, scoring="f1",
                          cv=StratifiedKFold(min(3, n_splits), shuffle=True, random_state=RS), n_jobs=config.N_JOBS)
        gs.fit(X_tr, y_tr)
        best_params = {k[len("clf__"):]: v for k, v in gs.best_params_.items()}
        estimator = factory().set_params(**best_params)
        log(f"[tune] Best parameters: {best_params}")

    oof = cross_val_predict(make_pipeline(estimator), X_tr, y_tr, cv=cv, method="predict_proba",
                            n_jobs=config.N_JOBS)[:, 1]
    threshold = best_threshold(y_tr, oof)
    log(f"[threshold] F1-optimal decision threshold = {threshold:.3f}")

    pipe = make_pipeline(estimator).fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    metrics = evaluate(y_te, proba, threshold)
    metrics["ci95"] = bootstrap_ci(y_te, proba, threshold)
    log(f"[test] precision={metrics['precision']} recall={metrics['recall']} f1={metrics['f1']} "
        f"roc_auc={metrics['roc_auc']} pr_auc={metrics['pr_auc']}")

    log("[grouped] Checking generalisation to UNSEEN companies (group-aware split) ...")
    grouped = grouped_holdout(X, y, df, estimator, log)
    if grouped:
        log(f"[grouped] precision={grouped['precision']} recall={grouped['recall']} f1={grouped['f1']} "
            f"pr_auc={grouped['pr_auc']}  (stricter than the random split above)")

    _plots(y_te, proba, threshold, out_dir)
    _top_features(pipe, out_dir)
    _error_analysis(df.iloc[idx_te], y_te, proba, threshold, out_dir)

    bundle = {
        "pipeline": pipe, "threshold": threshold, "model_name": best_name, "metrics": metrics,
        "data_source": source, "best_params": best_params, "n_rows": int(len(df)),
        "fraud_rate": float(y.mean()), "n_train": int(len(idx_tr)), "n_test": int(len(idx_te)),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__, "python_version": platform.python_version(),
        "feature_version": FEATURE_VERSION, "grouped_holdout": grouped,
    }
    _atomic_dump(bundle, out_dir / "model.joblib")
    summary = {k: v for k, v in bundle.items() if k != "pipeline"}
    summary["cv_comparison"] = comparison
    _atomic_text(out_dir / "metrics.json", json.dumps(summary, indent=2, default=str))
    _write_report(out_dir, summary)
    log(f"[done] Saved model + reports to {out_dir} in {time.time() - t0:.0f}s")
    return bundle


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--data", default=None, help="path to fake_job_postings.csv")
    p.add_argument("--synthetic", action="store_true", help="use generated demo data (metrics are NOT real)")
    p.add_argument("--n-synthetic", type=int, default=4000)
    p.add_argument("--models", default="lr,nb,svm", help="comma list from: lr,nb,svm,rf (rf is slower / heavier)")
    p.add_argument("--quick", action="store_true", help="fast mode: Logistic Regression only, 3-fold CV")
    p.add_argument("--tune", action="store_true", help="small grid search on the selected model")
    p.add_argument("--no-cache", action="store_true", help="do not cache processed features")
    p.add_argument("--out-dir", default=str(config.MODEL_DIR))


def run_from_args(a) -> None:
    models = ("lr",) if a.quick else tuple(m.strip() for m in a.models.split(",") if m.strip())
    run(a.data, a.synthetic, a.n_synthetic, models, a.out_dir, tune=a.tune, folds=3 if a.quick else 5,
        use_cache=not a.no_cache)


def main() -> None:
    p = argparse.ArgumentParser(description="Train the fake job posting classifier")
    add_arguments(p)
    run_from_args(p.parse_args())


if __name__ == "__main__":
    main()
