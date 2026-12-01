import json

import pytest

from fakejob import train


def test_artifacts_created(model_dir):
    for name in ("model.joblib", "metrics.json", "report.md", "model_comparison.csv", "errors.csv",
                 "top_features.csv", "confusion_matrix.png", "pr_curve.png", "roc_curve.png"):
        assert (model_dir / name).exists(), name
    info = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    assert info["data_source"] == "synthetic" and 0 < info["threshold"] < 1
    assert "NOT real" in (model_dir / "report.md").read_text(encoding="utf-8")
    assert not list(model_dir.glob("*.tmp"))


def test_unknown_model_key_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown model"):
        train.run(synthetic=True, n_synthetic=300, models=("zzz",), out_dir=tmp_path, verbose=False)


def test_best_threshold_edge_cases():
    assert train.best_threshold([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) > 0.2
    assert isinstance(train.best_threshold([0, 0], [0.1, 0.2]), float)  # degenerate input must not raise


def test_svm_and_nb_models_work(tmp_path):
    b = train.run(synthetic=True, n_synthetic=800, models=("nb", "svm"), out_dir=tmp_path, folds=3, verbose=False)
    assert b["model_name"] in {"Naive Bayes", "Linear SVM (calibrated)"}


def test_grouped_holdout_runs_and_handles_tiny_data():
    from sklearn.linear_model import LogisticRegression

    from fakejob.data import generate_synthetic
    from fakejob.features import build_frame

    quiet = lambda *a, **k: None  # noqa: E731
    df = generate_synthetic(1500)
    res = train.grouped_holdout(build_frame(df), df["fraudulent"].values, df,
                                LogisticRegression(max_iter=500, class_weight="balanced"), log=quiet)
    assert res is None or {"precision", "recall", "f1", "ci95", "n_test_fraud"} <= set(res)
    tiny = df.head(10).reset_index(drop=True)
    assert train.grouped_holdout(build_frame(tiny), tiny["fraudulent"].values, tiny, LogisticRegression(),
                                 log=quiet) is None
