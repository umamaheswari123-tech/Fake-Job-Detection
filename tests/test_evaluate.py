import pytest

from fakejob.evaluate import ORDER, summarise


def test_summarise_counts_and_rates():
    labels = [1, 1, 1, 0, 0, 0, 0, 0]
    verdicts = ["HIGH_RISK", "SUSPICIOUS", "LIKELY_LEGITIMATE", "LIKELY_LEGITIMATE", "LIKELY_LEGITIMATE",
                "INSUFFICIENT", "SUSPICIOUS", "HIGH_RISK"]
    s = summarise(labels, verdicts)
    assert s["counts"]["fraud"]["total"] == 3 and s["counts"]["legit"]["total"] == 5
    assert s["counts"]["fraud"]["HIGH_RISK"] == 1 and s["counts"]["legit"]["INSUFFICIENT"] == 1
    assert s["alert"] == {"tp": 2, "fp": 2, "fn": 1, "precision": 0.5, "recall": 0.667}
    assert s["high_only"]["tp"] == 1 and s["high_only"]["fp"] == 1
    assert set(s["rates"]["fraud"]) == set(ORDER)


def test_summarise_handles_empty_classes():
    s = summarise([0, 0], ["LIKELY_LEGITIMATE", "LIKELY_LEGITIMATE"])
    assert s["alert"]["precision"] is None and s["alert"]["recall"] is None


def test_evaluate_refuses_synthetic_model(model_dir, monkeypatch):
    from fakejob import config, evaluate
    monkeypatch.setattr(config, "MODEL_PATH", model_dir / "model.joblib")
    with pytest.raises(ValueError, match="real dataset"):
        evaluate.run()
