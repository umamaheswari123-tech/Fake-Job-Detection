from tests.conftest import LEGIT, SCAM


def test_scam_scores_higher_than_legit(detector):
    scam, legit = detector.predict_one(SCAM), detector.predict_one(LEGIT)
    assert scam["fraud_probability"] > legit["fraud_probability"]
    assert scam["label"] == "Fraudulent" and legit["label"] == "Legitimate"
    assert scam["risk_level"] in {"Medium", "High"} and legit["risk_level"] == "Low"


def test_result_structure(detector):
    res = detector.predict_one(SCAM)
    assert {"label", "fraud_probability", "risk_level", "rule_score", "red_flags", "top_words",
            "contacts", "advice", "warnings"} <= set(res)
    assert 0.0 <= res["fraud_probability"] <= 1.0 and res["red_flags"] and res["top_words"]
    assert res["contacts"]["free_email_addresses"]


def test_batch_matches_single_and_chunking(detector, monkeypatch):
    from fakejob import config
    monkeypatch.setattr(config, "BATCH_CHUNK", 2)
    batch = detector.predict_many([SCAM, LEGIT, SCAM, LEGIT, SCAM])
    assert [r["label"] for r in batch] == ["Fraudulent", "Legitimate"] * 2 + ["Fraudulent"]
    assert detector.predict_many([]) == []


def test_reliability_warnings(detector):
    assert detector.predict_one({"title": "Job", "description": "Apply now"})["warnings"]
    hindi = {"title": "नौकरी", "description": "यह एक बहुत अच्छी नौकरी है कृपया आवेदन करें " * 3}
    assert any("English" in w for w in detector.predict_one(hindi)["warnings"])


def test_missing_model_message(tmp_path):
    import pytest
    from fakejob.predict import FakeJobDetector
    with pytest.raises(FileNotFoundError, match="train"):
        FakeJobDetector(tmp_path / "none.joblib")


def test_corrupt_model_message(tmp_path):
    import pytest
    from fakejob.predict import FakeJobDetector, ModelLoadError
    bad = tmp_path / "bad.joblib"
    bad.write_bytes(b"not a model")
    with pytest.raises(ModelLoadError, match="retrain"):
        FakeJobDetector(bad)
