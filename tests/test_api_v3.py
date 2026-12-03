import pytest

from fakejob.api import create_app
from tests.conftest import LEGIT, SCAM


@pytest.fixture()
def client(detector, tmp_path):
    return create_app(detector, db_path=tmp_path / "t.db", api_key="").test_client()


def test_predict_returns_consistent_analysis(client):
    r = client.post("/predict", json={**SCAM, "company_name": "Quick Cash Ltd"})
    assert r.status_code == 200
    a = r.json["analysis"]
    assert a["verdict"] == "HIGH_RISK" and r.json["label"] == "Fraudulent" and r.json["risk_level"] == "High"
    assert a["scam_risk"]["factors"] and a["next_steps"] and a["limitations"]
    assert {f["code"] for f in r.json["red_flags"]} == {f["code"] for f in a["findings"]}   # one source of truth
    assert r.json["fraud_probability"] == r.json["model_score"]


def test_negated_fee_is_not_flagged_through_the_api(client):
    job = {"title": "Python Developer", "description": LEGIT["description"] + " We never ask candidates for any registration fee."}
    r = client.post("/predict", json=job)
    assert r.status_code == 200 and "advance_fee" not in {f["code"] for f in r.json["red_flags"]}


def test_thin_posting_is_insufficient_not_low(client):
    r = client.post("/predict", json={"title": "Developer", "description": "Good salary. Apply now."})
    assert r.json["verdict"] == "INSUFFICIENT" and r.json["risk_level"] == "Unknown"


def test_batch_is_compact_and_ordered(client):
    r = client.post("/predict/batch", json={"jobs": [SCAM, {"title": "Dev", "description": "Hiring now"}]})
    assert r.status_code == 200
    first, second = r.json["results"]
    assert first["verdict"] == "HIGH_RISK" and second["verdict"] == "INSUFFICIENT"
    assert "text" not in first["analysis"] and "spans" not in first["analysis"]


def test_company_name_must_be_a_string(client):
    assert client.post("/predict", json={**SCAM, "company_name": 5}).status_code == 400


def test_rate_limit_returns_429_and_exempts_health(detector, tmp_path):
    client = create_app(detector, db_path=tmp_path / "r.db", api_key="", rate_limit=3).test_client()
    codes = [client.post("/predict", json=SCAM).status_code for _ in range(5)]
    assert codes == [200, 200, 200, 429, 429]
    r = client.post("/predict", json=SCAM)
    assert r.status_code == 429 and "Retry-After" in r.headers and "Too many" in r.json["error"]
    assert client.get("/health").status_code == 200


def test_rate_limit_can_be_disabled(detector, tmp_path):
    client = create_app(detector, db_path=tmp_path / "r2.db", api_key="", rate_limit=0).test_client()
    assert all(client.post("/predict", json=SCAM).status_code == 200 for _ in range(6))
