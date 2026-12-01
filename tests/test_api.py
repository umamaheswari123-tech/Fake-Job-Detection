import pytest

from fakejob.api import create_app
from tests.conftest import LEGIT, SCAM


@pytest.fixture()
def client(detector, tmp_path):
    return create_app(detector, db_path=tmp_path / "t.db", api_key="").test_client()


def test_index_health_info(client):
    assert client.get("/").json["endpoints"]
    assert client.get("/health").json["status"] == "ok"
    assert "threshold" in client.get("/model/info").json


def test_predict_and_validation(client):
    r = client.post("/predict", json=SCAM)
    assert r.status_code == 200 and r.json["label"] == "Fraudulent" and "id" in r.json
    assert client.post("/predict", json={}).status_code == 400
    assert client.post("/predict", json={"title": 123}).status_code == 400
    assert client.post("/predict", json={"title": "x", "telecommuting": 5}).status_code == 400
    assert client.post("/predict", data="not json", content_type="text/plain").status_code == 400
    assert client.post("/predict", json={"description": "x" * 25_000}).status_code == 400


def test_batch_history_stats_feedback(client):
    r = client.post("/predict/batch", json={"jobs": [SCAM, LEGIT]})
    assert r.status_code == 200 and r.json["count"] == 2
    assert client.post("/predict/batch", json={"jobs": []}).status_code == 400
    assert client.post("/predict/batch", json={"jobs": [SCAM] * 101}).status_code == 400
    pid = r.json["results"][0]["id"]
    assert client.post("/feedback", json={"id": pid, "correct": True}).status_code == 200
    assert client.post("/feedback", json={"id": 99999, "correct": True}).status_code == 404
    assert client.post("/feedback", json={"id": "x", "correct": True}).status_code == 400
    assert client.post("/feedback", json={"id": pid, "correct": "yes"}).status_code == 400
    assert len(client.get("/history?limit=10").json) == 2
    s = client.get("/stats").json
    assert s["total_checked"] == 2 and s["fraudulent"] == 1 and s["feedback_count"] == 1


def test_errors_are_json(client):
    r = client.get("/nope")
    assert r.status_code == 404 and "error" in r.json
    assert client.put("/predict", json={}).status_code == 405


def test_body_size_limit(client):
    r = client.post("/predict", data=b"x" * (3 * 1024 * 1024), content_type="application/json")
    assert r.status_code == 413 and "error" in r.json


def test_api_key(detector, tmp_path):
    c = create_app(detector, db_path=tmp_path / "k.db", api_key="secret").test_client()
    assert c.get("/health").status_code == 200
    assert c.post("/predict", json=SCAM).status_code == 401
    assert c.post("/predict", json=SCAM, headers={"X-API-Key": "wrong"}).status_code == 401
    assert c.post("/predict", json=SCAM, headers={"X-API-Key": "secret"}).status_code == 200


def test_model_missing_gives_503(tmp_path, monkeypatch):
    from fakejob import config
    monkeypatch.setattr(config, "MODEL_PATH", tmp_path / "none.joblib")
    c = create_app(None, db_path=tmp_path / "m.db", api_key="").test_client()
    assert c.post("/predict", json=SCAM).status_code == 503
