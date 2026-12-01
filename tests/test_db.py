from fakejob import db

RES = {"label": "Fraudulent", "fraud_probability": 0.9, "risk_level": "High", "red_flags": [{"code": "urgency"}]}


def test_log_history_feedback_stats_clear(tmp_path):
    path = tmp_path / "t.db"
    pid = db.log_prediction({"title": "T", "description": "D"}, RES, path)
    assert db.add_feedback(pid, True, "ok", path) is True
    assert db.add_feedback(9999, True, "", path) is False
    h = db.get_history(10, path)
    assert len(h) == 1 and h[0]["user_feedback"] == 1
    s = db.get_stats(path)
    assert s["total_checked"] == 1 and s["fraudulent"] == 1 and s["feedback_marked_correct"] == 1.0
    db.clear_history(path)
    assert db.get_stats(path)["total_checked"] == 0
