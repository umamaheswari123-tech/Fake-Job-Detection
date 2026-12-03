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


def test_history_by_ids_only_returns_requested_rows(tmp_path):
    from fakejob import db
    path = tmp_path / "h.db"
    res = {"label": "Legitimate", "fraud_probability": 0.1, "risk_level": "Low", "red_flags": []}
    ids = [db.log_prediction({"title": f"job {i}", "description": f"secret text {i}"}, res, path) for i in range(4)]
    mine = db.get_history_by_ids([ids[1], ids[3]], db_path=path)
    assert [r["id"] for r in mine] == [ids[3], ids[1]]
    assert db.get_history_by_ids([], db_path=path) == []
    assert db.get_history_by_ids(["1; DROP TABLE predictions", None, True, 99999], db_path=path) == []
    assert len(db.get_history(10, path)) == 4        # nothing was damaged
