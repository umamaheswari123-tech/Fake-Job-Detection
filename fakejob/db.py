"""SQLite prediction history + user feedback. One short-lived connection per call (thread-safe, no locks left open)."""
from __future__ import annotations

import contextlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

from . import config


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _conn(db_path=None):
    db_path = db_path or config.DB_PATH
    conn = sqlite3.connect(db_path, timeout=10)
    conn.row_factory = sqlite3.Row
    with contextlib.suppress(sqlite3.DatabaseError):
        conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, created_at TEXT NOT NULL, title TEXT, snippet TEXT,
        label TEXT NOT NULL, fraud_probability REAL NOT NULL, risk_level TEXT NOT NULL, flags_json TEXT)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT, prediction_id INTEGER NOT NULL, created_at TEXT NOT NULL,
        correct INTEGER NOT NULL, comment TEXT,
        FOREIGN KEY (prediction_id) REFERENCES predictions(id))""")
    return conn


def log_prediction(job: dict, result: dict, db_path=None) -> int:
    with closing(_conn(db_path)) as conn, conn:
        cur = conn.execute(
            "INSERT INTO predictions (created_at, title, snippet, label, fraud_probability, risk_level, flags_json)"
            " VALUES (?,?,?,?,?,?,?)",
            (_now(), (job.get("title") or "")[:200], (job.get("description") or "")[:200], result["label"],
             result["fraud_probability"], result["risk_level"], json.dumps([f["code"] for f in result["red_flags"]])))
        return int(cur.lastrowid)


def add_feedback(prediction_id: int, correct: bool, comment: str = "", db_path=None) -> bool:
    """Store user feedback. Returns False if the prediction id does not exist."""
    with closing(_conn(db_path)) as conn, conn:
        if not conn.execute("SELECT 1 FROM predictions WHERE id=?", (prediction_id,)).fetchone():
            return False
        conn.execute("INSERT INTO feedback (prediction_id, created_at, correct, comment) VALUES (?,?,?,?)",
                     (prediction_id, _now(), int(bool(correct)), (comment or "")[:500]))
        return True


def get_history(limit: int = 50, db_path=None) -> list[dict]:
    with closing(_conn(db_path)) as conn:
        rows = conn.execute(
            "SELECT p.*, (SELECT correct FROM feedback f WHERE f.prediction_id=p.id ORDER BY f.id DESC LIMIT 1) AS user_feedback"
            " FROM predictions p ORDER BY p.id DESC LIMIT ?", (int(limit),)).fetchall()
    return [dict(r) for r in rows]


def get_history_by_ids(ids, limit: int = 200, db_path=None) -> list[dict]:
    """History restricted to the given prediction ids (used so that a visitor only ever sees their own checks)."""
    clean = [int(i) for i in list(ids)[-limit:] if isinstance(i, int) and not isinstance(i, bool)]
    if not clean:
        return []
    marks = ",".join("?" * len(clean))
    with closing(_conn(db_path)) as conn:
        rows = conn.execute(
            "SELECT p.*, (SELECT correct FROM feedback f WHERE f.prediction_id=p.id ORDER BY f.id DESC LIMIT 1) AS user_feedback"
            f" FROM predictions p WHERE p.id IN ({marks}) ORDER BY p.id DESC", clean).fetchall()  # placeholders only; ids are ints
    return [dict(r) for r in rows]


def get_stats(db_path=None) -> dict:
    with closing(_conn(db_path)) as conn:
        total = conn.execute("SELECT COUNT(*) FROM predictions").fetchone()[0]
        fake = conn.execute("SELECT COUNT(*) FROM predictions WHERE label='Fraudulent'").fetchone()[0]
        risk = conn.execute("SELECT risk_level, COUNT(*) c FROM predictions GROUP BY risk_level").fetchall()
        fb_total = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
        fb_ok = conn.execute("SELECT COUNT(*) FROM feedback WHERE correct=1").fetchone()[0]
    return {
        "total_checked": total, "fraudulent": fake, "legitimate": total - fake,
        "fraud_share": round(fake / total, 4) if total else 0.0,
        "by_risk": {r["risk_level"]: r["c"] for r in risk},
        "feedback_count": fb_total,
        "feedback_marked_correct": round(fb_ok / fb_total, 4) if fb_total else None,
    }


def clear_history(db_path=None) -> None:
    with closing(_conn(db_path)) as conn, conn:
        conn.execute("DELETE FROM feedback")
        conn.execute("DELETE FROM predictions")
