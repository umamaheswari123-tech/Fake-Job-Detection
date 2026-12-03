"""Flask REST API.

Run:  python -m fakejob api            (waitress server, works on Windows)
"""
from __future__ import annotations

import hmac
import threading
import time
from collections import deque
import logging

from flask import Flask, jsonify, request
from werkzeug.exceptions import HTTPException

from . import __version__, config, db
from .predict import FakeJobDetector, ModelLoadError

log = logging.getLogger(__name__)
_TEXT_KEYS = config.TEXT_FIELDS + ["salary_range", "company_name"]
_JOB_FIELDS = _TEXT_KEYS + ["telecommuting", "has_company_logo", "has_questions"]


class ValidationError(ValueError):
    pass


def validate_job(payload) -> dict:
    if not isinstance(payload, dict):
        raise ValidationError("Each job must be a JSON object.")
    job = {}
    for key in _JOB_FIELDS:
        val = payload.get(key)
        if val is None:
            continue
        if key in _TEXT_KEYS:
            if not isinstance(val, str):
                raise ValidationError(f"'{key}' must be a string.")
            if len(val) > config.MAX_FIELD_CHARS:
                raise ValidationError(f"'{key}' is longer than {config.MAX_FIELD_CHARS} characters.")
        elif isinstance(val, bool):
            val = int(val)
        elif val not in (0, 1):
            raise ValidationError(f"'{key}' must be 0/1 or true/false.")
        job[key] = val
    if not (job.get("title", "").strip() or job.get("description", "").strip()):
        raise ValidationError("Provide at least a non-empty 'title' or 'description'.")
    return job


def create_app(detector: FakeJobDetector | None = None, db_path=None, api_key: str | None = None,
               rate_limit: int | None = None) -> Flask:
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_REQUEST_BYTES
    state = {"detector": detector}
    key = config.API_KEY if api_key is None else api_key
    limit = config.RATE_LIMIT_PER_MIN if rate_limit is None else rate_limit
    hits: dict[str, deque] = {}
    hits_lock = threading.Lock()

    def get_detector() -> FakeJobDetector:
        if state["detector"] is None:
            state["detector"] = FakeJobDetector()
        return state["detector"]

    @app.before_request
    def _rate_limit():
        """Sliding-window limit per client IP (in memory). Protects the API from accidental or abusive floods."""
        if limit <= 0 or request.endpoint in ("index", "health"):
            return None
        now, ip = time.monotonic(), request.remote_addr or "unknown"
        with hits_lock:
            window = hits.setdefault(ip, deque())
            while window and now - window[0] > 60:
                window.popleft()
            if len(window) >= limit:
                wait = max(1, int(60 - (now - window[0])))
                resp = jsonify(error=f"Too many requests. Try again in {wait} seconds.")
                resp.status_code = 429
                resp.headers["Retry-After"] = str(wait)
                return resp
            window.append(now)
            if len(hits) > 5000:  # bounded memory: forget idle clients
                for stale in [k for k, w in hits.items() if not w or now - w[-1] > 60]:
                    hits.pop(stale, None)
        return None

    @app.before_request
    def _auth():
        if not key or request.endpoint in ("index", "health"):
            return None
        if not hmac.compare_digest(request.headers.get("X-API-Key", ""), key):
            return jsonify(error="Invalid or missing API key (send header X-API-Key)."), 401
        return None

    @app.errorhandler(ValidationError)
    def _bad_request(err):
        return jsonify(error=str(err)), 400

    @app.errorhandler(FileNotFoundError)
    def _no_model(err):
        return jsonify(error=str(err)), 503

    @app.errorhandler(ModelLoadError)
    def _bad_model(err):
        return jsonify(error=str(err)), 503

    @app.errorhandler(HTTPException)
    def _http(err):
        return jsonify(error=err.description), err.code

    @app.errorhandler(Exception)
    def _unexpected(err):
        log.exception("Unhandled error")
        return jsonify(error="Internal server error."), 500

    @app.get("/")
    def index():
        return jsonify(name=config.PROJECT_NAME, type="REST API", version=__version__, endpoints=[
            "GET /health", "GET /model/info", "POST /predict", "POST /predict/batch",
            "POST /feedback", "GET /history?limit=50", "GET /stats"])

    @app.get("/health")
    def health():
        d = get_detector()
        return jsonify(status="ok", version=__version__, model=d.bundle["model_name"],
                       data_source=d.bundle.get("data_source"), threshold=d.threshold)

    @app.get("/model/info")
    def model_info():
        return jsonify(get_detector().info)

    @app.post("/predict")
    def predict():
        job = validate_job(request.get_json(silent=True))
        result = get_detector().predict_one(job)
        result["id"] = db.log_prediction(job, result, db_path)
        return jsonify(result)

    @app.post("/predict/batch")
    def predict_batch():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or not isinstance(body.get("jobs"), list) or not body["jobs"]:
            raise ValidationError("Body must be {'jobs': [ {...}, ... ]} with at least one job.")
        if len(body["jobs"]) > config.MAX_BATCH:
            raise ValidationError(f"At most {config.MAX_BATCH} jobs per request.")
        jobs = [validate_job(j) for j in body["jobs"]]
        results = get_detector().predict_many(jobs)
        for job, res in zip(jobs, results, strict=True):
            res["id"] = db.log_prediction(job, res, db_path)
        return jsonify(count=len(results), results=results)

    @app.post("/feedback")
    def feedback():
        body = request.get_json(silent=True)
        if not isinstance(body, dict):
            raise ValidationError("Body must be a JSON object.")
        pid, correct, comment = body.get("id"), body.get("correct"), body.get("comment", "")
        if isinstance(pid, bool) or not isinstance(pid, int):
            raise ValidationError("'id' (prediction id) must be an integer.")
        if not isinstance(correct, bool):
            raise ValidationError("'correct' must be true or false.")
        if not isinstance(comment, str) or len(comment) > 500:
            raise ValidationError("'comment' must be a string of at most 500 characters.")
        if not db.add_feedback(pid, correct, comment, db_path):
            return jsonify(error=f"Prediction {pid} not found."), 404
        return jsonify(status="saved")

    @app.get("/history")
    def history():
        limit = min(max(request.args.get("limit", default=50, type=int), 1), 500)
        return jsonify(db.get_history(limit, db_path))

    @app.get("/stats")
    def stats():
        return jsonify(db.get_stats(db_path))

    return app


def serve(host: str = "127.0.0.1", port: int = 8000) -> None:
    app = create_app()
    try:
        from waitress import serve as waitress_serve
    except ImportError:
        log.warning("waitress not installed - using Flask's development server.")
        app.run(host=host, port=port, debug=False)
    else:
        print(f"API running on http://{host}:{port}  (Ctrl+C to stop)")
        waitress_serve(app, host=host, port=port, threads=4)


if __name__ == "__main__":
    serve()
