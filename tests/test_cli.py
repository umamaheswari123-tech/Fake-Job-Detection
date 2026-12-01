import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _run(args, model_dir):
    env = {**os.environ, "FJD_MODEL_DIR": str(model_dir), "FJD_LOG_DIR": str(model_dir / "logs"),
           "FJD_DB_PATH": str(model_dir / "cli.db")}
    return subprocess.run([sys.executable, "-m", "fakejob", *args], cwd=ROOT, env=env,
                          capture_output=True, text=True, timeout=120)


def test_doctor_runs(model_dir):
    r = _run(["doctor"], model_dir)
    assert "Python" in r.stdout and r.returncode in (0, 1)


def test_predict_cli(model_dir):
    r = _run(["predict", "--title", "Typing job", "--description",
              "URGENT earn $5000 per week, pay a refundable registration fee, WhatsApp us"], model_dir)
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout)["label"] == "Fraudulent"


def test_friendly_error_without_model(tmp_path):
    r = _run(["predict", "--description", "hello there"], tmp_path)
    assert r.returncode == 1 and "Train first" in r.stderr and "Traceback" not in r.stderr


def test_train_without_dataset_is_friendly(tmp_path):
    r = _run(["train", "--data", str(tmp_path / "missing.csv"), "--out-dir", str(tmp_path)], tmp_path)
    assert r.returncode == 1 and "Kaggle" in r.stderr and "Traceback" not in r.stderr
