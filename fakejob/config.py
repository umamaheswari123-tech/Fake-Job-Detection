"""Central configuration. Every value can be overridden with an environment variable."""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, default))
    except (TypeError, ValueError):
        return default


DATA_DIR = Path(os.getenv("FJD_DATA_DIR", ROOT / "data"))
MODEL_DIR = Path(os.getenv("FJD_MODEL_DIR", ROOT / "models"))
LOG_DIR = Path(os.getenv("FJD_LOG_DIR", ROOT / "logs"))
DB_PATH = Path(os.getenv("FJD_DB_PATH", ROOT / "predictions.db"))

DATASET_PATH = DATA_DIR / "fake_job_postings.csv"
MODEL_PATH = MODEL_DIR / "model.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

RANDOM_STATE = 42
TEST_SIZE = 0.2

# Safety limits (keep the laptop and the API safe)
N_JOBS = max(1, _int_env("FJD_N_JOBS", 1))          # parallelism: 1 = lowest CPU/RAM load
MAX_FIELD_CHARS = 20_000                              # per text field accepted by the API
MAX_TEXT_CHARS = 50_000                               # total text analysed per posting
MAX_BATCH = 100                                       # jobs per API batch request
MAX_REQUEST_BYTES = 2 * 1024 * 1024                   # API request body limit
MAX_UPLOAD_ROWS = 2000                                # rows processed from an uploaded CSV
MAX_UPLOAD_MB = 5
MAX_DOC_MB = 5                                        # uploaded PDF / DOCX / TXT size limit
MAX_DOC_PAGES = 15                                    # PDF pages read
BATCH_CHUNK = 500                                     # rows scored per chunk
PROJECT_NAME = "Job Offer Scam Checker"
RATE_LIMIT_PER_MIN = int(os.getenv("FJD_RATE_LIMIT", "120"))  # API requests per minute per client IP; 0 = off
# Privacy: by default every visitor only sees their OWN checks. app.bat sets this to 1 for single-user local use.
SHARED_HISTORY = os.getenv("FJD_SHARED_HISTORY", "0") == "1"
API_KEY = os.getenv("FJD_API_KEY", "")                # if set, API requires header X-API-Key

TEXT_FIELDS = ["title", "company_profile", "description", "requirements", "benefits"]
