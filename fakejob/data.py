"""Dataset loading (EMSCAD / Kaggle) with validation, plus a synthetic generator for demos & tests."""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from .config import DATASET_PATH, TEXT_FIELDS

TARGET = "fraudulent"
MIN_PER_CLASS = 10

KAGGLE_HELP = (
    "Dataset not found at '{path}'.\n"
    "Download 'fake_job_postings.csv' (Kaggle: 'Real / Fake Job Posting Prediction', EMSCAD) and put it in the "
    "data folder, or run with --synthetic for a demo dataset (its metrics are NOT real)."
)


def read_csv_safe(source, **kwargs) -> pd.DataFrame:
    """read_csv with UTF-8 (BOM-safe) first, then Latin-1 fallback (common on Windows-exported files)."""
    try:
        return pd.read_csv(source, encoding="utf-8-sig", **kwargs)
    except UnicodeDecodeError:
        if hasattr(source, "seek"):
            source.seek(0)
        return pd.read_csv(source, encoding="latin-1", **kwargs)


def load_dataset(path: str | Path = DATASET_PATH) -> pd.DataFrame:
    """Load + validate the real dataset. Raises FileNotFoundError / ValueError with a helpful message."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(KAGGLE_HELP.format(path=path))
    try:
        df = read_csv_safe(path)
    except Exception as exc:
        raise ValueError(f"Could not read '{path}' as CSV: {exc}") from exc
    if TARGET not in df.columns:
        raise ValueError(f"Column '{TARGET}' is missing in {path}. Found columns: {list(df.columns)[:12]}")
    df = df.dropna(subset=[TARGET]).copy()
    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    df = df.dropna(subset=[TARGET])
    df[TARGET] = df[TARGET].astype(int)
    if not set(df[TARGET].unique()) <= {0, 1}:
        raise ValueError(f"Column '{TARGET}' must contain only 0/1 values.")
    for col in TEXT_FIELDS + ["salary_range"]:
        if col not in df.columns:
            df[col] = ""
    df = df.drop_duplicates(subset=TEXT_FIELDS).reset_index(drop=True)
    counts = df[TARGET].value_counts()
    if len(df) < 100 or counts.min() < MIN_PER_CLASS or len(counts) < 2:
        raise ValueError(
            f"Not enough data to train: {len(df)} rows, class counts {counts.to_dict()}. "
            f"Need at least 100 rows and {MIN_PER_CLASS} per class."
        )
    return df


# ------------------------------------------------------------------ synthetic data
_COMPANIES = ["Brightpath Systems", "Nova Analytics", "Cloudnest Technologies", "Greenleaf Logistics",
              "BlueOrbit Software", "Sunrise Retail Group", "Vertex Engineering", "Lumen Education",
              "Axis Financial Services", "Orion Manufacturing", "Pixelcraft Studio", "Harbor Health Services"]
_FAMILIES = {
    "software": {
        "titles": ["Python Developer", "Backend Engineer", "Software Engineer", "QA Automation Engineer"],
        "resp": ["Design and maintain REST APIs", "Write clean, tested and documented code",
                 "Participate in code reviews and sprint planning", "Optimise database queries and services",
                 "Collaborate with product and design teams", "Monitor and improve application performance"],
        "req": ["Bachelor's degree in Computer Science or related field", "Strong knowledge of Python and SQL",
                "Experience with Git and version control", "Understanding of data structures and algorithms",
                "Good communication and teamwork skills", "Familiarity with cloud platforms is a plus"],
    },
    "analytics": {
        "titles": ["Data Analyst", "Business Analyst", "Machine Learning Engineer", "BI Developer"],
        "resp": ["Analyse large datasets to find trends", "Build dashboards and automated reports",
                 "Train and evaluate machine learning models", "Present insights to stakeholders",
                 "Clean and validate data pipelines", "Define metrics with business teams"],
        "req": ["Proficiency in Python, Pandas and SQL", "Experience with visualisation tools",
                "Knowledge of statistics and machine learning", "Strong analytical and problem solving skills",
                "Bachelor's degree in a quantitative field", "Ability to explain findings clearly"],
    },
    "sales": {
        "titles": ["Sales Executive", "Account Manager", "Marketing Associate", "Customer Success Manager"],
        "resp": ["Manage a portfolio of client accounts", "Generate and qualify new leads",
                 "Prepare proposals and negotiate contracts", "Track pipeline in the CRM",
                 "Plan and run marketing campaigns", "Meet quarterly revenue targets"],
        "req": ["2+ years in a sales or marketing role", "Excellent communication and negotiation skills",
                "Experience with CRM software", "Willingness to travel occasionally",
                "Bachelor's degree in business or related field", "Self-motivated and target oriented"],
    },
    "operations": {
        "titles": ["Operations Coordinator", "Supply Chain Analyst", "Project Manager", "HR Executive"],
        "resp": ["Coordinate daily operations across teams", "Maintain vendor relationships",
                 "Prepare schedules and status reports", "Ensure compliance with company policies",
                 "Manage onboarding and documentation", "Identify process improvements"],
        "req": ["Strong organisational skills", "Proficiency in Excel and office tools",
                "Experience in operations or administration", "Attention to detail",
                "Ability to manage multiple priorities", "Bachelor's degree preferred"],
    },
}
_BENEFITS = ["Health insurance and paid leave", "Flexible working hours", "Learning and certification budget",
             "Performance bonus", "Provident fund and gratuity", "Friendly and inclusive workplace"]
_PROFILE = ("{c} is a growing company with over {n} employees, delivering reliable products and services "
            "to customers across several industries. We value teamwork, learning and integrity.")
_FAKE_TITLES = ["Data Entry Operator - Work From Home", "Online Typing Job", "Home Based Part Time Job",
                "Customer Care Executive (Urgent Hiring)", "Overseas Job Opening - Visa Provided",
                "Account Assistant - Immediate Joining", "Online Survey Executive", "Personal Assistant to CEO",
                "Parcel Handling Assistant", "Work At Home Opportunity"]
_FAKE_DESC = [
    "URGENT HIRING!!! Earn ${a} per week working from home. No experience needed. Just a laptop and internet. "
    "Contact our HR manager on WhatsApp +91 98{p} to start today.",
    "We need data entry operators for simple copy paste work. Earn up to ${b} per day. "
    "A refundable registration fee of ${f} is required to activate your account. Send your resume to {n}@gmail.com.",
    "Overseas opportunity with free visa and accommodation. Salary {a} USD monthly guaranteed. "
    "Pay a small processing fee and send your passport copy and bank account details to confirm selection.",
    "Immediate joining. Limited seats available. Apply now and receive your training kit after paying the "
    "security deposit. Interview on Telegram. Guaranteed income and unlimited earning potential.",
    "Work from home and make ${b} daily with no prior experience required. Online earning made easy. "
    "Share your bank details so we can send your first payment. Hurry, offer ends soon!!",
    "Looking for a trusted assistant. Responsibilities are simple, details will be shared on chat. "
    "Kindly send your documents and a deposit of ${f} to {n}@yahoo.com to reserve your position.",
]
_SUBTLE_FAKE_CUES = [
    "Please send your documents to hr.{n}@gmail.com for further process.",
    "Candidates must bear a small onboarding cost which will be adjusted later.",
    "Final interview will be held on Telegram.",
    "Selected candidates will be asked to share bank details for salary setup.",
]
_LEGIT_NOISE = ["Remote work from home options are available.", "We have an urgent requirement for this position.",
                "Immediate joining preferred.", "Apply now through our careers page.",
                "No prior experience in our industry is required; we will train you."]


def _legit(rng: random.Random) -> dict:
    f = _FAMILIES[rng.choice(list(_FAMILIES))]
    company = rng.choice(_COMPANIES)
    desc = " ".join(rng.sample(f["resp"], 4)) + ". " + (rng.choice(_LEGIT_NOISE) if rng.random() < 0.12 else "")
    return {
        "title": rng.choice(f["titles"]),
        "company_profile": _PROFILE.format(c=company, n=rng.choice([50, 200, 500, 1200])) if rng.random() < 0.88 else "",
        "description": desc.strip(),
        "requirements": ". ".join(rng.sample(f["req"], 4)) + ".",
        "benefits": ". ".join(rng.sample(_BENEFITS, 3)) + ".",
        "salary_range": f"{rng.randint(25, 60) * 1000}-{rng.randint(65, 140) * 1000}" if rng.random() < 0.35 else "",
        "telecommuting": int(rng.random() < 0.18),
        "has_company_logo": int(rng.random() < 0.85),
        "has_questions": int(rng.random() < 0.5),
        "fraudulent": 0,
    }


def _fake(rng: random.Random) -> dict:
    n = rng.choice(["hr.jobs", "careers.team", "recruit.desk", "workhelp", "jobs.hr"]) + str(rng.randint(10, 99))
    fill = dict(a=rng.choice([1500, 3000, 5000, 8000]), b=rng.choice([100, 200, 300]),
                f=rng.choice([20, 50, 100]), p=rng.randint(10_000_000, 99_999_999), n=n)
    if rng.random() < 0.20:  # subtle fraud: professional-looking posting with one weak cue
        row = _legit(rng)
        row["fraudulent"] = 1
        if rng.random() < 0.7:
            row["description"] += " " + rng.choice(_SUBTLE_FAKE_CUES).format(n=n)
        row["has_company_logo"] = int(rng.random() < 0.4)
        row["company_profile"] = row["company_profile"] if rng.random() < 0.4 else ""
        return row
    desc = rng.choice(_FAKE_DESC).format(**fill)
    if rng.random() < 0.5:
        desc += " " + rng.choice(_FAKE_DESC).format(**fill)
    return {
        "title": rng.choice(_FAKE_TITLES),
        "company_profile": "" if rng.random() < 0.65 else _PROFILE.format(c="Global Reach", n=100),
        "description": desc,
        "requirements": "" if rng.random() < 0.5 else "Basic computer knowledge. Age 18+. No experience needed.",
        "benefits": "" if rng.random() < 0.5 else "Daily payment. Work from anywhere.",
        "salary_range": "" if rng.random() < 0.7 else f"{rng.randint(2, 9) * 10000}-{rng.randint(10, 20) * 10000}",
        "telecommuting": int(rng.random() < 0.55),
        "has_company_logo": int(rng.random() < 0.25),
        "has_questions": int(rng.random() < 0.1),
        "fraudulent": 1,
    }


def generate_synthetic(n: int = 4000, fraud_rate: float = 0.08, seed: int = 42) -> pd.DataFrame:
    """Synthetic EMSCAD-like data. FOR DEMO / TESTS ONLY - never quote its metrics as real results."""
    rng = random.Random(seed)
    rows = [(_fake(rng) if rng.random() < fraud_rate else _legit(rng)) for _ in range(n)]
    df = pd.DataFrame(rows)
    df.insert(0, "job_id", range(1, len(df) + 1))
    return df
