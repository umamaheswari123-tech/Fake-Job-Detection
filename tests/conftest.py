import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fakejob import train
from fakejob.predict import FakeJobDetector


@pytest.fixture(scope="session")
def model_dir(tmp_path_factory):
    out = tmp_path_factory.mktemp("model")
    train.run(synthetic=True, n_synthetic=1200, models=("lr",), out_dir=out, folds=3, verbose=False)
    return out


@pytest.fixture(scope="session")
def detector(model_dir):
    return FakeJobDetector(model_dir / "model.joblib")


SCAM = {"title": "Online Typing Job",
        "description": "URGENT!!! Earn $3000 per week. No experience needed. Pay a refundable registration fee "
                       "and message us on WhatsApp or hr21@gmail.com"}
LEGIT = {"title": "Python Developer", "company_profile": "Brightpath Systems builds reliable software for clients.",
         "description": "Design and maintain REST APIs, write tested code and join code reviews with the product "
                        "team. You will optimise database queries and monitor service performance every sprint.",
         "requirements": "Bachelor's degree in Computer Science, strong Python and SQL.", "has_company_logo": 1}
