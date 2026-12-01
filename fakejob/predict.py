"""Inference: load the saved bundle and score job postings with explanations."""
from __future__ import annotations

import argparse
import json
import logging
from functools import cached_property

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy.sparse import csr_matrix

from . import config
from .explain import linear_weights
from .features import build_frame, combine_text
from .rules import SEVERITY_WEIGHT, advice, analyse_contacts, find_red_flags, rule_score

log = logging.getLogger(__name__)


class ModelLoadError(RuntimeError):
    """The saved model exists but cannot be used (corrupt / incompatible)."""


class FakeJobDetector:
    def __init__(self, model_path=None):
        model_path = model_path or config.MODEL_PATH
        try:
            self.bundle = joblib.load(model_path)
        except FileNotFoundError as exc:
            raise FileNotFoundError(
                f"Model not found at '{model_path}'. Train first:  python -m fakejob train --data data/fake_job_postings.csv"
            ) from exc
        except Exception as exc:
            raise ModelLoadError(
                f"Could not load the model ({type(exc).__name__}). It was probably trained with a different "
                f"scikit-learn version. Please retrain:  python -m fakejob train"
            ) from exc
        self.pipeline = self.bundle["pipeline"]
        self.threshold = float(self.bundle["threshold"])
        self.notices: list[str] = []
        trained_with = self.bundle.get("sklearn_version")
        if trained_with and trained_with != sklearn.__version__:
            msg = f"Model trained with scikit-learn {trained_with}, installed is {sklearn.__version__}. Retraining is recommended."
            self.notices.append(msg)
            log.warning(msg)

    @property
    def info(self) -> dict:
        return {k: v for k, v in self.bundle.items() if k != "pipeline"}

    @cached_property
    def _names(self):
        return self.pipeline.named_steps["features"].get_feature_names_out()

    @cached_property
    def _weights(self):
        return linear_weights(self.pipeline.named_steps["clf"])

    def _top_words(self, row, k: int = 6) -> list[dict]:
        """Words that pushed this posting towards 'fake' (linear / NB / calibrated-linear models)."""
        if self._weights is None:
            return []
        row = csr_matrix(row)  # also accepts a dense 1-D row
        idx, vals = row.indices, row.data
        contrib = vals * self._weights[idx]
        out = []
        for i in np.argsort(contrib)[::-1]:
            name = self._names[idx[i]]
            if contrib[i] > 0 and name.startswith("text__"):
                out.append({"word": name[len("text__"):], "impact": round(float(contrib[i]), 4)})
            if len(out) == k:
                break
        return out

    def _risk(self, p: float, flags: list[dict]) -> str:
        severity = sum(SEVERITY_WEIGHT[f["severity"]] for f in flags)
        if p >= max(self.threshold, 0.75):
            return "High"
        if p >= self.threshold or p >= 0.35 or severity >= 5:
            return "Medium"
        return "Low"

    @staticmethod
    def _warnings(raw: str) -> list[str]:
        out = []
        if len(raw.split()) < 15:
            out.append("Very little text was provided, so this prediction is unreliable. Paste the full job description.")
        letters = [c for c in raw if c.isalpha()]
        if len(letters) >= 20 and sum(c.isascii() for c in letters) / len(letters) < 0.7:
            out.append("The text does not look English; the model was trained on English postings, so results may be unreliable.")
        return out

    def predict_many(self, jobs: list[dict]) -> list[dict]:
        results: list[dict] = []
        for start in range(0, len(jobs), config.BATCH_CHUNK):  # chunked: keeps memory flat for big uploads
            results.extend(self._predict_chunk(jobs[start:start + config.BATCH_CHUNK]))
        return results

    def _predict_chunk(self, jobs: list[dict]) -> list[dict]:
        df = pd.DataFrame(jobs)
        frame = build_frame(df)
        X = self.pipeline.named_steps["features"].transform(frame)  # transform once, reuse for proba + explanation
        proba = self.pipeline.named_steps["clf"].predict_proba(X)[:, 1]
        results = []
        for i, job in enumerate(df.to_dict("records")):
            raw = combine_text(job)
            flags = find_red_flags(raw, has_company_profile=bool(frame.at[i, "has_company_profile"]),
                                   has_logo=bool(frame.at[i, "has_company_logo"]))
            p = float(proba[i])
            results.append({
                "label": "Fraudulent" if p >= self.threshold else "Legitimate",
                "fraud_probability": round(p, 4),
                "risk_level": self._risk(p, flags),
                "rule_score": round(rule_score(flags), 3),
                "red_flags": flags,
                "top_words": self._top_words(X[i]),
                "contacts": analyse_contacts(raw),
                "advice": advice(flags),
                "warnings": self._warnings(raw),
            })
        return results

    def predict_one(self, job: dict) -> dict:
        return self.predict_many([job])[0]


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Score one job posting from the command line")
    add_arguments(p)
    run(p.parse_args(argv))


def add_arguments(p: argparse.ArgumentParser) -> None:
    p.add_argument("--title", default="")
    p.add_argument("--description", default="", help="job description text")
    p.add_argument("--file", default=None, help="read the description from a UTF-8 text file instead")
    p.add_argument("--company-profile", default="")
    p.add_argument("--requirements", default="")


def run(a) -> None:
    desc = a.description
    if a.file:
        with open(a.file, encoding="utf-8", errors="replace") as fh:
            desc = fh.read()
    if not (a.title.strip() or desc.strip()):
        raise SystemExit("Provide --description (or --file) and/or --title.")
    job = {"title": a.title, "description": desc, "company_profile": a.company_profile,
           "requirements": a.requirements, "has_company_logo": 1 if a.company_profile else 0}
    print(json.dumps(FakeJobDetector().predict_one(job), indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
