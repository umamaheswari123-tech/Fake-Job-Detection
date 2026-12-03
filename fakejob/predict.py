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
from .analysis import analyse
from .explain import linear_weights
from .features import build_frame, combine_text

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

    def _word_contributions(self, row, k: int = 8) -> dict:
        """Words pushing this posting towards 'fake' and towards 'legitimate' (model weights x TF-IDF)."""
        if self._weights is None:
            return {"fake": [], "legit": []}
        row = csr_matrix(row)
        idx, vals = row.indices, row.data
        contrib = vals * self._weights[idx]
        order = np.argsort(contrib)
        fake, legit = [], []
        for i in order[::-1]:
            name = self._names[idx[i]]
            if contrib[i] > 0 and name.startswith("text__") and len(fake) < k:
                fake.append({"word": name[len("text__"):], "impact": round(float(contrib[i]), 4)})
        for i in order:
            name = self._names[idx[i]]
            if contrib[i] < 0 and name.startswith("text__") and len(legit) < k:
                legit.append({"word": name[len("text__"):], "impact": round(float(contrib[i]), 4)})
        return {"fake": fake, "legit": legit}

    @staticmethod
    def _warnings(raw: str) -> list[str]:
        out = []
        if len(raw.split()) < 15:
            out.append("Very little text was provided, so this prediction is unreliable. Paste the full job description.")
        letters = [c for c in raw if c.isalpha()]
        if len(letters) >= 20 and sum(c.isascii() for c in letters) / len(letters) < 0.7:
            out.append("The text does not look English; the model was trained on English postings, so results may be unreliable.")
        return out

    def predict_many(self, jobs: list[dict], detail: bool = False) -> list[dict]:
        results: list[dict] = []
        for start in range(0, len(jobs), config.BATCH_CHUNK):  # chunked: keeps memory flat for big uploads
            results.extend(self._predict_chunk(jobs[start:start + config.BATCH_CHUNK], detail))
        return results

    @staticmethod
    def _compact(a: dict) -> dict:
        """Smaller analysis for batch results (no echoed text / spans / long lists)."""
        keep = ("verdict", "verdict_label", "headline", "scam_risk", "completeness", "company_check", "scam_types", "next_steps")
        out = {k: a[k] for k in keep}
        out["scam_risk"] = {"score": a["scam_risk"]["score"], "percent": a["scam_risk"]["percent"]}
        out["completeness"] = {"percent": a["completeness"]["percent"], "missing": a["completeness"]["missing"]}
        out["company_check"] = {"status": a["company_check"]["status"]}
        return out

    def _predict_chunk(self, jobs: list[dict], detail: bool = False) -> list[dict]:
        df = pd.DataFrame(jobs)
        frame = build_frame(df)
        X = self.pipeline.named_steps["features"].transform(frame)  # transform once, reuse for proba + explanation
        proba = self.pipeline.named_steps["clf"].predict_proba(X)[:, 1]
        results = []
        for i, job in enumerate(df.to_dict("records")):
            raw = combine_text(job)[:config.MAX_TEXT_CHARS]
            p = float(proba[i])
            words = self._word_contributions(X[i]) if detail else {"fake": self._top_words(X[i]), "legit": []}
            a = analyse(job, raw, p, self.threshold, words, self._warnings(raw))
            results.append({
                "label": a["legacy_label"],
                "verdict": a["verdict"],
                "risk_level": a["risk_level"],
                "fraud_probability": round(p, 4),      # kept for API compatibility: it is the MODEL SCORE, not a verified probability
                "model_score": round(p, 4),
                "scam_risk": a["scam_risk"]["score"],  # evidence-based risk (0..1)
                "rule_score": a["scam_risk"]["score"],  # legacy alias of scam_risk
                "info_completeness": a["completeness"]["percent"],
                "red_flags": [{k: f[k] for k in ("code", "label", "severity", "evidence", "category")} for f in a["findings"]],
                "top_words": words["fake"][:6],
                "contacts": a["contacts"],
                "advice": a["next_steps"],
                "warnings": a["warnings"],
                "analysis": a if detail else self._compact(a),
            })
        return results

    def predict_one(self, job: dict) -> dict:
        return self.predict_many([job], detail=True)[0]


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
