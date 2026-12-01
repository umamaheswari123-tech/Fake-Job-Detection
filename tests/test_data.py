import pandas as pd
import pytest

from fakejob.data import generate_synthetic, load_dataset
from fakejob.features import NUMERIC_COLS, build_frame


def test_synthetic_shape_and_balance():
    df = generate_synthetic(1000)
    assert {"title", "description", "fraudulent"} <= set(df.columns)
    assert 0.03 < df["fraudulent"].mean() < 0.15


def test_loader_errors_are_helpful(tmp_path):
    with pytest.raises(FileNotFoundError, match="Kaggle"):
        load_dataset(tmp_path / "missing.csv")
    p = tmp_path / "bad.csv"
    pd.DataFrame({"a": [1]}).to_csv(p, index=False)
    with pytest.raises(ValueError, match="fraudulent"):
        load_dataset(p)
    tiny = tmp_path / "tiny.csv"
    generate_synthetic(20).to_csv(tiny, index=False)
    with pytest.raises(ValueError, match="Not enough data"):
        load_dataset(tiny)


def test_loader_latin1_fallback_and_dedup(tmp_path):
    df = generate_synthetic(400)
    df.loc[0, "title"] = "Caf\xe9 Manager"
    p = tmp_path / "latin.csv"
    df.to_csv(p, index=False, encoding="latin-1")
    out = load_dataset(p)
    assert len(out) > 300 and "Caf\xe9 Manager" in set(out["title"])


def test_build_frame_tolerates_missing_and_bad_values():
    df = pd.DataFrame([{"title": "A", "description": "Python role", "has_company_logo": float("nan")},
                       {"description": None, "telecommuting": "yes"}])
    frame = build_frame(df)
    assert list(frame.columns) == ["clean_text"] + NUMERIC_COLS and len(frame) == 2
