"""Headless UI smoke test: every built-in example must render without an exception."""
import re

import pytest

from fakejob import config

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest


def test_every_example_renders(model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    monkeypatch.setattr(config, "MODEL_PATH", model_dir / "model.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", model_dir / "metrics.json")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ui.db")
    at = AppTest.from_file(str(config.ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    assert not at.exception
    options = list(at.selectbox[0].options)
    assert len(options) >= 5
    for opt in options[1:]:
        at.selectbox[0].select(opt).run()
        at.button[0].click().run()
        assert not at.exception, f"{opt}: {[e.value for e in at.exception]}"
        labels = [m.label for m in at.metric]
        assert "Scam risk" in labels and "Info completeness" in labels
    # empty input is a friendly warning, never a crash
    at.selectbox[0].select(options[0]).run()
    at.button[0].click().run()
    assert not at.exception and at.warning


def test_hostile_posting_is_not_rendered_as_links_or_images(model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    monkeypatch.setattr(config, "MODEL_PATH", model_dir / "model.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", model_dir / "metrics.json")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "ui2.db")
    attack = ("Pay a registration fee of Rs 500 to join. Apply at bit.ly/[verify-here](http://evil.example/login) "
              "![pixel](http://evil.example/p.png) <img src=x onerror=alert(1)> Contact hr.jobs@gmail.com")
    at = AppTest.from_file(str(config.ROOT / "app" / "streamlit_app.py"), default_timeout=120).run()
    at.text_area(key="f_description").set_value(attack).run()
    at.button[0].click().run()
    assert not at.exception
    shown = [e.value for e in list(at.markdown) + list(at.error) + list(at.warning) + list(at.info) + list(at.success)
             + list(at.caption)]
    assert shown
    for value in shown:
        for m in re.finditer(r"\]\(", value):   # the only allowed links are our own verification links
            assert value[m.end():].startswith(("https://www.google.com/", "https://www.linkedin.com/")), value[:200]
        own_links = re.sub(r"\]\(https://www\.(?:google|linkedin)\.com/[^)\s]*\)", "]", value)   # our own verification links
        for trigger in ("![", "](", "<img", "<script", "://"):
            assert trigger not in own_links, f"{trigger!r} reached the UI in: {value[:200]!r}"


def test_history_is_private_per_visitor(model_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODEL_DIR", model_dir)
    monkeypatch.setattr(config, "MODEL_PATH", model_dir / "model.joblib")
    monkeypatch.setattr(config, "METRICS_PATH", model_dir / "metrics.json")
    monkeypatch.setattr(config, "DB_PATH", tmp_path / "shared.db")
    monkeypatch.setattr(config, "SHARED_HISTORY", False)
    path = str(config.ROOT / "app" / "streamlit_app.py")
    alice = AppTest.from_file(path, default_timeout=120).run()
    alice.text_area(key="f_description").set_value("ALICE-PRIVATE-TEXT Pay a registration fee of Rs 500 to join the internship.").run()
    alice.button[0].click().run()
    def cells(app):   # every cell of every table, not pandas' abbreviated repr
        return " ".join(str(x) for df in app.dataframe for x in df.value.to_numpy().ravel())
    assert "ALICE-PRIVATE-TEXT" in cells(alice)                                         # she sees her own check
    bob = AppTest.from_file(path, default_timeout=120).run()                           # a different visitor, same server
    assert not bob.exception
    assert "ALICE-PRIVATE-TEXT" not in cells(bob)
    assert not any("ALICE-PRIVATE-TEXT" in str(x.value) for x in bob.markdown)
    assert [b for b in bob.button if "delete" in b.label.lower()] == []              # nobody can wipe everyone's data
