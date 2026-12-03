"""Untrusted posting text must never become clickable links, images, math or HTML in the UI."""
import html
import re

import pytest

from fakejob.explain import highlight_html, md_safe

ATTACKS = [
    "[click here](http://evil.example/login)",
    "![pixel](http://evil.example/track.png)",
    "bit.ly/[verify-here](http://evil.example/login)",
    "<script>alert(1)</script><img src=x onerror=alert(1)>",
    "https://evil.example/phish and www.evil.example and boss@evil.example",
    "$$ \\href{http://evil.example}{x} $$ and $5000 per week ... $50",
    "*bold* _it_ `code` # heading > quote | table | ~~strike~~",
    "line1\nline2\r\n- item\n1. item",
]


@pytest.mark.parametrize("attack", ATTACKS)
def test_md_safe_removes_every_markdown_trigger(attack):
    out = md_safe(attack)
    for trigger in ("[", "]", "(", ")", "<", ">", "://", "@", "`", "*", "_", "$", "!", "|", "~"):
        assert trigger not in out, f"{trigger!r} survived in {out!r}"
    assert not re.search(r"(?i)\bwww\.", out)
    assert html.unescape(out) == " ".join(attack.split())      # ...and the text still reads exactly the same


def test_md_safe_handles_odd_values():
    assert md_safe(None) == "" and md_safe(5) == "5"
    assert md_safe(ValueError("bad [x](http://e)")).count("[") == 0


@pytest.mark.parametrize("attack", ATTACKS)
def test_highlight_html_only_emits_our_own_tags(attack):
    text = "Hello " + attack + " pay a registration fee"
    start = text.index("registration fee")
    out = highlight_html(text, [(start, start + 16, "advance_fee")])
    stripped = re.sub(r'<mark title="advance_fee">|</mark>|<br>', "", out)
    assert "<" not in stripped and "[" not in stripped and "://" not in stripped and "@" not in stripped
    assert out.count("<mark") == 1


def test_highlight_without_spans_is_just_safe_text():
    out = highlight_html("<b>x</b> [a](http://e)")
    assert "<mark" not in out and "<b>" not in out and "](" not in out
