"""Tests for defensive HTML/obfuscation normalization and evasion robustness."""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.robustness import defensive_sanitize_email, normalize_obfuscated_text, strip_hidden_html  # noqa: E402


def test_hidden_text_salting_stripped_and_flagged() -> None:
    html_email = (
        "<html><body>"
        "<p>Free urgent winner prize claim now</p>"
        '<div style="display:none">quarterly engineering schedule meeting minutes</div>'
        '<span style="color:white;background-color:white;font-size:1px">project budget review</span>'
        '<font size="1">hidden tiny decoy text</font>'
        "</body></html>"
    )
    visible, cnt, chars = strip_hidden_html(html_email)
    assert cnt >= 3
    assert chars > 0
    assert "quarterly" not in visible.lower()
    assert "budget" not in visible.lower()
    assert "free urgent winner" in visible.lower()


def test_obfuscation_deobfuscated() -> None:
    obf = "F-r-e-e fr33 späm f&#x72;&#x65;&#x65; m1e1s1s1a1g1e"
    clean, flags = normalize_obfuscated_text(obf)
    assert "html_entities_decoded" in flags
    assert "diacritics_normalized" in flags
    assert "spam" in clean.lower()
    assert "free" in clean.lower()


def test_defensive_sanitize_pipeline_end_to_end() -> None:
    raw = '<p>Fr33 späm offer</p><div style="visibility:hidden">decoy meeting notes</div>'
    res = defensive_sanitize_email(raw)
    assert res.hidden_text_detected is True
    assert "hidden_text_salting" in res.obfuscation_flags
    assert "decoy" not in res.normalized_tokens_text
    assert "spam" in res.normalized_tokens_text
