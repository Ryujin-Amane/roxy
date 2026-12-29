"""Tests for coaching generation, Gemini JSON parsing, and HTML formatting."""

from __future__ import annotations

from pathlib import Path

from roxy.analysis import analyse_audio
from roxy.coaching import (
    GeminiInsights,
    build_rule_coaching,
    format_report_html,
    merge_insights,
)
from roxy.config import build_settings


def test_rule_coaching_and_html_formatting(off_pitch_wav: Path) -> None:
    cfg = build_settings({"ROXY_MIN_AUDIO_SECONDS": "2.0"})
    res = analyse_audio(off_pitch_wav, song_title="Test Song", settings=cfg, render_plot=False)

    fb = build_rule_coaching(res)
    assert fb.headline
    assert fb.flaws
    assert fb.slowdowns
    assert fb.drills

    insights = GeminiInsights(
        song_guess="Test Song",
        artist_guess="Tester",
        accent_and_diction_slips=["at 0:02 softened the 't' consonant"],
        slowdown_notes="Pulled back noticeably in the final 3 notes.",
        coaching_summary="Solid breath energy; focus on keeping pitch centred when slowing down.",
    )
    merged = merge_insights(fb, insights, res)
    assert merged.source == "rules+gemini"

    chunks = format_report_html(res, merged, gemini_enabled=True)
    assert len(chunks) >= 1
    assert all(len(c) <= 3900 for c in chunks)
    assert "Test Song" in chunks[0]
    assert "softened the &#x27;t&#x27;" in chunks[0] or "softened the 't'" in chunks[0]
