"""Format analysis + coaching feedback into readable Telegram HTML messages."""

from __future__ import annotations

from ..analysis.types import AnalysisResult
from ..util import bar, escape_html, format_duration
from .gemini import GeminiInsights
from .rules import CoachingFeedback

_TELEGRAM_MAX_CHARS = 3900


def merge_insights(
    feedback: CoachingFeedback,
    insights: GeminiInsights | None,
    result: AnalysisResult,
) -> CoachingFeedback:
    """Fold optional Gemini audio observations into the rule-based report."""
    if insights is None:
        return feedback

    if not result.song_title and insights.song_guess:
        artist = f" — {insights.artist_guess}" if insights.artist_guess else ""
        feedback.ai_song_guess = f"{insights.song_guess}{artist}"
        if result.score:
            feedback.headline = (
                f"{feedback.ai_song_guess} (heard by AI) · "
                f"{result.score.overall:.0f}/100"
            )

    if insights.accent_and_diction_slips:
        feedback.diction_and_accent = (
            insights.accent_and_diction_slips + feedback.diction_and_accent
        )[:5]

    if insights.slowdown_notes:
        feedback.slowdowns.insert(0, insights.slowdown_notes)
        feedback.slowdowns = feedback.slowdowns[:5]

    if insights.coaching_summary:
        feedback.ai_notes = insights.coaching_summary

    feedback.source = "rules+gemini"
    return feedback


def format_report_html(
    result: AnalysisResult,
    feedback: CoachingFeedback,
    *,
    gemini_enabled: bool = False,
) -> list[str]:
    """Render the complete report as one or two Telegram-safe HTML messages."""
    lines: list[str] = []

    # Header
    lines.append(f"🎤 <b>{escape_html(feedback.headline)}</b>")

    meta_bits: list[str] = [f"⏱ {format_duration(result.duration)}"]
    if result.tonality and result.tonality.has_key:
        meta_bits.append(f"🎼 {escape_html(result.tonality.key_name)}")
    if result.rhythm and result.rhythm.has_tempo:
        meta_bits.append(f"🥁 ~{result.rhythm.tempo_bpm:.0f} BPM")
    meta_bits.append(f"🎵 {result.note_count} notes")
    lines.append(" · ".join(meta_bits))

    if result.reference_available and result.reference_label:
        lines.append(
            f"📎 Compared against reference: <i>{escape_html(result.reference_label)}</i>"
        )
    elif feedback.ai_song_guess and not result.song_title:
        lines.append(
            f"🔎 Recognised from your singing: <b>{escape_html(feedback.ai_song_guess)}</b>"
        )

    # Recording warnings first, so the singer knows if the mic distorted the score
    if result.quality and result.quality.is_compromised:
        lines.append("")
        lines.append("⚠️ <b>Recording check</b>")
        for w in result.quality.warnings[:2]:
            lines.append(f"• {escape_html(w)}")

    # Score breakdown
    if result.score:
        lines.append("")
        lines.append(
            f"📊 <b>Scorecard — {result.score.overall:.0f}/100 ({escape_html(result.score.grade)})</b>"
        )
        for dim in result.score.sorted_dimensions():
            if not dim.measured:
                continue
            meter = bar(dim.score / 100.0, width=8)
            lines.append(
                f"<code>{meter}</code> <b>{dim.score:3.0f}</b> {escape_html(dim.label)}"
            )

    # Strengths
    if feedback.strengths:
        lines.append("")
        lines.append("✅ <b>What worked well</b>")
        for item in feedback.strengths:
            lines.append(f"• {escape_html(item)}")

    # Pitch & tone flaws
    if feedback.flaws:
        lines.append("")
        lines.append("🎯 <b>Flaws &amp; pitch slips</b>")
        for item in feedback.flaws:
            lines.append(f"• {escape_html(item)}")

    # Where you slowed down / timing
    if feedback.slowdowns:
        lines.append("")
        lines.append("⏳ <b>Timing &amp; slowdowns</b>")
        for item in feedback.slowdowns:
            lines.append(f"• {escape_html(item)}")

    # Accent & diction
    if feedback.diction_and_accent:
        lines.append("")
        lines.append("🗣 <b>Diction, vowels &amp; accent slips</b>")
        for item in feedback.diction_and_accent:
            lines.append(f"• {escape_html(item)}")
        if not gemini_enabled:
            lines.append(
                "<i>Tip: add a free Google AI Studio key (ROXY_GEMINI_API_KEY) for "
                "word-by-word accent &amp; lyric listening.</i>"
            )

    # AI coach summary if present
    if feedback.ai_notes:
        lines.append("")
        lines.append("🧠 <b>Coach's take</b>")
        lines.append(escape_html(feedback.ai_notes))

    # Actionable drills
    if feedback.drills:
        lines.append("")
        lines.append("🏋️ <b>How to improve next take</b>")
        for item in feedback.drills:
            lines.append(f"• {escape_html(item)}")

    full = "\n".join(lines)
    if len(full) <= _TELEGRAM_MAX_CHARS:
        return [full]

    # Split cleanly at paragraph boundaries if a long report exceeds Telegram's cap
    chunks: list[str] = []
    current = ""
    for block in full.split("\n\n"):
        candidate = f"{current}\n\n{block}".strip() if current else block
        if len(candidate) <= _TELEGRAM_MAX_CHARS:
            current = candidate
        else:
            if current:
                chunks.append(current)
            current = block[:_TELEGRAM_MAX_CHARS]
    if current:
        chunks.append(current)
    return chunks
