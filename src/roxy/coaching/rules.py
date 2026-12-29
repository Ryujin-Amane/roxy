"""Deterministic rule-based vocal coach (100% free, offline, always runs)."""

from __future__ import annotations

from dataclasses import dataclass, field

from ..analysis.dynamics import classify_voice_type, register_break_guess
from ..analysis.rhythm import tempo_drift_bpm
from ..analysis.timbre import advice_for as timbre_advice_for
from ..analysis.tonality import persistent_issues
from ..analysis.types import AnalysisResult
from ..util import format_duration, grade_word, midi_to_name


@dataclass(slots=True)
class CoachingFeedback:
    headline: str
    strengths: list[str] = field(default_factory=list)
    flaws: list[str] = field(default_factory=list)
    slowdowns: list[str] = field(default_factory=list)
    diction_and_accent: list[str] = field(default_factory=list)
    drills: list[str] = field(default_factory=list)
    ai_notes: str = ""
    ai_song_guess: str = ""
    source: str = "rules"  # "rules" | "rules+gemini"


def build_rule_coaching(result: AnalysisResult) -> CoachingFeedback:
    """Turn raw DSP measurements into specific, actionable singing feedback."""
    score = result.score
    overall = score.overall if score else 0.0
    headline = f"Overall {overall:.0f}/100 — {grade_word(overall).capitalize()} take"
    if result.song_title:
        artist = f" ({result.song_artist})" if result.song_artist else ""
        headline = f"{result.song_title}{artist} · {headline}"

    strengths = _collect_strengths(result)
    flaws = _collect_flaws(result)
    slowdowns = _collect_slowdowns(result)
    diction = _collect_diction(result)
    drills = _collect_drills(result)

    return CoachingFeedback(
        headline=headline,
        strengths=strengths,
        flaws=flaws,
        slowdowns=slowdowns,
        diction_and_accent=diction,
        drills=drills,
        source="rules",
    )


def _collect_strengths(result: AnalysisResult) -> list[str]:
    out: list[str] = []
    score = result.score
    if score:
        for dim in sorted(
            [d for d in score.dimensions if d.measured],
            key=lambda d: -d.score,
        )[:2]:
            if dim.score >= 70.0:
                out.append(f"{dim.label} ({dim.score:.0f}/100): {dim.summary}")

    if result.voice_range and result.voice_range.span_semitones > 0:
        vtype = classify_voice_type(result.voice_range)
        out.append(
            f"Sung range: {result.voice_range.describe()} — sits in a {vtype}."
        )

    vib_notes = [n for n in result.notes if n.vibrato.present and not n.vibrato.unsteady]
    if vib_notes:
        sample = vib_notes[0].vibrato
        out.append(f"Natural vibrato detected ({sample.describe()}).")

    if not out:
        out.append("You completed a full phrase-able take with measurable pitch contours.")
    return out[:3]


def _collect_flaws(result: AnalysisResult) -> list[str]:
    out: list[str] = []

    # Reference transposition note if applicable
    if result.alignment and abs(result.alignment.transposition_semitones) >= 1.0:
        st = result.alignment.transposition_semitones
        direction = "higher" if st > 0 else "lower"
        out.append(
            f"Note: you sang {abs(st):.0f} semitones {direction} than the reference track "
            "(scores were adjusted so key transposition didn't unfairly penalise you)."
        )

    # Habitual scale-degree bias
    if result.tonality and result.tonality.has_key:
        for deg_name, bias_cents, _ in persistent_issues(result.tonality)[:2]:
            direction = "sharp" if bias_cents > 0 else "flat"
            out.append(
                f"Recurring habit: your {deg_name} degree in {result.tonality.key_name} "
                f"consistently lands ~{abs(bias_cents):.0f}¢ {direction}."
            )

    # Specific timestamped pitch slips
    for issue in result.intonation_issues[:3]:
        out.append(f"Pitch slip {issue.detail}.")

    # Register break hint
    brk = register_break_guess(result.notes)
    if brk is not None:
        out.append(
            f"Possible register transition around {midi_to_name(brk)} — stability dipped there."
        )

    # Tone/breath tips
    for tip in timbre_advice_for(result.timbre)[:2]:
        out.append(tip)

    # Dynamics
    if result.dynamics and result.dynamics.monotone:
        out.append(
            f"Dynamics stayed narrow ({result.dynamics.phrase_range_db:.1f} dB range) — "
            "more contrast between verse and peak notes will bring the phrasing alive."
        )

    if not out:
        out.append("No glaring pitch or tone faults stood out — focus on polish and expression.")
    return out[:6]


def _collect_slowdowns(result: AnalysisResult) -> list[str]:
    out: list[str] = []

    if result.alignment and result.alignment.slow_regions:
        for s, e, pct in result.alignment.slow_regions[:3]:
            out.append(
                f"Slowed vs. reference between {format_duration(s)}–{format_duration(e)} "
                f"(~{pct:.0f}% slower pacing)."
            )

    if result.articulation and result.articulation.slowdown_segments:
        for s, e, pct in result.articulation.slowdown_segments[:3]:
            out.append(
                f"Pacing slowed around {format_duration(s)}–{format_duration(e)} "
                f"(~{pct:.0f}% wider note spacing than your baseline)."
            )

    start_bpm, end_bpm = tempo_drift_bpm(result.rhythm, result.notes) if result.rhythm else (0.0, 0.0)
    if start_bpm > 0 and end_bpm > 0:
        pct_change = (end_bpm - start_bpm) / start_bpm * 100.0
        if pct_change <= -9.0:
            out.append(
                f"Global slowdown: started around {start_bpm:.0f} BPM and drifted down to "
                f"~{end_bpm:.0f} BPM ({abs(pct_change):.0f}% slower by the end)."
            )
        elif pct_change >= 9.0:
            out.append(
                f"Global rush: started around {start_bpm:.0f} BPM and crept up to "
                f"~{end_bpm:.0f} BPM ({pct_change:.0f}% faster by the end)."
            )

    for t_issue in result.timing_issues[:3]:
        if t_issue.kind in {"dragged", "hesitation"} or t_issue.kind == "rushed":
            out.append(f"At {format_duration(t_issue.at)}: {t_issue.detail}.")

    if not out:
        if result.rhythm and result.rhythm.has_tempo:
            out.append(
                f"Pulse held steady around {result.rhythm.tempo_bpm:.0f} BPM with no major slowdowns."
            )
        else:
            out.append("Free-time phrasing — no abrupt drag or slowdown spikes detected.")
    return out[:5]


def _collect_diction(result: AnalysisResult) -> list[str]:
    out: list[str] = []
    art = result.articulation
    if art is None or not art.measured:
        return ["Diction clarity could not be measured reliably on this clip."]

    if art.consonant_clarity < 0.45:
        out.append(
            "Consonant attacks sounded soft/muffled — crisper starting consonants (T, K, P, S) "
            "will sharpen rhythm and word clarity."
        )
    elif art.consonant_clarity >= 0.72:
        out.append("Clear consonant attacks and crisp syllable boundaries.")

    if art.scoop_ratio > 0.30:
        stamps = ", ".join(format_duration(t) for t in art.slur_timestamps[:3])
        extra = f" (e.g. {stamps})" if stamps else ""
        out.append(
            f"Scooped or slurred into {art.scoop_ratio:.0%} of notes{extra} — aim to "
            "start cleanly on the vowel centre instead of sliding up from underneath."
        )

    if art.vowel_stability < 0.55:
        out.append(
            "Vowel shapes wandered slightly on held notes — keep tongue and jaw steady once "
            "you land on the vowel."
        )

    if not out:
        out.append("Clean vowel hold and balanced syllable articulation.")
    return out[:4]


def _collect_drills(result: AnalysisResult) -> list[str]:
    drills: list[str] = []
    score = result.score
    weakest_keys = (
        [d.key for d in score.by_score() if d.measured][:2] if score else []
    )

    for key in weakest_keys:
        if key == "pitch":
            drills.append(
                "Pitch drill: sing the tricky phrase slowly on a single 'oo' or 'ah' vowel "
                "against a drone/piano note to lock intonation before adding lyrics."
            )
        elif key == "stability":
            drills.append(
                "Stability drill: hold long notes on 'lip trills' or a gentle 'vvv' for 4 beats "
                "at steady airflow to stop end-of-note pitch sag."
            )
        elif key == "rhythm":
            drills.append(
                "Groove drill: speak the lyrics in strict rhythm over a metronome (around "
                f"{result.rhythm.tempo_bpm:.0f} BPM if in time) before singing the melody."
                if result.rhythm and result.rhythm.has_tempo
                else "Groove drill: tap a steady pulse on your thigh and speak the lyrics in time before singing."
            )
        elif key == "tonality":
            drills.append(
                "Key anchor drill: hum the root note of the song between phrases so your ear "
                "keeps the tonal centre."
            )
        elif key == "tone":
            drills.append(
                "Support drill: hiss on 'sss' for 10 seconds with ribs expanded, then sing the "
                "phrase with the same steady abdominal engagement."
            )
        elif key == "dynamics":
            drills.append(
                "Expression drill: mark one phrase soft (mp) and the chorus peak strong (f) so "
                "your voice tells a clearer story."
            )
        elif key == "articulation":
            drills.append(
                "Diction drill: whisper-speak the words with exaggerated crisp consonants, then "
                "sing it back keeping the vowel centres clean."
            )

    if not drills:
        drills.append(
            "Record one more take focusing on your favourite phrase and compare the pitch map."
        )
    return drills[:2]
