"""Scoring engine: converts acoustic measurements into a 0-100 report.

Calibration philosophy
----------------------
* A genuinely good amateur cover should score in the 72-86 range.
* A beginner with noticeable pitch/tempo slips should land around 50-68.
* An off-key, unsteady recording should fall below 48.
* No single bad dimension zeroes out the rest, and unmeasured dimensions (for
  example, when a recording is too short for vibrato/jitter) are excluded from
  the denominator rather than given a fake 50.
"""

from __future__ import annotations

import numpy as np

from ..util import format_duration, midi_to_name
from .types import (
    AlignmentResult,
    ArticulationAnalysis,
    DimensionScore,
    DynamicsAnalysis,
    IntonationIssue,
    Note,
    Phrase,
    RhythmAnalysis,
    SoundReport,
    TimbreAnalysis,
    TonalityAnalysis,
)


def score_performance(
    *,
    notes: list[Note],
    phrases: list[Phrase],
    rhythm: RhythmAnalysis | None,
    tonality: TonalityAnalysis | None,
    timbre: TimbreAnalysis | None,
    dynamics: DynamicsAnalysis | None,
    articulation: ArticulationAnalysis | None,
    alignment: AlignmentResult | None,
    duration: float,
) -> tuple[SoundReport, list[IntonationIssue]]:
    """Compute per-dimension scores, weighted overall grade, and intonation issues."""
    dimensions: list[DimensionScore] = []
    issues = find_intonation_issues(notes, tonality)

    # 1. Pitch Accuracy (32% weight — the anchor of singing quality)
    dimensions.append(_score_pitch_accuracy(notes, alignment))

    # 2. Pitch Stability & Control (16% weight)
    dimensions.append(_score_pitch_stability(notes))

    # 3. Rhythm & Tempo Consistency (20% weight)
    dimensions.append(_score_rhythm(rhythm, notes, alignment))

    # 4. Key & Scale Conformance (12% weight)
    dimensions.append(_score_tonality(tonality))

    # 5. Vocal Tone & Breath Support (10% weight)
    dimensions.append(_score_tone(timbre))

    # 6. Dynamics & Expression (5% weight)
    dimensions.append(_score_dynamics(dynamics))

    # 7. Articulation & Phrasing (5% weight)
    dimensions.append(_score_articulation(articulation, phrases))

    measured = [d for d in dimensions if d.measured and d.weight > 0]
    if measured:
        total_w = sum(d.weight for d in measured)
        overall = sum(d.score * d.weight for d in measured) / total_w
    else:
        overall = 0.0

    # Confidence reflects how much vocal evidence we actually had
    note_factor = min(1.0, len(notes) / 18.0)
    dur_factor = min(1.0, duration / 20.0)
    confidence = float(np.clip(0.55 * note_factor + 0.45 * dur_factor, 0.1, 1.0))

    report = SoundReport(
        dimensions=dimensions,
        overall=float(np.clip(overall, 0.0, 100.0)),
        confidence=confidence,
    )
    return report, issues


# --------------------------------------------------------------------------
# Dimension scorers
# --------------------------------------------------------------------------


def _score_pitch_accuracy(
    notes: list[Note], alignment: AlignmentResult | None
) -> DimensionScore:
    if not notes:
        return DimensionScore(
            key="pitch",
            label="Pitch Accuracy",
            score=0.0,
            weight=0.32,
            summary="No clear sung notes detected.",
            measured=False,
        )

    # Prefer reference-aligned errors if a reference track was supplied
    ref_errors = [
        abs(n.reference_error_cents)
        for n in notes
        if n.reference_error_cents is not None
    ]
    if alignment is not None and len(ref_errors) >= max(4, len(notes) // 3):
        arr = np.asarray(ref_errors, dtype=np.float64)
        mean_abs = float(np.mean(arr))
        within_50 = float(np.count_nonzero(arr <= 50.0) / arr.size)
        within_25 = float(np.count_nonzero(arr <= 25.0) / arr.size)
        score = 100.0 - max(0.0, mean_abs - 10.0) * 1.15
        score = 0.55 * score + 0.45 * (within_50 * 100.0)
        summary = (
            f"{within_50:.0%} within ±50¢ of reference (avg error {mean_abs:.0f}¢)"
        )
        return DimensionScore(
            key="pitch",
            label="Pitch Accuracy",
            score=float(np.clip(score, 0.0, 100.0)),
            weight=0.32,
            summary=summary,
            evidence={
                "mean_abs_cents": round(mean_abs, 1),
                "within_50": round(within_50, 3),
                "within_25": round(within_25, 3),
                "mode": "reference",
            },
        )

    # Self-contained intonation against settled note centres
    errs = np.array([abs(n.settled_cents) for n in notes], dtype=np.float64)
    weights = np.array([max(0.08, n.duration) for n in notes], dtype=np.float64)
    mean_abs = float(np.average(errs, weights=weights))
    within_50 = float(np.average((errs <= 50.0).astype(float), weights=weights))
    within_25 = float(np.average((errs <= 25.0).astype(float), weights=weights))

    # Map ~12¢ avg error -> 92, ~28¢ -> 75, ~50¢ -> 50
    score_from_err = 104.0 - mean_abs * 1.1
    score = 0.50 * score_from_err + 0.30 * (within_25 * 100.0) + 0.20 * (within_50 * 100.0)
    summary = f"{within_50:.0%} within ±50¢ ({mean_abs:.0f}¢ avg off centre)"
    return DimensionScore(
        key="pitch",
        label="Pitch Accuracy",
        score=float(np.clip(score, 0.0, 100.0)),
        weight=0.32,
        summary=summary,
        evidence={
            "mean_abs_cents": round(mean_abs, 1),
            "within_50": round(within_50, 3),
            "within_25": round(within_25, 3),
            "mode": "self",
        },
    )


def _score_pitch_stability(notes: list[Note]) -> DimensionScore:
    sustained = [n for n in notes if n.duration >= 0.16]
    if len(sustained) < 2:
        return DimensionScore(
            key="stability",
            label="Pitch Stability",
            score=70.0,
            weight=0.16,
            summary="Too few sustained notes to score stability reliably.",
            measured=False,
        )

    effective_stabs = []
    for n in sustained:
        s = n.stability_cents
        if n.vibrato.present and not n.vibrato.unsteady:
            # Periodic vibrato oscillation shouldn't be penalised as pitch wobble.
            vib_rms = n.vibrato.extent_cents / (2.0 * np.sqrt(2.0))
            s = max(0.0, s - 0.85 * vib_rms)
        effective_stabs.append(s)

    stabs = np.array(effective_stabs, dtype=np.float64)
    drifts = np.array([abs(n.drift_cents) for n in sustained], dtype=np.float64)
    median_stab = float(np.median(stabs))
    median_drift = float(np.median(drifts))

    # Allow reasonable vibrato without penalising stability
    vib_unsteady = sum(1 for n in sustained if n.vibrato.present and n.vibrato.unsteady)
    unsteady_penalty = min(15.0, vib_unsteady * 4.0)

    raw = 102.0 - max(0.0, median_stab - 10.0) * 1.05 - max(0.0, median_drift - 12.0) * 0.45 - unsteady_penalty
    score = float(np.clip(raw, 0.0, 100.0))
    summary = f"Median hold wobble {median_stab:.0f}¢, end-of-note drift {median_drift:.0f}¢"
    return DimensionScore(
        key="stability",
        label="Pitch Stability",
        score=score,
        weight=0.16,
        summary=summary,
        evidence={
            "median_stability_cents": round(median_stab, 1),
            "median_drift_cents": round(median_drift, 1),
        },
    )


def _score_rhythm(
    rhythm: RhythmAnalysis | None,
    notes: list[Note],
    alignment: AlignmentResult | None,
) -> DimensionScore:
    if rhythm is None or len(notes) < 4:
        return DimensionScore(
            key="rhythm",
            label="Rhythm & Timing",
            score=0.0,
            weight=0.20,
            summary="Not enough rhythmic events to measure groove.",
            measured=False,
        )

    # Combine beat-grid fit, onset regularity, and timing spread
    consistency_ms = rhythm.timing_consistency_ms
    consistency_score = 100.0 - max(0.0, consistency_ms - 25.0) * 0.55
    grid_score = rhythm.tempo_stability * 100.0 if rhythm.has_tempo else 68.0
    reg_score = rhythm.onset_regularity * 100.0

    score = 0.42 * consistency_score + 0.36 * grid_score + 0.22 * reg_score
    if alignment is not None and alignment.slow_regions:
        score -= min(12.0, len(alignment.slow_regions) * 4.0)

    score = float(np.clip(score, 0.0, 100.0))
    tempo_str = f"{rhythm.tempo_bpm:.0f} BPM, " if rhythm.has_tempo else ""
    summary = f"{tempo_str}timing spread ±{consistency_ms:.0f} ms"
    return DimensionScore(
        key="rhythm",
        label="Rhythm & Timing",
        score=score,
        weight=0.20,
        summary=summary,
        evidence={
            "tempo_bpm": round(rhythm.tempo_bpm, 1),
            "consistency_ms": round(consistency_ms, 1),
            "tempo_stability": round(rhythm.tempo_stability, 3),
        },
    )


def _score_tonality(tonality: TonalityAnalysis | None) -> DimensionScore:
    if tonality is None or not tonality.has_key:
        return DimensionScore(
            key="tonality",
            label="Key & Scale",
            score=0.0,
            weight=0.12,
            summary="Key could not be established confidently.",
            measured=False,
        )

    conf = tonality.scale_conformance * 100.0
    off_penalty = min(20.0, len(tonality.off_scale_notes) * 4.5)
    score = float(np.clip(conf - off_penalty * 0.5, 0.0, 100.0))
    summary = f"{tonality.key_name} ({tonality.scale_conformance:.0%} in-scale)"
    return DimensionScore(
        key="tonality",
        label="Key & Scale",
        score=score,
        weight=0.12,
        summary=summary,
        evidence={
            "key": tonality.key_name,
            "conformance": round(tonality.scale_conformance, 3),
            "off_scale_count": len(tonality.off_scale_notes),
        },
    )


def _score_tone(timbre: TimbreAnalysis | None) -> DimensionScore:
    if timbre is None or not timbre.measured:
        return DimensionScore(
            key="tone",
            label="Tone & Support",
            score=0.0,
            weight=0.10,
            summary="Tone quality could not be measured reliably.",
            measured=False,
        )

    # Clear voice: HNR ~16-24 dB, jitter <1.2%, shimmer <4.5%
    hnr_score = float(np.clip((timbre.hnr_db - 6.0) / 16.0 * 100.0, 20.0, 100.0))
    stability_penalty = timbre.roughness * 35.0 + timbre.tension * 18.0
    breath_penalty = max(0.0, timbre.breathiness - 0.55) * 30.0
    score = float(np.clip(hnr_score - stability_penalty - breath_penalty + 10.0, 0.0, 100.0))
    summary = f"{timbre.voice_type} (HNR {timbre.hnr_db:.1f} dB)"
    return DimensionScore(
        key="tone",
        label="Tone & Support",
        score=score,
        weight=0.10,
        summary=summary,
        evidence={
            "hnr_db": round(timbre.hnr_db, 1),
            "jitter_pct": round(timbre.jitter_percent, 2),
            "shimmer_pct": round(timbre.shimmer_percent, 2),
            "voice_type": timbre.voice_type,
        },
    )


def _score_dynamics(dynamics: DynamicsAnalysis | None) -> DimensionScore:
    if dynamics is None or dynamics.range_db <= 0:
        return DimensionScore(
            key="dynamics",
            label="Dynamics",
            score=0.0,
            weight=0.05,
            summary="Dynamics could not be measured.",
            measured=False,
        )

    # Ideal phrase dynamic span sits around 10-24 dB
    score = 52.0 + dynamics.variation * 46.0
    if dynamics.clipping:
        score -= 10.0
    score = float(np.clip(score, 0.0, 100.0))
    summary = f"{dynamics.phrase_range_db:.1f} dB phrase range"
    return DimensionScore(
        key="dynamics",
        label="Dynamics",
        score=score,
        weight=0.05,
        summary=summary,
        evidence={"phrase_range_db": round(dynamics.phrase_range_db, 1)},
    )


def _score_articulation(
    articulation: ArticulationAnalysis | None, phrases: list[Phrase]
) -> DimensionScore:
    if articulation is None or not articulation.measured:
        return DimensionScore(
            key="articulation",
            label="Diction & Phrasing",
            score=0.0,
            weight=0.05,
            summary="Diction could not be measured.",
            measured=False,
        )

    clarity_pts = articulation.consonant_clarity * 45.0
    vowel_pts = articulation.vowel_stability * 35.0
    scoop_pts = (1.0 - min(1.0, articulation.scoop_ratio * 1.5)) * 20.0
    score = float(np.clip(clarity_pts + vowel_pts + scoop_pts, 0.0, 100.0))
    summary = (
        f"Clarity {articulation.consonant_clarity:.0%}, "
        f"{articulation.slurred_transitions} scooped entries"
    )
    return DimensionScore(
        key="articulation",
        label="Diction & Phrasing",
        score=score,
        weight=0.05,
        summary=summary,
        evidence={
            "consonant_clarity": round(articulation.consonant_clarity, 2),
            "vowel_stability": round(articulation.vowel_stability, 2),
            "slurred_transitions": articulation.slurred_transitions,
        },
    )


# --------------------------------------------------------------------------
# Issue extraction
# --------------------------------------------------------------------------


def find_intonation_issues(
    notes: list[Note],
    tonality: TonalityAnalysis | None,
    *,
    limit: int = 6,
) -> list[IntonationIssue]:
    """Extract the most noticeable pitch flaws with timestamps."""
    issues: list[IntonationIssue] = []

    for note in notes:
        if note.duration < 0.14 or note.confidence < 0.4:
            continue

        # Prefer reference error when present
        if note.reference_error_cents is not None:
            err = note.reference_error_cents
            note_lbl = midi_to_name(note.reference_midi or note.semitone)
        else:
            err = note.settled_cents
            note_lbl = note.name

        abs_err = abs(err)
        if abs_err >= 32.0:
            kind = "sharp" if err > 0 else "flat"
            issues.append(
                IntonationIssue(
                    at=note.start,
                    kind=kind,
                    magnitude_cents=err,
                    note_name=note_lbl,
                    detail=f"at {format_duration(note.start)} on {note_lbl}: {abs_err:.0f}¢ {kind}",
                )
            )
            continue

        if abs(note.attack_cents - note.settled_cents) >= 55.0 and note.duration >= 0.25:
            issues.append(
                IntonationIssue(
                    at=note.start,
                    kind="scoop",
                    magnitude_cents=note.attack_cents - note.settled_cents,
                    note_name=note_lbl,
                    detail=f"at {format_duration(note.start)} on {note_lbl}: scooped into the note",
                )
            )
            continue

        if note.stability_cents >= 45.0 and note.duration >= 0.3 and not note.vibrato.present:
            issues.append(
                IntonationIssue(
                    at=note.start,
                    kind="unstable",
                    magnitude_cents=note.stability_cents,
                    note_name=note_lbl,
                    detail=f"at {format_duration(note.start)} on {note_lbl}: pitch wobbled ±{note.stability_cents:.0f}¢",
                )
            )

    if tonality and tonality.off_scale_notes:
        for at, pc in tonality.off_scale_notes[:2]:
            issues.append(
                IntonationIssue(
                    at=at,
                    kind="off_scale",
                    magnitude_cents=100.0,
                    note_name=midi_to_name(60 + pc, with_octave=False),
                    detail=f"at {format_duration(at)}: stepped outside {tonality.key_name}",
                )
            )

    issues.sort(key=lambda i: -abs(i.magnitude_cents))
    return issues[:limit]
