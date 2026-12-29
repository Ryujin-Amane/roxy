"""Key, scale and harmonic analysis.

Because we are analysing a *melody*, the right input is a duration-weighted
pitch-class histogram taken from the detected notes, not an STFT chromagram.
Melodic key finding is the original Krumhansl-Schmuckler problem and that is
what we implement, with the standard Krumhansl-Kessler profiles.

Why it matters for coaching
---------------------------
Knowing the key turns two vague complaints into precise ones:

* "You were out of tune" becomes "*that* G was flat" — still vague.
* With the key we can instead say "every time you hit the 6th degree it sits
  40 cents flat", which is a specific, fixable habit rather than a note-by-note
  accident. That is the difference between a score and a lesson.
"""

from __future__ import annotations

import numpy as np

from ..logging_setup import get_logger
from ..util import PITCH_CLASS_FLAT, PITCH_CLASS_SHARP, midi_to_name
from .types import Note, PitchTrack, Scale, TonalityAnalysis

log = get_logger("tonality")

# Krumhansl-Kessler key profiles: the perceived stability of each scale degree.
_MAJOR_PROFILE = np.array(
    [6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88]
)
_MINOR_PROFILE = np.array(
    [6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17]
)

_MODES: dict[str, np.ndarray] = {
    "major": _MAJOR_PROFILE,
    "minor": _MINOR_PROFILE,
}

# Scales we are willing to name, as step patterns from the tonic.
_SCALE_PATTERNS: dict[str, tuple[str, ...]] = {
    "major": ("W", "W", "H", "W", "W", "W", "H"),
    "natural_minor": ("W", "H", "W", "W", "H", "W", "W"),
}


def analyse_tonality(
    notes: list[Note],
    pitch: PitchTrack | None = None,
) -> TonalityAnalysis:
    """Estimate the key and check how well the singer stayed inside it."""
    chroma = _pitch_class_histogram(notes)
    analysis = TonalityAnalysis(chroma=chroma)

    if chroma.sum() <= 0:
        return analysis

    key_pc, mode, confidence = _best_key(chroma)
    analysis.tonic = key_pc
    analysis.mode = mode
    analysis.key_confidence = confidence
    analysis.key_name = f"{PITCH_CLASS_SHARP[key_pc]} {mode}"

    scale = _make_scale(key_pc, mode, confidence)
    analysis.scale = scale
    analysis.scale_conformance, analysis.off_scale_notes = _conformance(notes, scale)
    analysis.flat_degrees = _degree_bias(notes, key_pc)

    if analysis.key_confidence < 0.12:
        # Not confident enough to name a key. We still keep the degrees we
        # measured, but the report will not claim a key it cannot support.
        analysis.key_name = "unclear key"
        analysis.mode = "unknown"

    log.debug(
        "tonality",
        extra={
            "key": analysis.key_name,
            "confidence": round(analysis.key_confidence, 3),
            "conformance": round(analysis.scale_conformance, 3),
        },
    )
    return analysis


# --------------------------------------------------------------------------
# Chroma
# --------------------------------------------------------------------------


def _pitch_class_histogram(notes: list[Note]) -> np.ndarray:
    """Duration-weighted pitch-class histogram.

    Weighting by duration is deliberate: a singer holds the tonic far longer
    than a passing tone, so duration is a much better proxy for structural
    importance than event count.
    """
    chroma = np.zeros(12, dtype=np.float64)
    for note in notes:
        weight = max(0.04, note.duration) * max(0.25, note.confidence)
        chroma[note.semitone % 12] += weight
    total = float(chroma.sum())
    if total > 0:
        chroma /= total
    return chroma


def _best_key(chroma: np.ndarray) -> tuple[int, str, float]:
    """Correlate the histogram against every rotated profile."""
    best = (0, "major", -1.0)
    centred = chroma - float(np.mean(chroma))
    centred_norm = float(np.linalg.norm(centred))
    if centred_norm < 1e-9:
        return 0, "unknown", 0.0

    for mode, profile in _MODES.items():
        profile_centred = profile - float(np.mean(profile))
        profile_norm = float(np.linalg.norm(profile_centred))
        if profile_norm < 1e-9:
            continue
        for tonic in range(12):
            rotated = np.roll(profile_centred, tonic)
            # Pearson correlation; a good fit is a confident key.
            corr = float(np.dot(centred, rotated) / (centred_norm * profile_norm))
            if corr > best[2]:
                best = (tonic, mode, corr)

    tonic, mode, corr = best
    return int(tonic), mode, float(np.clip(corr, 0.0, 1.0))


# --------------------------------------------------------------------------
# Scales
# --------------------------------------------------------------------------


def _steps_to_pitch_classes(tonic: int, pattern: tuple[str, ...]) -> frozenset[int]:
    intervals = {"W": 2, "H": 1}
    current = 0
    classes = {tonic % 12}
    for step in pattern[:-1]:
        current += intervals[step]
        classes.add((tonic + current) % 12)
    return frozenset(classes)


def _make_scale(tonic: int, mode: str, strength: float) -> Scale | None:
    if mode == "major":
        pattern = _SCALE_PATTERNS["major"]
        name = f"{PITCH_CLASS_SHARP[tonic]} major"
    elif mode == "minor":
        # Natural minor is what singers most often actually produce; harmonic
        # minor's raised 7th is a stylistic choice we do not want to flag.
        pattern = _SCALE_PATTERNS["natural_minor"]
        name = f"{PITCH_CLASS_SHARP[tonic]} minor"
    else:
        return None

    return Scale(
        name=name,
        tonic=tonic % 12,
        mode=mode,
        pitch_classes=_steps_to_pitch_classes(tonic, pattern),
        relative_strength=strength,
    )


def _conformance(
    notes: list[Note], scale: Scale | None
) -> tuple[float, list[tuple[float, int]]]:
    """Fraction of sung time on in-scale degrees, plus where it slipped."""
    if scale is None or not notes:
        return 0.0, []

    total = 0.0
    inside = 0.0
    offenders: list[tuple[float, int]] = []

    for note in notes:
        weight = max(0.02, note.duration)
        total += weight
        if scale.contains(note.semitone):
            inside += weight
        else:
            # Only report a genuine slip: a chromatic passing tone or a blue
            # note is a legitimate choice, whereas a whole sustained note a
            # semitone off the scale usually means the singer lost the key.
            if note.duration >= 0.18 and abs(note.deviation_cents) < 45.0:
                offenders.append((note.start, note.semitone % 12))

    conformance = inside / total if total > 0 else 0.0
    return float(np.clip(conformance, 0.0, 1.0)), offenders


def _degree_bias(notes: list[Note], tonic: int) -> dict[int, float]:
    """Mean cent deviation per scale degree, relative to the tonic.

    This is the single most useful thing in the whole tonality stage. If the
    4th degree is consistently 30 cents flat across a recording, that is not
    ten separate mistakes — it is one habit, and telling the singer so is far
    more useful than ten note-level complaints.
    """
    buckets: dict[int, list[float]] = {}
    for note in notes:
        if note.duration < 0.12 or note.confidence < 0.35:
            continue
        # Measure against equal temperament of the intended note, but discount
        # notes the singer was clearly sliding through.
        if abs(note.settled_cents) > 90:
            continue
        degree = (note.semitone - tonic) % 12
        buckets.setdefault(degree, []).append(note.settled_cents)

    return {
        degree: float(np.mean(values))
        for degree, values in buckets.items()
        # Require a few observations before we call something a habit.
        if len(values) >= 3
    }


def degree_name(degree: int) -> str:
    names = {
        0: "root", 1: "flat 2nd", 2: "2nd", 3: "flat 3rd", 4: "3rd",
        5: "4th", 6: "flat 5th", 7: "5th", 8: "flat 6th", 9: "6th",
        10: "flat 7th", 11: "7th",
    }
    return names.get(degree % 12, f"degree {degree}")


def persistent_issues(
    analysis: TonalityAnalysis, *, min_notes: int = 3, min_cents: float = 22.0
) -> list[tuple[str, float, int]]:
    """Degrees the singer systematically pulls off pitch, worst first.

    Returns ``[(degree_name, mean_cents, count), ...]``.
    """
    if not analysis.flat_degrees:
        return []

    out: list[tuple[str, float, int]] = []
    for degree, mean in analysis.flat_degrees.items():
        if abs(mean) < min_cents:
            continue
        out.append((degree_name(degree), mean, min_notes))

    # Sort by absolute bias, largest first, and cap it — a list of nine
    # habitual errors is not coaching, it is a wall.
    out.sort(key=lambda item: -abs(item[1]))
    return out[:4]


def describe_key(analysis: TonalityAnalysis) -> str:
    if not analysis.has_key:
        return "key unclear from this take"
    tonic = PITCH_CLASS_FLAT[analysis.tonic] if analysis.mode == "minor" else PITCH_CLASS_SHARP[analysis.tonic]
    return (
        f"{tonic} {analysis.mode} "
        f"(confidence {analysis.key_confidence:.0%}, "
        f"{analysis.scale_conformance:.0%} of your singing stayed in key)"
    )


def reference_note_name(note: Note) -> str:
    return midi_to_name(note.semitone)
