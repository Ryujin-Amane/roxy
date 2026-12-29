"""Dynamics, vocal range and recording-quality advisories."""

from __future__ import annotations

import numpy as np

from ..logging_setup import get_logger
from .dsp import EPS, frame_signal
from .types import (
    AudioBuffer,
    DynamicsAnalysis,
    Note,
    PitchTrack,
    RecordingQuality,
    VoiceRange,
)

log = get_logger("dynamics")


# --------------------------------------------------------------------------
# Dynamics
# --------------------------------------------------------------------------


def analyse_dynamics(
    buffer: AudioBuffer, notes: list[Note] | None = None
) -> DynamicsAnalysis:
    """Measure loudness range and how much the singer used it."""
    out = DynamicsAnalysis()
    samples = buffer.samples.astype(np.float64)
    if samples.size < 1024:
        return out

    frame = max(512, int(buffer.sample_rate * 0.03))
    hop = max(128, frame // 2)
    frames = frame_signal(samples, frame, hop)
    if frames.size == 0:
        return out
    db = 10.0 * np.log10(np.maximum(np.mean(frames**2, axis=1), EPS))

    # Only frames that contain singing; silence would otherwise dominate.
    voiced_db = db[db > (buffer.noise_floor_db + 6.0)] if buffer.noise_floor_db > -100 else db
    if voiced_db.size < 4:
        voiced_db = db[db > -60.0]
    if voiced_db.size < 4:
        voiced_db = db

    out.mean_db = float(np.mean(voiced_db))
    out.min_db = float(np.min(voiced_db))
    out.max_db = float(np.max(voiced_db))
    out.p10_db = float(np.percentile(voiced_db, 10))
    out.p90_db = float(np.percentile(voiced_db, 90))
    out.range_db = float(out.max_db - out.min_db)

    # The 10-90 span is the musically meaningful range: it ignores the single
    # loudest and quietest frames, which are usually transients.
    out.phrase_range_db = float(out.p90_db - out.p10_db)

    # A useful dynamic performance uses roughly 12-25 dB between its quiet and
    # loud passages. Below about 8 dB it sounds flat and unengaged, no matter
    # how accurate the notes are.
    out.variation = float(np.clip((out.phrase_range_db - 4.0) / 18.0, 0.0, 1.0))
    out.monotone = out.phrase_range_db < 7.5
    out.clipping = buffer.clipping_ratio > 0.005

    if notes:
        loudness = np.array([n.loudness_db for n in notes], dtype=np.float64)
        if loudness.size >= 4:
            # Note-level range is smaller than frame-level by construction; use
            # it to detect a take that never changes gear at all.
            note_range = float(np.percentile(loudness, 90) - np.percentile(loudness, 10))
            out.phrase_range_db = float(max(out.phrase_range_db, note_range))

    return out


# --------------------------------------------------------------------------
# Vocal range
# --------------------------------------------------------------------------


def analyse_range(notes: list[Note], pitch: PitchTrack | None = None) -> VoiceRange:
    """Find the sung range plus the tessitura (the 10th-90th percentile)."""
    out = VoiceRange()
    if not notes:
        return out

    midis = np.array([n.semitone for n in notes], dtype=np.float64)
    if midis.size == 0:
        return out

    out.low_midi = float(np.min(midis))
    out.high_midi = float(np.max(midis))
    out.tessitura_low = float(np.percentile(midis, 10))
    out.tessitura_high = float(np.percentile(midis, 90))
    return out


def classify_voice_type(voice_range: VoiceRange, *, is_female_typical: bool | None = None) -> str:
    """Rough voice-part guess from the sung range.

    We are explicit that this is a guess from one take: range alone cannot
    determine voice type, and telling somebody they are a baritone because they
    sang low once would be obnoxious. So the labels stay descriptive.
    """
    if voice_range.span_semitones <= 0:
        return "unknown"

    high_midi = voice_range.high_midi
    low_midi = voice_range.low_midi

    # These boundaries come from typical choral ranges (MIDI: C4 = 60).
    if high_midi < 55 and low_midi < 45:
        return "bass-baritone range"
    if high_midi < 60:
        return "baritone range"
    if high_midi < 65:
        return "tenor range"
    if low_midi >= 48 and high_midi >= 72:
        return "soprano range"
    if low_midi >= 45 and high_midi >= 69:
        return "mezzo-soprano range"
    if low_midi >= 43:
        return "alto / low mezzo range"
    return "wide range (spans both typical registers)"


def register_break_guess(notes: list[Note]) -> float | None:
    """Guess where the passaggio sits, from where stability drops.

    A register change shows up as a cluster of notes that are markedly less
    stable than their neighbours and slightly under pitch on the way up. This
    is a heuristic; we only ever mention it as a suggestion.
    """
    sustained = [n for n in notes if n.is_sustained and n.confidence > 0.4]
    if len(sustained) < 8:
        return None

    midis = np.array([n.semitone for n in sustained], dtype=np.float64)
    stability = np.array([n.stability_cents for n in sustained], dtype=np.float64)

    width = max(3, len(sustained) // 5)
    scores: list[tuple[float, float]] = []
    for i in range(len(sustained) - width):
        local = float(np.mean(stability[i : i + width]))
        centre = float(np.median(midis[i : i + width]))
        scores.append((local, centre))

    if not scores:
        return None

    worst = max(scores, key=lambda item: item[0])
    baseline = float(np.median(stability))
    if worst[0] < baseline * 1.6:
        return None
    return worst[1]


# --------------------------------------------------------------------------
# Recording quality
# --------------------------------------------------------------------------


def assess_recording(buffer: AudioBuffer) -> RecordingQuality:
    """Produce advisories about the *capture*, kept separate from the singing.

    This stage exists so the report never blames a singer for a bad
    microphone. If the input clipped or is buried in hiss, intonation
    measurements are unreliable, and the honest thing to do is say so before
    quoting a score.
    """
    quality = RecordingQuality(snr_db=buffer.snr_db, clipping=buffer.is_clipped)

    if buffer.is_quiet:
        quality.warnings.append(
            f"The recording is quiet (average {buffer.rms_db:.0f} dBFS). "
            "Roxy had to work hard to hear you, and quiet takes tend to "
            "measure as less steady than they really are."
        )
    if buffer.is_clipped:
        quality.warnings.append(
            "The input is clipping — the peaks are running into the ceiling. "
            "Clipping adds distortion that makes pitch tracking less accurate, "
            "so pull the input gain back a little and re-record if you can."
        )
    if buffer.is_noisy:
        quality.warnings.append(
            f"There is a lot of background noise (about {buffer.snr_db:.0f} dB "
            "of headroom). A quieter room, or singing closer to the mic, will "
            "make the pitch report noticeably more accurate."
        )
    if buffer.silence_ratio > 0.55:
        quality.warnings.append(
            f"{buffer.silence_ratio:.0%} of the clip is silence, so only part "
            "of it could be analysed."
        )
    if buffer.duration < 18.0:
        quality.warnings.append(
            "Short takes are noisy statistically — a few notes can move the "
            "score a lot. 30-90 seconds gives a much more stable picture."
        )

    if not buffer.is_clipped and buffer.peak_db > -12.0:
        quality.positives.append("Good, healthy recording level.")
    if buffer.snr_db >= 22.0:
        quality.positives.append("Clean signal with very little background noise.")
    if 20.0 <= buffer.duration <= 150.0:
        quality.positives.append("A good length for a reliable assessment.")

    return quality
