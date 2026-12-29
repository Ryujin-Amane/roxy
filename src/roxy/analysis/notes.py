"""Note segmentation: pitch contour in, discrete sung notes out.

This is the step that turns "here is a wobbly line of frequencies" into "you
sang G4 at 0:12, held for 1.4 s, 38 cents flat, and drifted another 20 cents
sharper across the note". Everything the coach says is built on these notes, so
the segmentation is deliberately conservative: we would rather merge two similar
notes than invent a boundary that does not exist.

Two decisions worth knowing about:

* **Attack frames are excluded from the note centre.** Almost every singer
  scoops or slides into a note. Measuring intonation across the whole note
  would systematically report a flatness that is really just normal technique.
  We report the attack separately as ``attack_cents``.
* **Vibrato is measured, not assumed.** A wide, slow oscillation inside one
  note would otherwise look like terrible intonation, when it may well be
  exactly what the style calls for.
"""

from __future__ import annotations

import numpy as np

from ..logging_setup import get_logger
from .dsp import EPS, autocorrelation, smooth
from .pitch import frame_loudness_db
from .types import AudioBuffer, Note, Phrase, PitchTrack, Vibrato

log = get_logger("notes")

# --- Segmentation thresholds ------------------------------------------------
# A new note is declared when the contour moves this far from the running centre
# of the current note and stays there.
_PITCH_CHANGE_SEMITONES = 0.62
_CHANGE_HOLD_FRAMES = 3
# Unvoiced gaps longer than this always end a note.
_GAP_SECONDS = 0.055
# Anything shorter than this is a tracking artefact, not a note.
_MIN_NOTE_SECONDS = 0.06
# First N seconds of a note are treated as the attack.
_ATTACK_SECONDS = 0.08
# How long a note must be before vibrato is worth estimating.
_VIBRATO_MIN_SECONDS = 0.32
_VIBRATO_RATE_RANGE = (3.5, 8.5)
# A phrase break is a breath, not a staccato note change.
_PHRASE_GAP_SECONDS = 0.34


def segment_notes(
    pitch: PitchTrack,
    buffer: AudioBuffer,
    *,
    min_note_seconds: float = _MIN_NOTE_SECONDS,
) -> list[Note]:
    """Split a pitch contour into discrete notes."""
    if not pitch.voiced.any():
        return []

    loudness = frame_loudness_db(buffer, pitch.times)
    spans = _contiguous_spans(pitch.voiced, pitch)
    notes: list[Note] = []

    for span_start, span_end in spans:
        for note_start, note_end in _split_span(pitch, span_start, span_end):
            duration = (note_end - note_start + 1) * pitch.hop
            if duration < min_note_seconds:
                continue
            note = _build_note(
                pitch,
                loudness,
                len(notes),
                note_start,
                note_end,
            )
            if note is not None:
                notes.append(note)

    log.debug("segmented notes", extra={"count": len(notes)})
    return notes


# --------------------------------------------------------------------------
# Span detection
# --------------------------------------------------------------------------


def _contiguous_spans(voiced: np.ndarray, pitch: PitchTrack) -> list[tuple[int, int]]:
    """Index ranges of consecutive voiced frames, bridging tiny dropouts."""
    spans: list[tuple[int, int]] = []
    max_gap = max(1, int(_GAP_SECONDS / max(pitch.hop, EPS)))
    n = voiced.size
    i = 0
    while i < n:
        if not voiced[i]:
            i += 1
            continue
        start = i
        gap = 0
        end = i
        j = i
        while j < n:
            if voiced[j]:
                end = j
                gap = 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            j += 1
        spans.append((start, end))
        i = end + max_gap + 1
    return spans


def _split_span(pitch: PitchTrack, start: int, end: int) -> list[tuple[int, int]]:
    """Split one voiced span wherever the pitch settles on a new degree."""
    if end <= start:
        return []

    midi = pitch.midi[start : end + 1]
    if midi.size < 2:
        return [(start, end)]

    bounds = [0]
    anchor = float(np.nanmedian(midi[: min(6, midi.size)]))
    hold = 0
    previous = anchor

    for i in range(1, midi.size):
        value = midi[i]
        if np.isnan(value):
            continue
        delta = abs(value - anchor)
        if delta > _PITCH_CHANGE_SEMITONES:
            hold += 1
            if hold >= _CHANGE_HOLD_FRAMES:
                # Place the boundary at the start of the excursion, and re-anchor
                # on the new region so a slow glide gives one boundary not five.
                boundary = max(bounds[-1] + 1, i - hold + 1)
                bounds.append(boundary)
                anchor = float(np.nanmedian(midi[boundary : min(boundary + 8, midi.size)]))
                hold = 0
        else:
            hold = 0
            # Track slow drift so a long glissando does not emit a note per frame.
            anchor = 0.85 * anchor + 0.15 * value
            previous = value

    _ = previous
    bounds.append(midi.size)
    out: list[tuple[int, int]] = []
    for a, b in zip(bounds[:-1], bounds[1:], strict=False):
        if b - a < 2:
            continue
        out.append((start + a, start + b - 1))
    return out


# --------------------------------------------------------------------------
# Note construction
# --------------------------------------------------------------------------


def _build_note(
    pitch: PitchTrack,
    loudness: np.ndarray,
    index: int,
    start: int,
    end: int,
) -> Note | None:
    midi_segment = pitch.midi[start : end + 1]
    valid = ~np.isnan(midi_segment)
    if np.count_nonzero(valid) < 2:
        return None

    times = pitch.times[start : end + 1]
    values = midi_segment[valid]
    t_valid = times[valid]

    duration = float(t_valid[-1] - t_valid[0]) + pitch.hop
    if duration <= 0:
        return None

    # A robust centre: the median resists the odd tracker spike far better than
    # the mean, and for a steady note the two agree anyway.
    centre = float(np.median(values))
    semitone = int(round(centre))

    attack_frames = max(1, int(_ATTACK_SECONDS / max(pitch.hop, EPS)))
    if values.size > attack_frames + 2:
        settled_values = values[attack_frames:]
        attack_values = values[:attack_frames]
    else:
        settled_values = values
        attack_values = values[: max(1, values.size // 4)]

    settled_centre = float(np.median(settled_values))
    settled_cents = (settled_centre - semitone) * 100.0
    attack_cents = (float(np.median(attack_values)) - semitone) * 100.0

    quarter = max(1, values.size // 4)
    drift_cents = (float(np.median(values[-quarter:])) - float(np.median(values[:quarter]))) * 100.0
    stability_cents = float(np.std(settled_values)) * 100.0

    strength_window = pitch.strength[start : end + 1][valid]
    confidence = float(np.mean(strength_window)) if strength_window.size else 0.0

    loud_window = loudness[start : end + 1][valid]
    loudness_db = float(np.mean(loud_window)) if loud_window.size else -60.0

    vibrato = Vibrato()
    if duration >= _VIBRATO_MIN_SECONDS:
        vibrato = estimate_vibrato(
            settled_values, pitch.hop, deviation_cents=settled_cents
        )

    return Note(
        index=index,
        start=float(t_valid[0]),
        end=float(t_valid[-1]) + pitch.hop,
        midi=centre,
        semitone=semitone,
        hz=float(440.0 * 2.0 ** ((centre - 69.0) / 12.0)),
        confidence=confidence,
        deviation_cents=(centre - semitone) * 100.0,
        drift_cents=drift_cents,
        stability_cents=stability_cents,
        settled_cents=settled_cents,
        attack_cents=attack_cents,
        loudness_db=loudness_db,
        vibrato=vibrato,
    )


# --------------------------------------------------------------------------
# Vibrato
# --------------------------------------------------------------------------


def estimate_vibrato(
    midi_values: np.ndarray,
    hop: float,
    *,
    deviation_cents: float = 0.0,
) -> Vibrato:
    """Estimate vibrato rate, extent and regularity from a note's contour.

    We detrend first: the slow part of the contour is intonation (already
    reported elsewhere) and only the oscillation is vibrato. Then we look for
    the strongest periodicity in the physiological vibrato band, 3.5-8.5 Hz.
    """
    out = Vibrato()
    if midi_values.size < 8 or hop <= 0:
        return out

    cents = (midi_values - float(np.mean(midi_values))) * 100.0

    # Remove any linear drift so a rising note is not read as vibrato.
    idx = np.arange(cents.size, dtype=np.float64)
    if cents.size >= 4:
        slope, intercept = np.polyfit(idx, cents, 1)
        cents = cents - (slope * idx + intercept)

    extent = 2.0 * np.sqrt(2.0) * float(np.std(cents))

    acf = autocorrelation(cents)
    if acf.size < 4 or acf[0] < EPS:
        return out

    min_lag = max(1, int(round(1.0 / (_VIBRATO_RATE_RANGE[1] * hop))))
    max_lag = min(acf.size - 1, int(round(1.0 / (_VIBRATO_RATE_RANGE[0] * hop))))
    if max_lag <= min_lag:
        return out

    segment = acf[min_lag : max_lag + 1]
    if segment.size < 2:
        return out
    peak_index = int(np.argmax(segment)) + min_lag
    peak = float(acf[peak_index])

    # Not enough oscillation to call it vibrato; it is just a straight tone.
    if peak < 0.28 or extent < 25.0:
        out.extent_cents = extent
        return out

    # Parabolic refinement of the lag for a sub-frame rate estimate.
    if 0 < peak_index < acf.size - 1:
        y0, y1, y2 = acf[peak_index - 1], acf[peak_index], acf[peak_index + 1]
        denom = y0 - 2 * y1 + y2
        offset = 0.5 * (y0 - y2) / denom if abs(denom) > EPS else 0.0
        lag = peak_index + float(np.clip(offset, -0.5, 0.5))
    else:
        lag = float(peak_index)

    rate = 1.0 / max(lag * hop, EPS)
    if not (_VIBRATO_RATE_RANGE[0] * 0.8 <= rate <= _VIBRATO_RATE_RANGE[1] * 1.2):
        return out

    out.rate_hz = float(rate)
    out.extent_cents = float(extent)
    out.regularity = float(np.clip(peak, 0.0, 1.0))
    out.present = True
    # Fast and/or wide and/or irregular reads as an unsteady wobble rather than
    # a stylistic vibrato.
    out.unsteady = bool(rate > 7.6 or extent > 165 or out.regularity < 0.36)
    return out


# --------------------------------------------------------------------------
# Phrasing
# --------------------------------------------------------------------------


def group_phrases(
    notes: list[Note],
    buffer: AudioBuffer,
    *,
    gap_seconds: float = _PHRASE_GAP_SECONDS,
) -> list[Phrase]:
    """Group notes into phrases, separated by breaths."""
    if not notes:
        return []

    groups: list[list[Note]] = [[notes[0]]]
    breaths: list[float] = [0.0]

    for previous, current in zip(notes, notes[1:], strict=False):
        gap = current.start - previous.end
        if gap >= gap_seconds:
            groups.append([current])
            breaths.append(gap)
        else:
            groups[-1].append(current)

    phrases: list[Phrase] = []
    for i, group in enumerate(groups):
        start = group[0].start
        end = group[-1].end
        loudness = np.array([n.loudness_db for n in group], dtype=np.float64)
        slope = 0.0
        if group.__len__() >= 3:
            xs = np.array([n.start for n in group], dtype=np.float64)
            xs = xs - xs[0]
            if float(np.ptp(xs)) > 0.2:
                slope = float(np.polyfit(xs, loudness, 1)[0])
        phrases.append(
            Phrase(
                index=i,
                start=start,
                end=end,
                note_indices=[n.index for n in group],
                breath_before=float(breaths[i]) if i < len(breaths) else 0.0,
                mean_loudness_db=float(np.mean(loudness)),
                loudness_slope_db=slope,
            )
        )
    return phrases


def average_note_duration(notes: list[Note]) -> float:
    if not notes:
        return 0.0
    return float(np.mean([n.duration for n in notes]))


def note_density(notes: list[Note], duration: float) -> float:
    """Notes per second. Useful for guessing how demanding a passage was."""
    if duration <= 0:
        return 0.0
    return len(notes) / duration


def smooth_contour(midi_values: np.ndarray, window: int = 9) -> np.ndarray:
    """Smoothed copy of a MIDI contour, preserving NaN positions."""
    mask = np.isnan(midi_values)
    if mask.all():
        return midi_values.copy()
    filled = np.interp(
        np.arange(midi_values.size),
        np.flatnonzero(~mask),
        midi_values[~mask],
    )
    smoothed = smooth(filled, window)
    smoothed[mask] = np.nan
    return smoothed
