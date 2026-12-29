"""Rhythm, onset and groove analysis.

Free-time singing
-----------------
Most people who record themselves singing a cappella are not on a click track:
they slow down in the hard bit, they rush the chorus. That is exactly what the
singer wants to hear about, but a naive "compare to a fixed tempo" analysis
would only ever report "inconsistent tempo".

So we do it in two passes. We estimate *their* tempo and *their* beat grid, then
measure each note against that self-consistent grid. That separates the two
different faults:

* **Tempo drift** — the pulse itself wandered. We report this from how stable
  the estimated local tempo is.
* **Placement error** — the pulse held but a note landed late or early against
  it. This is what gives us per-note "you were 90 ms behind here".

Both are actionable, and neither requires a reference track.
"""

from __future__ import annotations

import numpy as np

from ..logging_setup import get_logger
from .dsp import (
    EPS,
    normalise,
    peaks,
    smooth,
    spectral_flux,
    stft_mag,
)
from .types import AudioBuffer, Note, PitchTrack, RhythmAnalysis, TimingIssue

log = get_logger("rhythm")

# Tempo search range. Beyond this we are not hearing a musical pulse.
_MIN_BPM = 45.0
_MAX_BPM = 220.0

_ONSET_FRAME = 1024
_ONSET_HOP = 256

# How far a note may sit from the grid before we mention it.
_NOTABLE_OFFSET_MS = 45.0


def analyse_rhythm(
    buffer: AudioBuffer,
    notes: list[Note] | None = None,
    *,
    pitch: PitchTrack | None = None,
) -> RhythmAnalysis:
    """Detect onsets, estimate the pulse, and grade note placement."""
    samples = buffer.samples.astype(np.float64)
    sr = buffer.sample_rate

    flux, flux_times = _onset_strength(samples, sr)
    onsets, strengths = _pick_onsets(flux, flux_times)

    tempo, confidence = _estimate_tempo(flux, sr)
    beat_times, offset, stability = _beat_grid(
        onsets, tempo if confidence > 0 else 0.0
    )

    analysis = RhythmAnalysis(
        onset_times=onsets,
        onset_strength=strengths,
        tempo_bpm=tempo,
        tempo_confidence=confidence,
        beat_times=beat_times,
        beat_offset=offset,
        tempo_stability=stability,
        onset_regularity=_onset_regularity(onsets),
    )

    if notes:
        _measure_note_placement(analysis, notes, beat_times)

    return analysis


# --------------------------------------------------------------------------
# Onset detection
# --------------------------------------------------------------------------


def _onset_strength(samples: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Spectral-flux onset strength envelope, plus its frame times."""
    _, mag = stft_mag(samples, n_fft=_ONSET_FRAME, hop=_ONSET_HOP)
    if mag.shape[0] == 0:
        return np.empty(0), np.empty(0)

    # Restrict to the vocal band. Bass and cymbal bleed from a backing track
    # would otherwise dominate the onset function.
    freqs = np.fft.rfftfreq(_ONSET_FRAME, d=1.0 / sr)
    band = (freqs >= 120.0) & (freqs <= 4500.0)
    flux = spectral_flux(mag[:, band])

    flux = normalise(flux)
    # Subtract a local mean so a sustained loud note is not a single huge onset.
    flux = np.maximum(flux - smooth(flux, 21), 0.0)
    times = (np.arange(flux.size) * _ONSET_HOP + _ONSET_FRAME / 2.0) / sr
    return flux, times


def _pick_onsets(flux: np.ndarray, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if flux.size < 3:
        return np.empty(0), np.empty(0)

    threshold = float(np.mean(flux) + 0.85 * np.std(flux))
    min_distance = max(1, int(0.07 * (times[1] - times[0] + 1e-9) / max(times[1] - times[0], EPS)))
    # At ~86 frames/second, 70 ms is about 6 frames.
    min_distance = max(2, int(0.07 / max(times[1] - times[0], EPS)))

    idx = peaks(flux, height=threshold, distance=min_distance)
    if idx.size == 0:
        return np.empty(0), np.empty(0)
    return times[idx], flux[idx]


def _onset_regularity(onsets: np.ndarray) -> float:
    """How evenly spaced the onsets are, 0..1.

    A singer with steady time feel produces inter-onset intervals clustered
    around a few simple ratios. We score that by looking at the spread of
    intervals relative to their median.
    """
    if onsets.size < 4:
        return 0.0
    intervals = np.diff(onsets)
    intervals = intervals[intervals > 0.02]
    if intervals.size < 3:
        return 0.0
    median = float(np.median(intervals))
    if median <= EPS:
        return 0.0
    # Coefficient of variation, mapped so 0 == perfectly even.
    cv = float(np.std(intervals) / median)
    return float(np.clip(1.0 - cv * 0.9, 0.0, 1.0))


# --------------------------------------------------------------------------
# Tempo
# --------------------------------------------------------------------------


def _estimate_tempo(flux: np.ndarray, sr: int) -> tuple[float, float]:
    """Autocorrelate the onset envelope to find the dominant pulse."""
    if flux.size < 32:
        return 0.0, 0.0

    frame_rate = sr / _ONSET_HOP
    envelope = flux - float(np.mean(flux))
    nfft = 1 << int(np.ceil(np.log2(2 * envelope.size)))
    spec = np.fft.rfft(envelope, nfft)
    acf = np.fft.irfft(spec * np.conj(spec), nfft)[: envelope.size]
    if acf[0] <= EPS:
        return 0.0, 0.0
    acf = acf / acf[0]

    min_lag = max(1, int(round(frame_rate * 60.0 / _MAX_BPM)))
    max_lag = min(acf.size - 1, int(round(frame_rate * 60.0 / _MIN_BPM)))
    if max_lag <= min_lag + 1:
        return 0.0, 0.0

    segment = acf[min_lag : max_lag + 1]
    lag = int(np.argmax(segment)) + min_lag
    strength = float(acf[lag])

    # Prefer a plausible mid tempo when the ACF is ambiguous between a tempo and
    # its half/double, which is the classic octave error in tempo tracking.
    for multiple in (2.0, 0.5):
        candidate = int(round(lag * multiple))
        if not (min_lag <= candidate <= max_lag):
            continue
        if acf[candidate] > strength * 0.92:
            bpm_candidate = 60.0 * frame_rate / candidate
            if 65.0 <= bpm_candidate <= 160.0:
                lag, strength = candidate, float(acf[candidate])

    bpm = 60.0 * frame_rate / lag
    while bpm < _MIN_BPM:
        bpm *= 2.0
    while bpm > _MAX_BPM:
        bpm /= 2.0

    return float(bpm), float(np.clip(strength, 0.0, 1.0))


def _beat_grid(
    onsets: np.ndarray, tempo: float
) -> tuple[np.ndarray, float, float]:
    """Fit a beat grid of the estimated period, best-phase first.

    The offset is chosen by maximising how many onsets land near a grid line,
    which avoids the fragile practice of trusting the very first onset.
    """
    if tempo <= 0 or onsets.size < 4:
        return np.empty(0), 0.0, 0.0

    period = 60.0 / tempo
    if period <= 0:
        return np.empty(0), 0.0, 0.0

    best_offset, best_score = 0.0, -1.0
    n_phases = 24
    for k in range(n_phases):
        offset = period * k / n_phases
        phase = np.mod(onsets - offset, period)
        distance = np.minimum(phase, period - phase)
        # Count onsets effectively "on" the grid, weighting by closeness.
        score = float(np.sum(np.exp(-((distance / (period * 0.18)) ** 2))))
        if score > best_score:
            best_offset, best_score = offset, score

    start = float(onsets[0] - np.mod(onsets[0] - best_offset, period))
    end = float(onsets[-1] + period)
    beats = np.arange(start, end, period)

    phase = np.mod(onsets - best_offset, period)
    distance = np.minimum(phase, period - phase)
    within = distance <= period * 0.25
    placed = float(np.count_nonzero(within) / onsets.size) if onsets.size else 0.0

    return beats, float(best_offset), float(np.clip(placed, 0.0, 1.0))


# --------------------------------------------------------------------------
# Note placement
# --------------------------------------------------------------------------


def _measure_note_placement(
    analysis: RhythmAnalysis, notes: list[Note], beat_times: np.ndarray
) -> None:
    """Attach a signed grid offset to every note and summarise the pattern."""
    if beat_times.size < 2:
        return

    period = float(np.median(np.diff(beat_times)))
    if period <= 0:
        return

    offsets: list[float] = []
    for note in notes:
        # Nearest beat, wrapped to +/- half a period.
        idx = int(np.argmin(np.abs(beat_times - note.start)))
        raw = note.start - float(beat_times[idx])
        wrapped = (raw + period / 2.0) % period - period / 2.0
        offset_ms = wrapped * 1000.0
        note.timing_offset_ms = offset_ms
        offsets.append(offset_ms)

    if not offsets:
        return

    arr = np.asarray(offsets, dtype=np.float64)
    analysis.timing_deviation_ms = float(np.mean(arr))
    # Consistency is the spread of the residuals after removing the mean bias:
    # a singer who is uniformly 40 ms behind has good time, a singer who is
    # sometimes 40 ahead and sometimes 60 behind does not.
    analysis.timing_consistency_ms = float(np.std(arr - np.mean(arr)))
    analysis.timing_deviation_ms = float(np.mean(arr))
    # 1.0 fully ahead of the beat, 0.5 centred. Used for the "you rush" note.
    shifted = arr - np.median(arr)
    analysis.rush_ratio = float(np.count_nonzero(shifted < -_NOTABLE_OFFSET_MS) / arr.size)


def find_timing_issues(
    analysis: RhythmAnalysis,
    notes: list[Note],
    *,
    limit: int = 5,
    threshold_ms: float = _NOTABLE_OFFSET_MS,
) -> list[TimingIssue]:
    """Pick out the individual moments worth telling the singer about."""
    if not notes:
        return []

    issues: list[TimingIssue] = []
    for note in notes:
        offset = note.timing_offset_ms
        if abs(offset) < threshold_ms:
            continue
        if offset > 0:
            kind = "dragged"
            detail = f"landed {offset:.0f} ms behind the pulse"
        else:
            kind = "rushed"
            detail = f"landed {-offset:.0f} ms ahead of the pulse"

        # A long note that arrives late is usually a hesitation, not a rush.
        if offset > threshold_ms * 2.5 and note.duration > 0.5:
            kind = "hesitation"
            detail = f"took {offset:.0f} ms to arrive, then held — reads as a hesitation"

        issues.append(
            TimingIssue(
                at=note.start,
                kind=kind,
                magnitude_ms=offset,
                detail=detail,
            )
        )

    issues.sort(key=lambda i: -abs(i.magnitude_ms))

    rushed = [i for i in issues if i.magnitude_ms < 0]
    dragged = [i for i in issues if i.magnitude_ms > 0]
    analysis.worst_rushed = [(i.at, i.magnitude_ms) for i in rushed[:4]]
    analysis.worst_dragged = [(i.at, i.magnitude_ms) for i in dragged[:4]]

    return issues[:limit]


def tempo_drift_bpm(analysis: RhythmAnalysis, notes: list[Note]) -> tuple[float, float]:
    """Estimate how much the local pulse wandered, as (first, last) BPM.

    We fit a straight line to note onsets against their index. The slope is the
    singer's actual tempo change across the take; the intercept * slope is the
    total acceleration. This is what lets the coach say "you were 14% faster by
    the end" instead of a vague "your tempo was inconsistent".
    """
    if len(notes) < 6:
        return 0.0, 0.0

    times = np.array([n.start for n in notes], dtype=np.float64)
    idx = np.arange(times.size, dtype=np.float64)
    if float(np.ptp(times)) < 1.5:
        return 0.0, 0.0

    slope, intercept = np.polyfit(idx, times, 1)
    if slope <= EPS:
        return 0.0, 0.0

    start_bpm = 60.0 / slope
    # Local finishing tempo: slope of the last third.
    tail = max(4, times.size // 3)
    tail_slope = float(np.polyfit(idx[-tail:], times[-tail:], 1)[0])
    end_bpm = 60.0 / tail_slope if tail_slope > EPS else start_bpm
    _ = intercept
    return float(start_bpm), float(end_bpm)
