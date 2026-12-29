"""Fundamental-frequency tracking for monophonic singing.

Strategy
--------
Praat's autocorrelation tracker (via ``parselmouth``) is the primary engine. It
is decades-tuned for exactly this job: monophonic, expressive voice, with
explicit octave-jump and voiced/unvoiced costs. It also gives us a per-frame
strength value, which we need to tell "sang a quiet note" from "tracker lost it".

A hand-rolled normalised-autocorrelation tracker is the fallback. It is not as
good, but it keeps Roxy working if Praat is unavailable, and it is what the unit
tests exercise (fast, no C extension, fully deterministic).
"""

from __future__ import annotations

import numpy as np

from ..logging_setup import get_logger
from .dsp import EPS, frame_signal, median_filter, parabolic_peak
from .types import AudioBuffer, PitchTrack, repair_octave_jumps

log = get_logger("pitch")

# Below this per-frame periodicity we treat the frame as unvoiced.
_MIN_STRENGTH = 0.30


def track_pitch(
    buffer: AudioBuffer,
    *,
    floor: float = 65.0,
    ceiling: float = 1100.0,
    hop: float = 0.01,
    method: str = "ac",
) -> PitchTrack:
    """Track F0 across the whole buffer.

    ``method`` is ``auto``, ``ac`` (Praat autocorrelation), ``cc`` (Praat
    cross-correlation) or ``numpy`` (the built-in fallback).
    """
    # Keep the search range inside what the sample rate can represent. The
    # Nyquist limit means we cannot resolve F0 above sample_rate/2, and we need
    # at least two periods per analysis frame to autocorrelate confidently.
    nyquist = buffer.sample_rate / 2.0
    ceiling = min(ceiling, nyquist * 0.92)
    floor = max(floor, buffer.sample_rate / 4000.0)
    if ceiling <= floor * 1.2:
        ceiling = min(nyquist * 0.92, floor * 4.0)

    method = (method or "auto").lower()
    if method in {"auto", "praat"}:
        method = "ac"

    if method in {"ac", "cc", "praat_ac", "praat_cc"}:
        try:
            times, hz, strength = _pitch_praat(
                buffer, floor=floor, ceiling=ceiling, hop=hop, method=method
            )
        except Exception as exc:  # noqa: BLE001 - fall back rather than fail
            log.warning("Praat pitch tracking failed; using fallback", extra={"error": str(exc)})
            times, hz, strength = _pitch_numpy(
                buffer, floor=floor, ceiling=ceiling, hop=hop
            )
            method = "numpy"
    else:
        times, hz, strength = _pitch_numpy(buffer, floor=floor, ceiling=ceiling, hop=hop)
        method = "numpy"

    return build_track(
        times, hz, strength, hop=hop, floor=floor, ceiling=ceiling, method=method
    )


def build_track(
    times: np.ndarray,
    hz: np.ndarray,
    strength: np.ndarray,
    *,
    hop: float,
    floor: float,
    ceiling: float,
    method: str,
    min_strength: float = _MIN_STRENGTH,
) -> PitchTrack:
    """Assemble a :class:`PitchTrack`, applying cleaning and octave repair."""
    times = np.asarray(times, dtype=np.float64).ravel()
    hz = np.asarray(hz, dtype=np.float64).ravel()
    strength = np.asarray(strength, dtype=np.float64).ravel()

    n = min(times.size, hz.size, strength.size)
    times, hz, strength = times[:n], hz[:n], strength[:n]

    voiced = np.zeros(n, dtype=bool)
    if n:
        voiced = (
            np.isfinite(hz)
            & (hz > 0.0)
            & (hz >= floor * 0.85)
            & (hz <= ceiling * 1.15)
            & (strength >= min_strength)
        )

    midi = np.full(n, np.nan, dtype=np.float64)
    midi[voiced] = 69.0 + 12.0 * np.log2(np.maximum(hz[voiced], EPS) / 440.0)

    # Median-filter the contour to kill single-frame spikes. The filter is
    # NaN-aware, so unvoiced frames survive as NaN instead of being smeared.
    if np.count_nonzero(voiced) >= 5:
        smoothed = median_filter(midi, 5)
        # Repair octave errors on the contiguous voiced run, then write back.
        midi[voiced] = repair_octave_jumps(smoothed[voiced])
        midi[~voiced] = np.nan
        hz[voiced] = 440.0 * (2.0 ** ((midi[voiced] - 69.0) / 12.0))

    return PitchTrack(
        times=times,
        hz=hz,
        midi=midi,
        strength=strength,
        voiced=voiced,
        hop=hop,
        floor=floor,
        ceiling=ceiling,
        method=method,
    )


# --------------------------------------------------------------------------
# Praat (primary)
# --------------------------------------------------------------------------


def _pitch_praat(
    buffer: AudioBuffer, *, floor: float, ceiling: float, hop: float, method: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    import parselmouth

    sound = parselmouth.Sound(buffer.samples.astype(np.float64), buffer.sample_rate)
    kwargs = {
        "time_step": hop,
        "pitch_floor": floor,
        "pitch_ceiling": ceiling,
    }
    if method == "cc":
        # Cross-correlation is more robust to noise but blurs rapid pitch motion.
        pitch = sound.to_pitch_cc(
            voicing_threshold=0.45, silence_threshold=0.03, **kwargs
        )
    else:
        # very_accurate trades time for fewer octave errors. We keep it off:
        # on a 0.1-CPU free instance the plain tracker is already plenty good.
        pitch = sound.to_pitch_ac(
            voicing_threshold=0.45,
            silence_threshold=0.03,
            octave_cost=0.055,
            octave_jump_cost=0.35,
            voiced_unvoiced_cost=0.14,
            very_accurate=False,
            **kwargs,
        )

    times = np.asarray(pitch.xs(), dtype=np.float64)
    selected = pitch.selected_array
    hz = np.asarray(selected["frequency"], dtype=np.float64)
    strength = np.asarray(selected["strength"], dtype=np.float64)

    # Praat marks unvoiced frames with 0 Hz rather than NaN.
    hz = np.where(hz <= 0.0, np.nan, hz)
    return times, hz, strength


# --------------------------------------------------------------------------
# NumPy fallback
# --------------------------------------------------------------------------


def _pitch_numpy(
    buffer: AudioBuffer, *, floor: float, ceiling: float, hop: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalised autocorrelation tracker.

    Frame length is chosen to hold at least two periods of the lowest pitch we
    are hunting for. Normalising by the frame energy makes the peak height a
    usable periodicity confidence, which is what lets us reject noise frames.
    """
    sr = buffer.sample_rate
    samples = buffer.samples.astype(np.float64)
    samples = samples - samples.mean()

    frame = int(2.0 ** np.ceil(np.log2(sr / max(floor, 1.0) * 2.5)))
    frame = int(np.clip(frame, 256, 8192))
    step = max(1, int(round(hop * sr)))
    min_lag = max(2, int(sr / ceiling))
    max_lag = min(frame - 2, int(sr / max(floor, 1.0)))
    if max_lag <= min_lag:
        max_lag = min(frame - 2, min_lag + 2)

    frames = frame_signal(samples, frame, step)
    n_frames = frames.shape[0]
    times = (np.arange(n_frames) * step + frame / 2.0) / sr

    hz = np.full(n_frames, np.nan, dtype=np.float64)
    strength = np.zeros(n_frames, dtype=np.float64)

    # A little high-passing in the frequency domain is cheaper than a filter
    # design per frame and removes most rumble before correlation.
    window = np.hanning(frame)

    for i in range(n_frames):
        seg = frames[i] * window
        energy = float(np.dot(seg, seg))
        if energy < 1e-9:
            continue
        # Autocorrelation via FFT.
        nfft = 1 << int(np.ceil(np.log2(2 * frame)))
        spec = np.fft.rfft(seg, nfft)
        acf = np.fft.irfft(spec * np.conj(spec), nfft)[: max_lag + 1]
        acf /= max(acf[0], EPS)

        # Bias towards shorter lags slightly: raw autocorrelation over-rewards
        # long lags because fewer samples overlap there.
        lags = np.arange(acf.size, dtype=np.float64)
        acf *= np.clip(1.0 - lags / (2.0 * frame), 0.0, 1.0)

        segment = acf[min_lag : max_lag + 1]
        if segment.size < 3:
            continue
        idx = int(np.argmax(segment)) + min_lag
        if acf[idx] < _MIN_STRENGTH:
            continue

        # Prefer the shortest lag whose peak is nearly as tall as the global
        # one; this is the usual cure for octave-down errors.
        candidates = np.where(acf[min_lag : max_lag + 1] >= 0.88 * acf[idx])[0]
        if candidates.size:
            idx = int(candidates[0]) + min_lag

        refined = parabolic_peak(acf, idx)
        if refined <= 0:
            continue
        freq = sr / refined
        if not (floor * 0.85 <= freq <= ceiling * 1.15):
            continue

        hz[i] = freq
        strength[i] = float(np.clip(acf[idx], 0.0, 1.0))

    return times, hz, strength


# --------------------------------------------------------------------------
# Per-frame loudness, for note-level dynamics
# --------------------------------------------------------------------------


def frame_loudness_db(
    buffer: AudioBuffer, times: np.ndarray, *, frame: int = 1024
) -> np.ndarray:
    """RMS in dBFS sampled at the given frame times."""
    sr = buffer.sample_rate
    samples = buffer.samples.astype(np.float64)
    hop = max(1, int(round((times[1] - times[0]) * sr))) if times.size > 1 else frame // 2
    frames = frame_signal(samples, frame, hop)
    if frames.size == 0:
        return np.full(times.size, -120.0)
    db = 10.0 * np.log10(np.maximum(np.mean(frames**2, axis=1), EPS))
    centres = (np.arange(db.size) * hop + frame / 2.0) / sr
    if times.size == 0:
        return db
    return np.interp(times, centres, db, left=db[0], right=db[-1])
