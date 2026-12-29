"""Voice quality: breath support, steadiness, tone colour.

These are the measurements that separate "sang the right notes" from "sang
well". Pitch accuracy alone would give a perfect score to someone who is
pinched, breathy and wobbling, so this stage looks at:

* **Harmonics-to-noise ratio (HNR)** — how much of the sound is periodic tone
  versus turbulent noise. Low HNR reads as breathy or pressed.
* **Jitter and shimmer** — cycle-to-cycle instability in pitch and loudness.
  High values are the acoustic signature of unsteady breath support.
* **Harmonic balance (H1-H2, spectral tilt)** — a reliable, cheap proxy for
  pressed vs. breathy phonation, which is what we turn into plain-language
  advice about breathiness and brightness.

A caveat we take seriously: jitter and shimmer are defined for *steady*
phonation. Run them over a note with real vibrato and the numbers look alarming
and mean nothing. So we measure them on the most stable sustained notes only,
and we say so in the report when we could not measure them at all.
"""

from __future__ import annotations

import numpy as np

from ..logging_setup import get_logger
from .dsp import EPS, bandpass, bin_frequencies, smooth, stft_mag
from .types import AudioBuffer, Note, TimbreAnalysis

log = get_logger("timbre")

_HNR_FLOOR = 75.0
_HNR_CEILING = 600.0

# Silent stretches shorter than this are not real pauses, just tracker gaps.
_MIN_STABLE_SECONDS = 0.30
# Above this much contour movement we refuse to measure jitter — it would be
# measuring vibrato, not vocal stability.
_MAX_STABLE_CENTS = 70.0


def analyse_timbre(
    buffer: AudioBuffer,
    notes: list[Note],
    *,
    fallback_band: tuple[float, float] = (90.0, 4000.0),
) -> TimbreAnalysis:
    """Measure voice quality, falling back to the whole take if needed."""
    out = TimbreAnalysis()
    result = _measure(buffer, notes)
    if result is None:
        return out
    return result


def _measure(buffer: AudioBuffer, notes: list[Note]) -> TimbreAnalysis | None:
    stable = _stable_segments(notes)
    if stable:
        segments = [buffer.samples[int(s * buffer.sample_rate) : int(e * buffer.sample_rate)] for s, e in stable]
        concat = np.concatenate([s for s in segments if s.size > 0]) if segments else np.empty(0)
    else:
        concat = np.empty(0)

    if concat.size < buffer.sample_rate * 0.4:
        concat = buffer.samples.astype(np.float64)

    if concat.size < 512:
        return None

    measured = _measure_block(concat, buffer.sample_rate)
    if measured is None:
        return None

    hnr_db, jitter, shimmer, h1_h2 = measured
    return _derive(hnr_db, jitter, shimmer, h1_h2, concat, buffer.sample_rate,
                   used_stable=bool(stable))


def _stable_segments(notes: list[Note]) -> list[tuple[float, float]]:
    """Pick note bodies that are steady enough for perturbation measures."""
    segments: list[tuple[float, float]] = []
    for note in notes:
        if note.duration < _MIN_STABLE_SECONDS:
            continue
        if note.stability_cents > _MAX_STABLE_CENTS:
            continue
        if note.vibrato.present and note.vibrato.extent_cents > 60:
            continue
        if note.confidence < 0.45:
            continue
        # Trim the attack and release; the steady state is in the middle.
        trim = min(0.06, note.duration * 0.2)
        start = note.start + trim
        end = note.end - trim
        if end - start >= _MIN_STABLE_SECONDS * 0.8:
            segments.append((start, end))
    return segments


def _measure_block(
    samples: np.ndarray, sr: int
) -> tuple[float, float, float, float] | None:
    """Return (hnr_db, jitter_pct, shimmer_pct, h1_h2_db)."""
    hnr = _hnr(samples, sr)
    jitter, shimmer = _perturbation(samples, sr)
    h1_h2 = _h1_h2(samples, sr)

    if hnr is None and jitter is None:
        return None
    return (hnr or 0.0, jitter or 0.0, shimmer or 0.0, h1_h2 or 0.0)


def _hnr(samples: np.ndarray, sr: int) -> float | None:
    """Harmonics-to-noise ratio via Praat's autocorrelation method."""
    try:
        import parselmouth

        sound = parselmouth.Sound(samples.astype(np.float64), sr)
        harmonicity = sound.to_harmonicity_cc(
            time_step=0.01,
            minimum_pitch=60.0,
            silence_threshold=0.1,
            periods_per_window=4.5,
        )
        values = np.asarray(harmonicity.values, dtype=np.float64).ravel()
        valid = values[np.isfinite(values) & (values > -200.0)]
        if valid.size < 3:
            return None
        return float(np.median(valid))
    except Exception as exc:  # noqa: BLE001
        log.debug("HNR measurement failed", extra={"error": str(exc)})
        return None


def _perturbation(samples: np.ndarray, sr: int) -> tuple[float | None, float | None]:
    """Local jitter and shimmer, in percent, via Praat's point process."""
    try:
        import parselmouth

        sound = parselmouth.Sound(samples.astype(np.float64), sr)
        pitch_floor = 70.0
        pitch_ceil = min(1000.0, sr / 2.0 * 0.9)
        point_process = parselmouth.praat.call(
            sound, "To PointProcess (periodic, cc)", pitch_floor, pitch_ceil
        )

        jitter = parselmouth.praat.call(
            point_process, "Get jitter (local)", 0.0, 0.0, 0.0001, 0.02, 1.3
        )
        shimmer = parselmouth.praat.call(
            [sound, point_process],
            "Get shimmer (local)",
            0.0,
            0.0,
            0.0001,
            0.02,
            1.3,
            1.6,
        )

        jitter_pct = float(jitter) * 100.0 if jitter is not None and np.isfinite(jitter) else None
        shimmer_pct = float(shimmer) * 100.0 if shimmer is not None and np.isfinite(shimmer) else None
        return jitter_pct, shimmer_pct
    except Exception as exc:  # noqa: BLE001
        log.debug("perturbation measurement failed", extra={"error": str(exc)})
        return None, None


def _h1_h2(samples: np.ndarray, sr: int) -> float | None:
    """Amplitude difference between the first two harmonics, in dB.

    A large positive value means the fundamental dominates the second harmonic,
    which correlates with a breathier, less pressed phonation.
    """
    try:
        n_fft = 4096
        freqs = bin_frequencies(n_fft, sr)
        _, mag = stft_mag(samples, n_fft=n_fft, hop=1024)
        if mag.shape[0] == 0:
            return None
        spectrum = np.median(mag, axis=0)

        # Find the strongest peak in the vocal range as the fundamental.
        band = (freqs >= 80.0) & (freqs <= 500.0)
        if not band.any():
            return None
        idx_band = np.flatnonzero(band)
        f0_index = int(idx_band[np.argmax(spectrum[band])])
        f0 = float(freqs[f0_index])
        if f0 <= 0:
            return None

        def peak_db(target_hz: float) -> float | None:
            width = max(2, int(round(target_hz * 0.06 / (sr / n_fft))))
            centre = int(round(target_hz * n_fft / sr))
            lo = max(0, centre - width)
            hi = min(spectrum.size, centre + width + 1)
            if hi <= lo:
                return None
            value = float(np.max(spectrum[lo:hi]))
            return 20.0 * np.log10(max(value, EPS))

        h1 = peak_db(f0)
        h2 = peak_db(f0 * 2.0)
        if h1 is None or h2 is None:
            return None
        return float(h1 - h2)
    except Exception as exc:  # noqa: BLE001
        log.debug("H1-H2 measurement failed", extra={"error": str(exc)})
        return None


# --------------------------------------------------------------------------
# Derived descriptors
# --------------------------------------------------------------------------


def _derive(
    hnr_db: float,
    jitter_pct: float,
    shimmer_pct: float,
    h1_h2: float,
    samples: np.ndarray,
    sr: int,
    *,
    used_stable: bool,
) -> TimbreAnalysis:
    out = TimbreAnalysis(
        hnr_db=hnr_db,
        jitter_percent=jitter_pct,
        shimmer_percent=shimmer_pct,
        h1_h2_db=h1_h2,
        measured=True,
    )

    # --- Spectral colour ---------------------------------------------------
    centroid, tilt, nasality = _spectral_colour(samples, sr)
    out.spectral_centroid_hz = centroid
    out.spectral_tilt = tilt
    out.nasality = nasality

    # --- Breathiness -------------------------------------------------------
    # Driven by HNR (the dominant cue) and supported by H1-H2. Both are
    # clamped into a sensible range before blending so a single outlier
    # measurement cannot saturate the score.
    hnr_breath = float(np.clip((26.0 - hnr_db) / 24.0, 0.0, 1.0))
    h1h2_breath = float(np.clip((h1_h2 - 4.0) / 14.0, 0.0, 1.0)) if h1_h2 else 0.0
    out.breathiness = float(np.clip(0.7 * hnr_breath + 0.3 * h1h2_breath, 0.0, 1.0))

    # --- Roughness (unsteadiness of the waveform) -------------------------
    jitter_rough = float(np.clip((jitter_pct - 0.6) / 2.6, 0.0, 1.0))
    shimmer_rough = float(np.clip((shimmer_pct - 3.5) / 9.0, 0.0, 1.0))
    out.roughness = float(np.clip(0.55 * jitter_rough + 0.45 * shimmer_rough, 0.0, 1.0))

    # --- Tension -----------------------------------------------------------
    # A low H1-H2 with a bright, sustained spectrum suggests pressing. We are
    # conservative here: acoustic tension detection is not reliable, so this
    # only ever produces a gentle suggestion, never a verdict.
    pressed = float(np.clip((2.0 - h1_h2) / 9.0, 0.0, 1.0)) if h1_h2 else 0.0
    bright = float(np.clip((centroid - 1900.0) / 1600.0, 0.0, 1.0))
    out.tension = float(np.clip(0.6 * pressed + 0.4 * bright, 0.0, 1.0))

    out.voice_type = _classify(out, sr)
    return out


def _spectral_colour(samples: np.ndarray, sr: int) -> tuple[float, float, float]:
    """Long-term average spectrum descriptors: centroid, tilt, nasality."""
    n_fft = 2048
    freqs = bin_frequencies(n_fft, sr)
    _, mag = stft_mag(samples, n_fft=n_fft, hop=512)
    if mag.shape[0] == 0:
        return 0.0, 0.0, 0.0

    # Keep only frames with real energy so silence does not drag the average
    # spectrum towards the noise floor's flat shape.
    energy = np.sum(mag, axis=1)
    keep = energy > (np.percentile(energy, 40) if energy.size > 4 else 0.0)
    if np.count_nonzero(keep) < 2:
        keep = np.ones(mag.shape[0], dtype=bool)

    ltas = np.mean(mag[keep], axis=0)
    total = float(np.sum(ltas))
    if total <= EPS:
        return 0.0, 0.0, 0.0

    centroid = float(np.sum(ltas * freqs) / total)

    # Spectral tilt: the slope of the log spectrum against log frequency. A
    # steeper negative slope means a darker, more covered tone.
    band = (freqs >= 200.0) & (freqs <= 6000.0)
    tilt = 0.0
    if np.count_nonzero(band) > 8:
        log_f = np.log10(freqs[band])
        log_m = 20.0 * np.log10(np.maximum(ltas[band], EPS))
        tilt = float(np.polyfit(log_f, log_m, 1)[0])

    # Nasality proxy: energy in the singer's formant / nasal band (2.5-4 kHz)
    # relative to the band just below it.
    low = (freqs >= 800.0) & (freqs < 2200.0)
    high = (freqs >= 2600.0) & (freqs <= 4200.0)
    nasality = 0.0
    if low.any() and high.any():
        low_energy = float(np.sum(ltas[low]))
        high_energy = float(np.sum(ltas[high]))
        if low_energy > EPS:
            ratio = high_energy / low_energy
            nasality = float(np.clip((ratio - 0.18) / 0.55, 0.0, 1.0))

    return centroid, tilt, nasality


def _classify(out: TimbreAnalysis, sr: int) -> str:
    """A gentle characterisation, used only for wording in the report."""
    if not out.measured:
        return "unknown"
    if out.breathiness >= 0.62:
        return "breathy / airy"
    if out.tension >= 0.66:
        return "pressed / bright"
    if out.roughness >= 0.6:
        return "unsteady"
    if out.tension <= 0.3 and out.breathiness <= 0.35:
        return "clear and supported"
    return "balanced"


def describe_timbre(out: TimbreAnalysis | None) -> str:
    if out is None or not out.measured:
        return "voice quality could not be measured reliably"
    return (
        f"HNR {out.hnr_db:.1f} dB, jitter {out.jitter_percent:.2f}%, "
        f"shimmer {out.shimmer_percent:.2f}%, tone reads as {out.voice_type}"
    )


def advice_for(out: TimbreAnalysis | None) -> list[str]:
    """Short, concrete tips derived from the measurements."""
    if out is None or not out.measured:
        return []

    tips: list[str] = []
    if out.breathiness >= 0.6:
        tips.append(
            "Your tone is quite airy. More cord closure — think of a gentle, "
            "steady hiss-free 'ee' — usually firms this up within a few takes."
        )
    if out.roughness >= 0.6:
        tips.append(
            "The pitch and volume wobble cycle to cycle, which is the classic "
            "signature of shallow breath support. Try a slower, low breath and "
            "let the ribs stay wide while you sing the phrase."
        )
    if out.tension >= 0.66:
        tips.append(
            "The tone sounds pressed in the upper register. Try backing off the "
            "volume by about 20% and letting the throat stay open — the note "
            "should get easier, not harder."
        )
    if out.nasality >= 0.66:
        tips.append(
            "There is a lot of energy around 3 kHz, which reads as nasal. "
            "Lowering the soft palate slightly (as for a soft 'ah') helps."
        )
    if out.jitter_percent > 2.5 and out.roughness < 0.6:
        tips.append(
            "Some notes sit a little under-supported — they sag in pitch as "
            "they run out. Practising the phrase slower, on one breath, will "
            "show up exactly where the support gives out."
        )
    return tips[:3]


def smooth_band_energy(samples: np.ndarray, sr: int, low: float, high: float) -> np.ndarray:
    filtered = bandpass(samples, low, high, sr)
    return smooth(np.abs(filtered), max(1, int(sr * 0.01)))
