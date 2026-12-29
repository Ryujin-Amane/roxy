"""Diction, articulation, vowel steadiness, and slowdown-spot detection.

Why this exists
---------------
Singers often ask two questions that pure pitch-contour grading misses:
1. "Where did I slow down / drag?" — Local tempo dips inside phrases.
2. "Did I slur words or have accent/diction slips?" — Without a large ASR
   model (which blows Render's 512 MB limit), pure DSP can still measure the
   acoustic hallmarks of unclear diction vs. crisp articulation:
   - **Consonant / syllable crispness**: sharp spectral-flux peaks at note
     onsets vs. smeared, gradual attacks.
   - **Scoops & slurs**: notes whose first 80 ms starts >35 cents away from the
     settled centre (sliding up into vowels rather than landing cleanly).
   - **Vowel steadiness**: sustained notes holding pitch & energy cleanly.

When the optional free-tier Gemini audio coach is enabled, these measurements
are paired with direct multimodal listening so Gemini can also name exact
lyric mispronunciations and accent slips.
"""

from __future__ import annotations

import numpy as np

from .dsp import EPS, normalise, spectral_flux, stft_mag
from .types import ArticulationAnalysis, AudioBuffer, Note, Phrase, RhythmAnalysis

_FRAME = 1024
_HOP = 256


def analyse_articulation(
    buffer: AudioBuffer,
    notes: list[Note],
    phrases: list[Phrase],
    rhythm: RhythmAnalysis | None = None,
) -> ArticulationAnalysis:
    """Measure articulation clarity, scoops, slurs, and local slowdowns."""
    out = ArticulationAnalysis()
    if not notes or buffer.n_samples < _FRAME:
        return out

    sr = buffer.sample_rate
    samples = buffer.samples.astype(np.float64)

    # 1. Consonant / syllable attack crispness from high-frequency flux (2-6 kHz)
    _, mag = stft_mag(samples, n_fft=_FRAME, hop=_HOP)
    clarity = 0.5
    if mag.shape[0] > 4:
        freqs = np.fft.rfftfreq(_FRAME, d=1.0 / sr)
        cons_band = (freqs >= 1800.0) & (freqs <= 6500.0)
        if cons_band.any():
            hf_flux = normalise(spectral_flux(mag[:, cons_band]))
            # Look at peak-to-median contrast around note starts
            note_peaks: list[float] = []
            for n in notes:
                idx = int(round(n.start * sr / _HOP))
                lo = max(0, idx - 3)
                hi = min(hf_flux.size, idx + 4)
                if hi > lo:
                    note_peaks.append(float(np.max(hf_flux[lo:hi])))
            if note_peaks:
                mean_peak = float(np.mean(note_peaks))
                clarity = float(np.clip(mean_peak / 0.45, 0.0, 1.0))

    # 2. Scoops and slurred transitions
    scoops = 0
    slur_times: list[float] = []
    for note in notes:
        if note.duration < 0.14:
            continue
        attack_diff = abs(note.attack_cents - note.settled_cents)
        if attack_diff >= 40.0:
            scoops += 1
            if len(slur_times) < 6:
                slur_times.append(note.start)

    eligible = max(1, sum(1 for n in notes if n.duration >= 0.14))
    scoop_ratio = scoops / eligible

    # 3. Vowel stability across sustained notes
    sustained = [n for n in notes if n.is_sustained]
    if sustained:
        stabilities = np.array([n.stability_cents for n in sustained], dtype=np.float64)
        mean_stab = float(np.median(stabilities))
        vowel_stability = float(np.clip(1.0 - (mean_stab - 10.0) / 55.0, 0.0, 1.0))
    else:
        vowel_stability = 0.6

    # 4. Local slowdowns inside phrases (inter-onset interval expansion)
    slowdowns = _detect_local_slowdowns(notes, phrases, rhythm)

    out.consonant_clarity = clarity
    out.vowel_stability = vowel_stability
    out.scoop_ratio = float(np.clip(scoop_ratio, 0.0, 1.0))
    out.slurred_transitions = scoops
    out.slur_timestamps = slur_times
    out.slowdown_segments = slowdowns
    out.measured = True
    return out


def _detect_local_slowdowns(
    notes: list[Note],
    phrases: list[Phrase],
    rhythm: RhythmAnalysis | None,
) -> list[tuple[float, float, float]]:
    """Identify phrase windows where pacing suddenly slows vs. baseline."""
    if len(notes) < 8:
        return []

    # Use phrase-internal note spacing so breath gaps don't look like slowdowns.
    phrase_iois: list[float] = []
    for ph in phrases:
        idxs = ph.note_indices
        for a, b in zip(idxs[:-1], idxs[1:], strict=False):
            ioi = notes[b].start - notes[a].start
            if 0.08 <= ioi <= 2.0:
                phrase_iois.append(ioi)

    if len(phrase_iois) < 6:
        return []

    baseline_ioi = float(np.median(phrase_iois))
    if baseline_ioi <= EPS:
        return []

    slow_windows: list[tuple[float, float, float]] = []
    for ph in phrases:
        idxs = ph.note_indices
        if len(idxs) < 4:
            continue
        for k in range(len(idxs) - 2):
            sub_iois = [
                notes[idxs[j + 1]].start - notes[idxs[j]].start
                for j in range(k, k + 2)
            ]
            local_ioi = float(np.mean(sub_iois))
            if local_ioi > baseline_ioi * 1.38:
                pct_slower = ((local_ioi - baseline_ioi) / local_ioi) * 100.0
                start_s = notes[idxs[k]].start
                end_s = notes[idxs[k + 2]].end
                if slow_windows and start_s <= slow_windows[-1][1] + 0.5:
                    ps, _, pp = slow_windows[-1]
                    slow_windows[-1] = (ps, end_s, max(pp, pct_slower))
                else:
                    slow_windows.append((start_s, end_s, pct_slower))

    # Also incorporate explicit dragged clusters if rhythm grid found them
    if rhythm and rhythm.worst_dragged and not slow_windows:
        for at, mag_ms in rhythm.worst_dragged[:2]:
            if mag_ms > 90.0:
                slow_windows.append((at, at + 1.2, min(40.0, mag_ms / 8.0)))

    slow_windows.sort(key=lambda x: -x[2])
    return slow_windows[:4]
