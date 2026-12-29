"""Shared test helpers: synthetic vocal audio generators."""

from __future__ import annotations

import wave
from pathlib import Path

import numpy as np
import pytest

from roxy.analysis.audio_io import measure
from roxy.analysis.types import AudioBuffer


def synthesise_melody(
    notes_hz_dur: list[tuple[float, float]],
    *,
    sample_rate: int = 22050,
    vibrato_hz: float = 0.0,
    vibrato_cents: float = 0.0,
    gap_s: float = 0.04,
) -> np.ndarray:
    """Create a harmonic-rich synthetic singing melody (fundamental + 3 harmonics)."""
    chunks: list[np.ndarray] = []
    phase = 0.0
    for freq, dur in notes_hz_dur:
        n = max(1, int(round(dur * sample_rate)))
        t = np.arange(n, dtype=np.float64) / sample_rate
        if freq <= 0:
            chunks.append(np.zeros(n, dtype=np.float64))
        else:
            if vibrato_hz > 0 and vibrato_cents > 0:
                inst_freq = freq * (
                    2.0 ** ((vibrato_cents * np.sin(2.0 * np.pi * vibrato_hz * t)) / 1200.0)
                )
            else:
                inst_freq = np.full(n, freq, dtype=np.float64)

            dphase = 2.0 * np.pi * inst_freq / sample_rate
            phases = phase + np.cumsum(dphase)
            phase = float(phases[-1] % (2.0 * np.pi))

            sig = (
                0.60 * np.sin(phases)
                + 0.25 * np.sin(2.0 * phases)
                + 0.10 * np.sin(3.0 * phases)
                + 0.05 * np.sin(4.0 * phases)
            )
            # Soft attack/release envelope
            fade = min(n // 5, int(0.02 * sample_rate))
            if fade > 1:
                sig[:fade] *= np.linspace(0.0, 1.0, fade)
                sig[-fade:] *= np.linspace(1.0, 0.0, fade)
            chunks.append(sig * 0.45)

        if gap_s > 0:
            chunks.append(np.zeros(int(round(gap_s * sample_rate)), dtype=np.float64))

    return np.concatenate(chunks).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray, sample_rate: int = 22050) -> Path:
    pcm = np.clip(samples, -1.0, 1.0)
    int16 = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(int16.tobytes())
    return path


@pytest.fixture
def c_major_wav(tmp_path: Path) -> Path:
    """Clean C-major melody in steady 100 BPM quarter/half-note rhythm."""
    melody = [
        (261.63, 0.56),
        (329.63, 0.56),
        (392.00, 0.56),
        (440.00, 1.16),
        (392.00, 0.56),
        (329.63, 0.56),
        (261.63, 1.16),
    ]
    samples = synthesise_melody(melody, vibrato_hz=5.5, vibrato_cents=45.0)
    return write_wav(tmp_path / "c_major.wav", samples)


@pytest.fixture
def off_pitch_wav(tmp_path: Path) -> Path:
    """Same melody sung ~48 cents flat with an unmusical slowdown at the end."""
    flat_factor = 2.0 ** (-48.0 / 1200.0)
    melody = [
        (261.63 * flat_factor, 0.55),
        (329.63 * flat_factor, 0.55),
        (392.00 * flat_factor, 0.55),
        (440.00 * flat_factor, 0.55),
        # Irregular slowdown section
        (392.00 * flat_factor, 0.92),
        (329.63 * flat_factor, 1.37),
        (261.63 * flat_factor, 1.75),
    ]
    samples = synthesise_melody(melody)
    return write_wav(tmp_path / "off_pitch.wav", samples)


@pytest.fixture
def c_major_buffer() -> AudioBuffer:
    melody = [(261.63, 0.6), (329.63, 0.6), (392.0, 0.6), (440.0, 0.6)]
    samples = synthesise_melody(melody)
    buf = AudioBuffer(samples=samples, sample_rate=22050, duration=samples.size / 22050.0)
    return measure(buf)
