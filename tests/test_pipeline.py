"""End-to-end pipeline tests (decode -> DSP -> scoring -> PNG chart)."""

from __future__ import annotations

from pathlib import Path

import pytest

from roxy.analysis import analyse_audio
from roxy.config import build_settings
from roxy.errors import AudioTooShortError, NoVoiceDetectedError

from .conftest import synthesise_melody, write_wav


def test_full_pipeline_good_vs_flat_take(c_major_wav: Path, off_pitch_wav: Path) -> None:
    cfg = build_settings({"ROXY_MIN_AUDIO_SECONDS": "2.0"})

    good = analyse_audio(c_major_wav, settings=cfg, render_plot=True)
    flat = analyse_audio(off_pitch_wav, settings=cfg, render_plot=False)

    assert good.score is not None
    assert flat.score is not None
    assert good.score.overall > flat.score.overall
    assert good.score.overall >= 72.0
    assert good.plot_png is not None and good.plot_png.startswith(b"\x89PNG")
    assert len(flat.intonation_issues) >= 1


def test_full_pipeline_reference_mode(c_major_wav: Path, off_pitch_wav: Path) -> None:
    cfg = build_settings({"ROXY_MIN_AUDIO_SECONDS": "2.0"})
    res = analyse_audio(
        off_pitch_wav,
        reference_path=c_major_wav,
        song_title="Test Scale",
        settings=cfg,
        render_plot=True,
    )
    assert res.reference_available
    assert res.mode == "reference"
    assert res.alignment is not None
    assert res.alignment.mean_abs_error_cents > 25.0


def test_rejects_too_short_and_silence(tmp_path: Path) -> None:
    cfg = build_settings({"ROXY_MIN_AUDIO_SECONDS": "5.0"})
    short = write_wav(tmp_path / "short.wav", synthesise_melody([(440.0, 1.0)]))
    with pytest.raises(AudioTooShortError):
        analyse_audio(short, settings=cfg)

    silent = write_wav(tmp_path / "silent.wav", synthesise_melody([(0.0, 6.0)]))
    with pytest.raises(NoVoiceDetectedError):
        analyse_audio(silent, settings=cfg)
