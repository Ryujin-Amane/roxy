"""End-to-end audio analysis orchestrator."""

from __future__ import annotations

import time
from pathlib import Path

from ..config import Settings, load_settings
from ..errors import NoVoiceDetectedError
from ..logging_setup import get_logger
from .alignment import align_to_reference
from .articulation import analyse_articulation
from .audio_io import decode
from .dynamics import analyse_dynamics, analyse_range, assess_recording
from .notes import group_phrases, segment_notes
from .pitch import track_pitch
from .plot import render_pitch_chart
from .rhythm import analyse_rhythm, find_timing_issues
from .scoring import score_performance
from .timbre import analyse_timbre
from .tonality import analyse_tonality
from .types import AnalysisResult, ReferenceMode

log = get_logger("pipeline")


def analyse_audio(
    audio_path: Path | str,
    *,
    reference_path: Path | str | None = None,
    song_title: str = "",
    song_artist: str = "",
    mode: ReferenceMode = "self",
    settings: Settings | None = None,
    render_plot: bool = True,
) -> AnalysisResult:
    """Run the full DSP singing analysis pipeline on ``audio_path``.

    This function is synchronous and CPU-bound so the async bot runs it inside
    ``asyncio.to_thread`` under the concurrency semaphore.
    """
    cfg = settings or load_settings()
    t0 = time.perf_counter()

    buffer = decode(
        audio_path,
        sample_rate=cfg.sample_rate,
        max_seconds=cfg.max_audio_seconds,
        min_seconds=cfg.min_audio_seconds,
        mono=True,
    )
    quality = assess_recording(buffer)

    pitch = track_pitch(
        buffer,
        floor=cfg.pitch_floor,
        ceiling=cfg.pitch_ceiling,
        hop=cfg.pitch_hop,
        method=cfg.pitch_method,
    )
    if not pitch.voiced.any() or pitch.voiced_ratio < 0.04:
        raise NoVoiceDetectedError()

    notes = segment_notes(pitch, buffer)
    if len(notes) < 2:
        raise NoVoiceDetectedError()

    phrases = group_phrases(notes, buffer)
    rhythm = analyse_rhythm(buffer, notes, pitch=pitch)
    timing_issues = find_timing_issues(rhythm, notes)
    tonality = analyse_tonality(notes, pitch=pitch)
    timbre = analyse_timbre(buffer, notes)
    dynamics = analyse_dynamics(buffer, notes)
    voice_range = analyse_range(notes, pitch=pitch)
    articulation = analyse_articulation(buffer, notes, phrases, rhythm=rhythm)

    alignment = None
    ref_ok = False
    ref_label = ""
    if reference_path is not None and Path(reference_path).exists():
        try:
            ref_buf = decode(
                reference_path,
                sample_rate=cfg.sample_rate,
                max_seconds=cfg.max_audio_seconds + 30.0,
                min_seconds=cfg.min_audio_seconds,
                mono=True,
            )
            ref_pitch = track_pitch(
                ref_buf,
                floor=cfg.pitch_floor,
                ceiling=cfg.pitch_ceiling,
                hop=cfg.pitch_hop,
                method=cfg.pitch_method,
            )
            alignment = align_to_reference(pitch, ref_pitch, notes)
            ref_ok = alignment.matched_frames >= 8
            if ref_ok:
                mode = "reference"
                ref_label = Path(reference_path).name
        except Exception as exc:  # noqa: BLE001
            log.warning("reference alignment failed", extra={"error": str(exc)})

    report, intonation_issues = score_performance(
        notes=notes,
        phrases=phrases,
        rhythm=rhythm,
        tonality=tonality,
        timbre=timbre,
        dynamics=dynamics,
        articulation=articulation,
        alignment=alignment,
        duration=buffer.duration,
    )

    elapsed = time.perf_counter() - t0
    result = AnalysisResult(
        mode=mode,
        audio=buffer,
        pitch=pitch,
        notes=notes,
        phrases=phrases,
        rhythm=rhythm,
        tonality=tonality,
        timbre=timbre,
        dynamics=dynamics,
        voice_range=voice_range,
        articulation=articulation,
        alignment=alignment,
        score=report,
        quality=quality,
        intonation_issues=intonation_issues,
        timing_issues=timing_issues,
        song_title=song_title,
        song_artist=song_artist,
        reference_label=ref_label,
        reference_available=ref_ok,
        elapsed_seconds=elapsed,
    )

    if render_plot:
        result.plot_png = render_pitch_chart(result)

    log.info(
        "analysis complete",
        extra={
            "duration_s": round(buffer.duration, 1),
            "notes": len(notes),
            "score": round(report.overall, 1),
            "elapsed_s": round(elapsed, 2),
        },
    )
    return result
