"""Decoding audio with no system dependencies.

Telegram hands us Opus-in-Ogg voice notes, and people will send MP3, M4A, WAV,
FLAC and whatever else. Rather than require the platform to provide ffmpeg, we
ship one via ``imageio-ffmpeg`` (a static binary, so it works on Render's plain
Python runtime without ``apt-get``) and fall back to a system ffmpeg if the
wheel is unavailable.

Decoding writes raw ``f32le`` to a pipe and hands the bytes to NumPy. Nothing
touches disk, which matters on a 512 MB instance with an ephemeral filesystem.
"""

from __future__ import annotations

import shutil
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np

from ..errors import AudioError, AudioTooLongError, AudioTooShortError
from ..logging_setup import get_logger
from .types import AudioBuffer

log = get_logger("audio")

_SILENCE_DB = -50.0


@lru_cache(maxsize=1)
def ffmpeg_path() -> str:
    """Locate an ffmpeg binary. Prefers the bundled static build."""
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:  # noqa: BLE001 - any failure means "try the system one"
        system = shutil.which("ffmpeg")
        if system:
            return system
    raise AudioError(
        "No ffmpeg binary is available, so audio cannot be decoded.",
        hint="Install `imageio-ffmpeg` (it ships a static ffmpeg) or put ffmpeg "
        "on the PATH.",
    )


def ffmpeg_available() -> bool:
    try:
        ffmpeg_path()
        return True
    except AudioError:
        return False


# --------------------------------------------------------------------------
# Probing
# --------------------------------------------------------------------------


def probe_duration(path: Path | str) -> float | None:
    """Ask ffmpeg for the duration without decoding the whole file.

    On success returns seconds. Returns ``None`` when the duration cannot be
    determined — the caller then trusts the decoded length instead of failing,
    because a missing ``Duration:`` line is common for piped or streamed input.
    """
    cmd = [
        ffmpeg_path(),
        "-nostdin",
        "-hide_banner",
        "-i",
        str(path),
        "-f",
        "null",
        "-",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (subprocess.TimeoutExpired, OSError):
        return None

    for line in proc.stderr.splitlines():
        line = line.strip()
        if not line.startswith("Duration:"):
            continue
        stamp = line.split("Duration:", 1)[1].split(",", 1)[0].strip()
        try:
            hours, minutes, seconds = stamp.split(":")
            total = int(hours) * 3600 + int(minutes) * 60 + float(seconds)
            return total if total > 0 else None
        except (ValueError, IndexError):
            return None
    return None


# --------------------------------------------------------------------------
# Decoding
# --------------------------------------------------------------------------


def decode(
    path: Path | str,
    *,
    sample_rate: int = 22050,
    max_seconds: float | None = None,
    min_seconds: float | None = None,
    mono: bool = True,
) -> AudioBuffer:
    """Decode any ffmpeg-readable audio file into an :class:`AudioBuffer`.

    Raises :class:`AudioTooLongError` / :class:`AudioTooShortError` with a
    singer-friendly message, and :class:`AudioError` for anything else.
    """
    source = Path(path)
    if not source.exists():
        raise AudioError(f"The audio file {source.name} was not found.")

    # Cheap up-front check so we never allocate for an hour-long upload.
    if max_seconds is not None:
        duration = probe_duration(source)
        if duration is not None and duration > max_seconds + 0.5:
            raise AudioTooLongError(duration, max_seconds)

    # Hard cap on decode: one extra second so we can detect the overflow.
    decode_limit = None if max_seconds is None else max_seconds + 1.0
    raw = _ffmpeg_decode(source, sample_rate=sample_rate, channels=1 if mono else 2,
                         limit_seconds=decode_limit)

    if raw.size == 0:
        raise AudioError(
            "ffmpeg produced no audio for that file.",
            hint="The file may be corrupt, DRM-protected or not actually audio.",
        )

    total = raw.size / float(sample_rate)
    if max_seconds is not None and total > max_seconds + 0.25:
        raise AudioTooLongError(total, max_seconds)
    if min_seconds is not None and total < min_seconds:
        raise AudioTooShortError(total, min_seconds)

    # Cheap insurance against pathological levels / NaN injection.
    raw = np.nan_to_num(raw, nan=0.0, posinf=1.0, neginf=-1.0)
    raw = np.clip(raw, -1.5, 1.5).astype(np.float32, copy=False)

    buffer = AudioBuffer(
        samples=raw,
        sample_rate=sample_rate,
        duration=total,
        source_path=source,
        source_format=source.suffix.lstrip(".").lower() or "unknown",
    )
    measure(buffer)
    return buffer


def _ffmpeg_decode(
    source: Path,
    *,
    sample_rate: int,
    channels: int,
    limit_seconds: float | None,
) -> np.ndarray:
    cmd = [
        ffmpeg_path(),
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(source),
        "-vn",  # ignore any embedded cover art
        "-map",
        "0:a:0",  # first audio stream only
        "-ac",
        str(channels),
        "-ar",
        str(sample_rate),
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
    ]
    if limit_seconds is not None:
        cmd += ["-t", f"{limit_seconds:.3f}"]
    cmd.append("-")

    try:
        proc = subprocess.run(cmd, capture_output=True, timeout=120, check=False)
    except subprocess.TimeoutExpired as exc:
        raise AudioError(
            "Decoding that file took too long.",
            hint="Try a shorter clip, or re-encode it and send it again.",
        ) from exc
    except OSError as exc:
        raise AudioError(f"ffmpeg could not be run: {exc}") from exc

    if proc.returncode != 0:
        detail = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        tail = detail[-1] if detail else "unknown error"
        log.warning("ffmpeg decode failed", extra={"file": source.name, "detail": tail})
        raise AudioError(
            f"Roxy could not decode {source.name}.",
            hint="Supported: voice notes, MP3, M4A, WAV, FLAC, OGG. Try "
            "re-recording or re-exporting the file.",
        )

    return np.frombuffer(proc.stdout, dtype="<f4").astype(np.float64, copy=False)


# --------------------------------------------------------------------------
# Measurement
# --------------------------------------------------------------------------


def measure(buffer: AudioBuffer) -> AudioBuffer:
    """Fill in the level / noise / clipping statistics, in place."""
    samples = buffer.samples.astype(np.float64, copy=False)
    if samples.size == 0:
        return buffer

    # Frames of 40 ms with 50% overlap is a good compromise for both speech and
    # sustained singing.
    frame = max(256, int(buffer.sample_rate * 0.04))
    hop = max(1, frame // 2)
    n_frames = 1 + max(0, (samples.size - frame) // hop)
    if n_frames < 1:
        frame, hop, n_frames = samples.size, samples.size, 1
    view = np.lib.stride_tricks.sliding_window_view(samples, frame)[::hop][:n_frames]
    power = np.mean(view**2, axis=1)
    frame_db = 10.0 * np.log10(np.maximum(power, 1e-12))

    buffer.rms_db = float(10.0 * np.log10(max(float(np.mean(samples**2)), 1e-12)))
    buffer.peak_db = float(20.0 * np.log10(max(float(np.max(np.abs(samples))), 1e-12)))

    loud = frame_db[frame_db > -70.0]
    if loud.size >= 4:
        buffer.noise_floor_db = float(np.percentile(frame_db, 10))
        signal_level = float(np.percentile(loud, 90))
        buffer.snr_db = max(0.0, signal_level - buffer.noise_floor_db)
        buffer.dynamic_range_db = float(np.percentile(loud, 95) - np.percentile(loud, 5))
    else:
        buffer.noise_floor_db = -120.0
        buffer.snr_db = 0.0
        buffer.dynamic_range_db = 0.0

    buffer.silence_ratio = float(np.count_nonzero(frame_db < _SILENCE_DB) / frame_db.size)
    # Count samples at or beyond 0.995 full scale; a handful of true peaks is
    # normal, a sustained run of them means the input stage clipped.
    buffer.clipping_ratio = float(np.count_nonzero(np.abs(samples) >= 0.995) / samples.size)

    return buffer


# --------------------------------------------------------------------------
# Pre-processing
# --------------------------------------------------------------------------


def remove_dc(samples: np.ndarray) -> np.ndarray:
    """Subtract the mean. Cheap, and it stops a biased ADC from faking pitch."""
    out = samples.astype(np.float64, copy=True)
    out -= out.mean()
    return out


def peak_normalise(samples: np.ndarray, *, target_db: float = -3.0) -> np.ndarray:
    """Scale to a target peak level. Never amplifies lossless silence."""
    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak < 1e-6:
        return samples.astype(np.float64, copy=True)
    target = 10.0 ** (target_db / 20.0)
    return samples.astype(np.float64, copy=True) * (target / peak)


def high_pass(samples: np.ndarray, sample_rate: int, cutoff: float = 55.0) -> np.ndarray:
    """Remove rumble/handling noise below the vocal range."""
    from scipy import signal as sps

    nyq = sample_rate / 2.0
    if cutoff >= nyq * 0.9:
        return samples.astype(np.float64, copy=True)
    sos = sps.butter(2, cutoff / nyq, btype="high", output="sos")
    return sps.sosfiltfilt(sos, samples.astype(np.float64))


def active_duration(buffer: AudioBuffer, *, threshold_db: float = -45.0) -> float:
    """Seconds of the clip that actually contain sound."""
    frame = max(256, int(buffer.sample_rate * 0.04))
    hop = frame // 2
    frames = np.lib.stride_tricks.sliding_window_view(
        buffer.samples.astype(np.float64), frame
    )[::hop]
    if frames.size == 0:
        return 0.0
    db = 10.0 * np.log10(np.maximum(np.mean(frames**2, axis=1), 1e-12))
    return float(np.count_nonzero(db > threshold_db) * hop / buffer.sample_rate)
