"""Song identification via Shazam (no API key required) + free metadata lookup."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from pathlib import Path

from ..logging_setup import get_logger

log = get_logger("identification")


@dataclass(slots=True)
class SongMatch:
    title: str
    artist: str
    album: str = ""
    genre: str = ""
    source: str = "shazam"  # "shazam" | "itunes" | "manual"
    confidence: float = 1.0
    cover_url: str = ""
    lyrics: str = ""

    @property
    def label(self) -> str:
        return f"{self.title} — {self.artist}" if self.artist else self.title


async def identify_audio(
    audio_path: Path | str,
    *,
    timeout: float = 25.0,
    enabled: bool = True,
) -> SongMatch | None:
    """Try to identify a song from ``audio_path`` via ``shazamio``.

    Returns ``None`` on a cappella singing, unknown clips, timeouts, or when
    disabled — never raises on normal recognition misses.
    """
    if not enabled:
        return None

    try:
        from shazamio import Shazam
    except ImportError:
        log.debug("shazamio not installed; skipping automatic recognition")
        return None

    path = str(audio_path)

    async def _run() -> SongMatch | None:
        shazam = Shazam()
        # shazamio v0.7+ supports async context manager or direct call
        if hasattr(shazam, "__aenter__"):
            async with shazam as client:
                raw = await client.recognize(path)
        else:
            raw = await shazam.recognize(path)

        if not isinstance(raw, dict):
            return None
        track = raw.get("track")
        if not isinstance(track, dict):
            return None

        title = str(track.get("title") or "").strip()
        artist = str(track.get("subtitle") or "").strip()
        if not title:
            return None

        genres = track.get("genres") or {}
        genre = str(genres.get("primary") or "") if isinstance(genres, dict) else ""
        images = track.get("images") or {}
        cover_url = str(images.get("coverart") or "") if isinstance(images, dict) else ""

        album = ""
        for section in track.get("sections") or []:
            if not isinstance(section, dict):
                continue
            for meta in section.get("metadata") or []:
                if isinstance(meta, dict) and str(meta.get("title")).lower() == "album":
                    album = str(meta.get("text") or "")
                    break

        return SongMatch(
            title=title,
            artist=artist,
            album=album,
            genre=genre,
            source="shazam",
            confidence=0.95,
            cover_url=cover_url,
        )

    try:
        match = await asyncio.wait_for(_run(), timeout=timeout)
        if match:
            log.info("song identified", extra={"title": match.title, "artist": match.artist})
        return match
    except TimeoutError:
        log.warning("shazam recognition timed out", extra={"timeout_s": timeout})
        return None
    except Exception as exc:  # noqa: BLE001
        log.warning("shazam recognition error", extra={"error": str(exc)})
        return None
