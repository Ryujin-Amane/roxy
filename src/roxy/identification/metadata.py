"""Free, zero-API-key song metadata & lyrics lookups (iTunes Search + LRCLIB)."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

import httpx

from ..logging_setup import get_logger
from .shazam import SongMatch

log = get_logger("metadata")

_ITUNES_URL = "https://itunes.apple.com/search"
_LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"
_LRC_LINE_RE = re.compile(r"^\[(\d{1,2}):(\d{2})(?:\.(\d{1,3}))?\]\s*(.*)$")


@dataclass(slots=True)
class SongLyrics:
    """Plain and optional time-synced LRC lyrics for a track."""

    plain: str = ""
    synced_lines: list[tuple[float, str]] = field(default_factory=list)

    @property
    def has_synced(self) -> bool:
        return bool(self.synced_lines)


def parse_lrc(lrc_text: str) -> list[tuple[float, str]]:
    """Parse LRC-formatted synced lyrics into sorted ``(seconds, line)`` pairs."""
    lines: list[tuple[float, str]] = []
    for raw_line in (lrc_text or "").splitlines():
        match = _LRC_LINE_RE.match(raw_line.strip())
        if not match:
            continue
        minutes = int(match.group(1))
        seconds = int(match.group(2))
        frac_str = match.group(3) or "0"
        # LRC uses centiseconds (2 digits) or milliseconds (3 digits)
        frac = int(frac_str) / (10 ** len(frac_str))
        ts = minutes * 60.0 + seconds + frac
        text = match.group(4).strip()
        if text:
            lines.append((ts, text))
    lines.sort(key=lambda item: item[0])
    return lines


async def search_song(query: str, *, limit: int = 3) -> list[SongMatch]:
    """Search iTunes public catalog (no API key) for canonical song info."""
    query = (query or "").strip()
    if not query:
        return []

    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.get(
                _ITUNES_URL,
                params={"term": query, "entity": "song", "limit": limit},
            )
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:  # noqa: BLE001
        log.debug("iTunes search failed", extra={"query": query, "error": str(exc)})
        return []

    results: list[SongMatch] = []
    for item in data.get("results") or []:
        title = str(item.get("trackName") or "").strip()
        artist = str(item.get("artistName") or "").strip()
        if not title:
            continue
        results.append(
            SongMatch(
                title=title,
                artist=artist,
                album=str(item.get("collectionName") or ""),
                genre=str(item.get("primaryGenreName") or ""),
                source="itunes",
                confidence=0.85,
                cover_url=str(item.get("artworkUrl100") or ""),
            )
        )
    return results


async def fetch_song_lyrics(title: str, artist: str = "") -> SongLyrics:
    """Fetch plain and synced LRC lyrics from LRCLIB (free, open-source, no API key)."""
    title = (title or "").strip()
    if not title:
        return SongLyrics()

    params: dict[str, str] = {"track_name": title}
    if artist.strip():
        params["artist_name"] = artist.strip()

    try:
        async with httpx.AsyncClient(
            timeout=8.0,
            headers={"User-Agent": "RoxySingingCoach/1.0 (https://github.com/Ryujin-Amane/roxy)"},
        ) as client:
            resp = await client.get(_LRCLIB_SEARCH_URL, params=params)
            resp.raise_for_status()
            items = resp.json()
    except Exception as exc:  # noqa: BLE001
        log.debug("LRCLIB lyrics lookup failed", extra={"title": title, "error": str(exc)})
        return SongLyrics()

    if not isinstance(items, list) or not items:
        return SongLyrics()

    best_plain = ""
    for item in items:
        if not isinstance(item, dict):
            continue
        synced_raw = str(item.get("syncedLyrics") or "").strip()
        plain = str(item.get("plainLyrics") or "").strip()
        if synced_raw:
            synced_lines = parse_lrc(synced_raw)
            if synced_lines:
                if not plain:
                    plain = "\n".join(line for _, line in synced_lines)
                return SongLyrics(plain=plain, synced_lines=synced_lines)
        if plain and not best_plain:
            best_plain = plain

    return SongLyrics(plain=best_plain)


async def fetch_lyrics(title: str, artist: str = "") -> str:
    """Fetch plain lyrics from LRCLIB (free, open-source, no API key).

    Used to help the optional Gemini coach detect exact lyric & accent slips.
    Returns empty string if unavailable.
    """
    lyrics = await fetch_song_lyrics(title, artist)
    return lyrics.plain[:3000] if lyrics.plain else ""
