"""Free, zero-API-key song metadata & lyrics lookups (iTunes Search + LRCLIB)."""

from __future__ import annotations

import httpx

from ..logging_setup import get_logger
from .shazam import SongMatch

log = get_logger("metadata")

_ITUNES_URL = "https://itunes.apple.com/search"
_LRCLIB_SEARCH_URL = "https://lrclib.net/api/search"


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


async def fetch_lyrics(title: str, artist: str = "") -> str:
    """Fetch plain lyrics from LRCLIB (free, open-source, no API key).

    Used to help the optional Gemini coach detect exact lyric & accent slips.
    Returns empty string if unavailable.
    """
    title = (title or "").strip()
    if not title:
        return ""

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
        return ""

    if not isinstance(items, list) or not items:
        return ""

    for item in items:
        plain = str(item.get("plainLyrics") or "").strip()
        if plain:
            # Cap length so we don't bloat prompts
            return plain[:3000]
    return ""
