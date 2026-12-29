"""Optional free-tier Google Gemini multimodal audio coach.

When ``ROXY_GEMINI_API_KEY`` is set, Gemini listens directly to the singing
clip alongside Roxy's DSP measurements (and song lyrics from LRCLIB if known).
That lets Roxy catch two things pure signal processing cannot do on 512 MB RAM:
1. **A cappella song recognition** — if Shazam missed because there was no
   backing track, Gemini can still hear the melody & words and name the song.
2. **Accent slips & mispronounced words** — pinpoint exact words or syllables
   where pronunciation, stress, or vowel colour slipped.

If no key is configured, or if the free-tier rate limit (429) is hit, Roxy
quietly skips this step and delivers the full deterministic coaching report.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path

import httpx

from ..analysis.types import AnalysisResult
from ..config import Settings
from ..logging_setup import get_logger
from ..util import format_duration

log = get_logger("gemini")

_GEMINI_API = "https://generativelanguage.googleapis.com/v1beta/models"
_MAX_INLINE_BYTES = 12 * 1024 * 1024  # stay comfortably under inline payload cap


@dataclass(slots=True)
class GeminiInsights:
    song_guess: str = ""
    artist_guess: str = ""
    accent_and_diction_slips: list[str] = None  # type: ignore[assignment]
    slowdown_notes: str = ""
    coaching_summary: str = ""

    def __post_init__(self) -> None:
        if self.accent_and_diction_slips is None:
            self.accent_and_diction_slips = []


def _guess_mime(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    return {
        "ogg": "audio/ogg",
        "oga": "audio/ogg",
        "opus": "audio/ogg",
        "mp3": "audio/mp3",
        "wav": "audio/wav",
        "m4a": "audio/mp4",
        "mp4": "audio/mp4",
        "flac": "audio/flac",
        "aac": "audio/aac",
        "webm": "audio/webm",
    }.get(ext, "audio/ogg")


async def enrich_with_gemini(
    audio_path: Path | str,
    result: AnalysisResult,
    *,
    settings: Settings,
    lyrics_hint: str = "",
) -> GeminiInsights | None:
    """Call Gemini free-tier API with audio + DSP telemetry. Returns None on skip/error."""
    if not settings.llm_enabled:
        return None

    path = Path(audio_path)
    if not path.exists():
        return None

    raw_bytes = path.read_bytes()
    if len(raw_bytes) > _MAX_INLINE_BYTES:
        log.info("audio too large for inline Gemini free-tier request; skipping")
        return None

    encoded = base64.b64encode(raw_bytes).decode("ascii")
    mime_type = _guess_mime(path)

    prompt = _build_prompt(result, lyrics_hint=lyrics_hint)
    url = f"{_GEMINI_API}/{settings.gemini_model}:generateContent"

    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": mime_type, "data": encoded}},
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.3,
            "maxOutputTokens": 650,
            "responseMimeType": "application/json",
        },
    }

    try:
        async with httpx.AsyncClient(timeout=settings.gemini_timeout) as client:
            resp = await client.post(
                url,
                params={"key": settings.gemini_api_key},
                json=payload,
            )
            if resp.status_code == 429:
                log.warning("Gemini free-tier rate limit hit (429); falling back to DSP coach")
                return None
            resp.raise_for_status()
            data = resp.json()
    except Exception as exc:  # noqa: BLE001
        log.warning("Gemini coaching request failed", extra={"error": str(exc)})
        return None

    return _parse_response(data)


def _build_prompt(result: AnalysisResult, *, lyrics_hint: str) -> str:
    score_line = (
        f"Overall DSP score: {result.score.overall:.0f}/100"
        if result.score
        else "Overall DSP score: n/a"
    )
    key_line = result.tonality.key_name if result.tonality else "unknown"
    tempo_line = (
        f"{result.rhythm.tempo_bpm:.0f} BPM"
        if result.rhythm and result.rhythm.has_tempo
        else "free time"
    )
    slow_lines = ", ".join(
        f"{format_duration(s)}-{format_duration(e)}"
        for s, e, _ in (
            result.articulation.slowdown_segments if result.articulation else []
        )
    ) or "none flagged"
    pitch_lines = "; ".join(i.detail for i in result.intonation_issues[:4]) or "none"

    song_ctx = (
        f"{result.song_title} by {result.song_artist}".strip()
        if result.song_title
        else "Unknown (Shazam did not match — try to identify from singing/lyrics if recognisable)"
    )

    lyrics_block = (
        f"\nReference lyrics snippet:\n{lyrics_hint[:1200]}\n" if lyrics_hint else ""
    )

    return (
        "You are Roxy, an encouraging, razor-sharp vocal & pronunciation coach.\n"
        "Listen carefully to this singer's audio clip and combine what you hear with "
        "the DSP measurements below.\n\n"
        f"Song context: {song_ctx}\n"
        f"{score_line} | Detected key: {key_line} | Tempo: {tempo_line}\n"
        f"DSP slowdown windows: {slow_lines}\n"
        f"DSP pitch slips: {pitch_lines}\n"
        f"{lyrics_block}\n"
        "Return ONLY valid JSON with these exact keys:\n"
        "{\n"
        '  "song_guess": "Song title if you recognise it, else empty string",\n'
        '  "artist_guess": "Artist if known, else empty string",\n'
        '  "accent_and_diction_slips": [\n'
        '    "Up to 3 specific pronunciation, accent, vowel, or lyric slips with approximate timestamp (e.g. \'at 0:14 on the word ...\')"\n'
        "  ],\n"
        '  "slowdown_notes": "1 concise sentence confirming where phrasing slowed/dragged or rushed",\n'
        '  "coaching_summary": "2-3 warm, practical sentences on how to improve the next take"\n'
        "}\n"
        "Be honest and specific; never invent lyrics you did not actually hear."
    )


def _parse_response(data: dict) -> GeminiInsights | None:
    try:
        candidates = data.get("candidates") or []
        parts = candidates[0]["content"]["parts"]
        raw_text = "".join(str(p.get("text") or "") for p in parts).strip()
        # Strip accidental markdown fences
        if raw_text.startswith("```"):
            raw_text = raw_text.strip("`").lstrip("json").strip()
        parsed = json.loads(raw_text)
        slips = parsed.get("accent_and_diction_slips") or []
        if not isinstance(slips, list):
            slips = [str(slips)]
        return GeminiInsights(
            song_guess=str(parsed.get("song_guess") or "").strip(),
            artist_guess=str(parsed.get("artist_guess") or "").strip(),
            accent_and_diction_slips=[str(s).strip() for s in slips if str(s).strip()][:4],
            slowdown_notes=str(parsed.get("slowdown_notes") or "").strip(),
            coaching_summary=str(parsed.get("coaching_summary") or "").strip(),
        )
    except Exception as exc:  # noqa: BLE001
        log.debug("failed to parse Gemini JSON", extra={"error": str(exc)})
        return None
