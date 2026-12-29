"""Song identification and free metadata/lyrics helpers."""

from .metadata import SongLyrics, fetch_lyrics, fetch_song_lyrics, parse_lrc, search_song
from .shazam import SongMatch, identify_audio

__all__ = [
    "SongLyrics",
    "SongMatch",
    "fetch_lyrics",
    "fetch_song_lyrics",
    "identify_audio",
    "parse_lrc",
    "search_song",
]
