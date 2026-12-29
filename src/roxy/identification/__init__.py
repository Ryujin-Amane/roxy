"""Song identification and free metadata/lyrics helpers."""

from .metadata import fetch_lyrics, search_song
from .shazam import SongMatch, identify_audio

__all__ = ["SongMatch", "fetch_lyrics", "identify_audio", "search_song"]
