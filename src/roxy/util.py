"""Small helpers shared across the codebase. Deliberately dependency-free."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
import re
import secrets
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from typing import TypeVar

T = TypeVar("T")

# --------------------------------------------------------------------------
# Music maths
# --------------------------------------------------------------------------

A4_HZ = 440.0
A4_MIDI = 69.0
_CENTS_PER_SEMITONE = 100.0
_SEMITONES_PER_OCTAVE = 12.0

NAN = float("nan")


def hz_to_midi(hz: float) -> float:
    """Convert a frequency in Hz to a fractional MIDI note number.

    Values at or below zero map to NaN so they can be treated as unvoiced
    without special-casing at every call site.
    """
    if hz is None or hz <= 0 or math.isnan(hz):
        return NAN
    return A4_MIDI + _SEMITONES_PER_OCTAVE * math.log2(hz / A4_HZ)


def midi_to_hz(midi: float) -> float:
    """Inverse of :func:`hz_to_midi`."""
    if midi is None or math.isnan(midi):
        return NAN
    return A4_HZ * (2.0 ** ((midi - A4_MIDI) / _SEMITONES_PER_OCTAVE))


def midi_to_cents(midi: float) -> float:
    """Absolute position of a MIDI note in cents (C-1 == 0 cents)."""
    return midi * _CENTS_PER_SEMITONE


def semitones_to_cents(semitones: float) -> float:
    return semitones * _CENTS_PER_SEMITONE


def cents_between(hz_a: float, hz_b: float) -> float:
    """Signed cent distance from ``hz_b`` to ``hz_a`` (positive == sharp)."""
    a, b = hz_to_midi(hz_a), hz_to_midi(hz_b)
    if math.isnan(a) or math.isnan(b):
        return NAN
    return (a - b) * _CENTS_PER_SEMITONE


def fold_to_octave(midi: float) -> float:
    """Fold a MIDI number into a single octave [0, 12) for chroma work."""
    return midi % _SEMITONES_PER_OCTAVE


PITCH_CLASS_SHARP = (
    "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B",
)
PITCH_CLASS_FLAT = (
    "C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B",
)


def midi_to_name(midi: float, *, flats: bool = False, with_octave: bool = True) -> str:
    """Name a fractional MIDI note, e.g. ``69.0 -> "A4"``.

    The fractional part is rounded to the nearest semitone on purpose: for
    coaching text we care about which note was intended, and the deviation is
    reported separately in cents.
    """
    if midi is None or math.isnan(midi):
        return "—"
    table = PITCH_CLASS_FLAT if flats else PITCH_CLASS_SHARP
    rounded = int(round(midi))
    pc = table[rounded % 12]
    if not with_octave:
        return pc
    octave = rounded // 12 - 1
    return f"{pc}{octave}"


def midi_to_octave(midi: float) -> int:
    if midi is None or math.isnan(midi):
        return 0
    return int(round(midi)) // 12 - 1


def note_deviation_label(cents: float) -> str:
    """Human wording for a signed cent error."""
    magnitude = abs(cents)
    if magnitude < 10:
        return "dead on"
    direction = "sharp" if cents > 0 else "flat"
    if magnitude < 25:
        return f"slightly {direction}"
    if magnitude < 50:
        return f"{direction}"
    if magnitude < 100:
        return f"badly {direction}"
    return f"a semitone or more {direction}"


def describe_cents(cents: float) -> str:
    """Compact human description, e.g. ``"+38 cents (flat by a third of a tone)"``."""
    if cents is None or math.isnan(cents):
        return "n/a"
    sign = "+" if cents >= 0 else "−"
    return f"{sign}{abs(cents):.0f} cents ({note_deviation_label(cents)})"


# --------------------------------------------------------------------------
# Formatting
# --------------------------------------------------------------------------


def format_duration(seconds: float) -> str:
    """``72.4 -> "1:12"``, ``8.0 -> "0:08"``."""
    if seconds is None or math.isnan(seconds) or seconds < 0:
        return "0:00"
    total = int(round(seconds))
    minutes, secs = divmod(total, 60)
    if minutes >= 60:
        hours, minutes = divmod(minutes, 60)
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def format_seconds(seconds: float) -> str:
    return f"{seconds:.1f} s"


def bar(value: float, *, width: int = 10, filled: str = "█", empty: str = "░") -> str:
    """A unicode progress bar for the report. ``bar(0.8) -> "████████░░"``."""
    value = 0.0 if value is None or math.isnan(value) else max(0.0, min(1.0, value))
    n = int(round(value * width))
    return filled * n + empty * (width - n)


def grade_letter(score_0_100: float) -> str:
    """Map a 0-100 score onto a friendly letter grade."""
    if score_0_100 is None or math.isnan(score_0_100):
        return "—"
    bands = (
        (92, "S"),
        (85, "A+"),
        (78, "A"),
        (72, "B+"),
        (65, "B"),
        (58, "C+"),
        (50, "C"),
        (40, "D"),
    )
    for threshold, letter in bands:
        if score_0_100 >= threshold:
            return letter
    return "E"


def grade_word(score_0_100: float) -> str:
    if score_0_100 is None or math.isnan(score_0_100):
        return "unknown"
    bands = (
        (92, "outstanding"),
        (85, "excellent"),
        (78, "very good"),
        (72, "good"),
        (65, "solid"),
        (58, "decent"),
        (50, "workable"),
        (40, "rough"),
    )
    for threshold, word in bands:
        if score_0_100 >= threshold:
            return word
    return "a long way off"


def pluralise(count: int, singular: str, plural: str | None = None) -> str:
    if count == 1:
        return f"{count} {singular}"
    return f"{count} {plural or singular + 's'}"


def truncate(text: str, limit: int, *, suffix: str = "…") -> str:
    text = (text or "").strip()
    if len(text) <= limit:
        return text
    return text[: max(0, limit - len(suffix))].rstrip() + suffix


def slugify(text: str, *, max_length: int = 48) -> str:
    text = unicodedata.normalize("NFKD", text or "")
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    text = re.sub(r"[^a-z0-9]+", "-", text).strip("-")
    return truncate(text, max_length).strip("-") or "untitled"


def escape_markdown_v1(text: str) -> str:
    """Escape Telegram's legacy Markdown special characters."""
    return re.sub(r"([_*`\[\]])", r"\\\1", text or "")


def escape_html(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


# --------------------------------------------------------------------------
# Collections
# --------------------------------------------------------------------------


def chunked(items: Sequence[T], size: int) -> Iterator[list[T]]:
    for i in range(0, len(items), size):
        yield list(items[i : i + size])


def flatten(iterables: Iterable[Iterable[T]]) -> list[T]:
    return [item for sub in iterables for item in sub]


def clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rounded(value: float, digits: int = 1) -> float:
    return round(float(value), digits)


# --------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------


def short_hash(*parts: object, length: int = 12) -> str:
    digest = hashlib.sha256("\x1f".join(str(p) for p in parts).encode()).hexdigest()
    return digest[:length]


def new_token(length: int = 16) -> str:
    return secrets.token_urlsafe(length)


def parse_int_list(raw: str | None) -> tuple[int, ...]:
    """Parse ``"123, 456 789"`` into ``(123, 456, 789)``, skipping junk."""
    if not raw:
        return ()
    out: list[int] = []
    for part in re.split(r"[,\s]+", raw.strip()):
        if not part:
            continue
        try:
            out.append(int(part))
        except ValueError:
            continue
    return tuple(out)


def env_flag(raw: str | None, *, default: bool = False) -> bool:
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on", "enabled"}


@contextlib.asynccontextmanager
async def null_async_context():
    yield None


async def shield(coro):
    """Await ``coro`` even if the surrounding task is being cancelled."""
    return await asyncio.shield(coro)


def human_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if abs(num) < 1024 or unit == "GB":
            return f"{num:.1f} {unit}" if unit != "B" else f"{int(num)} B"
        num /= 1024
    return f"{num:.1f} GB"
