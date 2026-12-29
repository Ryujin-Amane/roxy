"""Exception hierarchy.

Everything Roxy raises derives from :class:`RoxyError` so the bot layer can turn
any failure into a friendly Telegram message without leaking a traceback at the
singer. The one exception is :class:`UserFacingError`, which is allowed to show
its own message verbatim because it was written for humans.
"""

from __future__ import annotations


class RoxyError(Exception):
    """Base class for every error Roxy raises."""


class UserFacingError(RoxyError):
    """An error whose message is safe and useful to show the singer directly."""

    def __init__(self, message: str, *, hint: str | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.hint = hint

    def render(self) -> str:
        return f"{self.message}\n\n{self.hint}" if self.hint else self.message


class ConfigError(RoxyError):
    """Bad or missing configuration. Fatal at startup."""


class AudioError(UserFacingError):
    """The audio could not be decoded or is unusable."""


class AudioTooLongError(AudioError):
    def __init__(self, seconds: float, limit: float) -> None:
        super().__init__(
            f"That clip is {seconds:.0f} s long and Roxy's limit is {limit:.0f} s.",
            hint="Send a shorter section — 30 to 90 seconds of singing is plenty "
            "for a detailed report.",
        )
        self.seconds = seconds
        self.limit = limit


class AudioTooShortError(AudioError):
    def __init__(self, seconds: float, minimum: float) -> None:
        super().__init__(
            f"That clip is only {seconds:.1f} s long.",
            hint=f"Roxy needs at least about {minimum:.0f} seconds of singing to "
            "measure anything meaningful.",
        )
        self.seconds = seconds
        self.minimum = minimum


class NoVoiceDetectedError(AudioError):
    def __init__(self) -> None:
        super().__init__(
            "Roxy could not find a singing voice in that clip.",
            hint="Check that the recording is not silent or mostly noise, and "
            "that your voice is audible above any backing track.",
        )


class IdentificationError(RoxyError):
    """Song recognition failed. Usually recoverable by asking the user."""


class ReferenceError_(UserFacingError):
    """A reference source could not be prepared. Named with a trailing
    underscore so it never shadows the builtin ``ReferenceError``."""


class AnalysisError(RoxyError):
    """The analysis pipeline blew up."""


class StorageError(RoxyError):
    """Persistence failed. Never fatal — Roxy degrades to stateless."""


class CoachingError(RoxyError):
    """The optional LLM coach failed. The rule-based coach still runs."""
