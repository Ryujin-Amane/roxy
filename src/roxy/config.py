"""Central configuration, loaded once from the environment.

Design notes
------------
* Every setting has a safe default so that ``TELEGRAM_BOT_TOKEN`` is genuinely
  the only thing a user must provide.
* We deliberately do *not* use pydantic-settings: one fewer dependency means a
  faster Render build and a smaller container.
* ``load_settings`` is cached, so importing this module is cheap and getting the
  settings twice returns the identical object.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from .errors import ConfigError
from .util import parse_int_list

_TRUE = {"1", "true", "yes", "on"}
_FALSE = {"0", "false", "no", "off"}


def _get(name: str, default: str = "") -> str:
    value = os.environ.get(name)
    return default if value is None else value.strip()


def _get_float(name: str, default: float) -> float:
    raw = _get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _get_int(name: str, default: int) -> int:
    raw = _get(name)
    if not raw:
        return default
    try:
        return int(float(raw))
    except ValueError:
        return default


@dataclass(frozen=True, slots=True)
class Settings:
    """Immutable snapshot of the runtime configuration."""

    # --- Telegram ---
    telegram_bot_token: str = ""
    admin_ids: tuple[int, ...] = ()
    bot_username: str = "roxy"

    # --- Storage ---
    db_path: Path = Path("data/roxy.sqlite3")
    database_url: str = ""

    # --- Audio ---
    max_audio_seconds: float = 180.0
    min_audio_seconds: float = 5.0
    sample_rate: int = 22050
    pitch_hop: float = 0.01
    pitch_floor: float = 65.0
    pitch_ceiling: float = 1100.0
    pitch_method: str = "ac"

    # --- Identification ---
    enable_shazam: bool = True
    shazam_timeout: float = 25.0

    # --- Lyrics (optional) ---
    lyrics_provider: str = ""
    lyrics_api_key: str = ""

    # --- Coaching ---
    gemini_api_key: str = ""
    gemini_model: str = "gemini-2.5-flash"
    llm_coaching: str = "auto"  # auto | always | off
    gemini_timeout: float = 45.0

    # --- Web & Keep-Alive ---
    port: int = 8080
    metrics_token: str = ""
    public_url: str = ""
    self_ping_enabled: bool = True
    self_ping_interval: float = 480.0
    ping_targets: tuple[str, ...] = ()
    local_watchdog: bool = True

    # --- Runtime ---
    log_level: str = "INFO"
    log_json: bool = False
    max_concurrency: int = 1
    analysis_timeout: float = 180.0
    ephemeral_audio: bool = True
    work_dir: Path = Path("tmp")
    keep_work_files: bool = False

    # --- Defaults / provenance ---
    default_reference_mode: str = "self"
    extra: dict[str, str] = field(default_factory=dict)

    # ------------------------------------------------------------------
    # Derived helpers
    # ------------------------------------------------------------------

    @property
    def llm_enabled(self) -> bool:
        """True when an LLM key is present *and* the user has not disabled it."""
        if self.llm_coaching == "off":
            return False
        return bool(self.gemini_api_key)

    @property
    def llm_required(self) -> bool:
        return self.llm_coaching == "always"

    @property
    def is_admin_configured(self) -> bool:
        return bool(self.admin_ids)

    def is_admin(self, user_id: int | None) -> bool:
        return user_id is not None and user_id in self.admin_ids

    @property
    def pitch_step_cents(self) -> float:
        """Cent resolution implied by the chosen sample rate, for reporting."""
        return 1.0

    def describe(self) -> dict[str, object]:
        """Redacted view, safe to log or show on the landing page."""
        return {
            "bot_token_set": bool(self.telegram_bot_token),
            "admins": len(self.admin_ids),
            "max_audio_seconds": self.max_audio_seconds,
            "sample_rate": self.sample_rate,
            "shazam": self.enable_shazam,
            "llm": "gemini" if self.gemini_api_key else "off",
            "llm_mode": self.llm_coaching,
            "db_backend": "postgres" if self.database_url else "sqlite",
            "db_path": str(self.db_path),
            "public_url": self.public_url or None,
            "max_concurrency": self.max_concurrency,
            "ephemeral_audio": self.ephemeral_audio,
        }


def _coerce_bool(raw: str, default: bool) -> bool:
    value = raw.strip().lower()
    if value in _TRUE:
        return True
    if value in _FALSE:
        return False
    return default


def _normalise_llm_mode(raw: str) -> str:
    value = (raw or "auto").strip().lower()
    if value in {"auto", "always", "off"}:
        return value
    if value in _TRUE:
        return "always"
    if value in _FALSE:
        return "off"
    return "auto"


def build_settings(environ: dict[str, str] | None = None) -> Settings:
    """Build a :class:`Settings` from a mapping (defaults to ``os.environ``)."""
    env = os.environ if environ is None else environ

    def g(name: str, default: str = "") -> str:
        value = env.get(name)
        return default if value is None else value.strip()

    def gf(name: str, default: float) -> float:
        raw = g(name)
        if not raw:
            return default
        try:
            return float(raw)
        except ValueError:
            return default

    def gi(name: str, default: int) -> int:
        raw = g(name)
        if not raw:
            return default
        try:
            return int(float(raw))
        except ValueError:
            return default

    def gb(name: str, default: bool) -> bool:
        raw = g(name)
        return default if raw == "" else _coerce_bool(raw, default)

    # Render sets PORT and RENDER_EXTERNAL_URL automatically for Web Services.
    port = gi("PORT", 0) or gi("ROXY_PORT", 8080)
    public_url = (g("ROXY_PUBLIC_URL") or g("RENDER_EXTERNAL_URL")).rstrip("/")
    raw_targets = g("ROXY_PING_TARGETS")
    ping_targets = tuple(
        t.strip() for t in raw_targets.replace("\n", ",").split(",") if t.strip()
    )

    floor = gf("ROXY_PITCH_FLOOR", 65.0)
    ceiling = gf("ROXY_PITCH_CEILING", 1100.0)
    if ceiling <= floor:
        floor, ceiling = 65.0, 1100.0

    return Settings(
        telegram_bot_token=g("TELEGRAM_BOT_TOKEN") or g("ROXY_BOT_TOKEN"),
        admin_ids=parse_int_list(g("ROXY_ADMIN_IDS")),
        bot_username=g("ROXY_BOT_USERNAME", "roxy").lstrip("@") or "roxy",
        db_path=Path(g("ROXY_DB_PATH", "data/roxy.sqlite3")),
        database_url=g("DATABASE_URL") or g("ROXY_DATABASE_URL"),
        max_audio_seconds=gf("ROXY_MAX_AUDIO_SECONDS", 180.0),
        min_audio_seconds=gf("ROXY_MIN_AUDIO_SECONDS", 5.0),
        sample_rate=gi("ROXY_SAMPLE_RATE", 22050),
        pitch_hop=gf("ROXY_PITCH_HOP", 0.01),
        pitch_floor=floor,
        pitch_ceiling=ceiling,
        pitch_method=g("ROXY_PITCH_METHOD", "ac").lower() or "ac",
        enable_shazam=gb("ROXY_ENABLE_SHAZAM", True),
        shazam_timeout=gf("ROXY_SHAZAM_TIMEOUT", 25.0),
        lyrics_provider=g("ROXY_LYRICS_PROVIDER"),
        lyrics_api_key=g("ROXY_LYRICS_API_KEY"),
        gemini_api_key=g("ROXY_GEMINI_API_KEY") or g("GEMINI_API_KEY"),
        gemini_model=g("ROXY_GEMINI_MODEL", "gemini-2.5-flash"),
        llm_coaching=_normalise_llm_mode(g("ROXY_LLM_COACHING", "auto")),
        gemini_timeout=gf("ROXY_GEMINI_TIMEOUT", 45.0),
        port=port,
        metrics_token=g("ROXY_METRICS_TOKEN"),
        public_url=public_url,
        self_ping_enabled=gb("ROXY_SELF_PING", True),
        self_ping_interval=max(60.0, gf("ROXY_PING_INTERVAL", 480.0)),
        ping_targets=ping_targets,
        local_watchdog=gb("ROXY_LOCAL_WATCHDOG", True),
        log_level=g("ROXY_LOG_LEVEL", "INFO").upper() or "INFO",
        log_json=gb("ROXY_LOG_JSON", False),
        max_concurrency=max(1, gi("ROXY_MAX_CONCURRENCY", 1)),
        analysis_timeout=gf("ROXY_ANALYSIS_TIMEOUT", 180.0),
        ephemeral_audio=gb("ROXY_EPHEMERAL_AUDIO", True),
        work_dir=Path(g("ROXY_WORK_DIR", "tmp")),
        keep_work_files=gb("ROXY_KEEP_WORK_FILES", False),
        default_reference_mode=g("ROXY_DEFAULT_REFERENCE_MODE", "self"),
    )


@lru_cache(maxsize=1)
def load_settings() -> Settings:
    """Load and cache settings from ``os.environ``.

    ``.env`` is read first (if present) so local development works with no
    extra flags, but real environment variables always win on Render.
    """
    _load_dotenv()
    return build_settings()


def _load_dotenv() -> None:
    try:
        from dotenv import load_dotenv
    except ImportError:  # pragma: no cover - dotenv is optional at runtime
        return
    load_dotenv(override=False)


def validate_for_run(settings: Settings) -> None:
    """Raise :class:`ConfigError` if the bot cannot possibly start."""
    if not settings.telegram_bot_token:
        raise ConfigError(
            "TELEGRAM_BOT_TOKEN is not set. Create a bot with @BotFather on "
            "Telegram, then put the token in your environment (or .env file)."
        )
    if ":" not in settings.telegram_bot_token:
        raise ConfigError(
            "TELEGRAM_BOT_TOKEN does not look like a Telegram token "
            "(expected something like '123456:ABC-DEF...')."
        )
    if settings.min_audio_seconds <= 0:
        raise ConfigError("ROXY_MIN_AUDIO_SECONDS must be positive.")
    if settings.max_audio_seconds < settings.min_audio_seconds:
        raise ConfigError(
            "ROXY_MAX_AUDIO_SECONDS must be greater than ROXY_MIN_AUDIO_SECONDS."
        )


def reset_cache() -> None:
    """Drop the cached settings (used by tests)."""
    load_settings.cache_clear()
