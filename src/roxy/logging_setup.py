"""Logging setup: readable locally, JSON-shaped in production.

Roxy runs unattended on a free instance with no debugger attached, so the logs
are the only forensic trail. We keep a small ring buffer in memory as well, so
an admin can pull recent lines from inside Telegram via ``/admin logs`` without
needing dashboard access.
"""

from __future__ import annotations

import contextlib
import json
import logging
import sys
import time
from collections import deque
from typing import Any

_RING: deque[str] = deque(maxlen=500)


class _RingHandler(logging.Handler):
    """Keep the last N formatted records in memory."""

    def emit(self, record: logging.LogRecord) -> None:  # pragma: no cover - trivial
        with contextlib.suppress(Exception):
            _RING.append(self.format(record))


class _JsonFormatter(logging.Formatter):
    _SKIP = frozenset(
        {"args", "asctime", "created", "exc_info", "exc_text", "filename",
         "funcName", "levelname", "levelno", "lineno", "module", "msecs",
         "message", "msg", "name", "pathname", "process", "processName",
         "relativeCreated", "stack_info", "thread", "threadName", "taskName"}
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "ts": round(record.created, 3),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key, value in record.__dict__.items():
            if key not in self._SKIP and not key.startswith("_"):
                try:
                    json.dumps(value)
                    payload[key] = value
                except (TypeError, ValueError):
                    payload[key] = repr(value)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class _HumanFormatter(logging.Formatter):
    LEVEL_COLOURS = {
        "DEBUG": "\033[38;5;244m",
        "INFO": "\033[38;5;39m",
        "WARNING": "\033[38;5;214m",
        "ERROR": "\033[38;5;203m",
        "CRITICAL": "\033[48;5;203;38;5;231m",
    }
    RESET = "\033[0m"

    def __init__(self, *, colour: bool) -> None:
        super().__init__(datefmt="%H:%M:%S")
        self.colour = colour

    def format(self, record: logging.LogRecord) -> str:
        stamp = time.strftime("%H:%M:%S", time.localtime(record.created))
        level = record.levelname.ljust(8)
        if self.colour:
            tint = self.LEVEL_COLOURS.get(record.levelname, "")
            level = f"{tint}{level}{self.RESET}"
        name = record.name.replace("roxy.", "").ljust(18)[:18]
        base = f"{stamp} {level} {name} {record.getMessage()}"
        extras = {
            k: v
            for k, v in record.__dict__.items()
            if k not in _JsonFormatter._SKIP and not k.startswith("_")
        }
        if extras:
            rendered = " ".join(f"{k}={v}" for k, v in extras.items())
            base = f"{base}  ({rendered})"
        if record.exc_info:
            base += "\n" + self.formatException(record.exc_info)
        return base


_configured = False


def setup_logging(level: str = "INFO", *, json_output: bool = False) -> None:
    """Install handlers on the root logger. Idempotent."""
    global _configured

    numeric = getattr(logging, str(level).upper(), logging.INFO)
    root = logging.getLogger()

    if _configured:
        root.setLevel(numeric)
        return

    for handler in list(root.handlers):
        root.removeHandler(handler)

    stream = logging.StreamHandler(sys.stdout)
    colour = sys.stdout.isatty() and not json_output
    stream.setFormatter(_JsonFormatter() if json_output else _HumanFormatter(colour=colour))
    root.addHandler(stream)
    root.setLevel(numeric)

    ring = _RingHandler()
    ring.setFormatter(_HumanFormatter(colour=False))
    ring.setLevel(logging.INFO)
    root.addHandler(ring)

    # These libraries are chatty at INFO on every single update.
    for noisy in ("httpx", "httpcore", "telegram.ext.Application", "apscheduler",
                  "asyncio", "urllib3", "matplotlib", "PIL"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    logging.getLogger("telegram").setLevel(logging.WARNING)

    _configured = True


def recent_logs(limit: int = 60, *, min_level: str = "INFO") -> list[str]:
    """Return the most recent log lines, oldest first."""
    floor = getattr(logging, str(min_level).upper(), logging.INFO)
    lines = list(_RING)
    if floor > logging.INFO:
        wanted = logging.getLevelName(floor)
        lines = [ln for ln in lines if wanted in ln]
    return lines[-limit:]


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name if name.startswith("roxy") else f"roxy.{name}")
