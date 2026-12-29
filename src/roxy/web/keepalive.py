"""Multi-method self-pinging & keep-alive subsystem for free-tier hosting.

Render's Free Web Service spins down after 15 minutes with no inbound HTTP
traffic. This module provides four complementary in-process keep-alive loops:

1. **External-ingress rotating self-pinger**: Pings ``public_url`` (auto-read
   from ``RENDER_EXTERNAL_URL`` or ``ROXY_PUBLIC_URL``) across ``/ping``,
   ``/healthz``, and ``/status`` with alternating GET/HEAD and jitter so
   traffic goes through Render's public edge router.
2. **Multi-target peer / heartbeat pinger**: Pings any URLs configured in
   ``ROXY_PING_TARGETS`` (e.g. Healthchecks.io dead-man's switch, companion
   apps, or custom ping relays).
3. **Local server loopback watchdog**: Checks ``http://127.0.0.1:$PORT/ping``
   to verify the aiohttp loop is responsive.
4. **Telegram API heartbeat**: Periodically calls ``bot.get_me()`` to verify
   Telegram connectivity remains healthy alongside long-polling.
"""

from __future__ import annotations

import asyncio
import contextlib
import random
import time
from dataclasses import dataclass, field
from typing import Any

import httpx

from ..config import Settings
from ..logging_setup import get_logger

log = get_logger("keepalive")

_SELF_PATHS = ("/ping", "/healthz", "/status")


@dataclass(slots=True)
class PingStats:
    total_ok: int = 0
    total_fail: int = 0
    local_ok: int = 0
    local_fail: int = 0
    telegram_ok: int = 0
    telegram_fail: int = 0
    last_ok_at: float = 0.0
    last_target: str = ""
    last_error: str = ""
    active_methods: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "total_ok": self.total_ok,
            "total_fail": self.total_fail,
            "local_ok": self.local_ok,
            "local_fail": self.local_fail,
            "telegram_ok": self.telegram_ok,
            "telegram_fail": self.telegram_fail,
            "last_ok_at": round(self.last_ok_at, 1) if self.last_ok_at else None,
            "last_target": self.last_target or None,
            "last_error": self.last_error or None,
            "active_methods": list(self.active_methods),
        }


class KeepAliveManager:
    """Runs background self-pingers and watchdogs cleanly inside asyncio."""

    def __init__(self, settings: Settings, *, bot: Any = None) -> None:
        self.settings = settings
        self.bot = bot
        self.stats = PingStats()
        self._tasks: list[asyncio.Task[None]] = []
        self._stop = asyncio.Event()
        self._path_idx = 0

    def start(self) -> None:
        self._stop.clear()
        methods: list[str] = []

        if self.settings.self_ping_enabled and self.settings.public_url:
            methods.append("external_self_ping")
            self._tasks.append(asyncio.create_task(self._external_self_ping_loop()))

        if self.settings.ping_targets:
            methods.append("multi_target_ping")
            self._tasks.append(asyncio.create_task(self._multi_target_loop()))

        if self.settings.local_watchdog:
            methods.append("local_loopback_watchdog")
            self._tasks.append(asyncio.create_task(self._local_watchdog_loop()))

        if self.bot is not None:
            methods.append("telegram_heartbeat")
            self._tasks.append(asyncio.create_task(self._telegram_heartbeat_loop()))

        self.stats.active_methods = methods
        log.info("Keep-alive manager started", extra={"methods": methods})

    async def stop(self) -> None:
        self._stop.set()
        for task in self._tasks:
            task.cancel()
        for task in self._tasks:
            with contextlib.suppress(asyncio.CancelledError):
                await task
        self._tasks.clear()

    async def ping_once(self, url: str, *, method: str = "GET", timeout: float = 12.0) -> bool:
        """Issue a single HTTP ping against ``url`` and return True on 2xx/3xx."""
        headers = {
            "User-Agent": "RoxyKeepAlive/1.0",
            "Cache-Control": "no-cache",
        }
        try:
            async with httpx.AsyncClient(timeout=timeout, follow_redirects=True) as client:
                resp = await client.request(method, url, headers=headers)
                ok = 200 <= resp.status_code < 400
                if ok:
                    self.stats.total_ok += 1
                    self.stats.last_ok_at = time.time()
                    self.stats.last_target = url
                    self.stats.last_error = ""
                else:
                    self.stats.total_fail += 1
                    self.stats.last_error = f"HTTP {resp.status_code} from {url}"
                return ok
        except Exception as exc:  # noqa: BLE001
            self.stats.total_fail += 1
            self.stats.last_error = f"{type(exc).__name__}: {exc}"
            log.debug("ping failed", extra={"url": url, "error": self.stats.last_error})
            return False

    async def _sleep_or_stop(self, seconds: float) -> bool:
        try:
            await asyncio.wait_for(self._stop.wait(), timeout=max(1.0, seconds))
            return True  # stop requested
        except TimeoutError:
            return False

    async def _external_self_ping_loop(self) -> None:
        """Rotate across /ping, /healthz, /status using GET & HEAD with jitter."""
        # Wait briefly after boot so HTTP server & Render route are ready
        if await self._sleep_or_stop(20.0):
            return

        base = self.settings.public_url.rstrip("/")
        interval = self.settings.self_ping_interval
        backoff = 1.0

        while not self._stop.is_set():
            path = _SELF_PATHS[self._path_idx % len(_SELF_PATHS)]
            method = "HEAD" if (self._path_idx % 2 == 1) else "GET"
            self._path_idx += 1

            ok = await self.ping_once(f"{base}{path}", method=method)
            if ok:
                backoff = 1.0
                jitter = random.uniform(-30.0, 30.0)
                wait_s = max(60.0, interval + jitter)
            else:
                backoff = min(4.0, backoff * 1.5)
                wait_s = min(interval, 60.0 * backoff)

            if await self._sleep_or_stop(wait_s):
                return

    async def _multi_target_loop(self) -> None:
        """Ping external companion/heartbeat URLs (e.g. Healthchecks.io)."""
        if await self._sleep_or_stop(35.0):
            return

        interval = max(120.0, self.settings.self_ping_interval)
        while not self._stop.is_set():
            for target in self.settings.ping_targets:
                if self._stop.is_set():
                    return
                await self.ping_once(target, method="GET")
            if await self._sleep_or_stop(interval + random.uniform(-20.0, 20.0)):
                return

    async def _local_watchdog_loop(self) -> None:
        """Verify local aiohttp listener responds cleanly."""
        if await self._sleep_or_stop(15.0):
            return

        url = f"http://127.0.0.1:{self.settings.port}/ping"
        while not self._stop.is_set():
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.get(url)
                if resp.status_code == 200:
                    self.stats.local_ok += 1
                else:
                    self.stats.local_fail += 1
            except Exception as exc:  # noqa: BLE001
                self.stats.local_fail += 1
                log.warning("local HTTP watchdog missed", extra={"error": str(exc)})
            if await self._sleep_or_stop(300.0):
                return

    async def _telegram_heartbeat_loop(self) -> None:
        """Periodic Telegram API getMe heartbeat to keep connection pool warm."""
        if await self._sleep_or_stop(60.0):
            return

        while not self._stop.is_set():
            try:
                await asyncio.wait_for(self.bot.get_me(), timeout=15.0)
                self.stats.telegram_ok += 1
            except Exception as exc:  # noqa: BLE001
                self.stats.telegram_fail += 1
                log.warning("Telegram heartbeat failed", extra={"error": str(exc)})
            if await self._sleep_or_stop(360.0):
                return
