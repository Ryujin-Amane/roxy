"""Minimal HTTP server for Render Free Tier health checks & landing page.

Render Free Tier only offers Web Services (Background Workers are paid). By
binding ``$PORT`` with aiohttp while Telegram runs long-polling in the same
asyncio event loop, Render marks the deploy healthy at ``/healthz`` and you get
a clean open-source status/landing page for free.
"""

from __future__ import annotations

import time
from typing import Any

from aiohttp import web

from ..analysis.audio_io import ffmpeg_available
from ..config import Settings
from ..logging_setup import get_logger
from ..util import escape_html
from ..version import __repo_url__, __version__

log = get_logger("web")


class WebServer:
    def __init__(
        self,
        settings: Settings,
        stats_provider: Any = None,
        keepalive_provider: Any = None,
    ) -> None:
        self.settings = settings
        self.stats_provider = stats_provider
        self.keepalive_provider = keepalive_provider
        self.started_at = time.time()
        self._runner: web.AppRunner | None = None
        self._site: web.TCPSite | None = None

    async def start(self) -> None:
        app = web.Application()
        for path, handler in (
            ("/", self._handle_index),
            ("/ping", self._handle_ping),
            ("/healthz", self._handle_health),
            ("/status", self._handle_status),
        ):
            app.router.add_get(path, handler)
        app.router.add_get("/metrics", self._handle_metrics)

        self._runner = web.AppRunner(app, access_log=None)
        await self._runner.setup()
        self._site = web.TCPSite(self._runner, host="0.0.0.0", port=self.settings.port)
        await self._site.start()
        log.info("HTTP health server listening", extra={"port": self.settings.port})

    async def stop(self) -> None:
        if self._runner is not None:
            await self._runner.cleanup()
            self._runner = None
            self._site = None

    async def _handle_ping(self, request: web.Request) -> web.Response:
        """Ultra-light endpoint for UptimeRobot, Cron-job.org, and self-pings."""
        if request.method == "HEAD":
            return web.Response(status=200)
        return web.Response(text="pong", content_type="text/plain")

    async def _handle_health(self, request: web.Request) -> web.Response:
        if request.method == "HEAD":
            return web.Response(status=200)
        uptime = round(time.time() - self.started_at, 1)
        payload: dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "uptime_s": uptime,
            "ffmpeg": ffmpeg_available(),
            "shazam": self.settings.enable_shazam,
            "gemini": self.settings.llm_enabled,
        }
        if self.keepalive_provider is not None:
            payload["keepalive"] = self.keepalive_provider()
        return web.json_response(payload)

    async def _handle_status(self, request: web.Request) -> web.Response:
        if request.method == "HEAD":
            return web.Response(status=200)
        stats = (
            await self.stats_provider()
            if self.stats_provider is not None
            else {"users": 0, "takes": 0, "avg_score": 0.0}
        )
        payload: dict[str, Any] = {
            "status": "ok",
            "version": __version__,
            "uptime_s": round(time.time() - self.started_at, 1),
            "public_url": self.settings.public_url or None,
            "stats": stats,
            "keepalive": self.keepalive_provider() if self.keepalive_provider else None,
        }
        return web.json_response(payload)

    async def _handle_metrics(self, request: web.Request) -> web.Response:
        if self.settings.metrics_token:
            auth = request.headers.get("Authorization", "")
            token = request.query.get("token", "")
            if auth != f"Bearer {self.settings.metrics_token}" and token != self.settings.metrics_token:
                return web.Response(status=401, text="Unauthorized")

        stats = (
            await self.stats_provider()
            if self.stats_provider is not None
            else {"users": 0, "takes": 0, "avg_score": 0.0}
        )
        uptime = time.time() - self.started_at
        lines = [
            "# HELP roxy_uptime_seconds Seconds since process start",
            "# TYPE roxy_uptime_seconds gauge",
            f"roxy_uptime_seconds {uptime:.1f}",
            "# HELP roxy_users_total Known Telegram users",
            "# TYPE roxy_users_total gauge",
            f"roxy_users_total {stats.get('users', 0)}",
            "# HELP roxy_takes_total Analysed takes",
            "# TYPE roxy_takes_total counter",
            f"roxy_takes_total {stats.get('takes', 0)}",
            "# HELP roxy_avg_score Average overall singing score",
            "# TYPE roxy_avg_score gauge",
            f"roxy_avg_score {stats.get('avg_score', 0.0)}",
        ]
        return web.Response(text="\n".join(lines) + "\n", content_type="text/plain")

    async def _handle_index(self, request: web.Request) -> web.Response:
        uptime = int(time.time() - self.started_at)
        bot_link = f"https://t.me/{escape_html(self.settings.bot_username)}"
        html = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>Roxy — Free Open-Source Singing Coach</title>
  <style>
    body {{
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      background: #0f172a; color: #e2e8f0; margin: 0; padding: 3rem 1.5rem;
      display: flex; justify-content: center;
    }}
    main {{ max-width: 680px; width: 100%; }}
    h1 {{ font-size: 2rem; margin-bottom: 0.4rem; color: #f8fafc; }}
    .badge {{
      display: inline-block; background: #1e293b; border: 1px solid #334155;
      color: #38bdf8; padding: 0.2rem 0.6rem; border-radius: 999px; font-size: 0.8rem;
    }}
    p {{ line-height: 1.6; color: #cbd5e1; }}
    .card {{
      background: #1e293b; border: 1px solid #334155; border-radius: 12px;
      padding: 1.25rem; margin: 1.5rem 0;
    }}
    a {{ color: #38bdf8; text-decoration: none; }}
    a:hover {{ text-decoration: underline; }}
    code {{ background: #0f172a; padding: 0.15rem 0.35rem; border-radius: 4px; }}
  </style>
</head>
<body>
  <main>
    <span class="badge">v{escape_html(__version__)} · Online · Uptime {uptime}s</span>
    <h1>🎤 Roxy Singing Coach</h1>
    <p>A free, open-source Telegram bot that recognises the music you sing, grades your pitch, rhythm, key, breath support &amp; diction, pinpoints where you slowed down or slipped, and sends a visual pitch map.</p>
    <div class="card">
      <strong>Status</strong><br/>
      • Audio decoder (ffmpeg): {"ready" if ffmpeg_available() else "missing"}<br/>
      • Song ID (Shazam): {"enabled" if self.settings.enable_shazam else "off"}<br/>
      • AI Accent &amp; Lyric Coach (Gemini free tier): {"enabled" if self.settings.llm_enabled else "rule-based only"}
    </div>
    <p>
      👉 Open in Telegram: <a href="{bot_link}">@{escape_html(self.settings.bot_username)}</a><br/>
      📦 Source &amp; Render deploy guide: <a href="{escape_html(__repo_url__)}">{escape_html(__repo_url__)}</a>
    </p>
  </main>
</body>
</html>"""
        return web.Response(text=html, content_type="text/html")
