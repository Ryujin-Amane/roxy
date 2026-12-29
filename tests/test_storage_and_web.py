"""Tests for SQLite persistence and aiohttp health/metrics endpoints."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from roxy.config import build_settings
from roxy.storage import Database
from roxy.web import KeepAliveManager, WebServer


@pytest.mark.asyncio
async def test_database_roundtrip(tmp_path: Path) -> None:
    db = Database(tmp_path / "test.sqlite3")
    await db.open()
    try:
        prefs = await db.get_user(42, "singer")
        assert prefs.user_id == 42
        prefs.active_song_title = "Yellow"
        prefs.send_chart = False
        await db.save_user(prefs)

        loaded = await db.get_user(42)
        assert loaded.active_song_title == "Yellow"
        assert loaded.send_chart is False

        await db.record_take(
            user_id=42,
            song_title="Yellow",
            song_artist="Coldplay",
            mode="self",
            duration_s=35.0,
            overall_score=82.5,
            pitch_score=85.0,
            rhythm_score=80.0,
            tonality_score=88.0,
            tone_score=76.0,
            key_name="B major",
            tempo_bpm=86.0,
        )
        takes = await db.recent_takes(42)
        assert len(takes) == 1
        assert takes[0].overall_score == 82.5

        stats = await db.global_stats()
        assert stats["users"] == 1
        assert stats["takes"] == 1
    finally:
        await db.close()


@pytest.mark.asyncio
async def test_web_health_and_metrics(tmp_path: Path) -> None:
    cfg = build_settings({"PORT": "18089", "ROXY_METRICS_TOKEN": "secret-tok"})
    db = Database(tmp_path / "web.sqlite3")
    await db.open()
    ka = KeepAliveManager(cfg)
    srv = WebServer(
        cfg,
        stats_provider=db.global_stats,
        keepalive_provider=ka.stats.as_dict,
    )
    await srv.start()
    try:
        async with httpx.AsyncClient() as client:
            p = await client.get("http://127.0.0.1:18089/ping")
            assert p.status_code == 200
            assert p.text == "pong"

            ph = await client.head("http://127.0.0.1:18089/ping")
            assert ph.status_code == 200

            ok = await ka.ping_once("http://127.0.0.1:18089/ping")
            assert ok is True
            assert ka.stats.total_ok == 1

            st = await client.get("http://127.0.0.1:18089/status")
            assert st.status_code == 200
            assert st.json()["keepalive"]["total_ok"] == 1

            r = await client.get("http://127.0.0.1:18089/healthz")
            assert r.status_code == 200
            assert r.json()["status"] == "ok"

            r_unauth = await client.get("http://127.0.0.1:18089/metrics")
            assert r_unauth.status_code == 401

            r_auth = await client.get(
                "http://127.0.0.1:18089/metrics",
                headers={"Authorization": "Bearer secret-tok"},
            )
            assert r_auth.status_code == 200
            assert "roxy_takes_total" in r_auth.text
    finally:
        await srv.stop()
        await db.close()
