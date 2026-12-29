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

        # Add a second take for user 42 and a second singer (99) for leaderboard tests
        await db.record_take(
            user_id=42,
            song_title="Fix You",
            song_artist="Coldplay",
            mode="self",
            duration_s=45.0,
            overall_score=87.5,
            pitch_score=89.0,
            rhythm_score=84.0,
            tonality_score=90.0,
            tone_score=82.0,
            key_name="Eb major",
            tempo_bpm=70.0,
        )
        p2 = await db.get_user(99, "alto_star", "Aria")
        assert p2.public_label == "Aria"
        await db.record_take(
            user_id=99,
            song_title="Shallow",
            song_artist="Lady Gaga",
            mode="self",
            duration_s=30.0,
            overall_score=91.0,
            pitch_score=93.0,
            rhythm_score=88.0,
            tonality_score=92.0,
            tone_score=90.0,
            key_name="G major",
            tempo_bpm=96.0,
        )

        best_avg = await db.leaderboard_best_average()
        assert best_avg[0].user_id == 99
        assert best_avg[0].avg_score == 91.0

        most_active = await db.leaderboard_most_active()
        assert most_active[0].user_id == 42
        assert most_active[0].takes_count == 2

        top_takes = await db.leaderboard_top_takes()
        assert top_takes[0].best_score == 91.0
        assert top_takes[0].top_song == "Shallow"

        summary = await db.user_summary(42)
        assert summary is not None
        assert summary.takes_count == 2
        assert summary.avg_score == 85.0
        assert summary.rank_by_avg == 2

        stats = await db.global_stats()
        assert stats["users"] == 2
        assert stats["takes"] == 3
        assert stats["backend"] == "sqlite"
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
