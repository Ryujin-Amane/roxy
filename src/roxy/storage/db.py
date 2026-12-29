"""Lightweight async SQLite persistence for user state & take history.

On Render's free tier the filesystem is ephemeral, so history resets on
redeploy. Nothing critical depends on persistence, and all errors degrade
cleanly so the bot keeps running even if SQLite cannot write.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from pathlib import Path

import aiosqlite

from ..logging_setup import get_logger

log = get_logger("storage")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    username TEXT DEFAULT '',
    mode TEXT DEFAULT 'auto',
    active_song_title TEXT DEFAULT '',
    active_song_artist TEXT DEFAULT '',
    active_ref_path TEXT DEFAULT '',
    send_chart INTEGER DEFAULT 1,
    use_gemini INTEGER DEFAULT 1,
    awaiting_reference INTEGER DEFAULT 0,
    updated_at REAL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS takes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    song_title TEXT DEFAULT '',
    song_artist TEXT DEFAULT '',
    mode TEXT DEFAULT 'self',
    duration_s REAL DEFAULT 0,
    overall_score REAL DEFAULT 0,
    pitch_score REAL DEFAULT 0,
    rhythm_score REAL DEFAULT 0,
    tonality_score REAL DEFAULT 0,
    tone_score REAL DEFAULT 0,
    key_name TEXT DEFAULT '',
    tempo_bpm REAL DEFAULT 0,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_takes_user_time ON takes(user_id, created_at DESC);
"""


@dataclass(slots=True)
class UserPrefs:
    user_id: int
    username: str = ""
    mode: str = "auto"  # auto | self | reference
    active_song_title: str = ""
    active_song_artist: str = ""
    active_ref_path: str = ""
    send_chart: bool = True
    use_gemini: bool = True
    awaiting_reference: bool = False


@dataclass(slots=True)
class TakeRecord:
    id: int
    user_id: int
    song_title: str
    song_artist: str
    mode: str
    duration_s: float
    overall_score: float
    pitch_score: float
    rhythm_score: float
    tonality_score: float
    tone_score: float
    key_name: str
    tempo_bpm: float
    created_at: float


class Database:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._conn: aiosqlite.Connection | None = None

    async def open(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(str(self.path))
            self._conn.row_factory = aiosqlite.Row
            await self._conn.executescript(_SCHEMA)
            await self._conn.commit()
        except Exception as exc:  # noqa: BLE001
            log.warning("SQLite open failed; continuing stateless", extra={"error": str(exc)})
            self._conn = None

    async def close(self) -> None:
        if self._conn is not None:
            with contextlib.suppress(Exception):
                await self._conn.close()
            self._conn = None

    async def get_user(self, user_id: int, username: str = "") -> UserPrefs:
        if self._conn is None:
            return UserPrefs(user_id=user_id, username=username)

        try:
            async with self._conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (user_id,)
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                prefs = UserPrefs(user_id=user_id, username=username)
                await self.save_user(prefs)
                return prefs
            return UserPrefs(
                user_id=int(row["user_id"]),
                username=str(row["username"] or username),
                mode=str(row["mode"] or "auto"),
                active_song_title=str(row["active_song_title"] or ""),
                active_song_artist=str(row["active_song_artist"] or ""),
                active_ref_path=str(row["active_ref_path"] or ""),
                send_chart=bool(row["send_chart"]),
                use_gemini=bool(row["use_gemini"]),
                awaiting_reference=bool(row["awaiting_reference"]),
            )
        except Exception as exc:  # noqa: BLE001
            log.debug("get_user failed", extra={"error": str(exc)})
            return UserPrefs(user_id=user_id, username=username)

    async def save_user(self, prefs: UserPrefs) -> None:
        if self._conn is None:
            return
        try:
            await self._conn.execute(
                """
                INSERT INTO users (
                    user_id, username, mode, active_song_title, active_song_artist,
                    active_ref_path, send_chart, use_gemini, awaiting_reference, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    username = excluded.username,
                    mode = excluded.mode,
                    active_song_title = excluded.active_song_title,
                    active_song_artist = excluded.active_song_artist,
                    active_ref_path = excluded.active_ref_path,
                    send_chart = excluded.send_chart,
                    use_gemini = excluded.use_gemini,
                    awaiting_reference = excluded.awaiting_reference,
                    updated_at = excluded.updated_at
                """,
                (
                    prefs.user_id,
                    prefs.username,
                    prefs.mode,
                    prefs.active_song_title,
                    prefs.active_song_artist,
                    prefs.active_ref_path,
                    int(prefs.send_chart),
                    int(prefs.use_gemini),
                    int(prefs.awaiting_reference),
                    time.time(),
                ),
            )
            await self._conn.commit()
        except Exception as exc:  # noqa: BLE001
            log.debug("save_user failed", extra={"error": str(exc)})

    async def record_take(
        self,
        *,
        user_id: int,
        song_title: str,
        song_artist: str,
        mode: str,
        duration_s: float,
        overall_score: float,
        pitch_score: float,
        rhythm_score: float,
        tonality_score: float,
        tone_score: float,
        key_name: str,
        tempo_bpm: float,
    ) -> None:
        if self._conn is None:
            return
        try:
            await self._conn.execute(
                """
                INSERT INTO takes (
                    user_id, song_title, song_artist, mode, duration_s,
                    overall_score, pitch_score, rhythm_score, tonality_score,
                    tone_score, key_name, tempo_bpm, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    user_id,
                    song_title,
                    song_artist,
                    mode,
                    duration_s,
                    overall_score,
                    pitch_score,
                    rhythm_score,
                    tonality_score,
                    tone_score,
                    key_name,
                    tempo_bpm,
                    time.time(),
                ),
            )
            await self._conn.commit()
        except Exception as exc:  # noqa: BLE001
            log.debug("record_take failed", extra={"error": str(exc)})

    async def recent_takes(self, user_id: int, *, limit: int = 10) -> list[TakeRecord]:
        if self._conn is None:
            return []
        try:
            async with self._conn.execute(
                "SELECT * FROM takes WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ) as cur:
                rows = await cur.fetchall()
            return [
                TakeRecord(
                    id=int(r["id"]),
                    user_id=int(r["user_id"]),
                    song_title=str(r["song_title"] or ""),
                    song_artist=str(r["song_artist"] or ""),
                    mode=str(r["mode"] or "self"),
                    duration_s=float(r["duration_s"] or 0.0),
                    overall_score=float(r["overall_score"] or 0.0),
                    pitch_score=float(r["pitch_score"] or 0.0),
                    rhythm_score=float(r["rhythm_score"] or 0.0),
                    tonality_score=float(r["tonality_score"] or 0.0),
                    tone_score=float(r["tone_score"] or 0.0),
                    key_name=str(r["key_name"] or ""),
                    tempo_bpm=float(r["tempo_bpm"] or 0.0),
                    created_at=float(r["created_at"] or 0.0),
                )
                for r in rows
            ]
        except Exception as exc:  # noqa: BLE001
            log.debug("recent_takes failed", extra={"error": str(exc)})
            return []

    async def global_stats(self) -> dict[str, int | float]:
        if self._conn is None:
            return {"users": 0, "takes": 0, "avg_score": 0.0}
        try:
            async with self._conn.execute("SELECT COUNT(*) FROM users") as c1:
                u = (await c1.fetchone())[0]
            async with self._conn.execute(
                "SELECT COUNT(*), COALESCE(AVG(overall_score), 0) FROM takes"
            ) as c2:
                row = await c2.fetchone()
                t, avg = row[0], row[1]
            return {"users": int(u), "takes": int(t), "avg_score": round(float(avg), 1)}
        except Exception:  # noqa: BLE001
            return {"users": 0, "takes": 0, "avg_score": 0.0}
