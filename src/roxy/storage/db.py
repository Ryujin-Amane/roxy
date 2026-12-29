"""Persistent async storage for user preferences, ratings, and leaderboards.

Zero audio files are ever stored here — only numeric ratings, song titles,
and usage statistics.

Dual backend:
* **PostgreSQL** (``asyncpg``) whenever ``DATABASE_URL`` / ``ROXY_DATABASE_URL``
  is set (recommended for Render using a free-forever Neon or Supabase DB so
  leaderboards survive redeploys and restarts).
* **SQLite** (``aiosqlite``) automatic fallback for local dev or zero-config
  deployments.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite

from ..logging_setup import get_logger

log = get_logger("storage")

_SQLITE_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY,
    username TEXT DEFAULT '',
    display_name TEXT DEFAULT '',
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
CREATE INDEX IF NOT EXISTS idx_takes_score ON takes(overall_score DESC);
"""

_PG_SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    user_id BIGINT PRIMARY KEY,
    username TEXT NOT NULL DEFAULT '',
    display_name TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'auto',
    active_song_title TEXT NOT NULL DEFAULT '',
    active_song_artist TEXT NOT NULL DEFAULT '',
    active_ref_path TEXT NOT NULL DEFAULT '',
    send_chart BOOLEAN NOT NULL DEFAULT TRUE,
    use_gemini BOOLEAN NOT NULL DEFAULT TRUE,
    awaiting_reference BOOLEAN NOT NULL DEFAULT FALSE,
    updated_at DOUBLE PRECISION NOT NULL DEFAULT 0
);

ALTER TABLE users ADD COLUMN IF NOT EXISTS display_name TEXT NOT NULL DEFAULT '';

CREATE TABLE IF NOT EXISTS takes (
    id BIGSERIAL PRIMARY KEY,
    user_id BIGINT NOT NULL,
    song_title TEXT NOT NULL DEFAULT '',
    song_artist TEXT NOT NULL DEFAULT '',
    mode TEXT NOT NULL DEFAULT 'self',
    duration_s DOUBLE PRECISION NOT NULL DEFAULT 0,
    overall_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    pitch_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    rhythm_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    tonality_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    tone_score DOUBLE PRECISION NOT NULL DEFAULT 0,
    key_name TEXT NOT NULL DEFAULT '',
    tempo_bpm DOUBLE PRECISION NOT NULL DEFAULT 0,
    created_at DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_takes_user_time ON takes(user_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_takes_score ON takes(overall_score DESC);
"""


@dataclass(slots=True)
class UserPrefs:
    user_id: int
    username: str = ""
    display_name: str = ""
    mode: str = "auto"
    active_song_title: str = ""
    active_song_artist: str = ""
    active_ref_path: str = ""
    send_chart: bool = True
    use_gemini: bool = True
    awaiting_reference: bool = False

    @property
    def public_label(self) -> str:
        if self.display_name.strip():
            return self.display_name.strip()
        if self.username.strip():
            return f"@{self.username.strip().lstrip('@')}"
        return f"Singer #{str(self.user_id)[-4:]}"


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


@dataclass(slots=True)
class LeaderboardEntry:
    rank: int
    user_id: int
    label: str
    avg_score: float
    best_score: float
    takes_count: int
    total_seconds: float
    top_song: str = ""


@dataclass(slots=True)
class UserStats:
    takes_count: int
    avg_score: float
    best_score: float
    total_seconds: float
    avg_pitch: float
    avg_rhythm: float
    avg_tonality: float
    avg_tone: float
    rank_by_avg: int | None
    total_ranked_users: int


def _public_label(display_name: str, username: str, user_id: int) -> str:
    if display_name and display_name.strip():
        return display_name.strip()
    if username and username.strip():
        return f"@{username.strip().lstrip('@')}"
    return f"Singer #{str(user_id)[-4:]}"


class Database:
    def __init__(self, path: Path, *, database_url: str = "") -> None:
        self.path = path
        self.database_url = (database_url or "").strip()
        self._conn: aiosqlite.Connection | None = None
        self._pool: Any = None  # asyncpg.Pool when Postgres is configured

    @property
    def backend(self) -> str:
        if self._pool is not None:
            return "postgres"
        if self._conn is not None:
            return "sqlite"
        return "none"

    async def open(self) -> None:
        if self.database_url:
            if await self._open_postgres():
                return
            log.warning("Falling back to local SQLite after Postgres connection failure")

        await self._open_sqlite()

    async def _open_postgres(self) -> bool:
        try:
            from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

            import asyncpg

            dsn = self.database_url
            if dsn.startswith("postgres://"):
                dsn = "postgresql://" + dsn[len("postgres://") :]

            # Strip libpq-only query params (e.g. channel_binding=require from
            # Neon's dashboard URL) which asyncpg forwards as startup params
            # and PgBouncer poolers reject.
            parsed = urlparse(dsn)
            kept_params = [
                (k, v)
                for k, v in parse_qsl(parsed.query, keep_blank_values=True)
                if k.lower() not in {"channel_binding"}
            ]
            clean_dsn = urlunparse(parsed._replace(query=urlencode(kept_params)))

            self._pool = await asyncpg.create_pool(
                dsn=clean_dsn,
                min_size=1,
                max_size=4,
                command_timeout=15.0,
                statement_cache_size=0,  # safe with Neon/Supabase PgBouncer poolers
            )
            async with self._pool.acquire() as conn:
                await conn.execute(_PG_SCHEMA)
            log.info("Connected to PostgreSQL database (persistent ratings & leaderboards)")
            return True
        except Exception as exc:  # noqa: BLE001
            log.warning("PostgreSQL init failed", extra={"error": str(exc)})
            self._pool = None
            return False

    async def _open_sqlite(self) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = await aiosqlite.connect(str(self.path))
            self._conn.row_factory = aiosqlite.Row
            await self._conn.executescript(_SQLITE_SCHEMA)
            # Lightweight migration if an older SQLite DB exists without display_name
            async with self._conn.execute("PRAGMA table_info(users)") as cur:
                cols = {r["name"] for r in await cur.fetchall()}
            if "display_name" not in cols:
                await self._conn.execute(
                    "ALTER TABLE users ADD COLUMN display_name TEXT DEFAULT ''"
                )
            await self._conn.commit()
            log.info("Using SQLite database", extra={"path": str(self.path)})
        except Exception as exc:  # noqa: BLE001
            log.warning("SQLite open failed; continuing stateless", extra={"error": str(exc)})
            self._conn = None

    async def close(self) -> None:
        if self._pool is not None:
            with contextlib.suppress(Exception):
                await self._pool.close()
            self._pool = None
        if self._conn is not None:
            with contextlib.suppress(Exception):
                await self._conn.close()
            self._conn = None

    # ------------------------------------------------------------------
    # Users
    # ------------------------------------------------------------------

    async def get_user(
        self, user_id: int, username: str = "", display_name: str = ""
    ) -> UserPrefs:
        if self._pool is not None:
            try:
                async with self._pool.acquire() as conn:
                    row = await conn.fetchrow(
                        "SELECT * FROM users WHERE user_id = $1", user_id
                    )
                if row is None:
                    prefs = UserPrefs(
                        user_id=user_id, username=username, display_name=display_name
                    )
                    await self.save_user(prefs)
                    return prefs
                prefs = UserPrefs(
                    user_id=int(row["user_id"]),
                    username=str(row["username"] or username),
                    display_name=str(row["display_name"] or display_name),
                    mode=str(row["mode"] or "auto"),
                    active_song_title=str(row["active_song_title"] or ""),
                    active_song_artist=str(row["active_song_artist"] or ""),
                    active_ref_path=str(row["active_ref_path"] or ""),
                    send_chart=bool(row["send_chart"]),
                    use_gemini=bool(row["use_gemini"]),
                    awaiting_reference=bool(row["awaiting_reference"]),
                )
                if (username and username != row["username"]) or (
                    display_name and display_name != row["display_name"]
                ):
                    prefs.username = username or prefs.username
                    prefs.display_name = display_name or prefs.display_name
                    await self.save_user(prefs)
                return prefs
            except Exception as exc:  # noqa: BLE001
                log.debug("pg get_user failed", extra={"error": str(exc)})
                return UserPrefs(
                    user_id=user_id, username=username, display_name=display_name
                )

        if self._conn is None:
            return UserPrefs(
                user_id=user_id, username=username, display_name=display_name
            )

        try:
            async with self._conn.execute(
                "SELECT * FROM users WHERE user_id = ?", (user_id,)
            ) as cur:
                row = await cur.fetchone()
            if row is None:
                prefs = UserPrefs(
                    user_id=user_id, username=username, display_name=display_name
                )
                await self.save_user(prefs)
                return prefs
            prefs = UserPrefs(
                user_id=int(row["user_id"]),
                username=str(row["username"] or username),
                display_name=str(row["display_name"] or display_name),
                mode=str(row["mode"] or "auto"),
                active_song_title=str(row["active_song_title"] or ""),
                active_song_artist=str(row["active_song_artist"] or ""),
                active_ref_path=str(row["active_ref_path"] or ""),
                send_chart=bool(row["send_chart"]),
                use_gemini=bool(row["use_gemini"]),
                awaiting_reference=bool(row["awaiting_reference"]),
            )
            if (username and username != row["username"]) or (
                display_name and display_name != row["display_name"]
            ):
                prefs.username = username or prefs.username
                prefs.display_name = display_name or prefs.display_name
                await self.save_user(prefs)
            return prefs
        except Exception as exc:  # noqa: BLE001
            log.debug("sqlite get_user failed", extra={"error": str(exc)})
            return UserPrefs(
                user_id=user_id, username=username, display_name=display_name
            )

    async def save_user(self, prefs: UserPrefs) -> None:
        if self._pool is not None:
            try:
                async with self._pool.acquire() as conn:
                    await conn.execute(
                        """
                        INSERT INTO users (
                            user_id, username, display_name, mode, active_song_title,
                            active_song_artist, active_ref_path, send_chart, use_gemini,
                            awaiting_reference, updated_at
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11)
                        ON CONFLICT (user_id) DO UPDATE SET
                            username = EXCLUDED.username,
                            display_name = EXCLUDED.display_name,
                            mode = EXCLUDED.mode,
                            active_song_title = EXCLUDED.active_song_title,
                            active_song_artist = EXCLUDED.active_song_artist,
                            active_ref_path = EXCLUDED.active_ref_path,
                            send_chart = EXCLUDED.send_chart,
                            use_gemini = EXCLUDED.use_gemini,
                            awaiting_reference = EXCLUDED.awaiting_reference,
                            updated_at = EXCLUDED.updated_at
                        """,
                        prefs.user_id,
                        prefs.username,
                        prefs.display_name,
                        prefs.mode,
                        prefs.active_song_title,
                        prefs.active_song_artist,
                        prefs.active_ref_path,
                        bool(prefs.send_chart),
                        bool(prefs.use_gemini),
                        bool(prefs.awaiting_reference),
                        time.time(),
                    )
            except Exception as exc:  # noqa: BLE001
                log.debug("pg save_user failed", extra={"error": str(exc)})
            return

        if self._conn is None:
            return
        try:
            await self._conn.execute(
                """
                INSERT INTO users (
                    user_id, username, display_name, mode, active_song_title,
                    active_song_artist, active_ref_path, send_chart, use_gemini,
                    awaiting_reference, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(user_id) DO UPDATE SET
                    username = excluded.username,
                    display_name = excluded.display_name,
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
                    prefs.display_name,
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
            log.debug("sqlite save_user failed", extra={"error": str(exc)})

    # ------------------------------------------------------------------
    # Takes (ratings only, never audio)
    # ------------------------------------------------------------------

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
        now = time.time()
        if self._pool is not None:
            try:
                async with self._pool.acquire() as conn:
                    await conn.execute(
                        """
                        INSERT INTO takes (
                            user_id, song_title, song_artist, mode, duration_s,
                            overall_score, pitch_score, rhythm_score, tonality_score,
                            tone_score, key_name, tempo_bpm, created_at
                        ) VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9, $10, $11, $12, $13)
                        """,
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
                        now,
                    )
            except Exception as exc:  # noqa: BLE001
                log.debug("pg record_take failed", extra={"error": str(exc)})
            return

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
                    now,
                ),
            )
            await self._conn.commit()
        except Exception as exc:  # noqa: BLE001
            log.debug("sqlite record_take failed", extra={"error": str(exc)})

    async def recent_takes(self, user_id: int, *, limit: int = 10) -> list[TakeRecord]:
        if self._pool is not None:
            try:
                async with self._pool.acquire() as conn:
                    rows = await conn.fetch(
                        "SELECT * FROM takes WHERE user_id = $1 ORDER BY created_at DESC LIMIT $2",
                        user_id,
                        limit,
                    )
                return [_row_to_take(r) for r in rows]
            except Exception as exc:  # noqa: BLE001
                log.debug("pg recent_takes failed", extra={"error": str(exc)})
                return []

        if self._conn is None:
            return []
        try:
            async with self._conn.execute(
                "SELECT * FROM takes WHERE user_id = ? ORDER BY created_at DESC LIMIT ?",
                (user_id, limit),
            ) as cur:
                rows = await cur.fetchall()
            return [_row_to_take(r) for r in rows]
        except Exception as exc:  # noqa: BLE001
            log.debug("sqlite recent_takes failed", extra={"error": str(exc)})
            return []

    # ------------------------------------------------------------------
    # Leaderboards & Community Stats
    # ------------------------------------------------------------------

    async def leaderboard_best_average(
        self, *, limit: int = 10, min_takes: int = 1
    ) -> list[LeaderboardEntry]:
        """Singers ranked by highest average singing rating."""
        sql_pg = """
            SELECT t.user_id,
                   COALESCE(u.display_name, '') AS display_name,
                   COALESCE(u.username, '') AS username,
                   AVG(t.overall_score) AS avg_score,
                   MAX(t.overall_score) AS best_score,
                   COUNT(*) AS takes_count,
                   COALESCE(SUM(t.duration_s), 0) AS total_seconds
            FROM takes t
            LEFT JOIN users u ON u.user_id = t.user_id
            GROUP BY t.user_id, u.display_name, u.username
            HAVING COUNT(*) >= $1
            ORDER BY avg_score DESC, takes_count DESC
            LIMIT $2
        """
        sql_sq = """
            SELECT t.user_id,
                   COALESCE(u.display_name, '') AS display_name,
                   COALESCE(u.username, '') AS username,
                   AVG(t.overall_score) AS avg_score,
                   MAX(t.overall_score) AS best_score,
                   COUNT(*) AS takes_count,
                   COALESCE(SUM(t.duration_s), 0) AS total_seconds
            FROM takes t
            LEFT JOIN users u ON u.user_id = t.user_id
            GROUP BY t.user_id, u.display_name, u.username
            HAVING COUNT(*) >= ?
            ORDER BY avg_score DESC, takes_count DESC
            LIMIT ?
        """
        rows = await self._fetch_all(sql_pg, sql_sq, (min_takes, limit))
        return [
            LeaderboardEntry(
                rank=i + 1,
                user_id=int(r["user_id"]),
                label=_public_label(
                    str(r["display_name"]), str(r["username"]), int(r["user_id"])
                ),
                avg_score=round(float(r["avg_score"]), 1),
                best_score=round(float(r["best_score"]), 1),
                takes_count=int(r["takes_count"]),
                total_seconds=float(r["total_seconds"]),
            )
            for i, r in enumerate(rows)
        ]

    async def leaderboard_most_active(self, *, limit: int = 10) -> list[LeaderboardEntry]:
        """Singers who used the bot the most (takes count, then minutes sung)."""
        sql_pg = """
            SELECT t.user_id,
                   COALESCE(u.display_name, '') AS display_name,
                   COALESCE(u.username, '') AS username,
                   AVG(t.overall_score) AS avg_score,
                   MAX(t.overall_score) AS best_score,
                   COUNT(*) AS takes_count,
                   COALESCE(SUM(t.duration_s), 0) AS total_seconds
            FROM takes t
            LEFT JOIN users u ON u.user_id = t.user_id
            GROUP BY t.user_id, u.display_name, u.username
            ORDER BY takes_count DESC, total_seconds DESC, avg_score DESC
            LIMIT $1
        """
        sql_sq = """
            SELECT t.user_id,
                   COALESCE(u.display_name, '') AS display_name,
                   COALESCE(u.username, '') AS username,
                   AVG(t.overall_score) AS avg_score,
                   MAX(t.overall_score) AS best_score,
                   COUNT(*) AS takes_count,
                   COALESCE(SUM(t.duration_s), 0) AS total_seconds
            FROM takes t
            LEFT JOIN users u ON u.user_id = t.user_id
            GROUP BY t.user_id, u.display_name, u.username
            ORDER BY takes_count DESC, total_seconds DESC, avg_score DESC
            LIMIT ?
        """
        rows = await self._fetch_all(sql_pg, sql_sq, (limit,))
        return [
            LeaderboardEntry(
                rank=i + 1,
                user_id=int(r["user_id"]),
                label=_public_label(
                    str(r["display_name"]), str(r["username"]), int(r["user_id"])
                ),
                avg_score=round(float(r["avg_score"]), 1),
                best_score=round(float(r["best_score"]), 1),
                takes_count=int(r["takes_count"]),
                total_seconds=float(r["total_seconds"]),
            )
            for i, r in enumerate(rows)
        ]

    async def leaderboard_top_takes(self, *, limit: int = 10) -> list[LeaderboardEntry]:
        """Highest individual single-take performances."""
        sql_pg = """
            SELECT t.user_id,
                   COALESCE(u.display_name, '') AS display_name,
                   COALESCE(u.username, '') AS username,
                   t.overall_score AS best_score,
                   t.song_title AS top_song,
                   t.duration_s AS total_seconds
            FROM takes t
            LEFT JOIN users u ON u.user_id = t.user_id
            ORDER BY t.overall_score DESC, t.created_at DESC
            LIMIT $1
        """
        sql_sq = """
            SELECT t.user_id,
                   COALESCE(u.display_name, '') AS display_name,
                   COALESCE(u.username, '') AS username,
                   t.overall_score AS best_score,
                   t.song_title AS top_song,
                   t.duration_s AS total_seconds
            FROM takes t
            LEFT JOIN users u ON u.user_id = t.user_id
            ORDER BY t.overall_score DESC, t.created_at DESC
            LIMIT ?
        """
        rows = await self._fetch_all(sql_pg, sql_sq, (limit,))
        return [
            LeaderboardEntry(
                rank=i + 1,
                user_id=int(r["user_id"]),
                label=_public_label(
                    str(r["display_name"]), str(r["username"]), int(r["user_id"])
                ),
                avg_score=round(float(r["best_score"]), 1),
                best_score=round(float(r["best_score"]), 1),
                takes_count=1,
                total_seconds=float(r["total_seconds"]),
                top_song=str(r["top_song"] or "Freeform take"),
            )
            for i, r in enumerate(rows)
        ]

    async def user_summary(self, user_id: int) -> UserStats | None:
        """Personal singing stats + community rank by average score."""
        sql_pg = """
            SELECT COUNT(*) AS takes_count,
                   COALESCE(AVG(overall_score), 0) AS avg_score,
                   COALESCE(MAX(overall_score), 0) AS best_score,
                   COALESCE(SUM(duration_s), 0) AS total_seconds,
                   COALESCE(AVG(pitch_score), 0) AS avg_pitch,
                   COALESCE(AVG(rhythm_score), 0) AS avg_rhythm,
                   COALESCE(AVG(tonality_score), 0) AS avg_tonality,
                   COALESCE(AVG(tone_score), 0) AS avg_tone
            FROM takes
            WHERE user_id = $1
        """
        sql_sq = """
            SELECT COUNT(*) AS takes_count,
                   COALESCE(AVG(overall_score), 0) AS avg_score,
                   COALESCE(MAX(overall_score), 0) AS best_score,
                   COALESCE(SUM(duration_s), 0) AS total_seconds,
                   COALESCE(AVG(pitch_score), 0) AS avg_pitch,
                   COALESCE(AVG(rhythm_score), 0) AS avg_rhythm,
                   COALESCE(AVG(tonality_score), 0) AS avg_tonality,
                   COALESCE(AVG(tone_score), 0) AS avg_tone
            FROM takes
            WHERE user_id = ?
        """
        rows = await self._fetch_all(sql_pg, sql_sq, (user_id,))
        if not rows or int(rows[0]["takes_count"]) == 0:
            return None
        r = rows[0]

        ranked = await self.leaderboard_best_average(limit=500, min_takes=1)
        rank = next((e.rank for e in ranked if e.user_id == user_id), None)

        return UserStats(
            takes_count=int(r["takes_count"]),
            avg_score=round(float(r["avg_score"]), 1),
            best_score=round(float(r["best_score"]), 1),
            total_seconds=float(r["total_seconds"]),
            avg_pitch=round(float(r["avg_pitch"]), 1),
            avg_rhythm=round(float(r["avg_rhythm"]), 1),
            avg_tonality=round(float(r["avg_tonality"]), 1),
            avg_tone=round(float(r["avg_tone"]), 1),
            rank_by_avg=rank,
            total_ranked_users=len(ranked),
        )

    async def global_stats(self) -> dict[str, int | float | str]:
        if self._pool is not None:
            try:
                async with self._pool.acquire() as conn:
                    u = await conn.fetchval("SELECT COUNT(*) FROM users")
                    row = await conn.fetchrow(
                        "SELECT COUNT(*) AS cnt, COALESCE(AVG(overall_score), 0) AS avg FROM takes"
                    )
                return {
                    "backend": "postgres",
                    "users": int(u or 0),
                    "takes": int(row["cnt"] or 0),
                    "avg_score": round(float(row["avg"] or 0.0), 1),
                }
            except Exception:  # noqa: BLE001
                return {"backend": "postgres", "users": 0, "takes": 0, "avg_score": 0.0}

        if self._conn is None:
            return {"backend": "none", "users": 0, "takes": 0, "avg_score": 0.0}
        try:
            async with self._conn.execute("SELECT COUNT(*) FROM users") as c1:
                u = (await c1.fetchone())[0]
            async with self._conn.execute(
                "SELECT COUNT(*), COALESCE(AVG(overall_score), 0) FROM takes"
            ) as c2:
                row = await c2.fetchone()
                t, avg = row[0], row[1]
            return {
                "backend": "sqlite",
                "users": int(u),
                "takes": int(t),
                "avg_score": round(float(avg), 1),
            }
        except Exception:  # noqa: BLE001
            return {"backend": "sqlite", "users": 0, "takes": 0, "avg_score": 0.0}

    async def _fetch_all(
        self, sql_pg: str, sql_sq: str, params: tuple[Any, ...]
    ) -> list[Any]:
        if self._pool is not None:
            try:
                async with self._pool.acquire() as conn:
                    return list(await conn.fetch(sql_pg, *params))
            except Exception as exc:  # noqa: BLE001
                log.debug("pg query failed", extra={"error": str(exc)})
                return []

        if self._conn is None:
            return []
        try:
            async with self._conn.execute(sql_sq, params) as cur:
                return list(await cur.fetchall())
        except Exception as exc:  # noqa: BLE001
            log.debug("sqlite query failed", extra={"error": str(exc)})
            return []


def _row_to_take(r: Any) -> TakeRecord:
    return TakeRecord(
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
