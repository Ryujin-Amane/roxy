"""Tests for configuration, identification fallbacks, and bot wiring."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from roxy.bot import build_application
from roxy.bot.handlers import BotHandlers, _format_sync_frame
from roxy.config import build_settings, validate_for_run
from roxy.errors import ConfigError
from roxy.identification import SongLyrics, SongMatch, identify_audio, parse_lrc
from roxy.storage import Database


def test_config_validation() -> None:
    bad = build_settings({"TELEGRAM_BOT_TOKEN": ""})
    with pytest.raises(ConfigError):
        validate_for_run(bad)

    good = build_settings({"TELEGRAM_BOT_TOKEN": "12345:abcDEF"})
    validate_for_run(good)
    assert good.enable_shazam is True
    assert good.ephemeral_audio is True


@pytest.mark.asyncio
async def test_identify_disabled_returns_none(c_major_wav) -> None:
    res = await identify_audio(c_major_wav, enabled=False)
    assert res is None


@pytest.mark.asyncio
async def test_bot_application_builds_cleanly(tmp_path) -> None:
    cfg = build_settings({"TELEGRAM_BOT_TOKEN": "123456:TEST_TOKEN"})
    db = Database(tmp_path / "bot.sqlite3")
    await db.open()
    try:
        app = build_application(cfg, db)
        assert app is not None
        assert len(app.handlers[0]) >= 9
    finally:
        await db.close()


def test_parse_lrc_parses_and_sorts_timestamps() -> None:
    lrc = "[00:12.50] Second line\n[00:05.100] First line\n[ar:Artist]\n[00:20.00] \n"
    parsed = parse_lrc(lrc)
    assert parsed == [(5.1, "First line"), (12.5, "Second line")]


def test_format_sync_frame_highlights_current_line() -> None:
    lines = [(5.0, "Line one"), (10.0, "Line two"), (15.0, "Line three")]
    frame = _format_sync_frame("Yellow — Coldplay", lines, 1, 10.5)
    assert "<i>Line one</i>" in frame
    assert "▶ <b>Line two</b>" in frame
    assert "Line three" in frame


@pytest.mark.asyncio
async def test_plain_text_song_search_and_lyrics_on_pick(tmp_path, monkeypatch) -> None:
    cfg = build_settings({"TELEGRAM_BOT_TOKEN": "123456:TEST_TOKEN"})
    db = Database(tmp_path / "bot_song.sqlite3")
    await db.open()
    try:
        handlers = BotHandlers(settings=cfg, db=db)
        matches = [SongMatch(title="Yellow", artist="Coldplay", source="itunes")]
        monkeypatch.setattr("roxy.bot.handlers.search_song", AsyncMock(return_value=matches))
        monkeypatch.setattr(
            "roxy.bot.handlers.fetch_song_lyrics",
            AsyncMock(
                return_value=SongLyrics(
                    plain="Look at the stars\nLook how they shine for you",
                    synced_lines=[(10.0, "Look at the stars"), (15.0, "Look how they shine for you")],
                )
            ),
        )

        # 1. Plain text in private chat triggers song search without /song
        msg = SimpleNamespace(
            text="Yellow",
            chat=SimpleNamespace(type="private"),
            reply_to_message=None,
            reply_text=AsyncMock(),
        )
        user = SimpleNamespace(id=42, username="singer", full_name="Singer")
        update = SimpleNamespace(effective_user=user, effective_message=msg)
        await handlers.on_text(update, SimpleNamespace(args=[]))

        assert msg.reply_text.await_count == 1
        assert "Pick the matching song" in msg.reply_text.await_args.args[0]

        # 2. Unprompted plain text in group chat is ignored
        group_msg = SimpleNamespace(
            text="hello everyone",
            chat=SimpleNamespace(type="group"),
            reply_to_message=None,
            reply_text=AsyncMock(),
        )
        await handlers.on_text(
            SimpleNamespace(effective_user=user, effective_message=group_msg),
            SimpleNamespace(args=[]),
        )
        assert group_msg.reply_text.await_count == 0

        # 3. Picking the song sends lyrics with Live Sync button
        cb_msg = SimpleNamespace(reply_text=AsyncMock())
        query = SimpleNamespace(
            data="song:pick:0",
            answer=AsyncMock(),
            edit_message_text=AsyncMock(),
            message=cb_msg,
        )
        await handlers.on_callback(
            SimpleNamespace(callback_query=query, effective_user=user),
            SimpleNamespace(args=[]),
        )
        prefs = await db.get_user(42, "singer", "Singer")
        assert prefs.active_song_title == "Yellow"
        assert prefs.active_song_artist == "Coldplay"
        assert cb_msg.reply_text.await_count == 1
        lyrics_text = cb_msg.reply_text.await_args.args[0]
        assert "Look at the stars" in lyrics_text
        markup = cb_msg.reply_text.await_args.kwargs["reply_markup"]
        assert markup is not None
        assert markup.inline_keyboard[0][0].callback_data == "lyrics:sync"
    finally:
        await db.close()
