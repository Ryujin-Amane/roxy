"""Tests for configuration, identification fallbacks, and bot wiring."""

from __future__ import annotations

import pytest

from roxy.bot import build_application
from roxy.config import build_settings, validate_for_run
from roxy.errors import ConfigError
from roxy.identification import identify_audio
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
