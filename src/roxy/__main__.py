"""Process entrypoint: runs the Render HTTP health server + Telegram bot."""

from __future__ import annotations

import asyncio
import contextlib
import signal
import sys

from .bot import build_application, start_polling, stop_polling
from .config import load_settings, validate_for_run
from .errors import ConfigError
from .logging_setup import get_logger, setup_logging
from .storage import Database
from .web import KeepAliveManager, WebServer

log = get_logger("main")


async def _run() -> int:
    settings = load_settings()
    setup_logging(settings.log_level, json_output=settings.log_json)

    try:
        validate_for_run(settings)
    except ConfigError as exc:
        log.error(str(exc))
        return 2

    db = Database(settings.db_path, database_url=settings.database_url)
    await db.open()

    app = build_application(settings, db)
    keepalive = KeepAliveManager(settings, bot=app.bot)

    web_server = WebServer(
        settings,
        stats_provider=db.global_stats,
        keepalive_provider=keepalive.stats.as_dict,
    )
    await web_server.start()
    await start_polling(app)
    keepalive.start()

    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)

    log.info("Roxy is ready", extra=settings.describe())
    try:
        await stop_event.wait()
    finally:
        log.info("shutting down Roxy")
        await keepalive.stop()
        await stop_polling(app)
        await web_server.stop()
        await db.close()

    return 0


def main() -> None:
    try:
        code = asyncio.run(_run())
    except KeyboardInterrupt:
        code = 0
    sys.exit(code)


if __name__ == "__main__":
    main()
