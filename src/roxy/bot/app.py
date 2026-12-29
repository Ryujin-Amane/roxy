"""Telegram Application wiring (python-telegram-bot v21/v22)."""

from __future__ import annotations

from telegram import BotCommand, Update
from telegram.ext import (
    Application,
    CallbackQueryHandler,
    CommandHandler,
    MessageHandler,
    filters,
)

from ..config import Settings
from ..logging_setup import get_logger
from ..storage import Database
from .handlers import BotHandlers

log = get_logger("bot.app")


def build_application(settings: Settings, db: Database) -> Application:
    """Construct and configure the Telegram ``Application``."""
    handlers = BotHandlers(settings=settings, db=db)

    app = Application.builder().token(settings.telegram_bot_token).build()

    app.add_handler(CommandHandler("start", handlers.cmd_start))
    app.add_handler(CommandHandler("help", handlers.cmd_help))
    app.add_handler(CommandHandler("song", handlers.cmd_song))
    app.add_handler(CommandHandler("reference", handlers.cmd_reference))
    app.add_handler(CommandHandler("clearref", handlers.cmd_clearref))
    app.add_handler(CommandHandler("cancel", handlers.cmd_cancel))
    app.add_handler(CommandHandler("history", handlers.cmd_history))
    app.add_handler(CommandHandler("stats", handlers.cmd_stats))
    app.add_handler(CommandHandler(["leaderboard", "top", "lb"], handlers.cmd_leaderboard))
    app.add_handler(CommandHandler("settings", handlers.cmd_settings))
    app.add_handler(CommandHandler("admin", handlers.cmd_admin))

    app.add_handler(CallbackQueryHandler(handlers.on_callback))

    audio_filter = filters.VOICE | filters.AUDIO | filters.VIDEO_NOTE | filters.Document.ALL
    app.add_handler(MessageHandler(audio_filter, handlers.on_audio))
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handlers.on_text))

    async def _post_init(application: Application) -> None:
        try:
            me = await application.bot.get_me()
            log.info("Telegram bot connected", extra={"username": me.username})
            await application.bot.set_my_commands(
                [
                    BotCommand("start", "Welcome & quick start"),
                    BotCommand("song", "Pick or clear the song you're singing"),
                    BotCommand("reference", "Upload original track to compare against"),
                    BotCommand("clearref", "Clear saved reference track"),
                    BotCommand("history", "See your recent scores"),
                    BotCommand("stats", "Your averages and rank"),
                    BotCommand("leaderboard", "Top average ratings & most active singers"),
                    BotCommand("settings", "Toggle pitch chart & AI accent coach"),
                    BotCommand("help", "How Roxy works"),
                ]
            )
        except Exception as exc:  # noqa: BLE001
            log.warning("post_init failed", extra={"error": str(exc)})

    app.post_init = _post_init
    return app


async def start_polling(app: Application) -> None:
    """Start the bot inside an existing asyncio event loop."""
    await app.initialize()
    await app.start()
    if app.updater is None:
        raise RuntimeError("Telegram Application has no updater")
    await app.updater.start_polling(
        allowed_updates=Update.ALL_TYPES,
        drop_pending_updates=True,
    )
    log.info("Telegram long-polling started")


async def stop_polling(app: Application) -> None:
    """Gracefully stop polling and shut down the Telegram Application."""
    if app.updater and app.updater.running:
        await app.updater.stop()
    await app.stop()
    await app.shutdown()
    log.info("Telegram bot stopped")
