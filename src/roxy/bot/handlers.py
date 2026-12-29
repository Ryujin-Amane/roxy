"""Telegram command, callback, and audio message handlers."""

from __future__ import annotations

import asyncio
import contextlib
import io
import time
from pathlib import Path

from telegram import Update
from telegram.constants import ChatAction, ParseMode
from telegram.ext import ContextTypes

from ..analysis import AnalysisResult, analyse_audio
from ..coaching import (
    build_rule_coaching,
    enrich_with_gemini,
    format_report_html,
    merge_insights,
)
from ..config import Settings
from ..errors import UserFacingError
from ..identification import (
    SongLyrics,
    SongMatch,
    fetch_lyrics,
    fetch_song_lyrics,
    identify_audio,
    search_song,
)
from ..logging_setup import get_logger, recent_logs
from ..storage import Database, UserPrefs
from ..util import escape_html, format_duration, grade_letter, new_token
from .keyboards import (
    leaderboard_keyboard,
    lyrics_actions_keyboard,
    lyrics_sync_keyboard,
    settings_keyboard,
    song_results_keyboard,
    start_keyboard,
)

log = get_logger("bot")


class BotHandlers:
    def __init__(
        self,
        *,
        settings: Settings,
        db: Database,
    ) -> None:
        self.settings = settings
        self.db = db
        self.semaphore = asyncio.Semaphore(settings.max_concurrency)
        self._song_search_cache: dict[int, list[SongMatch]] = {}
        self._lyrics_cache: dict[int, SongLyrics] = {}
        self._awaiting_song: set[int] = set()
        self._sync_tasks: dict[int, asyncio.Task[None]] = {}

    # ------------------------------------------------------------------
    # Commands
    # ------------------------------------------------------------------

    async def cmd_start(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        if user and update.effective_message:
            await self.db.get_user(
                user.id, user.username or "", user.full_name or ""
            )
            text = (
                "🎤 <b>Hey! I'm Roxy — your free singing coach.</b>\n\n"
                "Send me a <b>voice note</b> or <b>audio file</b> of you singing and I will:\n"
                "• Identify the song when recognisable\n"
                "• Grade your pitch, stability, rhythm, key, breath support &amp; diction\n"
                "• Pinpoint exact timestamps of <b>pitch slips</b>, <b>where you slowed down</b>, "
                "and <b>diction/accent slips</b>\n"
                "• Send back a visual <b>Pitch &amp; Pacing Map</b>\n\n"
                "<b>Tips for best results:</b>\n"
                "1. Send 20–90 seconds of singing (a cappella or over a track).\n"
                "2. Want note-for-note comparison? Tap <i>Upload Reference</i> (or use /reference) "
                "to send the original track first, then sing your take!\n"
                "3. Singing bare a cappella? Tap <i>Pick a Song</i> or just type the song name to get lyrics &amp; set the track."
            )
            await update.effective_message.reply_text(
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=start_keyboard(),
            )

    async def cmd_help(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        if not update.effective_message:
            return
        text = (
            "📖 <b>Roxy Commands</b>\n\n"
            "• <b>Send a voice note / MP3 / M4A / WAV</b> — Analyse &amp; grade your singing\n"
            "• <b>Send any song name</b> (or tap <i>Pick a Song</i>) — Search song &amp; get lyrics to sing along\n"
            "• /song <code>&lt;title&gt;</code> — Same song search (handy in group chats) or /song <code>clear</code>\n"
            "• /reference — Upload a clean original/karaoke track to grade against\n"
            "• /clearref — Remove your saved reference track\n"
            "• /history — View your last 10 takes &amp; score progress\n"
            "• /stats — Your personal singing stats &amp; community rank\n"
            "• /leaderboard — Top average ratings, best takes &amp; most active singers\n"
            "• /settings — Toggle pitch chart image or AI accent coach\n"
            "• /cancel — Cancel waiting for reference upload\n\n"
            "<i>100% free &amp; open-source. Audio files are deleted right after analysis.</i>"
        )
        await update.effective_message.reply_text(text, parse_mode=ParseMode.HTML)

    async def cmd_song(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return

        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )
        query = " ".join(context.args).strip() if context.args else ""

        if not query:
            current = (
                f"Active song: <b>{escape_html(prefs.active_song_title)}</b>"
                + (f" — {escape_html(prefs.active_song_artist)}" if prefs.active_song_artist else "")
                if prefs.active_song_title
                else "No active song set."
            )
            await msg.reply_text(
                f"{current}\n\nJust type a song name (or send <code>/song Blinding Lights</code>) to set one, or <code>/song clear</code>.",
                parse_mode=ParseMode.HTML,
            )
            return

        self._awaiting_song.discard(user.id)
        await self._search_and_prompt_song(msg, user.id, prefs, query)

    async def on_text(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        """Handle plain text messages as song searches without needing /song."""
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return

        query = (msg.text or "").strip()
        if not query:
            return

        is_private = (msg.chat.type == "private") if msg.chat else True
        is_awaiting = user.id in self._awaiting_song
        is_reply_to_bot = bool(
            msg.reply_to_message
            and msg.reply_to_message.from_user
            and msg.reply_to_message.from_user.is_bot
        )
        if not (is_private or is_awaiting or is_reply_to_bot):
            return

        self._awaiting_song.discard(user.id)
        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )
        await self._search_and_prompt_song(msg, user.id, prefs, query)

    async def cmd_reference(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )
        prefs.awaiting_reference = True
        await self.db.save_user(prefs)
        await msg.reply_text(
            "📎 Send me the <b>original / reference audio</b> now (voice note or audio file).\n"
            "After that, every singing take you send will be aligned and graded against it!\n\n"
            "Use /cancel to abort, or /clearref later to return to self-analysis.",
            parse_mode=ParseMode.HTML,
        )

    async def cmd_clearref(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )
        _safe_unlink(prefs.active_ref_path)
        prefs.active_ref_path = ""
        prefs.awaiting_reference = False
        self._awaiting_song.discard(user.id)
        self._stop_sync_task(user.id)
        await self.db.save_user(prefs)
        await msg.reply_text("🧹 Reference track cleared. Back to automatic / self-analysis mode.")

    async def cmd_cancel(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )
        prefs.awaiting_reference = False
        self._awaiting_song.discard(user.id)
        self._stop_sync_task(user.id)
        await self.db.save_user(prefs)
        await msg.reply_text("Cancelled. Send a singing clip whenever you're ready!")

    async def cmd_history(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        takes = await self.db.recent_takes(user.id, limit=10)
        if not takes:
            await msg.reply_text("No takes recorded yet. Send a voice note singing to get your first score!")
            return

        lines = ["📈 <b>Your Recent Takes</b>", ""]
        for t in takes:
            title = t.song_title or "Freeform take"
            stamp = time.strftime("%b %d %H:%M", time.localtime(t.created_at))
            grade = grade_letter(t.overall_score)
            lines.append(
                f"• <b>{t.overall_score:.0f}/100 ({grade})</b> — {escape_html(title)} "
                f"<i>({format_duration(t.duration_s)}, {stamp})</i>"
            )
        avg = sum(t.overall_score for t in takes) / len(takes)
        lines.append(f"\nAverage over last {len(takes)}: <b>{avg:.1f}/100</b>")
        await msg.reply_text("\n".join(lines), parse_mode=ParseMode.HTML)

    async def cmd_stats(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        await self.db.get_user(user.id, user.username or "", user.full_name or "")
        text = await self._render_user_stats(user.id)
        await msg.reply_text(text, parse_mode=ParseMode.HTML)

    async def cmd_leaderboard(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        await self.db.get_user(user.id, user.username or "", user.full_name or "")
        arg = (context.args[0].lower() if context.args else "avg").strip()
        tab = (
            "active"
            if arg in {"active", "most", "usage", "takes"}
            else "top"
            if arg in {"top", "best", "single"}
            else "avg"
        )
        text = await self._render_leaderboard(tab)
        await msg.reply_text(
            text,
            parse_mode=ParseMode.HTML,
            reply_markup=leaderboard_keyboard(tab),
        )

    async def cmd_settings(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )
        await msg.reply_text(
            self._settings_summary(prefs),
            parse_mode=ParseMode.HTML,
            reply_markup=settings_keyboard(prefs, gemini_available=self.settings.llm_enabled),
        )

    async def cmd_admin(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        user = update.effective_user
        msg = update.effective_message
        if not user or not msg:
            return
        if not self.settings.is_admin(user.id):
            await msg.reply_text("Admin only.")
            return

        sub = (context.args[0].lower() if context.args else "stats").strip()
        if sub == "logs":
            lines = recent_logs(25)
            body = "\n".join(lines) if lines else "(no logs yet)"
            await msg.reply_text(f"<pre>{escape_html(body[-3500:])}</pre>", parse_mode=ParseMode.HTML)
            return

        stats = await self.db.global_stats()
        desc = self.settings.describe()
        await msg.reply_text(
            "🛠 <b>Roxy Admin Stats</b>\n"
            f"• Users: {stats['users']} | Takes: {stats['takes']} | Avg score: {stats['avg_score']}\n"
            f"• Shazam: {desc['shazam']} | LLM: {desc['llm']}\n"
            f"• Max clip: {desc['max_audio_seconds']}s | Concurrency: {desc['max_concurrency']}",
            parse_mode=ParseMode.HTML,
        )

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    async def on_callback(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        query = update.callback_query
        user = update.effective_user
        if not query or not user:
            return
        await query.answer()

        data = query.data or ""
        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )

        if data == "menu:song":
            self._awaiting_song.add(user.id)
            await query.message.reply_text(  # type: ignore[union-attr]
                "🎵 Write the song name you want to sing (for example: <code>Someone Like You</code>).\n\n"
                "<i>Tip: in private chat you can type any song name anytime — no /song command needed!</i>",
                parse_mode=ParseMode.HTML,
            )
            return
        if data == "menu:ref":
            prefs.awaiting_reference = True
            await self.db.save_user(prefs)
            await query.message.reply_text(  # type: ignore[union-attr]
                "📎 Send the original/reference audio file or voice note now!"
            )
            return
        if data == "menu:leaderboard":
            text = await self._render_leaderboard("avg")
            await query.message.reply_text(  # type: ignore[union-attr]
                text,
                parse_mode=ParseMode.HTML,
                reply_markup=leaderboard_keyboard("avg"),
            )
            return
        if data == "menu:stats":
            text = await self._render_user_stats(user.id)
            await query.message.reply_text(text, parse_mode=ParseMode.HTML)  # type: ignore[union-attr]
            return
        if data.startswith("lb:"):
            tab = data.split(":", 1)[1]
            text = await self._render_leaderboard(tab)
            with contextlib.suppress(Exception):
                await query.edit_message_text(
                    text,
                    parse_mode=ParseMode.HTML,
                    reply_markup=leaderboard_keyboard(tab),
                )
            return
        if data == "menu:history":
            takes = await self.db.recent_takes(user.id, limit=5)
            if not takes:
                await query.message.reply_text("No takes recorded yet!")  # type: ignore[union-attr]
            else:
                lines = [
                    f"• <b>{t.overall_score:.0f}/100</b> — {escape_html(t.song_title or 'Freeform')}"
                    for t in takes
                ]
                await query.message.reply_text(  # type: ignore[union-attr]
                    "📈 <b>Last 5 takes</b>\n" + "\n".join(lines),
                    parse_mode=ParseMode.HTML,
                )
            return
        if data == "menu:settings":
            await query.message.reply_text(  # type: ignore[union-attr]
                self._settings_summary(prefs),
                parse_mode=ParseMode.HTML,
                reply_markup=settings_keyboard(prefs, gemini_available=self.settings.llm_enabled),
            )
            return

        if data == "cfg:toggle_chart":
            prefs.send_chart = not prefs.send_chart
            await self.db.save_user(prefs)
        elif data == "cfg:toggle_gemini":
            prefs.use_gemini = not prefs.use_gemini
            await self.db.save_user(prefs)
        elif data == "cfg:clear_ctx":
            _safe_unlink(prefs.active_ref_path)
            prefs.active_song_title = ""
            prefs.active_song_artist = ""
            prefs.active_ref_path = ""
            await self.db.save_user(prefs)

        if data.startswith("cfg:"):
            await query.edit_message_text(
                self._settings_summary(prefs),
                parse_mode=ParseMode.HTML,
                reply_markup=settings_keyboard(prefs, gemini_available=self.settings.llm_enabled),
            )
            return

        if data == "song:cancel":
            self._awaiting_song.discard(user.id)
            await query.edit_message_text("Cancelled song search.")
            return

        if data.startswith("song:pick:"):
            try:
                idx = int(data.split(":")[-1])
                matches = self._song_search_cache.get(user.id, [])
                chosen = matches[idx]
            except (ValueError, IndexError):
                await query.edit_message_text("Selection expired — send the song name again.")
                return
            self._stop_sync_task(user.id)
            prefs.active_song_title = chosen.title
            prefs.active_song_artist = chosen.artist
            await self.db.save_user(prefs)
            await query.edit_message_text(
                f"🎵 Active song set to <b>{escape_html(chosen.label)}</b>.\n"
                "Fetching lyrics…",
                parse_mode=ParseMode.HTML,
            )
            await self._send_lyrics_for_song(
                query.message,  # type: ignore[arg-type]
                user.id,
                chosen.title,
                chosen.artist,
                chosen.label,
            )
            return

        if data == "lyrics:stop":
            self._stop_sync_task(user.id)
            with contextlib.suppress(Exception):
                await query.edit_message_text("⏹ Live lyrics sync stopped.")
            return

        if data == "lyrics:sync":
            lyrics = self._lyrics_cache.get(user.id)
            if (not lyrics or not lyrics.has_synced) and prefs.active_song_title:
                lyrics = await fetch_song_lyrics(prefs.active_song_title, prefs.active_song_artist)
                self._lyrics_cache[user.id] = lyrics
            if not lyrics or not lyrics.has_synced:
                await query.message.reply_text(  # type: ignore[union-attr]
                    "No time-synced lyrics available for this song. Search a song first to get lyrics."
                )
                return

            self._stop_sync_task(user.id)
            label = (
                f"{prefs.active_song_title} — {prefs.active_song_artist}"
                if prefs.active_song_artist
                else prefs.active_song_title or "Current Song"
            )
            initial_text = _format_sync_frame(label, lyrics.synced_lines, 0, 0.0)
            sync_msg = await query.message.reply_text(  # type: ignore[union-attr]
                initial_text,
                parse_mode=ParseMode.HTML,
                reply_markup=lyrics_sync_keyboard(),
            )
            self._sync_tasks[user.id] = asyncio.create_task(
                self._run_live_lyrics_sync(user.id, sync_msg, label, lyrics.synced_lines)
            )

    # ------------------------------------------------------------------
    # Audio ingestion & pipeline execution
    # ------------------------------------------------------------------

    async def on_audio(self, update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
        msg = update.effective_message
        user = update.effective_user
        if not msg or not user:
            return

        attachment = msg.voice or msg.audio or msg.video_note or msg.document
        if attachment is None:
            return

        # Guard documents so random non-audio files are ignored politely
        if (
            msg.document
            and msg.document.mime_type
            and not (
                msg.document.mime_type.startswith("audio/")
                or msg.document.mime_type.startswith("video/")
            )
        ):
            await msg.reply_text("Please send a voice note or an audio file (MP3, OGG, M4A, WAV, FLAC).")
            return

        # Enforce Telegram download size cap (20 MB on standard Bot API)
        file_size = getattr(attachment, "file_size", None) or 0
        if file_size > 19 * 1024 * 1024:
            await msg.reply_text(
                "That file is over 19 MB, which hits Telegram's bot download limit. "
                "Please trim or send a compressed voice note / MP3."
            )
            return

        prefs = await self.db.get_user(
            user.id, user.username or "", user.full_name or ""
        )
        ext = _guess_extension(msg)
        work_dir = self.settings.work_dir
        work_dir.mkdir(parents=True, exist_ok=True)
        local_path = work_dir / f"take_{user.id}_{new_token(6)}{ext}"

        try:
            await msg.chat.send_action(ChatAction.TYPING)
            tg_file = await context.bot.get_file(attachment.file_id)
            await tg_file.download_to_drive(custom_path=str(local_path))

            # Reference upload flow
            caption = (msg.caption or "").strip().lower()
            if prefs.awaiting_reference or caption in {"ref", "reference"}:
                _safe_unlink(prefs.active_ref_path)
                ref_dest = work_dir / f"ref_{user.id}_{new_token(6)}{ext}"
                local_path.replace(ref_dest)
                prefs.active_ref_path = str(ref_dest)
                prefs.awaiting_reference = False
                # Try to recognise the reference automatically!
                match = await identify_audio(
                    ref_dest,
                    timeout=self.settings.shazam_timeout,
                    enabled=self.settings.enable_shazam,
                )
                if match:
                    prefs.active_song_title = match.title
                    prefs.active_song_artist = match.artist
                await self.db.save_user(prefs)
                song_note = f" (identified as <b>{escape_html(match.label)}</b>)" if match else ""
                await msg.reply_text(
                    f"📎 Reference track saved{song_note}!\n"
                    "Now send me your singing take and I'll compare it note-by-note.",
                    parse_mode=ParseMode.HTML,
                )
                return

            status_msg = await msg.reply_text("🎧 Listening and analysing your singing…")

            # Run Shazam & DSP concurrently or sequentially under semaphore
            async with self.semaphore:
                shazam_task = asyncio.create_task(
                    identify_audio(
                        local_path,
                        timeout=self.settings.shazam_timeout,
                        enabled=self.settings.enable_shazam and not prefs.active_song_title,
                    )
                )

                ref_path = (
                    prefs.active_ref_path
                    if prefs.active_ref_path and Path(prefs.active_ref_path).exists()
                    else None
                )

                analysis_coro = asyncio.to_thread(
                    analyse_audio,
                    local_path,
                    reference_path=ref_path,
                    song_title=prefs.active_song_title,
                    song_artist=prefs.active_song_artist,
                    settings=self.settings,
                    render_plot=prefs.send_chart,
                )
                result: AnalysisResult = await asyncio.wait_for(
                    analysis_coro, timeout=self.settings.analysis_timeout
                )
                match = await shazam_task

                if match and not result.song_title:
                    result.song_title = match.title
                    result.song_artist = match.artist

                # Fetch free lyrics if we know the song
                lyrics_hint = ""
                if result.song_title and prefs.use_gemini and self.settings.llm_enabled:
                    lyrics_hint = await fetch_lyrics(result.song_title, result.song_artist)

                feedback = build_rule_coaching(result)

                if prefs.use_gemini and self.settings.llm_enabled:
                    insights = await enrich_with_gemini(
                        local_path,
                        result,
                        settings=self.settings,
                        lyrics_hint=lyrics_hint,
                    )
                    feedback = merge_insights(feedback, insights, result)
                    if insights and insights.song_guess and not result.song_title:
                        result.song_title = insights.song_guess
                        result.song_artist = insights.artist_guess

            # Persist take summary
            if result.score:
                pitch_d = result.score.get("pitch")
                rhythm_d = result.score.get("rhythm")
                tonal_d = result.score.get("tonality")
                tone_d = result.score.get("tone")
                await self.db.record_take(
                    user_id=user.id,
                    song_title=result.song_title,
                    song_artist=result.song_artist,
                    mode=result.mode,
                    duration_s=result.duration,
                    overall_score=result.score.overall,
                    pitch_score=pitch_d.score if pitch_d else 0.0,
                    rhythm_score=rhythm_d.score if rhythm_d else 0.0,
                    tonality_score=tonal_d.score if tonal_d else 0.0,
                    tone_score=tone_d.score if tone_d else 0.0,
                    key_name=result.tonality.key_name if result.tonality else "",
                    tempo_bpm=result.rhythm.tempo_bpm if result.rhythm else 0.0,
                )

            # Remove "Listening..." placeholder cleanly
            with contextlib.suppress(Exception):
                await status_msg.delete()

            # Send visual chart first if rendered
            if prefs.send_chart and result.plot_png:
                await msg.reply_photo(
                    photo=io.BytesIO(result.plot_png),
                    caption=(
                        f"🎼 {result.song_title or 'Your Take'} · "
                        f"{result.score.overall:.0f}/100 ({result.score.grade})"
                        if result.score
                        else "🎼 Vocal Pitch & Pacing Map"
                    ),
                )

            # Send coaching report
            messages = format_report_html(
                result,
                feedback,
                gemini_enabled=prefs.use_gemini and self.settings.llm_enabled,
            )
            for chunk in messages:
                await msg.reply_text(chunk, parse_mode=ParseMode.HTML)

        except UserFacingError as exc:
            await msg.reply_text(exc.render())
        except TimeoutError:
            await msg.reply_text(
                "⏱ That clip took too long to analyse on this server. "
                "Try sending a 30–60 second clip instead."
            )
        except Exception as exc:  # noqa: BLE001
            log.exception("unexpected error handling audio", extra={"error": str(exc)})
            await msg.reply_text(
                "Something went wrong while analysing that audio. "
                "Please try another clip or format (voice note / MP3 / WAV)."
            )
        finally:
            if self.settings.ephemeral_audio and not self.settings.keep_work_files:
                _safe_unlink(local_path)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _settings_summary(self, prefs: UserPrefs) -> str:
        song_txt = (
            f"{escape_html(prefs.active_song_title)}"
            + (f" — {escape_html(prefs.active_song_artist)}" if prefs.active_song_artist else "")
            if prefs.active_song_title
            else "Auto-detect"
        )
        ref_txt = "Set (active)" if prefs.active_ref_path else "None"
        ai_txt = (
            ("ON" if prefs.use_gemini else "OFF")
            if self.settings.llm_enabled
            else "Unavailable (no ROXY_GEMINI_API_KEY)"
        )
        return (
            "⚙️ <b>Your Roxy Settings</b>\n\n"
            f"• Active Song: <b>{song_txt}</b>\n"
            f"• Reference Track: <b>{ref_txt}</b>\n"
            f"• Pitch Chart Image: <b>{'ON' if prefs.send_chart else 'OFF'}</b>\n"
            f"• AI Accent &amp; Lyric Coach: <b>{ai_txt}</b>"
        )

    async def _render_user_stats(self, user_id: int) -> str:
        stats = await self.db.user_summary(user_id)
        if stats is None:
            return (
                "📈 <b>Your Singing Stats</b>\n\n"
                "No rated takes yet — send a voice note singing to appear on the leaderboard!"
            )
        rank_txt = (
            f"#{stats.rank_by_avg} of {stats.total_ranked_users}"
            if stats.rank_by_avg is not None
            else "Unranked"
        )
        mins = stats.total_seconds / 60.0
        return (
            "📈 <b>Your Singing Stats</b>\n\n"
            f"• Community Rank (Avg): <b>{rank_txt}</b>\n"
            f"• Average Rating: <b>{stats.avg_score:.1f}/100 ({grade_letter(stats.avg_score)})</b>\n"
            f"• Personal Best: <b>{stats.best_score:.1f}/100</b>\n"
            f"• Takes Rated: <b>{stats.takes_count}</b> ({mins:.1f} min sung)\n\n"
            "<b>Category Averages</b>\n"
            f"• Pitch Accuracy: <b>{stats.avg_pitch:.1f}</b>\n"
            f"• Rhythm &amp; Timing: <b>{stats.avg_rhythm:.1f}</b>\n"
            f"• Key &amp; Scale: <b>{stats.avg_tonality:.1f}</b>\n"
            f"• Tone &amp; Support: <b>{stats.avg_tone:.1f}</b>"
        )

    async def _render_leaderboard(self, tab: str = "avg") -> str:
        medals = {1: "🥇", 2: "🥈", 3: "🥉"}
        gstats = await self.db.global_stats()
        header_meta = (
            f"<i>{gstats['takes']} total takes rated across {gstats['users']} singers "
            "(no audio saved — ratings only)</i>"
        )

        if tab == "active":
            rows = await self.db.leaderboard_most_active(limit=10)
            title = "🔥 <b>Leaderboard — Most Active Singers</b>"
            if not rows:
                return f"{title}\n\nNo takes recorded yet!"
            lines = [title, header_meta, ""]
            for e in rows:
                badge = medals.get(e.rank, f"{e.rank}.")
                mins = e.total_seconds / 60.0
                lines.append(
                    f"{badge} <b>{escape_html(e.label)}</b> — "
                    f"<b>{e.takes_count}</b> takes ({mins:.1f} min, avg {e.avg_score:.1f})"
                )
            return "\n".join(lines)

        if tab == "top":
            rows = await self.db.leaderboard_top_takes(limit=10)
            title = "⭐ <b>Leaderboard — Highest Single Takes</b>"
            if not rows:
                return f"{title}\n\nNo takes recorded yet!"
            lines = [title, header_meta, ""]
            for e in rows:
                badge = medals.get(e.rank, f"{e.rank}.")
                lines.append(
                    f"{badge} <b>{e.best_score:.1f}/100 ({grade_letter(e.best_score)})</b> — "
                    f"{escape_html(e.label)} · <i>{escape_html(e.top_song)}</i>"
                )
            return "\n".join(lines)

        rows = await self.db.leaderboard_best_average(limit=10, min_takes=2)
        min_note = " (min 2 takes)"
        if len(rows) < 3:
            rows = await self.db.leaderboard_best_average(limit=10, min_takes=1)
            min_note = ""
        title = f"🏆 <b>Leaderboard — Best Average Rating{min_note}</b>"
        if not rows:
            return f"{title}\n\nNo takes recorded yet!"
        lines = [title, header_meta, ""]
        for e in rows:
            badge = medals.get(e.rank, f"{e.rank}.")
            lines.append(
                f"{badge} <b>{escape_html(e.label)}</b> — "
                f"<b>{e.avg_score:.1f}/100 ({grade_letter(e.avg_score)})</b> "
                f"<i>({e.takes_count} takes, best {e.best_score:.0f})</i>"
            )
        return "\n".join(lines)


    async def _search_and_prompt_song(
        self,
        msg,
        user_id: int,
        prefs: UserPrefs,
        query: str,
    ) -> None:
        if query.lower() in {"clear", "off", "none", "reset"}:
            self._stop_sync_task(user_id)
            prefs.active_song_title = ""
            prefs.active_song_artist = ""
            await self.db.save_user(prefs)
            await msg.reply_text("Cleared your active song.")
            return

        matches = await search_song(query, limit=4)
        if not matches:
            # Allow manual song title even if offline / obscure
            self._stop_sync_task(user_id)
            prefs.active_song_title = query
            prefs.active_song_artist = ""
            await self.db.save_user(prefs)
            await msg.reply_text(
                f"🎵 Set active song to <b>{escape_html(query)}</b>.",
                parse_mode=ParseMode.HTML,
            )
            await self._send_lyrics_for_song(msg, user_id, query, "", query)
            return

        self._song_search_cache[user_id] = matches
        await msg.reply_text(
            "Pick the matching song:",
            reply_markup=song_results_keyboard(matches),
        )

    async def _send_lyrics_for_song(
        self,
        msg,
        user_id: int,
        title: str,
        artist: str,
        label: str,
    ) -> None:
        lyrics = await fetch_song_lyrics(title, artist)
        self._lyrics_cache[user_id] = lyrics
        if not lyrics.plain:
            await msg.reply_text(
                "<i>No lyrics found for this track — send your singing clip whenever you're ready!</i>",
                parse_mode=ParseMode.HTML,
            )
            return

        header = f"🎶 <b>Lyrics — {escape_html(label)}</b>\n\n"
        chunks = _chunk_lyrics(lyrics.plain, max_len=3500)
        kb = lyrics_actions_keyboard(has_synced=lyrics.has_synced)
        for idx, chunk in enumerate(chunks):
            prefix = header if idx == 0 else ""
            is_last = idx == len(chunks) - 1
            await msg.reply_text(
                f"{prefix}{escape_html(chunk)}",
                parse_mode=ParseMode.HTML,
                reply_markup=kb if is_last else None,
            )

    def _stop_sync_task(self, user_id: int) -> None:
        task = self._sync_tasks.pop(user_id, None)
        if task and not task.done():
            task.cancel()

    async def _run_live_lyrics_sync(
        self,
        user_id: int,
        sync_msg,
        label: str,
        synced_lines: list[tuple[float, str]],
    ) -> None:
        if not synced_lines:
            return
        loop = asyncio.get_running_loop()
        start_time = loop.time()
        last_edit = start_time
        idx = 0
        total = len(synced_lines)
        try:
            while idx < total:
                now = loop.time() - start_time
                while idx + 1 < total and synced_lines[idx + 1][0] <= now:
                    idx += 1

                next_idx = idx + 1
                if next_idx >= total:
                    await asyncio.sleep(3.0)
                    break

                wait_s = max(0.2, synced_lines[next_idx][0] - now)
                # Respect Telegram edit rate limits (~1.2s minimum between edits)
                since_edit = loop.time() - last_edit
                if wait_s < 1.2 - since_edit:
                    wait_s = max(0.2, 1.2 - since_edit)
                await asyncio.sleep(wait_s)

                now = loop.time() - start_time
                while idx + 1 < total and synced_lines[idx + 1][0] <= now:
                    idx += 1

                text = _format_sync_frame(label, synced_lines, idx, now)
                try:
                    await sync_msg.edit_text(
                        text,
                        parse_mode=ParseMode.HTML,
                        reply_markup=lyrics_sync_keyboard(),
                    )
                    last_edit = loop.time()
                except Exception as exc:  # noqa: BLE001
                    retry_after = getattr(exc, "retry_after", None)
                    if retry_after:
                        await asyncio.sleep(float(retry_after))
                        last_edit = loop.time()
                    else:
                        log.debug("live lyrics sync edit stopped", extra={"error": str(exc)})
                        return

            with contextlib.suppress(Exception):
                await sync_msg.edit_text(
                    f"🎶 <b>End of lyrics — {escape_html(label)}</b>\n"
                    "Send your singing clip whenever you're ready!",
                    parse_mode=ParseMode.HTML,
                )
        except asyncio.CancelledError:
            return
        finally:
            if self._sync_tasks.get(user_id) is asyncio.current_task():
                self._sync_tasks.pop(user_id, None)


def _format_sync_frame(
    label: str,
    synced_lines: list[tuple[float, str]],
    idx: int,
    elapsed_s: float,
) -> str:
    total_s = synced_lines[-1][0] if synced_lines else 0.0
    parts = [
        f"🎤 <b>Live Lyrics — {escape_html(label)}</b>  "
        f"<code>[{format_duration(elapsed_s)} / {format_duration(total_s)}]</code>",
        "",
    ]
    if idx > 0:
        parts.append(f"<i>{escape_html(synced_lines[idx - 1][1])}</i>")
    parts.append(f"▶ <b>{escape_html(synced_lines[idx][1])}</b>")
    for lookahead in range(idx + 1, min(idx + 3, len(synced_lines))):
        parts.append(escape_html(synced_lines[lookahead][1]))
    return "\n".join(parts)


def _chunk_lyrics(text: str, *, max_len: int = 3500) -> list[str]:
    lines = text.splitlines()
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in lines:
        add_len = len(line) + 1
        if current and current_len + add_len > max_len:
            chunks.append("\n".join(current))
            current = [line]
            current_len = add_len
        else:
            current.append(line)
            current_len += add_len
    if current:
        chunks.append("\n".join(current))
    return chunks or [text[:max_len]]


def _guess_extension(msg) -> str:
    if msg.voice:
        return ".ogg"
    if msg.video_note:
        return ".mp4"
    name = ""
    if msg.audio and msg.audio.file_name:
        name = msg.audio.file_name
    elif msg.document and msg.document.file_name:
        name = msg.document.file_name
    suffix = Path(name).suffix.lower() if name else ""
    return suffix if suffix else ".mp3"


def _safe_unlink(path: str | Path | None) -> None:
    if not path:
        return
    try:
        p = Path(path)
        if p.exists():
            p.unlink()
    except OSError:
        pass
