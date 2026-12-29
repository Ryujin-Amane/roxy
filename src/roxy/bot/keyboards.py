"""Inline keyboards for Telegram interactions."""

from __future__ import annotations

from telegram import InlineKeyboardButton, InlineKeyboardMarkup

from ..identification import SongMatch
from ..storage import UserPrefs


def start_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton("🎵 Pick a Song", callback_data="menu:song"),
                InlineKeyboardButton("📎 Upload Reference", callback_data="menu:ref"),
            ],
            [
                InlineKeyboardButton("🏆 Leaderboard", callback_data="menu:leaderboard"),
                InlineKeyboardButton("📈 My Stats", callback_data="menu:stats"),
            ],
            [
                InlineKeyboardButton("⚙️ Settings", callback_data="menu:settings"),
            ],
        ]
    )


def leaderboard_keyboard(active_tab: str = "avg") -> InlineKeyboardMarkup:
    def _lbl(key: str, label: str) -> str:
        return f"• {label} •" if active_tab == key else label

    return InlineKeyboardMarkup(
        [
            [
                InlineKeyboardButton(_lbl("avg", "🏆 Best Avg"), callback_data="lb:avg"),
                InlineKeyboardButton(_lbl("active", "🔥 Most Active"), callback_data="lb:active"),
                InlineKeyboardButton(_lbl("top", "⭐ Top Takes"), callback_data="lb:top"),
            ]
        ]
    )


def settings_keyboard(prefs: UserPrefs, *, gemini_available: bool) -> InlineKeyboardMarkup:
    chart_lbl = "📊 Pitch Chart: ON" if prefs.send_chart else "📊 Pitch Chart: OFF"
    rows = [
        [InlineKeyboardButton(chart_lbl, callback_data="cfg:toggle_chart")],
    ]
    if gemini_available:
        ai_lbl = "🧠 AI Accent Coach: ON" if prefs.use_gemini else "🧠 AI Accent Coach: OFF"
        rows.append([InlineKeyboardButton(ai_lbl, callback_data="cfg:toggle_gemini")])
    if prefs.active_song_title or prefs.active_ref_path:
        rows.append([InlineKeyboardButton("🧹 Clear Active Song & Reference", callback_data="cfg:clear_ctx")])
    return InlineKeyboardMarkup(rows)


def song_results_keyboard(matches: list[SongMatch]) -> InlineKeyboardMarkup:
    buttons = []
    for idx, m in enumerate(matches[:4]):
        label = f"{m.title} — {m.artist}" if m.artist else m.title
        buttons.append(
            [InlineKeyboardButton(label[:56], callback_data=f"song:pick:{idx}")]
        )
    buttons.append([InlineKeyboardButton("✖️ Cancel", callback_data="song:cancel")])
    return InlineKeyboardMarkup(buttons)


def lyrics_actions_keyboard(*, has_synced: bool) -> InlineKeyboardMarkup | None:
    if not has_synced:
        return None
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("▶ Live Sync Lyrics", callback_data="lyrics:sync")]]
    )


def lyrics_sync_keyboard() -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        [[InlineKeyboardButton("⏹ Stop Sync", callback_data="lyrics:stop")]]
    )
