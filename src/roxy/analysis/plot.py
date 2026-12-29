"""Render a clean pitch-contour & issue-marker PNG for Telegram.

Uses Matplotlib's non-interactive Agg backend and renders directly to an
in-memory BytesIO buffer so nothing needs to persist on disk.
"""

from __future__ import annotations

import io

import numpy as np

from ..logging_setup import get_logger
from ..util import midi_to_name
from .types import AnalysisResult

log = get_logger("plot")


def render_pitch_chart(result: AnalysisResult) -> bytes | None:
    """Render a pitch contour + slowdown/pitch-slip annotation chart as PNG bytes."""
    pitch = result.pitch
    if not pitch.voiced.any() or pitch.times.size < 4:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # noqa: BLE001
        log.warning("matplotlib unavailable for plotting", extra={"error": str(exc)})
        return None

    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=140)
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#111827")

    # Background grid & spines
    ax.grid(True, linestyle="--", linewidth=0.5, color="#334155", alpha=0.6)
    for spine in ax.spines.values():
        spine.set_color("#334155")

    # Plot reference contour behind user pitch if available
    if result.alignment is not None and result.alignment.aligned_ref_midi.size == pitch.times.size:
        ref = result.alignment.aligned_ref_midi
        ax.plot(
            pitch.times,
            ref,
            color="#38bdf8",
            linewidth=1.5,
            alpha=0.55,
            linestyle="--",
            label="Reference",
        )

    # Note targets as horizontal segments
    for note in result.notes:
        target = note.reference_midi if note.reference_midi is not None else float(note.semitone)
        err = note.reference_error_cents if note.reference_error_cents is not None else note.settled_cents
        colour = "#22c55e" if abs(err) <= 30 else "#f59e0b" if abs(err) <= 55 else "#ef4444"
        ax.plot([note.start, note.end], [target, target], color=colour, linewidth=2.2, alpha=0.65)

    # User sung pitch contour
    ax.plot(pitch.times, pitch.midi, color="#f8fafc", linewidth=1.7, label="Your voice")

    # Highlight slowdown segments
    if result.articulation and result.articulation.slowdown_segments:
        for idx, (s, e, _pct) in enumerate(result.articulation.slowdown_segments[:3]):
            ax.axvspan(
                s,
                e,
                color="#f59e0b",
                alpha=0.14,
                label="Slowdown zone" if idx == 0 else None,
            )

    # Highlight top pitch slips
    for idx, issue in enumerate(result.intonation_issues[:4]):
        y_vals = pitch.midi[(pitch.times >= issue.at) & (pitch.times <= issue.at + 0.2)]
        y_valid = y_vals[~np.isnan(y_vals)]
        if y_valid.size:
            ax.scatter(
                [issue.at],
                [float(np.median(y_valid))],
                color="#fb7185",
                s=42,
                zorder=5,
                label="Pitch slip" if idx == 0 else None,
            )

    # Y-axis labelled with musical note names
    valid_midi = pitch.midi[pitch.voiced]
    lo = int(np.floor(np.min(valid_midi))) - 1
    hi = int(np.ceil(np.max(valid_midi))) + 1
    step = 2 if (hi - lo) > 14 else 1
    ticks = list(range(lo, hi + 1, step))
    ax.set_yticks(ticks)
    ax.set_yticklabels([midi_to_name(t) for t in ticks], color="#cbd5e1", fontsize=8)
    ax.tick_params(axis="x", colors="#cbd5e1", labelsize=8)

    title_parts = ["Roxy Vocal Pitch & Pacing Map"]
    if result.song_title:
        title_parts.append(result.song_title)
    if result.score:
        title_parts.append(f"{result.score.overall:.0f}/100 ({result.score.grade})")
    ax.set_title(" · ".join(title_parts), color="#f1f5f9", fontsize=11, pad=10, fontweight="bold")
    ax.set_xlabel("Time (seconds)", color="#94a3b8", fontsize=9)
    ax.set_ylabel("Note", color="#94a3b8", fontsize=9)

    handles, labels = ax.get_legend_handles_labels()
    if handles:
        ax.legend(
            loc="upper right",
            facecolor="#1e293b",
            edgecolor="#334155",
            labelcolor="#e2e8f0",
            fontsize=8,
        )

    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", facecolor=fig.get_facecolor())
    plt.close(fig)
    return buf.getvalue()
