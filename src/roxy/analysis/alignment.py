"""Dynamic Time Warping alignment against a reference vocal/melody track.

When a singer sends both an original/karaoke reference and their own take, we
need two things before grading note-by-note:

1. **Key transposition invariance** — singing an octave lower or a couple of
   semitones down (e.g. male singing a female song or vice versa) is normal and
   should not automatically fail pitch accuracy. We estimate the global pitch
   shift via histogram correlation on octave-folded / full MIDI contours,
   report the transposition, and evaluate relative interval & intonation error.
2. **Time alignment (DTW)** — even a good take starts slightly later, breathes
   differently, or slows down on a bridge. A banded DTW on voiced pitch
   sequences aligns the two takes and directly exposes where the singer slowed
   down (warping path slope < 1) or rushed ahead (slope > 1).
"""

from __future__ import annotations

import numpy as np

from ..logging_setup import get_logger
from .types import AlignmentResult, Note, PitchTrack

log = get_logger("alignment")

# Downsample 10ms hops by 4 -> 40ms frames so DTW stays O(N*M) tiny in 512MB RAM.
_DOWNSAMPLE = 4


def align_to_reference(
    user_pitch: PitchTrack,
    ref_pitch: PitchTrack,
    user_notes: list[Note],
) -> AlignmentResult:
    """Align ``user_pitch`` onto ``ref_pitch`` and annotate ``user_notes``."""
    out = AlignmentResult()

    u_midi_full = user_pitch.midi
    r_midi_full = ref_pitch.midi
    u_valid = u_midi_full[user_pitch.voiced]
    r_valid = r_midi_full[ref_pitch.voiced]

    if u_valid.size < 10 or r_valid.size < 10:
        return out

    # 1. Estimate optimal semitone shift (allows +/- 15 semitones for octave/key change)
    shift = _estimate_transposition(u_valid, r_valid)
    out.transposition_semitones = float(shift)

    # 2. Downsample to ~40ms steps for memory-safe banded DTW
    u_sub = u_midi_full[::_DOWNSAMPLE]
    r_sub = r_midi_full[::_DOWNSAMPLE]
    t_u = user_pitch.times[::_DOWNSAMPLE]
    t_r = ref_pitch.times[::_DOWNSAMPLE]

    u_idx = np.flatnonzero(~np.isnan(u_sub))
    r_idx = np.flatnonzero(~np.isnan(r_sub))
    if u_idx.size < 8 or r_idx.size < 8:
        return out

    u_seq = u_sub[u_idx] - shift
    r_seq = r_sub[r_idx]

    path = _dtw_path(u_seq, r_seq)
    if not path:
        return out

    # Map aligned reference MIDI back onto user_pitch.times
    aligned_u = np.full(user_pitch.times.size, np.nan, dtype=np.float64)
    errors_cents: list[float] = []
    lags_ms: list[float] = []

    matched_u_times: list[float] = []
    matched_r_times: list[float] = []

    for i_u, i_r in path:
        orig_u = int(u_idx[i_u]) * _DOWNSAMPLE
        if orig_u < aligned_u.size:
            ref_note = float(r_seq[i_r]) + shift
            aligned_u[orig_u] = ref_note
            err = (float(u_seq[i_u]) - float(r_seq[i_r])) * 100.0
            errors_cents.append(abs(err))

            tu = float(t_u[u_idx[i_u]])
            tr = float(t_r[r_idx[i_r]])
            matched_u_times.append(tu)
            matched_r_times.append(tr)
            lags_ms.append((tu - tr) * 1000.0)

    # Fill tiny gaps within the downsampled grid via nearest valid neighbor
    valid_aligned = ~np.isnan(aligned_u)
    if np.count_nonzero(valid_aligned) >= 4:
        grid = np.arange(aligned_u.size)
        aligned_u = np.interp(grid, grid[valid_aligned], aligned_u[valid_aligned])
        aligned_u[~user_pitch.voiced] = np.nan

    out.aligned_ref_midi = aligned_u
    out.matched_frames = len(path)
    if errors_cents:
        arr = np.asarray(errors_cents, dtype=np.float64)
        out.mean_abs_error_cents = float(np.mean(arr))
        out.in_tune_ratio_50 = float(np.count_nonzero(arr <= 50.0) / arr.size)
    if lags_ms:
        # Remove global start offset so timing_lag_ms reflects relative drift
        lag_arr = np.asarray(lags_ms, dtype=np.float64)
        out.timing_lag_ms = float(np.median(lag_arr - lag_arr[0]))

    # Detect local slowdowns from warping slope (dt_ref / dt_user < 0.80)
    out.slow_regions = _detect_warping_slowdowns(matched_u_times, matched_r_times)

    # Annotate each sung note with its aligned reference pitch
    for note in user_notes:
        mask = (user_pitch.times >= note.start) & (user_pitch.times < note.end)
        ref_slice = aligned_u[mask]
        ref_valid = ref_slice[~np.isnan(ref_slice)]
        if ref_valid.size >= 2:
            ref_m = float(np.median(ref_valid))
            note.reference_midi = ref_m
            note.reference_error_cents = (note.midi - ref_m) * 100.0

    log.debug(
        "aligned take to reference",
        extra={
            "shift_semitones": round(shift, 1),
            "mae_cents": round(out.mean_abs_error_cents, 1),
            "in_tune_50": round(out.in_tune_ratio_50, 2),
        },
    )
    return out


def _estimate_transposition(user_midi: np.ndarray, ref_midi: np.ndarray) -> float:
    """Find integer semitone shift maximising pitch-histogram overlap."""
    u_hist, _ = np.histogram(np.round(user_midi), bins=np.arange(20, 108))
    r_hist, _ = np.histogram(np.round(ref_midi), bins=np.arange(20, 108))

    u_f = u_hist.astype(np.float64)
    r_f = r_hist.astype(np.float64)

    # Prefer minimal transposition when correlation ties (e.g. unison vs octave)
    best_shift = 0
    best_score = -1.0
    for shift in range(-15, 16):
        shifted = np.roll(r_f, shift)
        if shift > 0:
            shifted[:shift] = 0.0
        elif shift < 0:
            shifted[shift:] = 0.0
        score = float(np.dot(u_f, shifted)) - abs(shift) * 0.02 * float(np.sum(u_f))
        if score > best_score:
            best_score = score
            best_shift = shift

    # Fine-tune using the median difference on near-matched frames (cents)
    return float(best_shift)


def _dtw_path(u_seq: np.ndarray, r_seq: np.ndarray) -> list[tuple[int, int]]:
    """Standard Sakoe-Chiba banded DTW using pitch distance in semitones."""
    n, m = u_seq.size, r_seq.size
    if n == 0 or m == 0:
        return []

    band = max(abs(n - m) + 12, int(0.30 * max(n, m)))
    inf = 1e12
    cost = np.full((n + 1, m + 1), inf, dtype=np.float64)
    cost[0, 0] = 0.0

    for i in range(1, n + 1):
        j_start = max(1, int(i * m / n) - band)
        j_end = min(m, int(i * m / n) + band)
        u_val = u_seq[i - 1]
        for j in range(j_start, j_end + 1):
            d = min(abs(u_val - r_seq[j - 1]), 6.0)
            best_prev = min(cost[i - 1, j], cost[i, j - 1], cost[i - 1, j - 1])
            cost[i, j] = d + best_prev

    # If the banded corner wasn't reached, fall back to nearest final state
    i, j = n, m
    if not np.isfinite(cost[n, m]) or cost[n, m] >= inf * 0.5:
        return []

    path: list[tuple[int, int]] = []
    while i > 0 and j > 0:
        path.append((i - 1, j - 1))
        prevs = (
            (cost[i - 1, j - 1], i - 1, j - 1),
            (cost[i - 1, j], i - 1, j),
            (cost[i, j - 1], i, j - 1),
        )
        _, i, j = min(prevs, key=lambda x: x[0])
    path.reverse()
    return path


def _detect_warping_slowdowns(
    u_times: list[float], r_times: list[float]
) -> list[tuple[float, float, float]]:
    """Find segments where user time progresses significantly slower than reference."""
    if len(u_times) < 20:
        return []

    u_arr = np.asarray(u_times, dtype=np.float64)
    r_arr = np.asarray(r_times, dtype=np.float64)
    win = 15  # ~0.6s window at 40ms hop
    slow_regions: list[tuple[float, float, float]] = []

    i = 0
    while i + win < u_arr.size:
        du = u_arr[i + win] - u_arr[i]
        dr = r_arr[i + win] - r_arr[i]
        if du > 0.35 and dr > 0.05:
            ratio = dr / du  # < 1.0 means user took longer than reference
            if ratio < 0.78:
                pct_slower = (1.0 - ratio) * 100.0
                start_s = float(u_arr[i])
                end_s = float(u_arr[i + win])
                if slow_regions and start_s <= slow_regions[-1][1] + 0.4:
                    prev_s, _, prev_pct = slow_regions[-1]
                    slow_regions[-1] = (prev_s, end_s, max(prev_pct, pct_slower))
                else:
                    slow_regions.append((start_s, end_s, pct_slower))
        i += max(1, win // 2)

    slow_regions.sort(key=lambda x: -x[2])
    return slow_regions[:4]
