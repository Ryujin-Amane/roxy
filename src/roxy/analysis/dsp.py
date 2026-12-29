"""Small, dependency-light signal-processing primitives.

Written against NumPy and SciPy directly rather than pulling in librosa. That is
a deliberate trade-off: librosa drags in numba and llvmlite, which makes the
Render build slow and the container large, and none of what we need here
(STFT, spectral flux, envelope autocorrelation) actually requires it.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sps

EPS = 1e-12


def frame_signal(x: np.ndarray, frame_length: int, hop_length: int) -> np.ndarray:
    """Split ``x`` into overlapping frames of shape ``(n_frames, frame_length)``."""
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size < frame_length:
        padded = np.zeros(frame_length, dtype=np.float64)
        padded[: x.size] = x
        return padded[None, :]
    n_frames = 1 + (x.size - frame_length) // hop_length
    view = np.lib.stride_tricks.sliding_window_view(x, frame_length)
    return np.ascontiguousarray(view[::hop_length][:n_frames])


def stft_mag(
    x: np.ndarray,
    *,
    n_fft: int = 1024,
    hop: int = 256,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray]:
    """Short-time Fourier transform magnitude.

    Returns ``(freqs_hz, magnitudes)`` where magnitudes has shape
    ``(n_frames, n_fft // 2 + 1)``.
    """
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return np.zeros(n_fft // 2 + 1), np.zeros((0, n_fft // 2 + 1))

    noverlap = max(0, n_fft - hop)
    freqs, _, spec = sps.stft(
        x,
        fs=1.0,
        window=window,
        nperseg=n_fft,
        noverlap=noverlap,
        boundary=None,
        padded=False,
    )
    # sps.stft normalises frequencies by fs; we asked for fs=1 so scale back.
    mag = np.abs(spec).T
    return freqs * 1.0, mag


def bin_frequencies(n_fft: int, sample_rate: int) -> np.ndarray:
    return np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)


def rms_envelope(
    x: np.ndarray,
    sample_rate: float,
    *,
    frame: int = 1024,
    hop: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Frame-wise RMS in dBFS plus the frame-centre times in seconds."""
    frames = frame_signal(x, frame, hop)
    if frames.size == 0:
        return np.empty(0), np.empty(0)
    power = np.mean(frames.astype(np.float64) ** 2, axis=1)
    db = 10.0 * np.log10(np.maximum(power, EPS))
    times = (np.arange(frames.shape[0]) * hop + frame / 2.0) / float(sample_rate)
    return db, times


def db_floor(x: np.ndarray, sample_rate: float, *, percentile: float = 5.0) -> float:
    """A robust noise floor: a low percentile of the frame energies."""
    db, _ = rms_envelope(x, sample_rate)
    if db.size == 0:
        return -120.0
    return float(np.percentile(db, percentile))


def spectral_flux(mag: np.ndarray, *, log_compress: bool = True) -> np.ndarray:
    """Positive half-wave rectified spectral flux — the classic onset function."""
    if mag.shape[0] < 2:
        return np.zeros(mag.shape[0])
    if log_compress:
        mag = np.log1p(mag * 100.0)
    diff = np.diff(mag, axis=0)
    flux = np.sum(np.maximum(diff, 0.0), axis=1)
    return np.concatenate([[0.0], flux])


def normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return x
    peak = float(np.max(np.abs(x)))
    if peak < EPS:
        return np.zeros_like(x)
    return x / peak


def smooth(x: np.ndarray, window: int) -> np.ndarray:
    """Moving average with edge preservation."""
    x = np.asarray(x, dtype=np.float64)
    if window <= 1 or x.size == 0:
        return x.copy()
    window = min(window, x.size)
    kernel = np.ones(window, dtype=np.float64) / window
    padded = np.pad(x, (window // 2, window - 1 - window // 2), mode="edge")
    return np.convolve(padded, kernel, mode="valid")[: x.size]


def median_filter(x: np.ndarray, size: int) -> np.ndarray:
    """NaN-aware median filter.

    SciPy's ``medfilt`` propagates NaNs, which would wipe out an entire pitch
    contour because unvoiced frames are NaN. So we interpolate across the gaps
    first, filter, then restore the original NaN positions.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0 or size <= 1:
        return x.copy()
    size = size if size % 2 == 1 else size + 1
    mask = np.isnan(x)
    if mask.all():
        return x.copy()
    filled = x.copy()
    if mask.any():
        idx = np.arange(x.size)
        filled[mask] = np.interp(idx[mask], idx[~mask], x[~mask])
    filtered = sps.medfilt(filled, kernel_size=size)
    filtered[mask] = np.nan
    return filtered


def bandpass(
    x: np.ndarray, low: float, high: float, sample_rate: float, *, order: int = 3
) -> np.ndarray:
    nyq = sample_rate / 2.0
    low = max(low, 1e-3)
    high = min(high, nyq * 0.98)
    if low >= high:
        return np.zeros_like(x, dtype=np.float64)
    sos = sps.butter(order, [low / nyq, high / nyq], btype="band", output="sos")
    return sps.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))


def autocorrelation(x: np.ndarray, *, max_lag: int | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64).ravel()
    if x.size == 0:
        return np.empty(0)
    x = x - x.mean()
    n = x.size
    nfft = 1 << int(np.ceil(np.log2(2 * n)))
    spec = np.fft.rfft(x, nfft)
    acf = np.fft.irfft(spec * np.conj(spec), nfft)[:n]
    if max_lag is not None:
        acf = acf[: max_lag + 1]
    if acf[0] > EPS:
        acf = acf / acf[0]
    return acf


def parabolic_peak(y: np.ndarray, index: int) -> float:
    """Sub-sample position of a peak using parabolic interpolation."""
    if index <= 0 or index >= y.size - 1:
        return float(index)
    y0, y1, y2 = float(y[index - 1]), float(y[index]), float(y[index + 1])
    denom = y0 - 2.0 * y1 + y2
    if abs(denom) < EPS:
        return float(index)
    return float(index) + 0.5 * (y0 - y2) / denom


def peaks(
    y: np.ndarray,
    *,
    height: float | None = None,
    distance: int = 1,
    prominence: float | None = None,
) -> np.ndarray:
    kwargs: dict[str, object] = {"distance": max(1, distance)}
    if height is not None:
        kwargs["height"] = height
    if prominence is not None:
        kwargs["prominence"] = prominence
    found, _ = sps.find_peaks(y, **kwargs)
    return found


def hz_to_bin(hz: float, n_fft: int, sample_rate: int) -> int:
    return int(round(hz * n_fft / sample_rate))


def spectral_centroid(mag: np.ndarray, freqs: np.ndarray) -> np.ndarray:
    denom = np.sum(mag, axis=1, keepdims=True)
    weights = mag / np.maximum(denom, EPS)
    return np.sum(weights * freqs[None, :], axis=1)


def spectral_rolloff(mag: np.ndarray, freqs: np.ndarray, *, fraction: float = 0.85) -> np.ndarray:
    cumulative = np.cumsum(mag, axis=1)
    total = cumulative[:, -1:]
    threshold = total * fraction
    out = np.zeros(mag.shape[0], dtype=np.float64)
    for i in range(mag.shape[0]):
        idx = int(np.searchsorted(cumulative[i], threshold[i, 0]))
        out[i] = freqs[min(idx, freqs.size - 1)]
    return out


def spectral_flatness(mag: np.ndarray) -> np.ndarray:
    """Geometric mean over arithmetic mean. Near 1 for noise, near 0 for tone."""
    safe = np.maximum(mag, EPS)
    geo = np.exp(np.mean(np.log(safe), axis=1))
    arith = np.mean(safe, axis=1)
    return geo / np.maximum(arith, EPS)


def parabolic_frame_shift(values: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a per-frame series to ``target_len`` frames."""
    if values.size == 0:
        return np.full(target_len, np.nan)
    if values.size == target_len:
        return values.astype(np.float64, copy=True)
    src = np.linspace(0.0, 1.0, values.size)
    dst = np.linspace(0.0, 1.0, target_len)
    return np.interp(dst, src, values.astype(np.float64))
