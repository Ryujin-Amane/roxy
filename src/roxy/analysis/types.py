"""Typed data structures passed between the analysis stages.

Everything here is a plain dataclass holding NumPy arrays. The stages are pure
functions of these objects, which keeps the pipeline testable: you can build a
:class:`PitchTrack` by hand and assert on the scorer without touching audio.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np

ReferenceMode = Literal["self", "reference", "free"]

# --------------------------------------------------------------------------
# Recording
# --------------------------------------------------------------------------


@dataclass(slots=True)
class AudioBuffer:
    """Decoded, mono, resampled audio plus the measurements we take up front.

    These are the "is this recording even usable?" numbers. They feed the
    recording-quality advisory and, importantly, let the coach avoid blaming a
    singer's intonation for what is actually a bad microphone or a clipped take.
    """

    samples: np.ndarray  # float32, mono, range roughly [-1, 1]
    sample_rate: int
    duration: float

    rms_db: float = -120.0
    peak_db: float = -120.0
    dynamic_range_db: float = 0.0
    noise_floor_db: float = -120.0
    snr_db: float = 0.0
    clipping_ratio: float = 0.0
    silence_ratio: float = 1.0

    source_path: Path | None = None
    source_format: str = ""
    original_path: Path | None = None

    @property
    def n_samples(self) -> int:
        return int(self.samples.shape[0])

    @property
    def is_clipped(self) -> bool:
        return self.clipping_ratio > 0.005

    @property
    def is_quiet(self) -> bool:
        return self.rms_db < -34.0

    @property
    def is_noisy(self) -> bool:
        return self.snr_db < 12.0

    @property
    def is_usable(self) -> bool:
        return (
            not self.is_quiet
            and self.silence_ratio < 0.92
            and self.snr_db > 4.0
        )

    def to_sound(self):
        """Hand the buffer to Praat. Imported lazily to keep startup fast."""
        import parselmouth

        return parselmouth.Sound(self.samples.astype(np.float64), self.sample_rate)


# --------------------------------------------------------------------------
# Pitch
# --------------------------------------------------------------------------


@dataclass(slots=True)
class PitchTrack:
    """Fundamental-frequency contour, one value per analysis hop.

    ``hz`` and ``midi`` are NaN wherever the frame is unvoiced, so downstream
    code can simply use ``np.isnan`` as the voicing test.
    """

    times: np.ndarray
    hz: np.ndarray
    midi: np.ndarray
    strength: np.ndarray
    voiced: np.ndarray  # bool
    hop: float
    floor: float
    ceiling: float
    method: str = "ac"

    @property
    def voiced_ratio(self) -> float:
        if self.times.size == 0:
            return 0.0
        return float(np.count_nonzero(self.voiced) / self.times.size)

    @property
    def voiced_midi(self) -> np.ndarray:
        """Voiced MIDI values only, octave-glitch-repaired. May be empty."""
        if not self.voiced.any():
            return np.empty(0, dtype=np.float64)
        out = self.midi[self.voiced].astype(np.float64, copy=True)
        return repair_octave_jumps(out)

    @property
    def voiced_hz(self) -> np.ndarray:
        return self.hz[self.voiced]

    def time_mask(self, start: float, end: float) -> np.ndarray:
        return (self.times >= start) & (self.times < end)

    def slice(self, start: float, end: float) -> PitchTrack:
        mask = self.time_mask(start, end)
        return PitchTrack(
            times=self.times[mask],
            hz=self.hz[mask],
            midi=self.midi[mask],
            strength=self.strength[mask],
            voiced=self.voiced[mask],
            hop=self.hop,
            floor=self.floor,
            ceiling=self.ceiling,
            method=self.method,
        )

    def resample_to(self, times: np.ndarray) -> np.ndarray:
        """Nearest-neighbour lookup of the MIDI contour at arbitrary times."""
        if self.times.size == 0:
            return np.full(times.shape, np.nan)
        idx = np.clip(np.searchsorted(self.times, times), 0, self.times.size - 1)
        left = np.clip(idx - 1, 0, self.times.size - 1)
        pick = np.where(
            np.abs(self.times[idx] - times) <= np.abs(self.times[left] - times), idx, left
        )
        return self.midi[pick]


def repair_octave_jumps(midi: np.ndarray, *, window: int = 5) -> np.ndarray:
    """Undo isolated octave errors in a monophonic pitch contour.

    Autocorrelation trackers occasionally latch onto the second harmonic for a
    frame or two, producing a jump of almost exactly 12 semitones that snaps
    straight back. Left alone these poison every deviation statistic, so we
    average over a short window and snap back anything that deviates by an
    octave or more from the local median.
    """
    if midi.size < 3:
        return midi
    out = midi.astype(np.float64, copy=True)
    half = max(1, window // 2)
    for i in range(out.size):
        lo = max(0, i - half)
        hi = min(out.size, i + half + 1)
        local = np.median(out[lo:hi])
        diff = out[i] - local
        if abs(diff) > 7.5:
            candidate = out[i] - 12.0 * round(diff / 12.0)
            if abs(candidate - local) < abs(diff):
                out[i] = candidate
    return out


# --------------------------------------------------------------------------
# Notes
# --------------------------------------------------------------------------


@dataclass(slots=True)
class Vibrato:
    """Vibrato measured on a single sustained note."""

    rate_hz: float = 0.0
    extent_cents: float = 0.0
    regularity: float = 0.0  # 0..1, how periodic the modulation is
    present: bool = False
    unsteady: bool = False

    def describe(self) -> str:
        if not self.present:
            return "straight tone (no measurable vibrato)"
        quality = "even" if self.regularity >= 0.55 else "uneven"
        width = (
            "narrow" if self.extent_cents < 40
            else "wide" if self.extent_cents > 140
            else "well-sized"
        )
        return f"{self.rate_hz:.1f} Hz vibrato, {self.extent_cents:.0f} cents {width} ({quality})"


@dataclass(slots=True)
class Note:
    """One detected sung note (a run of frames holding a single scale degree)."""

    index: int
    start: float
    end: float
    midi: float  # robust centre of the note, fractional
    semitone: int  # nearest integer MIDI
    hz: float
    confidence: float = 0.0

    # Intonation inside the note
    deviation_cents: float = 0.0  # signed, note centre vs equal temperament
    drift_cents: float = 0.0  # end-start, +ve means it crept sharp
    stability_cents: float = 0.0  # std of the contour, how steady it was
    settled_cents: float = 0.0  # deviation once the attack transient passed
    attack_cents: float = 0.0  # deviation during the first 80 ms (scoop/flat entry)

    # Timing
    timing_offset_ms: float = 0.0  # vs the detected beat grid
    onset_strength: float = 0.0

    loudness_db: float = -60.0
    vibrato: Vibrato = field(default_factory=Vibrato)

    # Reference comparison (only in reference mode)
    reference_midi: float | None = None
    reference_error_cents: float | None = None

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def name(self) -> str:
        from ..util import midi_to_name

        return midi_to_name(self.semitone)

    @property
    def in_tune_50(self) -> bool:
        return abs(self.deviation_cents) <= 50.0

    @property
    def in_tune_25(self) -> bool:
        from ..util import midi_to_name  # noqa: F401  (keeps import local & cheap)

        return abs(self.deviation_cents) <= 25.0

    @property
    def is_sustained(self) -> bool:
        return self.duration >= 0.35

    def describe_position(self) -> str:
        from ..util import format_duration

        return f"{format_duration(self.start)}"


@dataclass(slots=True)
class Phrase:
    """A run of notes uninterrupted by a breath or a long silence."""

    index: int
    start: float
    end: float
    note_indices: list[int]
    breath_before: float = 0.0
    mean_loudness_db: float = -60.0
    loudness_slope_db: float = 0.0  # +ve means the phrase grew

    @property
    def duration(self) -> float:
        return self.end - self.start

    @property
    def note_count(self) -> int:
        return len(self.note_indices)


# --------------------------------------------------------------------------
# Supporting analyses
# --------------------------------------------------------------------------


@dataclass(slots=True)
class RhythmAnalysis:
    onset_times: np.ndarray
    onset_strength: np.ndarray
    tempo_bpm: float = 0.0
    tempo_confidence: float = 0.0
    beat_times: np.ndarray = field(default_factory=lambda: np.empty(0))
    beat_offset: float = 0.0
    tempo_stability: float = 0.0  # 0..1
    onset_regularity: float = 0.0  # 0..1
    timing_deviation_ms: float = 0.0
    timing_consistency_ms: float = 0.0
    rush_ratio: float = 0.0  # >0 means ahead of the beat on average
    worst_rushed: list[tuple[float, float]] = field(default_factory=list)
    worst_dragged: list[tuple[float, float]] = field(default_factory=list)

    @property
    def has_tempo(self) -> bool:
        return self.tempo_bpm > 0 and self.tempo_confidence > 0.15


@dataclass(slots=True)
class Scale:
    name: str
    tonic: int  # pitch class, 0 = C
    mode: str  # "major" | "minor" | ...
    pitch_classes: frozenset[int]
    relative_strength: float = 0.0

    def contains(self, midi: float) -> bool:
        if midi is None or np.isnan(midi):
            return False
        return int(round(midi)) % 12 in self.pitch_classes


@dataclass(slots=True)
class TonalityAnalysis:
    chroma: np.ndarray
    key_name: str = "unknown"
    tonic: int = 0
    mode: str = "unknown"
    key_confidence: float = 0.0
    scale: Scale | None = None
    scale_conformance: float = 0.0  # fraction of sung time on in-scale degrees
    off_scale_notes: list[tuple[float, int]] = field(default_factory=list)
    flat_degrees: dict[int, float] = field(default_factory=dict)  # pc -> mean cents

    @property
    def has_key(self) -> bool:
        return self.scale is not None and self.key_confidence > 0.12


@dataclass(slots=True)
class TimbreAnalysis:
    hnr_db: float = 0.0
    jitter_percent: float = 0.0
    shimmer_percent: float = 0.0
    h1_h2_db: float = 0.0  # positive = breathier
    spectral_centroid_hz: float = 0.0
    spectral_tilt: float = 0.0
    breathiness: float = 0.0  # 0..1 derived
    nasality: float = 0.0  # 0..1 derived
    roughness: float = 0.0  # 0..1 derived
    tension: float = 0.0  # 0..1 derived
    voice_type: str = "unknown"
    measured: bool = False


@dataclass(slots=True)
class DynamicsAnalysis:
    mean_db: float = -60.0
    min_db: float = -60.0
    max_db: float = -60.0
    range_db: float = 0.0
    p10_db: float = -60.0
    p90_db: float = -60.0
    phrase_range_db: float = 0.0
    variation: float = 0.0  # 0..1
    monotone: bool = False
    clipping: bool = False


@dataclass(slots=True)
class VoiceRange:
    low_midi: float = 0.0
    high_midi: float = 0.0
    tessitura_low: float = 0.0
    tessitura_high: float = 0.0

    @property
    def span_semitones(self) -> float:
        return max(0.0, self.high_midi - self.low_midi)

    @property
    def low_name(self) -> str:
        from ..util import midi_to_name

        return midi_to_name(self.low_midi)

    @property
    def high_name(self) -> str:
        from ..util import midi_to_name

        return midi_to_name(self.high_midi)

    def describe(self) -> str:
        if self.span_semitones <= 0:
            return "not measurable"
        return (
            f"{self.low_name}–{self.high_name} "
            f"({self.span_semitones:.0f} semitones, about "
            f"{self.span_semitones / 12:.1f} octaves)"
        )


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------


@dataclass(slots=True)
class DimensionScore:
    """A single graded dimension, 0-100, with the evidence behind it."""

    key: str
    label: str
    score: float
    weight: float = 1.0
    summary: str = ""
    evidence: dict[str, Any] = field(default_factory=dict)
    measured: bool = True

    @property
    def grade(self) -> str:
        from ..util import grade_letter

        return grade_letter(self.score)


@dataclass(slots=True)
class SoundReport:
    """The full set of dimension scores for one take."""

    dimensions: list[DimensionScore] = field(default_factory=list)
    overall: float = 0.0
    confidence: float = 0.0  # how much evidence the score rests on, 0..1

    def get(self, key: str) -> DimensionScore | None:
        for dim in self.dimensions:
            if dim.key == key:
                return dim
        return None

    def sorted_dimensions(self) -> list[DimensionScore]:
        return sorted(self.dimensions, key=lambda d: (-d.weight, d.key))

    def by_score(self) -> list[DimensionScore]:
        return sorted(self.dimensions, key=lambda d: d.score)

    @property
    def strongest(self) -> DimensionScore | None:
        measured = [d for d in self.dimensions if d.measured]
        return max(measured, key=lambda d: d.score) if measured else None

    @property
    def weakest(self) -> DimensionScore | None:
        measured = [d for d in self.dimensions if d.measured]
        return min(measured, key=lambda d: d.score) if measured else None

    @property
    def grade(self) -> str:
        from ..util import grade_letter

        return grade_letter(self.overall)


@dataclass(slots=True)
class TimingIssue:
    at: float
    kind: str  # "rushed" | "dragged" | "hesitation"
    magnitude_ms: float
    detail: str = ""


@dataclass(slots=True)
class IntonationIssue:
    at: float
    kind: str  # "flat" | "sharp" | "unstable" | "scoop" | "off_scale"
    magnitude_cents: float
    note_name: str = ""
    detail: str = ""


@dataclass(slots=True)
class RecordingQuality:
    """Advisories about the capture, which the report never blames on singing."""

    warnings: list[str] = field(default_factory=list)
    positives: list[str] = field(default_factory=list)
    snr_db: float = 0.0
    clipping: bool = False

    @property
    def is_compromised(self) -> bool:
        return bool(self.warnings)


@dataclass(slots=True)
class ArticulationAnalysis:
    """Diction, syllable clarity, vowel steadiness and slowdown cues."""

    consonant_clarity: float = 0.0  # 0..1 (higher = crisper attacks / enunciation)
    vowel_stability: float = 0.0  # 0..1 (steady pitch & formant hold on sustained vowels)
    scoop_ratio: float = 0.0  # fraction of notes that scoop/slide into pitch
    slurred_transitions: int = 0  # count of smeared/unclear note entries
    slowdown_segments: list[tuple[float, float, float]] = field(
        default_factory=list
    )  # (start_s, end_s, pct_slower)
    slur_timestamps: list[float] = field(default_factory=list)
    measured: bool = False


@dataclass(slots=True)
class AlignmentResult:
    """Summary of DTW alignment against a user-supplied reference recording."""

    transposition_semitones: float = 0.0
    mean_abs_error_cents: float = 0.0
    in_tune_ratio_50: float = 0.0
    timing_lag_ms: float = 0.0
    matched_frames: int = 0
    aligned_ref_midi: np.ndarray = field(default_factory=lambda: np.empty(0))
    slow_regions: list[tuple[float, float, float]] = field(default_factory=list)


@dataclass(slots=True)
class AnalysisResult:
    """Everything the pipeline produces for one performance."""

    mode: ReferenceMode
    audio: AudioBuffer
    pitch: PitchTrack
    notes: list[Note] = field(default_factory=list)
    phrases: list[Phrase] = field(default_factory=list)
    rhythm: RhythmAnalysis | None = None
    tonality: TonalityAnalysis | None = None
    timbre: TimbreAnalysis | None = None
    dynamics: DynamicsAnalysis | None = None
    voice_range: VoiceRange | None = None
    articulation: ArticulationAnalysis | None = None
    alignment: AlignmentResult | None = None
    score: SoundReport | None = None
    quality: RecordingQuality | None = None

    intonation_issues: list[IntonationIssue] = field(default_factory=list)
    timing_issues: list[TimingIssue] = field(default_factory=list)

    # Provenance
    song_title: str = ""
    song_artist: str = ""
    reference_label: str = ""
    reference_available: bool = False

    elapsed_seconds: float = 0.0
    warnings: list[str] = field(default_factory=list)
    plot_png: bytes | None = None

    @property
    def duration(self) -> float:
        return self.audio.duration

    @property
    def note_count(self) -> int:
        return len(self.notes)

    @property
    def has_reference(self) -> bool:
        return self.reference_available and any(
            n.reference_error_cents is not None for n in self.notes
        )

    def summary_line(self) -> str:
        from ..util import grade_word

        parts = [f"{self.score.overall:.0f}/100" if self.score else "unscored"]
        if self.score:
            parts.append(grade_word(self.score.overall))
        if self.tonality and self.tonality.has_key:
            parts.append(self.tonality.key_name)
        return " · ".join(parts)


def empty_pitch_track(hop: float = 0.01, floor: float = 65.0, ceiling: float = 1100.0) -> PitchTrack:
    empty = np.empty(0, dtype=np.float64)
    return PitchTrack(
        times=empty,
        hz=empty,
        midi=empty,
        strength=empty,
        voiced=np.empty(0, dtype=bool),
        hop=hop,
        floor=floor,
        ceiling=ceiling,
    )
