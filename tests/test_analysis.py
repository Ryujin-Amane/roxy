"""Unit tests for pitch, segmentation, tonality, rhythm, and alignment."""

from __future__ import annotations

import numpy as np

from roxy.analysis.alignment import align_to_reference
from roxy.analysis.notes import group_phrases, segment_notes
from roxy.analysis.pitch import track_pitch
from roxy.analysis.rhythm import analyse_rhythm
from roxy.analysis.tonality import analyse_tonality
from roxy.analysis.types import AudioBuffer
from roxy.util import cents_between, hz_to_midi, midi_to_hz, midi_to_name

from .conftest import synthesise_melody


def test_music_math_roundtrip() -> None:
    assert abs(hz_to_midi(440.0) - 69.0) < 1e-6
    assert abs(midi_to_hz(60.0) - 261.625565) < 1e-3
    assert midi_to_name(69.0) == "A4"
    assert abs(cents_between(440.0 * 2 ** (50 / 1200), 440.0) - 50.0) < 0.1


def test_pitch_tracking_praat_and_numpy(c_major_buffer: AudioBuffer) -> None:
    for method in ("ac", "numpy"):
        track = track_pitch(c_major_buffer, method=method)
        assert track.voiced_ratio > 0.6
        med_midi = float(np.median(track.voiced_midi))
        assert 59.0 <= med_midi <= 69.5


def test_note_segmentation_and_tonality(c_major_buffer: AudioBuffer) -> None:
    track = track_pitch(c_major_buffer, method="ac")
    notes = segment_notes(track, c_major_buffer)
    assert len(notes) >= 4
    phrases = group_phrases(notes, c_major_buffer)
    assert len(phrases) >= 1

    tonality = analyse_tonality(notes, track)
    assert tonality.has_key
    assert tonality.scale_conformance >= 0.85


def test_rhythm_estimates_pulse(c_major_buffer: AudioBuffer) -> None:
    track = track_pitch(c_major_buffer, method="ac")
    notes = segment_notes(track, c_major_buffer)
    rhythm = analyse_rhythm(c_major_buffer, notes, pitch=track)
    assert rhythm.onset_times.size >= 3
    assert rhythm.tempo_bpm > 0


def test_alignment_handles_octave_transposition() -> None:
    melody_high = [(523.25, 0.5), (659.25, 0.5), (783.99, 0.5), (880.0, 0.5)]
    melody_low = [(261.63, 0.5), (329.63, 0.5), (392.00, 0.5), (440.00, 0.5)]

    s_ref = synthesise_melody(melody_high)
    s_usr = synthesise_melody(melody_low)
    b_ref = AudioBuffer(samples=s_ref, sample_rate=22050, duration=s_ref.size / 22050.0)
    b_usr = AudioBuffer(samples=s_usr, sample_rate=22050, duration=s_usr.size / 22050.0)

    p_ref = track_pitch(b_ref)
    p_usr = track_pitch(b_usr)
    notes_usr = segment_notes(p_usr, b_usr)

    aligned = align_to_reference(p_usr, p_ref, notes_usr)
    assert aligned.matched_frames >= 10
    assert abs(aligned.transposition_semitones - (-12.0)) <= 1.0
    assert aligned.mean_abs_error_cents < 35.0
