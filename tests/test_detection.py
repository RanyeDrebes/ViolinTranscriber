from __future__ import annotations

import numpy as np
import pytest
import soundfile as sf

from app.detection.models import PitchCandidate, PitchFrame
from app.detection.note_segmentation import segment_melody
from app.detection.onset_detection import detect_onsets
from app.detection.pipeline import detect_notes
from app.detection.pitch_detection import analyze_pitch_frames
from app.detection.tempo_detection import estimate_tempo


def _two_note_tone(sample_rate: int = 16_000, note_seconds: float = 0.7) -> np.ndarray:
    time_axis = np.arange(round(sample_rate * note_seconds * 2), dtype=np.float64) / sample_rate
    split = round(sample_rate * note_seconds)
    signal = np.empty(len(time_axis), dtype=np.float32)
    signal[:split] = 0.5 * np.sin(2.0 * np.pi * 440.0 * time_axis[:split])
    signal[split:] = 0.5 * np.sin(2.0 * np.pi * 523.251 * time_axis[split:])
    return signal


def test_pitch_pipeline_detects_pitch_change_and_segments_notes(tmp_path):
    sample_rate = 16_000
    source = _two_note_tone(sample_rate)
    path = tmp_path / "two-notes.wav"
    sf.write(path, source, sample_rate, subtype="FLOAT")

    result = detect_notes(path)

    assert result.source_path == path.resolve()
    assert result.candidates
    notes = result.candidates[0].notes
    assert [note.note_name for note in notes[:2]] == ["A4", "C5"]
    assert notes[0].start_seconds < 0.08
    assert abs(notes[1].start_seconds - 0.7) < 0.08
    assert all(0.0 <= note.confidence <= 1.0 for note in notes)


def test_pitch_detection_keeps_a_lower_octave_as_the_fundamental():
    sample_rate = 16_000
    time_axis = np.arange(sample_rate, dtype=np.float64) / sample_rate
    signal = 0.5 * np.sin(2.0 * np.pi * 220.0 * time_axis)

    frames = analyze_pitch_frames(signal, sample_rate)

    assert frames[len(frames) // 2].candidates[0].midi_note == 57


def test_polyphonic_mix_exposes_separate_upper_melody_candidate(tmp_path):
    sample_rate = 16_000
    seconds_per_note = 0.6
    pitches = (69, 72, 71, 74)
    lead = np.zeros(round(len(pitches) * seconds_per_note * sample_rate), dtype=np.float64)
    for index, midi in enumerate(pitches):
        start = round(index * seconds_per_note * sample_rate)
        end = round((index + 1) * seconds_per_note * sample_rate)
        local_time = np.arange(end - start) / sample_rate
        envelope = np.minimum(1.0, local_time / 0.025) * np.minimum(
            1.0, (seconds_per_note - local_time) / 0.04,
        )
        frequency = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        lead[start:end] = 0.18 * envelope * np.sin(2.0 * np.pi * frequency * local_time)
    time_axis = np.arange(len(lead)) / sample_rate
    bass = 0.4 * np.sin(2.0 * np.pi * 196.0 * time_axis)
    source = tmp_path / "lead-with-bass.wav"
    sf.write(source, (lead + bass).astype(np.float32), sample_rate, subtype="FLOAT")

    result = detect_notes(source)

    upper = next(candidate for candidate in result.candidates if candidate.label.startswith("Oberstimme"))
    assert [note.midi_note for note in upper.notes] == list(pitches)
    assert all(abs(note.start_seconds - index * seconds_per_note) < 0.1
               for index, note in enumerate(upper.notes))
    assert result.candidates[0].label == "Dominante Linie (bereinigt)"


def test_moving_melody_candidate_discounts_held_chord_tones(tmp_path):
    sample_rate = 16_000
    seconds_per_note = 0.6
    pitches = (69, 72, 71, 74, 76, 74, 72, 71)
    length = round(len(pitches) * seconds_per_note * sample_rate)
    time_axis = np.arange(length) / sample_rate
    lead = np.zeros(length, dtype=np.float64)
    for index, midi in enumerate(pitches):
        start = round(index * seconds_per_note * sample_rate)
        end = round((index + 1) * seconds_per_note * sample_rate)
        local_time = np.arange(end - start) / sample_rate
        envelope = np.minimum(1.0, local_time / 0.025) * np.minimum(
            1.0, (seconds_per_note - local_time) / 0.04,
        )
        frequency = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        lead[start:end] = 0.18 * envelope * np.sin(2.0 * np.pi * frequency * local_time)
    chord = np.zeros(length, dtype=np.float64)
    for start, end, frequencies in (
        (0, length // 2, (130.8128, 261.6256, 329.6276, 391.9954)),
        (length // 2, length, (146.8324, 293.6648, 369.9944, 440.0)),
    ):
        chord[start:end] = sum(
            amplitude * np.sin(2.0 * np.pi * frequency * time_axis[start:end])
            for amplitude, frequency in zip((0.30, 0.30, 0.26, 0.24), frequencies, strict=True)
        )
    source = tmp_path / "lead-with-held-chord.wav"
    sf.write(source, (lead + chord).astype(np.float32), sample_rate, subtype="FLOAT")

    result = detect_notes(source)

    moving = next(candidate for candidate in result.candidates
                  if candidate.label.startswith("Bewegte Oberstimme"))
    assert [note.midi_note for note in moving.notes] == list(pitches)
    assert all(abs(note.start_seconds - index * seconds_per_note) < 0.1
               for index, note in enumerate(moving.notes))
    # Keep the unweighted register path as a separate review option: a
    # sustained melody must not be silently suppressed by this heuristic.
    held = next(candidate for candidate in result.candidates
                if candidate.label.startswith("Oberstimme"))
    assert {note.midi_note for note in held.notes} == {67, 69}


def test_repeated_pitch_can_be_split_by_onset():
    frames = tuple(
        PitchFrame(
            time_seconds=index * 0.05,
            rms=0.2,
            candidates=(PitchCandidate(69, 1.0, 0.99, 0.8),),
        )
        for index in range(20)
    )

    notes = segment_melody(frames, (69,) * len(frames), (0.0, 0.5), 1.0, 120.0)

    assert [note.note_name for note in notes] == ["A4", "A4"]
    assert abs(notes[1].start_seconds - 0.5) < 0.08


def test_onsets_and_tempo_from_regular_clicks():
    sample_rate = 8000
    signal = np.zeros(sample_rate * 4, dtype=np.float32)
    for onset in np.arange(0.0, 4.0, 0.5):
        start = round(onset * sample_rate)
        count = min(128, len(signal) - start)
        sample = np.arange(count)
        signal[start : start + count] = (
            0.8 * np.exp(-sample / 24.0) * np.sin(2.0 * np.pi * 1000.0 * sample / sample_rate)
        )

    onsets = detect_onsets(signal, sample_rate)
    tempo = estimate_tempo(onsets, 4.0)

    assert len(onsets.onset_times) >= 7
    assert tempo.bpm is not None
    assert abs(tempo.bpm - 120.0) < 8.0
    assert tempo.beat_times


def test_short_input_does_not_get_a_confident_tempo_guess():
    sample_rate = 8000
    signal = np.zeros(sample_rate, dtype=np.float32)
    signal[:128] = np.sin(2.0 * np.pi * 1000.0 * np.arange(128) / sample_rate)
    tempo = estimate_tempo(detect_onsets(signal, sample_rate), 1.0)

    assert tempo.bpm is None
    assert tempo.meter_suggestion is None


def test_pitch_detection_can_be_cancelled():
    with pytest.raises(InterruptedError, match="abgebrochen"):
        analyze_pitch_frames(np.ones(4096, dtype=np.float32), 8000, cancelled=lambda: True)
