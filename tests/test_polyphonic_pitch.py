"""Synthetic dense-mix checks for independent melodic pitch evidence."""

from __future__ import annotations

import numpy as np

from app.detection.pitch_detection import analyze_pitch_frames, trace_register_sequence


def test_quieter_melody_remains_available_above_sustained_bass_and_can_rest():
    sample_rate = 16_000
    seconds = 3.5
    time_axis = np.arange(round(seconds * sample_rate)) / sample_rate
    # A sustained two-partial bass is louder than the lead. The lead has a
    # near-sine spectrum, which a geometric-mean harmonic product suppresses.
    bass = 0.52 * np.sin(2 * np.pi * 196 * time_axis)
    bass += 0.18 * np.sin(2 * np.pi * 392 * time_axis)
    lead = np.zeros_like(bass)
    for second, midi in enumerate((69, 71, 72)):
        local_time = np.arange(sample_rate) / sample_rate
        frequency = 440.0 * 2.0 ** ((midi - 69) / 12.0)
        envelope = np.minimum(1.0, local_time / 0.025) * np.minimum(1.0, (1.0 - local_time) / 0.04)
        lead[second * sample_rate : (second + 1) * sample_rate] = (
            0.20 * envelope * (
                np.sin(2 * np.pi * frequency * local_time)
                + 0.25 * np.sin(4 * np.pi * frequency * local_time)
            )
        )

    frames = analyze_pitch_frames((bass + lead).astype(np.float32), sample_rate, hop_size=1024)
    for second, midi in ((0.3, 69), (1.3, 71), (2.3, 72)):
        frame = frames[round(second * sample_rate / 1024)]
        assert midi in {candidate.midi_note for candidate in frame.candidates[:5]}

    first = trace_register_sequence(frames, 68, 84)
    second = trace_register_sequence(frames, 68, 84)
    assert first == second and first is not None
    sequence, _score = first
    assert [sequence[round(second * sample_rate / 1024)] for second in (0.3, 1.3, 2.3)] == [69, 71, 72]
    assert sequence[round(3.2 * sample_rate / 1024)] is None
