"""Short diagnostic events for separating a foreground line from accompaniment."""

import numpy as np
import pytest
import soundfile as sf

from app.arrangement.violin_fingering import MAX_POSITION, optimize_fingering
from app.detection import dettato_match
from app.detection.dettato_match import DettatoEvent
from app.detection.lead_melody import lead_candidates
from app.detection.pipeline import detect_notes
from app.models.note_sequence import NoteSequence


def _event(pitch, start, end, confidence=0.93):
    return DettatoEvent(start, end, pitch, confidence, False)


def test_lead_crosses_chord_and_keeps_repeated_attacks_and_rests():
    lead = (_event(70, 0.1, 0.42), _event(69, 0.4, 0.67), _event(69, 0.70, 1.0))
    chord = (_event(43, 0.0, 1.0, 0.99), _event(81, 0.05, 0.96, 0.91))
    evidence = (*chord, *lead, _event(80, 0.405, 0.485, 0.5), _event(77, 1.1, 1.4, 0.20))
    samples = np.zeros(24000)
    lines = lead_candidates(evidence, samples, 1.5, 120)
    assert lines == lead_candidates(tuple(reversed(evidence)), samples, 1.5, 120)
    assert [n.midi_note for n in lines[0].notes] == [70, 69, 69]
    assert [(n.start_seconds, n.end_seconds) for n in lines[0].notes] == [
        (0.1, 0.4), (0.4, 0.67), (0.7, 1.0),
    ]


def test_lead_preserves_a_sustained_solo_note_over_short_accompaniment_hits():
    lead = _event(70, 0.0, 1.2)
    backing = tuple(_event(43, i / 5, i / 5 + 0.08, 0.90) for i in range(6))
    lines = lead_candidates((lead, *backing), np.zeros(20000), 1.2, None)
    assert len(lines[0].notes) == 1
    assert lines[0].notes[0].midi_note == 70
    assert lines[0].notes[0].end_seconds == 1.2


def test_long_lead_survives_repeated_midrange_backing_attacks():
    held = _event(76, 0, 3.8, 0.95)
    repeated = tuple(_event(60, i / 4, i / 4 + 0.16, 0.85) for i in range(15))
    lines = lead_candidates((held, *repeated), np.zeros(64000), 4, 120)
    assert [(n.midi_note, n.duration_seconds) for n in lines[0].notes] == [(76, 3.8)]
    assert any(len(line.notes) == len(repeated) for line in lines[1:])


def test_quieter_repeated_attacks_over_louder_sustained_bass():
    # Rounded evidence from the local two-frequency CPU diagnostic.
    bass = _event(42, 0.37, 3.51, 0.99)
    attacks = tuple(_event(69, start, end, 0.99) for start, end in (
        (0.42, 1.30), (1.60, 2.39), (2.65, 3.53),
    ))
    t = np.arange(64000) / 16000
    samples = 0.35 * np.sin(2 * np.pi * 92.5 * t) + 0.20 * np.sin(2 * np.pi * 440 * t)
    lead = lead_candidates((bass, *attacks), samples, 4, None)[0]
    assert [n.midi_note for n in lead.notes] == [69, 69, 69]


def test_register_alternatives_and_spectral_support_for_inner_voice():
    # A stationary calibration tone with two simultaneous model hypotheses.
    t = np.arange(16000) / 16000
    samples = np.sin(2 * np.pi * 440 * t)
    lines = lead_candidates((_event(69, 0, 1), _event(77, 0, 1)), samples, 1, None)
    assert lines[0].notes[0].midi_note == 69
    assert any(line.notes[0].midi_note == 77 for line in lines)


def test_lead_pipeline_runs_before_candidate_selection_and_keeps_source(monkeypatch, tmp_path):
    source = tmp_path / "stem.wav"
    sf.write(source, np.zeros(22050), 22050)
    evidence = (_event(54, 0, 0.42), _event(50, 0.5, 1.05))
    calls = []

    def predict(path, directory, **callbacks):
        calls.append((path, directory))
        return evidence, "cpu", np.zeros(16000, dtype=np.float32)

    monkeypatch.setattr(dettato_match, "transcribe_dettato", predict)
    phases = []
    result = detect_notes(source, lead_weights=tmp_path, progress=lambda f, label: phases.append(f))
    assert calls == [(source.resolve(), tmp_path)]
    assert result.sample_rate == 22050 and result.duration_seconds == 1.0
    assert phases == sorted(phases) and phases[-1] == 1.0
    violin, original = result.candidates[:2]
    assert "Geige" in violin.label
    assert [n.midi_note for n in original.notes] == [54, 50]
    assert [n.midi_note for n in violin.notes] == [66, 62]
    assert violin.notes[-1].end_seconds == original.notes[-1].end_seconds == 1.0
    sequence = NoteSequence.from_candidate(source, result.sample_rate, result.duration_seconds, violin)
    result = optimize_fingering(sequence, maximum_position=MAX_POSITION)
    assert result.paths and not result.unplayable_note_ids
    assert all(assignment.option for assignment in result.paths[0].assignments)


def test_ambitus_too_wide_for_a_single_octave_shift_preserves_pitches():
    evidence = (_event(40, 0, 0.4), _event(95, 1.3, 1.9))
    line = lead_candidates(evidence, np.zeros(32000), 2, None)[0]
    assert [n.midi_note for n in line.notes] == [40, 95]
    assert "Original" in line.label


def test_lead_respects_cancellation_and_empty_model_output():
    assert not lead_candidates((), np.zeros(16000), 1, 90)
    with pytest.raises(InterruptedError):
        lead_candidates((_event(69, 0, 0.5),), np.zeros(16000), 1, 90, cancelled=lambda: True)
