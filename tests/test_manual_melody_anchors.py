"""User-edited melody notes are authoritative during optional AI cleanup."""

from __future__ import annotations

import os
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import soundfile as sf

from app.detection import basic_pitch_match, dettato_match
from app.detection.manual_anchors import preserve_manual_anchors
from app.models.note_sequence import NoteEvent, NoteSequence


def _sequence(tmp_path) -> NoteSequence:
    source = tmp_path / "exercise.wav"
    sf.write(source, np.zeros(24_000, dtype=np.float32), 8000)
    return NoteSequence(
        source, 8000, 3.0,
        (
            NoteEvent("first", 60, 0.0, 0.5, confidence=0.9),
            NoteEvent("anchor", 72, 0.5, 1.0, confidence=0.1, is_manual=True),
            NoteEvent("last", 64, 1.0, 1.5, confidence=0.3),
        ),
    )


def test_model_timing_is_clipped_around_unchanged_manual_anchor(tmp_path):
    sequence = _sequence(tmp_path)
    accepted = {
        0: NoteEvent("first", 60, 0.1, 0.8, confidence=0.9),
        2: NoteEvent("last", 64, 0.8, 1.4, confidence=0.9),
    }
    kept = preserve_manual_anchors(sequence, accepted, minimum_duration_seconds=0.12)
    assert tuple(index for index, _note in kept) == (0, 1, 2)
    assert kept[0][1].end_seconds == 0.5
    assert kept[1][1] is sequence.events[1]
    assert kept[2][1].start_seconds == 1.0
    NoteSequence(sequence.source_path, sequence.sample_rate, sequence.duration_seconds,
                 tuple(note for _index, note in kept))


def test_dettato_insertions_are_only_suggested_when_confident_and_in_a_gap():
    arranged = (
        NoteEvent("first", 60, 0.0, 0.5),
        NoteEvent("last", 64, 1.0, 1.5),
    )
    evidence = (
        dettato_match.DettatoEvent(0.55, 0.85, 62, 0.91, True),
        dettato_match.DettatoEvent(0.20, 0.35, 67, 0.94, True),
        dettato_match.DettatoEvent(0.55, 0.85, 65, 0.72, True),
        dettato_match.DettatoEvent(0.55, 0.85, 21, 0.96, True),
        dettato_match.DettatoEvent(0.55, 0.85, 62, 0.99, False),
    )

    suggestions = dettato_match._suggest_insertions(
        evidence, arranged, duration_seconds=2.0, minimum_duration_seconds=0.12,
    )

    assert suggestions == (evidence[0],)


def test_basic_pitch_keeps_manual_note_despite_conflicting_model_pitch(tmp_path, monkeypatch):
    sequence = _sequence(tmp_path)
    monkeypatch.setattr(
        basic_pitch_match, "_run_onnx",
        lambda *_args, **_kwargs: (np.empty((0,)), np.empty((0,)), np.empty((0,)), "CPU"),
    )
    monkeypatch.setattr(
        basic_pitch_match, "_decode_violin_events",
        lambda *_args: (
            basic_pitch_match.BasicPitchEvent(0.0, 0.5, 60, 0.95),
            basic_pitch_match.BasicPitchEvent(0.5, 1.0, 73, 0.98),
        ),
    )
    result = basic_pitch_match.match_sequence_with_basic_pitch(sequence, tmp_path / "unused.onnx")
    assert result.source_indices == (0, 1)
    assert tuple(note.note_id for note in result.sequence.events) == ("first", "anchor")
    assert result.sequence.events[1] is sequence.events[1]
    assert result.sequence.events[1].midi_note == 72
    assert result.sequence.events[1].start_seconds == 0.5
    assert result.sequence.events[1].end_seconds == 1.0
    assert result.kept_unconfirmed_notes == 1


def test_dettato_keeps_manual_note_when_model_misses_it(tmp_path, monkeypatch):
    sequence = _sequence(tmp_path)
    torch = ModuleType("torch")
    torch.cuda = SimpleNamespace(is_available=lambda: False)
    torch.backends = SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False))
    package = ModuleType("dettato")
    package.__path__ = []
    audio = ModuleType("dettato.audio")
    audio.load = lambda _path: SimpleNamespace(at=lambda _rate: object())
    transcriber = ModuleType("dettato.transcriber")
    transcriber.Transcriber = SimpleNamespace(from_pretrained=lambda _device: object())
    evidence = ModuleType("dettato.evidence")

    class Repairer:
        @classmethod
        def from_pretrained(cls, _device):
            return cls()

        def __call__(self, _transcriber, _audio):
            return (
                {
                    "onset": [0.0, 0.5], "offset": [0.5, 1.0],
                    "pitch": [60, 73], "score": [0.95, 0.99],
                },
                None,
                {},
            )

    evidence.EvidenceRepairer = Repairer
    for name, module in (
        ("torch", torch), ("dettato", package), ("dettato.audio", audio),
        ("dettato.transcriber", transcriber), ("dettato.evidence", evidence),
    ):
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("DETTATO_WEIGHTS", "before-test")

    result = dettato_match.match_sequence_with_dettato(
        sequence, tmp_path / "unused-weights", minimum_duration_seconds=0.12,
    )
    assert os.environ["DETTATO_WEIGHTS"] == "before-test"
    assert result.source_indices == (0, 1)
    assert tuple(note.note_id for note in result.sequence.events) == ("first", "anchor")
    assert result.sequence.events[1] is sequence.events[1]
    assert result.sequence.events[1].midi_note == 72
    assert result.matched_notes == 1
    assert result.kept_unconfirmed_notes == 1
    assert result.candidate.score == 1 / 3


def test_dettato_melody_corrects_only_supported_unambiguous_inner_notes(tmp_path):
    sequence = NoteSequence(tmp_path / "guide.wav", 16000, 2.0, (
        NoteEvent("a", 68, 0.0, 0.5, is_manual=True),
        NoteEvent("b", 56, 0.5, 1.0),
        NoteEvent("c", 72, 1.0, 1.5),
    ))
    lead = dettato_match.DettatoEvent(0.5, 1.0, 70, 0.97, False)
    bass = dettato_match.DettatoEvent(0.5, 1.0, 55, 0.99, False)
    conflict = dettato_match.DettatoEvent(0.5, 1.0, 71, 0.96, False)
    last = dettato_match.DettatoEvent(1.0, 1.5, 72, 0.97, False)
    fixed = [(2, last, 72, 0.95)]
    result = dettato_match._follow_melody(sequence, (bass, lead, last), fixed, 0.12, None)
    assert [(i, pitch) for i, _, pitch, _ in result] == [(1, 70), (2, 72)]
    assert dettato_match._follow_melody(sequence, (lead, conflict, last), fixed, 0.12, None) == fixed
    assert dettato_match._follow_melody(sequence, (bass, last), fixed, 0.12, None) == fixed
    assert dettato_match._follow_melody(sequence, (lead,), [], 0.12, None) == []
