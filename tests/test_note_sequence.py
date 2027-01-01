from __future__ import annotations

import os
from dataclasses import dataclass

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QPointF, Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QApplication

from app.audio.loader import load_audio_summary
from app.detection.models import DetectedNote, MelodyCandidate
from app.models.note_sequence import NoteEvent, NoteSequence
from app.ui.note_editor_page import NoteEditorPage


@dataclass
class _MouseEvent:
    point: QPointF
    mouse_button: Qt.MouseButton = Qt.MouseButton.LeftButton

    def position(self) -> QPointF:
        return self.point

    def button(self) -> Qt.MouseButton:
        return self.mouse_button


def _sequence(duration: float = 3.0) -> NoteSequence:
    first = NoteEvent.create(69, 0.5, 1.0, confidence=0.9)
    second = NoteEvent.create(69, 1.0, 1.5, confidence=0.8)
    third = NoteEvent.create(72, 1.8, 2.2, confidence=0.7)
    return NoteSequence(
        source_path="fixture.wav",
        sample_rate=8000,
        duration_seconds=duration,
        events=(first, second, third),
    )


def test_note_sequence_edits_keep_model_independent_from_widgets():
    original = _sequence()
    first = original.events[0]
    updated = original.update_note(first.note_id, midi_note=70, start_seconds=0.4, end_seconds=0.9)

    assert original.events[0].midi_note == 69
    assert updated.events[0].midi_note == 70
    assert updated.events[0].is_manual
    assert updated.revision == original.revision + 1

    added = updated.add_note(65, 2.4, 0.3)
    manual = next(note for note in added.events if note.note_id not in {event.note_id for event in updated.events})
    assert manual.note_name == "F4"
    assert manual.is_manual
    assert added.delete_notes({manual.note_id}).events == updated.events


def test_insertion_and_note_extension_ripple_later_notes():
    original = NoteSequence(
        source_path="fixture.wav",
        sample_rate=8000,
        duration_seconds=5.0,
        events=(
            NoteEvent.create(69, 0.5, 1.0),
            NoteEvent.create(72, 1.5, 2.0),
        ),
    )
    first, later = original.events
    inserted = original.add_note(70, 1.0, 0.25)
    inserted_later = inserted.get(later.note_id)
    assert (inserted_later.start_seconds, inserted_later.end_seconds) == (1.75, 2.25)

    extended = original.update_note(first.note_id, end_seconds=1.5)
    extended_later = extended.get(later.note_id)
    assert (extended_later.start_seconds, extended_later.end_seconds) == (2.0, 2.5)


def test_split_then_merge_restores_same_pitch_note_span():
    original = _sequence()
    first = original.events[0]
    split = original.split_note(first.note_id, 0.75)
    left = next(note for note in split.events if note.note_id == first.note_id)
    right = next(note for note in split.events if note.start_seconds == 0.75)

    assert left.end_seconds == right.start_seconds == 0.75
    merged = split.merge_notes({left.note_id, right.note_id})
    restored = merged.get(first.note_id)
    assert restored.start_seconds == first.start_seconds
    assert restored.end_seconds == first.end_seconds
    assert len(merged.events) == len(original.events)


def test_sequence_rejects_overlaps_and_invalid_split():
    original = _sequence()
    with pytest.raises(ValueError, match="überlappen"):
        original.move_note(original.events[0].note_id, 0.2)
    with pytest.raises(ValueError, match="Teilungspunkt"):
        original.split_note(original.events[0].note_id, 0.52)


def test_paste_events_duplicates_a_group_and_preserves_relative_spacing():
    original = NoteSequence(
        source_path="fixture.wav",
        sample_rate=8000,
        duration_seconds=5.0,
        events=(
            NoteEvent.create(69, 0.5, 0.8, confidence=0.9),
            NoteEvent.create(72, 1.0, 1.2, confidence=0.8),
        ),
    )
    pasted = original.paste_events(original.events, 1.2)
    copies = pasted.events[2:]
    assert [(event.start_seconds, event.end_seconds) for event in copies] == [
        (1.2, 1.5), (1.7, 1.9),
    ]
    assert all(event.is_manual for event in copies)
    assert all(event.note_id not in {source.note_id for source in original.events} for event in copies)
    with pytest.raises(ValueError, match="überlappen"):
        original.paste_events(original.events[:1], 0.6)


def test_note_editor_actions_update_sequence_and_emit_play_position(tmp_path):
    app = QApplication.instance() or QApplication([])
    sample_rate = 8000
    audio_path = tmp_path / "editor-stem.wav"
    sf.write(audio_path, np.zeros(sample_rate * 3, dtype=np.float32), sample_rate)
    summary = load_audio_summary(audio_path)
    candidate = MelodyCandidate(
        "Dominante Linie",
        0.9,
        (DetectedNote(69, 0.5, 1.0, 0.9),),
    )
    page = NoteEditorPage()
    playback_positions: list[int] = []
    note_ranges: list[tuple[int, int]] = []
    seek_positions: list[int] = []
    revisions: list[int] = []
    paused: list[bool] = []
    stopped: list[bool] = []
    page.play_requested.connect(playback_positions.append)
    page.play_note_requested.connect(lambda start, end: note_ranges.append((start, end)))
    page.seek_requested.connect(seek_positions.append)
    page.pause_requested.connect(lambda: paused.append(True))
    page.stop_requested.connect(lambda: stopped.append(True))
    page.sequence_changed.connect(lambda sequence: revisions.append(sequence.revision))
    page.load_candidate(summary, candidate)

    page.set_playhead(1500)
    page.add_button.click()
    assert page.sequence is not None
    assert len(page.sequence.events) == 2
    added = next(event for event in page.sequence.events if event.is_manual)
    page._select_from_roll(added.note_id)
    page.pitch_spin.setValue(72)
    page.apply_button.click()
    assert page.sequence.get(added.note_id).note_name == "C5"
    assert note_ranges == [(1500, 2000)]
    page.play_note_button.click()
    assert note_ranges == [(1500, 2000), (1500, 2000)]
    assert page.player_position_label.text() == "00:01.500"
    assert page.player_slider.value() == 500
    page.transport_play_button.click()
    assert playback_positions == [1500]
    page.player_slider.setSliderDown(True)
    page._preview_slider_position(750)
    page.player_slider.setSliderDown(False)
    assert seek_positions == [2250]
    page.set_playing(True)
    assert page.transport_pause_button.isEnabled()
    page.transport_pause_button.click()
    page.transport_stop_button.click()
    assert paused == [True]
    assert stopped == [True]

    page.delete_button.click()
    assert len(page.sequence.events) == 1
    assert revisions == [0, 1, 2, 3]
    page.close()
    app.processEvents()


def test_note_editor_copies_and_repeatedly_pastes_selected_note_group():
    app = QApplication.instance() or QApplication([])
    page = NoteEditorPage()
    first = NoteEvent.create(69, 0.5, 0.8, confidence=0.9)
    second = NoteEvent.create(72, 1.0, 1.2, confidence=0.8)
    page.set_sequence(NoteSequence("fixture.wav", 8000, 5.0, (first, second)))
    page._select_ids_from_roll({first.note_id, second.note_id})

    assert page.copy_button.isEnabled()
    page.copy_button.click()
    page.paste_button.click()
    page.paste_button.click()
    assert page.sequence is not None
    copies = page.sequence.events[2:]
    assert len(copies) == 4
    assert [(event.start_seconds, event.end_seconds) for event in copies] == [
        (1.2, 1.5), (1.7, 1.9), (1.9, 2.2), (2.4, 2.6),
    ]
    assert len({event.note_id for event in copies}) == len(copies)
    assert all(event.is_manual for event in copies)
    page.close()
    app.processEvents()


def test_piano_roll_drag_resizes_and_double_click_adds_a_note(tmp_path):
    app = QApplication.instance() or QApplication([])
    sample_rate = 8000
    audio_path = tmp_path / "piano-roll-stem.wav"
    sf.write(audio_path, np.zeros(sample_rate * 3, dtype=np.float32), sample_rate)
    page = NoteEditorPage()
    page.load_candidate(
        load_audio_summary(audio_path),
        MelodyCandidate("Linie", 0.8, (DetectedNote(69, 0.5, 1.0, 0.9),)),
    )
    roll = page.roll
    image = QImage(roll.size(), QImage.Format.Format_ARGB32_Premultiplied)
    image.fill(Qt.GlobalColor.transparent)
    roll.render(image)

    first = page.sequence.events[0]
    center = roll._note_rect(first).center()
    moved = QPointF(center.x() - 9, center.y())
    roll.mousePressEvent(_MouseEvent(center))
    roll.mouseMoveEvent(_MouseEvent(moved))
    roll.mouseReleaseEvent(_MouseEvent(moved))
    assert page.sequence.events[0].start_seconds == 0.4

    resized = page.sequence.events[0]
    right_edge = roll._note_rect(resized)
    start_point = QPointF(right_edge.right() - 2, right_edge.center().y())
    end_point = QPointF(start_point.x() + 9, start_point.y())
    roll.mousePressEvent(_MouseEvent(start_point))
    roll.mouseMoveEvent(_MouseEvent(end_point))
    roll.mouseReleaseEvent(_MouseEvent(end_point))
    assert page.sequence.events[0].end_seconds == 1.0

    empty_time_x = roll.LEFT + 2.0 * roll.PIXELS_PER_SECOND
    pitch_y = roll.TOP + (roll._maximum_midi - 69) * roll.ROW_HEIGHT + roll.ROW_HEIGHT / 2
    roll.mouseDoubleClickEvent(_MouseEvent(QPointF(empty_time_x, pitch_y)))
    assert len(page.sequence.events) == 2
    assert page.sequence.events[-1].start_seconds == 2.0
    assert page.sequence.events[-1].is_manual
    page.close()
    app.processEvents()
