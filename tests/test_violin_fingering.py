from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.arrangement.violin_fingering import enumerate_fingerings, optimize_fingering
from app.detection.dettato_match import DettatoEvent
from app.models.note_sequence import NoteEvent, NoteSequence
from app.ui.violin_arrangement_page import ViolinArrangementPage


def _sequence(notes: tuple[tuple[int, float, float], ...]) -> NoteSequence:
    events = tuple(NoteEvent.create(midi, start, end) for midi, start, end in notes)
    return NoteSequence("violin-fixture.wav", 44_100, 4.0, events)


def _wait_for_fingering(page: ViolinArrangementPage) -> None:
    deadline = time.monotonic() + 5.0
    app = QApplication.instance()
    while page._fingering_thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert page._fingering_thread is None


def test_first_position_range_and_open_string_candidates():
    g3 = enumerate_fingerings(55)
    a4 = enumerate_fingerings(69)

    assert any(option.string == "G" and option.finger == 0 for option in g3)
    assert {(option.string, option.finger) for option in a4} == {("A", 0), ("D", 4)}
    assert enumerate_fingerings(54) == ()
    assert enumerate_fingerings(84) == ()


def test_dynamic_optimizer_prefers_continuous_string_and_reports_unplayable_notes():
    sequence = _sequence(((69, 0.0, 0.4), (71, 0.4, 0.8), (84, 0.8, 1.2), (72, 1.2, 1.6)))

    result = optimize_fingering(sequence, maximum_paths=3)

    assert len(result.paths) == 3
    best = result.paths[0]
    assert best.assignments[0].option is not None
    assert best.assignments[0].option.string == "A"
    assert best.assignments[1].option is not None
    assert best.assignments[1].option.string == "A"
    assert best.assignments[2].option is None
    assert result.unplayable_note_ids == (sequence.events[2].note_id,)


def test_arrangement_page_allows_valid_manual_grip_and_octave_correction():
    app = QApplication.instance() or QApplication([])
    sequence = _sequence(((69, 0.0, 0.5),))
    page = ViolinArrangementPage()
    emitted: list[NoteSequence] = []
    page.sequence_changed.connect(emitted.append)
    page.set_sequence(sequence)
    page.calculate_button.click()
    assert not page.fingering_progress.isHidden()
    _wait_for_fingering(page)
    assert page.fingering_progress.isHidden()
    assert page.table.rowCount() == 1

    page.table.selectRow(0)
    assert page.octave_up_button.isEnabled()
    assert page.octave_down_button.isEnabled()
    page.string_select.setCurrentIndex(page.string_select.findData("D"))
    assert page.finger_select.count() == 1
    assert page.finger_select.currentData() == 4
    page.finger_select.setCurrentIndex(0)
    page.apply_button.click()
    assignment = page._current_path().assignments[0]
    assert assignment.option is not None
    assert (assignment.option.string, assignment.option.finger) == ("D", 4)
    assert assignment.is_manual

    page.octave_up_button.click()
    assert page.sequence.events[0].midi_note == 81
    assert page.result is None
    assert emitted[-1].events[0].midi_note == 81
    page.close()
    app.processEvents()


def test_unplayable_selected_note_can_be_shifted_back_into_first_position():
    app = QApplication.instance() or QApplication([])
    page = ViolinArrangementPage()
    page.set_sequence(_sequence(((84, 0.0, 0.5),)))
    page.calculate_button.click()
    _wait_for_fingering(page)

    page.table.selectRow(0)
    assert "C6" in page.selected_note_label.text()
    assert page.octave_down_button.isEnabled()
    page.octave_down_button.click()

    assert page.sequence.events[0].midi_note == 72
    assert page.result is None
    page.close()
    app.processEvents()


def test_dettato_note_suggestions_are_user_selected_and_reoptimize_fingering():
    app = QApplication.instance() or QApplication([])
    page = ViolinArrangementPage()
    page.set_sequence(_sequence(((69, 0.0, 0.5),)))
    page._show_dettato_suggestions((DettatoEvent(0.6, 0.9, 71, 0.91, True),))

    assert not page.ai_suggestion_panel.isHidden()
    assert not page.apply_ai_suggestions_button.isEnabled()
    page.ai_suggestion_table.item(0, 0).setCheckState(Qt.CheckState.Checked)
    assert page.apply_ai_suggestions_button.isEnabled()
    page.apply_ai_suggestions_button.click()
    _wait_for_fingering(page)

    assert [(note.midi_note, note.start_seconds, note.end_seconds) for note in page.sequence.events] == [
        (69, 0.0, 0.5),
        (71, 0.6, 0.9),
    ]
    assert page.ai_suggestion_table.rowCount() == 0
    assert page.sequence.events[-1].is_manual
    page.close()
    app.processEvents()


def test_arrangement_free_choice_keeps_pitch_and_passes_through_to_score_and_tab(tmp_path):
    from app.ui.score_page import ScorePage
    from app.ui.tablature_page import TablaturePage

    app = QApplication.instance() or QApplication([])
    page = ViolinArrangementPage()
    score = ScorePage()
    tabs = TablaturePage(library_path=tmp_path / "tabs.json")
    page.arrangement_changed.connect(score.set_arrangement)
    score.score_changed.connect(tabs.set_document)
    page.set_sequence(_sequence(((55, 0.0, 0.5), (40, 0.5, 1.0))))
    page.calculate_button.click()
    _wait_for_fingering(page)
    page.table.selectRow(0)
    page.free_grip.click()
    assert page.finger_select.count() == 5
    page.finger_select.setCurrentIndex(page.finger_select.findData(4))
    page.position_select.setCurrentIndex(page.position_select.findData(11))
    page.string_select.setCurrentIndex(page.string_select.findData("E"))
    page.apply_button.click()
    note = tabs.document.notes[0]
    assert note == score.document.notes[0]
    assert (note.midi_note, note.string, note.position, note.finger) == (55, "E", 11, 4)
    assert "frei" in page.table.item(0, 5).text()
    assert tabs.tracks[-1].document().notes[0].finger == 0
    page.table.selectRow(1)
    page.finger_select.setCurrentIndex(page.finger_select.findData(3))
    page.apply_button.click()
    assert tabs.document.notes[1].midi_note == 40
    assert tabs.document.notes[1].finger == 3
    page.table.selectRow(0)
    assert page.finger_select.currentData() == 4
    page.free_grip.click()
    assert page.finger_select.currentData() == 0
    assert score.document.notes[0].finger == 4
    for widget in (tabs, score, page):
        widget.close()
    app.processEvents()
