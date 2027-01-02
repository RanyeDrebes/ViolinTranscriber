"""Interaction and local storage checks for the stacked tab editor."""

from dataclasses import replace
import os
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QObject, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QWheelEvent
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox

from app.core.tablature_library import TabLibrary, TabTrack
from app.notation.score_model import ScoreDocument, ScoreNote, ScoreSettings
from app.ui.tablature_page import TablaturePage


@pytest.fixture
def editor(tmp_path):
    app = QApplication.instance() or QApplication([])
    page = TablaturePage(library_path=tmp_path / "tabs.json")
    page.resize(1000, 900)
    page.show()
    page.set_document(ScoreDocument(
        "Original", tmp_path / "base.wav", ScoreSettings(),
        (ScoreNote("first", 55, 0, 1, "G", 0, 1), ScoreNote("last", 69, 50, 51, "A", 0, 1)), (),
    ))
    app.processEvents()
    yield page
    page.close()
    app.processEvents()


def test_finger_edits_update_pitch_and_keep_unapplied_timing(editor):
    original = editor.source_document
    editor.tab_duration_spin.setValue(2.0)
    expected_pitches = {1: 57, 2: 59, 3: 60, 0: 55, 4: 62}
    for finger in (1, 2, 3, 0, 4):
        QTest.mouseClick(editor.tab_fingers.button(finger), Qt.MouseButton.LeftButton)
        note = editor.document.notes[0]
        assert (note.midi_note, note.finger, note.pitch_source, note.fingering_source) == (
            expected_pitches[finger], finger, "manual", "manual",
        )
        assert editor.tab_fingers.checkedId() == finger
        assert editor.tab_duration_spin.value() == 2.0
        assert editor.tab_pitch_spin.value() == expected_pitches[finger]
        assert editor.play_mode_select.currentData() == "violin"
    editor.tab_string_select.setCurrentIndex(editor.tab_string_select.findData("E"))
    editor.tab_position_select.setCurrentIndex(editor.tab_position_select.findData(11))
    editor.apply_tab_edit_button.click()
    editor._apply_canvas_drag("first", 2.0, 4.0, "E", "move")
    editor._apply_canvas_drag("first", 2.0, 5.0, "G", "resize-end")
    assert editor.document.notes[0] == ScoreNote(
        "first", 101, 2, 5, "E", 4, 11, timing_source="manual", fingering_source="manual",
        pitch_source="manual",
    )
    assert original.notes[0] == ScoreNote("first", 55, 0, 1, "G", 0, 1)
    editor.reset_tab_edit_button.click()
    assert editor.document.notes[0] == original.notes[0]
    assert editor.document.notes[1].start_beat == 52.0
    editor.reset_all_tab_button.click()
    assert editor.document is original


def test_vocal_tab_loop_cannot_take_over_another_player_or_restart_on_seek(editor):
    source = editor.document.source_path
    source.touch()
    editor.play_mode_select.setCurrentIndex(editor.play_mode_select.findData("audio"))
    player = MagicMock()
    player.property.return_value = str(source)
    player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    editor.set_playback_clock(player, None)
    plays = []
    editor.audio_play_requested.connect(lambda *args: plays.append(args))
    editor.loop_start_spin.setValue(0.25)
    editor.loop_end_spin.setValue(12.0)
    editor.loop_check.setChecked(True)

    # A click on a vocal tab can seek, but no position notification owns playback.
    editor._seek_from_canvas(0.5)
    editor.set_audio_playhead(13_000)
    editor.set_playhead(13.0)
    assert plays == []
    editor.play_button.click()
    assert len(plays) == 1
    player.property.return_value = str(source.with_name("Original.wav"))
    player.position.return_value = 13_000
    editor._poll_playback_clock()
    editor.set_audio_playhead(13_000)
    player.setPosition.assert_not_called()
    assert len(plays) == 1

    # In a valid active loop seek only the current player, once per B crossing.
    player.property.return_value = str(source)
    editor._set_sync_offset(0.05)
    editor._poll_playback_clock()
    editor._poll_playback_clock()
    player.setPosition.assert_called_once_with(200)
    player.position.return_value = 500
    editor._poll_playback_clock()
    player.position.return_value = 13_000
    editor._poll_playback_clock()
    assert player.setPosition.call_count == 2
    assert len(plays) == 1
    editor.pause_button.click()
    editor.set_audio_playhead(13_000)
    editor.set_playhead(13.0)
    editor._poll_playback_clock()
    assert player.setPosition.call_count == 2
    assert len(plays) == 1


def test_ordinary_playback_releases_tab_loop_even_on_the_same_file(editor):
    editor.document.source_path.touch()
    editor.play_mode_select.setCurrentIndex(editor.play_mode_select.findData("audio"))
    player = MagicMock()
    player.property.return_value = str(editor.document.source_path)
    player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    player.position.return_value = 5_000
    editor.set_playback_clock(player, None)
    editor.loop_check.setChecked(True)
    editor.play_button.click()
    assert editor._clock_timer.isActive()
    editor.release_playback()
    editor.set_audio_playhead(5_000)
    editor._poll_playback_clock()
    assert not editor._clock_timer.isActive()
    player.setPosition.assert_not_called()


def test_violin_loop_cannot_seek_a_different_arrangement_or_a_paused_preview(editor):
    score = MagicMock()
    score._playback_document = editor.document
    player = score._player
    player.position.return_value = 2400
    player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    editor.set_playback_clock(None, score)
    editor.loop_check.setChecked(True)
    editor.play_button.click()
    editor._poll_playback_clock()
    player.setPosition.assert_called_once_with(0)
    player.playbackState.return_value = QMediaPlayer.PlaybackState.PausedState
    editor._poll_playback_clock()
    assert not editor._clock_timer.isActive()
    editor.play_button.click()
    player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    score._playback_document = replace(editor.document, title="Another arrangement")
    editor._poll_playback_clock()
    assert not editor._clock_timer.isActive()
    player.setPosition.assert_called_once_with(0)


def test_manual_sideways_scroll_keeps_playing_until_follow_is_restored(editor):
    score = MagicMock()
    score._playback_document = editor.document
    score._player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    score._player.position.return_value = 1200
    editor.set_playback_clock(None, score)
    editor.play_button.click()
    seeks = []
    editor.seek_requested.connect(lambda _doc, seconds: seeks.append(seconds))
    bar = editor.scroll.horizontalScrollBar()
    editor._poll_playback_clock()
    assert editor.follow_check.isChecked()
    bar.triggerAction(bar.SliderAction.SliderPageStepAdd)
    manual = bar.value()
    assert manual > 0 and not editor.follow_check.isChecked()
    score._player.position.return_value = 2100
    editor._poll_playback_clock()
    editor.set_score_playhead(2.2)
    assert bar.value() == editor.canvas.viewport_left == manual
    assert editor.canvas.playhead_seconds == editor.animated_view.canvas.current_time == 2.2
    assert editor._clock_timer.isActive()
    editor.follow_check.click()
    assert bar.value() < manual
    score._player.position.return_value = 19_000
    editor._poll_playback_clock()
    assert bar.value() > manual and editor.follow_check.isChecked()
    assert not seeks
    score._player.pause.assert_not_called()
    score._player.setPosition.assert_not_called()


def test_wheel_browses_time_and_shift_wheel_keeps_stacked_tracks_aligned(editor):
    viewport = editor.scroll.viewport()
    horizontal = editor.scroll.horizontalScrollBar()
    vertical = editor.scroll.verticalScrollBar()

    def wheel(modifiers, *, pixels=QPoint(), angle=QPoint(0, -120)):
        point = viewport.rect().center()
        event = QWheelEvent(
            QPointF(point), QPointF(viewport.mapToGlobal(point)), pixels, angle,
            Qt.MouseButton.NoButton, modifiers, Qt.ScrollPhase.ScrollUpdate, False,
        )
        QApplication.sendEvent(viewport, event)

    assert not vertical.maximum()
    wheel(Qt.KeyboardModifier.NoModifier)
    assert horizontal.value() == editor.canvas.PIXELS_PER_SECOND
    assert not editor.follow_check.isChecked()
    editor.follow_check.click()
    wheel(Qt.KeyboardModifier.NoModifier, pixels=QPoint(-57, 0), angle=QPoint())
    assert horizontal.value() == 57 and not editor.follow_check.isChecked()
    editor.duplicate_button.click()
    editor.resize(1000, 640)
    QApplication.processEvents()
    assert vertical.maximum() > 0
    editor.follow_check.click()
    vertical.setValue(0)
    wheel(Qt.KeyboardModifier.NoModifier)
    assert vertical.value() > 0 and editor.follow_check.isChecked()
    top = vertical.value()
    wheel(Qt.KeyboardModifier.ShiftModifier)
    assert vertical.value() == top
    assert not editor.follow_check.isChecked()
    assert all(canvas.viewport_left == horizontal.value() > 0 for canvas in editor._canvases.values())


def test_timeline_scrub_previews_locally_and_seeks_once_on_release(editor):
    requests = []
    editor.seek_requested.connect(lambda _doc, seconds: requests.append(seconds))
    slider = editor.seek_slider
    score = MagicMock()
    score._playback_document = editor.document
    score._player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    score._player.position.return_value = 1200
    editor.set_playback_clock(None, score)
    editor.play_button.click()
    requests.clear()
    editor._poll_playback_clock()
    assert slider.value() == 1200
    y = slider.height() // 2
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() // 4, y))
    QTest.mouseMove(slider, QPoint(slider.width() // 2, y))
    editor.set_score_playhead(1.25)
    editor._poll_playback_clock()
    assert not requests
    assert editor._playhead == pytest.approx(slider.maximum() / 2000, abs=0.1)
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=QPoint(slider.width() // 2, y))
    assert requests == [pytest.approx(slider.maximum() / 2000, abs=0.1)]
    assert editor._clock_timer.isActive()
    assert editor.canvas.playhead_seconds == editor.animated_view.canvas.current_time == requests[0]
    QTest.keyClick(slider, Qt.Key.Key_Left)
    assert requests[-1] == pytest.approx(requests[0] - 1.0)
    editor.skip_forward_button.click()
    assert requests[-1] == pytest.approx(requests[0] + 4)
    editor.skip_back_button.click()
    assert requests[-1] == pytest.approx(requests[0] - 1.0)


def test_violin_skip_and_speed_retain_clock_during_output_restart(editor):
    from app.ui.score_page import ScorePage

    score = ScorePage()
    player = MagicMock()
    score._player = player
    score._playback_document = editor.document
    player.mediaStatus.return_value = QMediaPlayer.MediaStatus.BufferingMedia
    player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    player.position.return_value = 1000
    player.playbackRate.return_value = 1.0
    editor.seek_requested.connect(score.seek_document)
    editor.score_speed_requested.connect(score.set_playback_speed)
    editor.set_playback_clock(None, score)
    try:
        editor.play_button.click()
        editor._poll_playback_clock()
        editor.skip_forward_button.click()
        player.setPosition.assert_called_with(6000)
        assert score._pending_seek_ms is None
        score._audio_stream_preparing(True)
        player.playbackState.return_value = QMediaPlayer.PlaybackState.PausedState
        editor._poll_playback_clock()
        assert editor._clock_timer.isActive()
        editor.speed_spin.setValue(70)
        player.setPlaybackRate.assert_called_with(0.7)
        editor.seek_slider.setValue(4300)
        player.setPosition.assert_called_with(4300)
        player.position.return_value = 4300
        player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
        score._audio_stream_preparing(False)
        editor._poll_playback_clock()
        assert editor._playhead == pytest.approx(4.3)
        editor.pause_button.click()
        editor.skip_forward_button.click()
        assert not editor._clock_timer.isActive()
        player.play.assert_not_called()
        editor.play_button.click()
        player.setPosition.assert_called_with(9300)
        assert score._playback_speed == 0.7
        editor.normal_speed_button.click()
        assert score._playback_speed == 1
    finally:
        editor.release_playback()
        score._player = None
        score.close()


def test_audio_skip_and_tempo_use_track_time_and_reset_loop_outside_section(editor):
    source = editor.document.source_path
    source.touch()
    player = MagicMock()
    player.property.return_value = str(source.resolve())
    player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    player.position.return_value = 3000
    editor.set_playback_clock(player, None)
    editor.play_mode_select.setCurrentIndex(editor.play_mode_select.findData("audio"))
    editor._set_sync_offset(0.2)
    seeks, starts, rates = [], [], []
    editor.audio_seek_requested.connect(lambda path, sec: seeks.append((path, sec)))
    editor.audio_play_requested.connect(lambda *args: starts.append(args))
    editor.audio_speed_requested.connect(rates.append)
    editor.speed_spin.setValue(75)
    editor.play_button.click()
    assert starts == [(str(source.resolve()), 0.0, 0.75)]
    editor._poll_playback_clock()
    editor.loop_end_spin.setValue(4)
    editor.loop_check.setChecked(True)
    editor.skip_forward_button.click()
    assert not editor.loop_check.isChecked()
    assert seeks == [(str(source.resolve()), pytest.approx(8.0))]
    editor.set_score_playhead(0.0)
    assert editor._playhead == pytest.approx(8.2)
    editor.speed_spin.setValue(125)
    editor.normal_speed_button.click()
    assert rates == [1.25, 1.0]
    assert len(starts) == 1


def test_violin_clock_waits_for_preview_render_and_media_start(editor):
    score = MagicMock()
    score._player = None
    score._playback_document = None
    score.is_rendering_document.return_value = True
    editor.set_playback_clock(None, score)
    editor.play_button.click()
    assert editor._clock_timer.isActive()
    editor._poll_playback_clock()
    assert editor._clock_timer.isActive()
    score._player = MagicMock()
    score._playback_document = editor.document
    score._player.playbackState.return_value = QMediaPlayer.PlaybackState.StoppedState
    editor._poll_playback_clock()
    assert editor._clock_timer.isActive()
    score.is_rendering_document.return_value = False
    score._player.playbackState.return_value = QMediaPlayer.PlaybackState.PlayingState
    score._player.position.return_value = 1200
    editor._poll_playback_clock()
    assert editor._clock_timer.isActive()
    assert editor._playhead == pytest.approx(1.2)


def test_stacked_rows_share_time_but_route_edits_and_preview_to_clicked_row(editor):
    emitted, seeks, played = [], [], []
    editor.tab_document_changed.connect(emitted.append)
    editor.seek_requested.connect(lambda doc, seconds: seeks.append((doc, seconds)))
    editor.play_requested.connect(played.append)
    editor.stop_requested.connect(lambda: editor.set_playhead(0.0))
    original = editor.active_id
    editor.duplicate_button.click()
    copy = editor.active_id
    QApplication.processEvents()
    first, second = editor._canvases.values()
    assert first.y() + first.height() <= second.y()
    assert first.width() == second.width()
    assert first.visibleRegion() and second.visibleRegion()
    QTest.mouseClick(second, Qt.MouseButton.LeftButton, pos=QPoint(second.LEFT + 240, 32))
    assert first.playhead_seconds == second.playhead_seconds == 2.5
    assert seeks == [(second.document, 2.5)]
    QTest.mouseClick(first, Qt.MouseButton.LeftButton, pos=QPoint(first.LEFT + 20, first.TOP + 3 * first.ROW_GAP))
    assert editor.active_id == original
    assert first.playhead_seconds == second.playhead_seconds == 2.5
    assert len(seeks) == 1
    QTest.keyClick(first, Qt.Key.Key_4)
    assert emitted[-1].notes[0].finger == first.document.notes[0].finger == 4
    assert second.document.notes[0].finger == 0
    editor.play_button.click()
    assert played == [first.document]
    assert seeks[-1] == (first.document, 2.5)
    editor.scroll.horizontalScrollBar().setValue(550)
    assert first.viewport_left == second.viewport_left == 550
    editor.track_select.setCurrentIndex(1)
    assert editor.active_id == copy and editor.tab_fingers.checkedId() == 0
    assert emitted[-1] is second.document
    editor.duplicate_button.click()
    QApplication.processEvents()
    assert all(row.viewport_left == 550 for row in editor._canvases.values())


def test_short_note_label_and_unassigned_note_accept_free_fingers(editor):
    source = editor.source_document
    editor.set_document(replace(source, notes=(
        source.notes[0], ScoreNote("short", 69, 2, 2.125, "A", 0, 1),
        ScoreNote("missing", 30, 4, 5),
    )))
    QApplication.processEvents()
    canvas = editor.canvas
    seeks = []
    editor.seek_requested.connect(lambda *args: seeks.append(args))
    # At 120 BPM the short note ends at x=LEFT+102. Its label extends beyond that.
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(canvas.LEFT + 106, canvas.TOP + canvas.ROW_GAP))
    QTest.keyClick(canvas, Qt.Key.Key_4)
    assert editor.document.notes[1].finger == 4
    QApplication.processEvents()
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(canvas.LEFT + 197, canvas.warning_y))
    assert not editor.tab_grip_suggestions.isEnabled()
    editor.tab_fingers.button(2).click()
    editor.tab_string_select.setCurrentIndex(editor.tab_string_select.findData("G"))
    assert editor.document.notes[2] == ScoreNote(
        "missing", 59, 4, 5, "G", 2, 1,
        pitch_source="manual", fingering_source="manual",
    )
    assert not seeks


def test_added_note_fingering_changes_tab_pitch_and_violin_preview(editor):
    played = []
    editor.play_requested.connect(played.append)
    editor.play_mode_select.setCurrentIndex(editor.play_mode_select.findData("audio"))
    editor._add_tab_note(3.0, "A")
    note_id = editor._active.selected_id
    editor.tab_fingers.button(1).click()
    note = editor._find_tab_note(note_id)
    assert note is not None and note.midi_note == 71  # A string, normal first finger: B4.
    assert note.pitch_source == note.fingering_source == "manual"
    assert editor.play_mode_select.currentData() == "violin"

    editor.tab_placement_select.setCurrentIndex(editor.tab_placement_select.findData("low"))
    note = editor._find_tab_note(note_id)
    assert note is not None and note.midi_note == 70  # Low first finger: A♯4.
    editor.play_button.click()
    assert played and next(n for n in played[-1].notes if n.note_id == note_id).midi_note == 70


def test_copy_paste_repeats_selected_note_at_the_insert_cursor(editor):
    original = editor.document.notes[0]
    editor._select_tab_note(original.note_id)
    editor.canvas.setFocus()
    QTest.keyClick(
        editor.canvas, Qt.Key.Key_C, Qt.KeyboardModifier.ControlModifier,
    )
    assert editor.paste_tab_note_button.isEnabled()
    QTest.keyClick(
        editor.canvas, Qt.Key.Key_V, Qt.KeyboardModifier.ControlModifier,
    )
    first_copy = editor.document.notes[1]
    assert first_copy.note_id != original.note_id
    assert (first_copy.midi_note, first_copy.string, first_copy.finger, first_copy.position) == (
        original.midi_note, original.string, original.finger, original.position,
    )
    assert (first_copy.start_beat, first_copy.end_beat) == (original.end_beat, original.end_beat + 1)
    editor.paste_tab_note_button.click()
    second_copy = editor.document.notes[2]
    assert (second_copy.start_beat, second_copy.end_beat) == (
        first_copy.end_beat, first_copy.end_beat + 1,
    )
    assert len({original.note_id, first_copy.note_id, second_copy.note_id}) == 3


def test_inserting_and_extending_tab_notes_ripples_later_notes(editor):
    editor._add_tab_note(3.0, "D")
    inserted = editor._find_tab_note(editor._active.selected_id)
    last = editor._find_tab_note("last")
    assert inserted is not None and (inserted.start_beat, inserted.end_beat) == (3.0, 3.5)
    assert last is not None and (last.start_beat, last.end_beat) == (50.5, 51.5)

    editor._apply_canvas_drag("first", 0.0, 2.0, "G", "resize-end")
    inserted = editor._find_tab_note(inserted.note_id)
    last = editor._find_tab_note("last")
    assert inserted is not None and (inserted.start_beat, inserted.end_beat) == (4.0, 4.5)
    assert last is not None and (last.start_beat, last.end_beat) == (51.5, 52.5)


def test_score_note_rejects_physical_finger_five():
    with pytest.raises(ValueError, match="0 to 4"):
        ScoreNote("bad-finger", 69, 0, 1, "A", 5, 1)


def test_reopen_autosave_and_delete_just_one_track(editor, monkeypatch):
    doc = editor.document
    editor.set_document(doc)
    assert len(editor.tracks) == 1
    editor._add_tab_note(3.0, "D")
    editor.tab_fingers.button(3).click()
    editor._select_tab_note("last")
    editor.remove_tab_note_button.click()
    edited = editor.document
    editor.set_document(None)
    editor.set_document(replace(doc, source_path=doc.source_path.with_name("second.wav"), title="Second"))
    editor.set_document(None)
    reopened = TablaturePage(library_path=editor.library.path)
    assert len(reopened.tracks) == 2 and reopened.active_id == editor.active_id
    reopened.track_select.setCurrentIndex(1)
    assert reopened.document == edited
    assert reopened.document.notes[-1].finger == 3
    assert reopened.document.notes[-1].pitch_source == "manual"
    assert reopened.document.notes[-1].timing_source == "manual"
    assert reopened.document.notes[-1].fingering_source == "manual"
    monkeypatch.setattr(QMessageBox, "question", lambda *args: QMessageBox.StandardButton.Yes)
    reopened.delete_track_button.click()
    tracks, active = TabLibrary(editor.library.path).load()
    assert len(tracks) == 1 and active == tracks[0].track_id
    assert tracks[0].name == "Second"
    reopened.delete_track_button.click()
    assert TabLibrary(editor.library.path).load() == ([], None)
    assert reopened.document is None and not reopened.play_button.isEnabled()
    reopened.close()


def test_project_merge_keeps_newer_local_edit_and_legacy_finger(editor):
    original = editor.source_document
    editor.restore_overrides({"first": {"finger": 2}})
    saved = editor.tracks[0].to_record()
    editor.tab_fingers.button(4).click()
    for _ in range(2):
        editor.restore_project(original, [TabTrack.from_record(saved)], saved["track_id"])
        assert editor.document.notes[0].finger == 2
        assert [row.document().notes[0].finger for row in editor.tracks] == [2, 4]


def test_tab_audio_waits_for_preparation_resumes_at_cursor_and_volume_is_adjustable(editor):
    source = editor.document.source_path.resolve()
    source.touch()

    class FakeAudioPlayer(QObject):
        stream_preparing = Signal(bool)

        def __init__(self):
            super().__init__()
            self.prepared_source = str(source)
            self.position_ms = 3456
            self.state = QMediaPlayer.PlaybackState.StoppedState

        def property(self, name):
            return self.prepared_source if name == "originalSource" else None

        def position(self):
            return self.position_ms

        def playbackState(self):
            return self.state

    player = FakeAudioPlayer()
    editor.set_playback_clock(player, None)
    editor._clock_mode = "audio"
    editor._clock_source_path = source
    editor._clock_timer.start()
    player.stream_preparing.emit(True)
    QApplication.instance().processEvents()
    editor._poll_playback_clock()
    assert editor._clock_timer.isActive()

    player.state = QMediaPlayer.PlaybackState.PlayingState
    player.stream_preparing.emit(False)
    QApplication.instance().processEvents()
    editor._poll_playback_clock()
    assert editor._playhead == pytest.approx(3.456)
    editor._pause_tab_playback()
    assert not editor._clock_timer.isActive()

    starts = []
    editor.audio_play_requested.connect(lambda *args: starts.append(args))
    editor.play_mode_select.setCurrentIndex(editor.play_mode_select.findData("audio"))
    editor.play_button.click()
    assert starts[-1][1] == pytest.approx(3.456)

    volume_updates = []
    editor.volume_changed.connect(volume_updates.append)
    editor.volume_slider.setValue(42)
    assert volume_updates == [42]
    editor.set_volume(67)
    assert editor.volume_slider.value() == 67
    assert volume_updates == [42]


def test_invalid_library_is_preserved_when_another_score_arrives(editor, tmp_path):
    bad = tmp_path / "broken.json"
    bad.write_text("{", encoding="utf-8")
    page = TablaturePage(library_path=bad)
    page.set_document(editor.document)
    assert bad.read_text(encoding="utf-8") == "{"
    assert "fehlgeschlagen" in page.save_status.text()
    page.close()
