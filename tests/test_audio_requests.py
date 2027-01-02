"""Reproduce late load completions without depending on thread timing or speakers."""

import os
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.audio.loader import load_audio_summary
from app.ui import audio_page


@pytest.fixture
def tracks(tmp_path, monkeypatch):
    class Player(audio_page.QMediaPlayer):
        plays = 0
        seeks = 0
        pauses = 0
        cursor = 0

        def setAudioOutput(self, output):
            pass

        def setSource(self, source):
            self.cursor = 0

        def play(self):
            self.plays += 1

        def pause(self):
            self.pauses += 1

        def position(self):
            return self.cursor

        def setPosition(self, value):
            self.cursor = value
            self.seeks += 1

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(audio_page, "QAudioOutput", MagicMock())
    monkeypatch.setattr(audio_page, "QMediaPlayer", Player)
    page = audio_page.AudioPage()
    files = [tmp_path / f"{stem}.wav" for stem in ("Original", "Instrumental", "Vocals", "Extra")]
    for path in files:
        sf.write(path, np.zeros(8000), 8000)
    for path in files[:2]:
        page._summary_loaded(load_audio_summary(path), path.stem)
    page.track_select.setCurrentIndex(0)

    def defer():
        page._loading_path, page._pending_label = page._load_queue.pop(0)
        page._load_thread = object()

    monkeypatch.setattr(page, "_start_next_load", defer)
    yield page, files
    page.close()
    app.processEvents()


def _finish(page):
    page._summary_loaded(load_audio_summary(page._loading_path), page._pending_label)
    page._load_finished()


@pytest.mark.parametrize("request_type", ["play", "seek", "comparison"])
@pytest.mark.parametrize("action", ["play", "pause", "stop", "track", "seek"])
def test_late_vocal_load_cannot_override_newer_action(tracks, request_type, action):
    page, (original, instrumental, vocals, _) = tracks
    if request_type == "play":
        page.play_source(str(vocals), 0.3)
    elif request_type == "seek":
        page.seek_source(str(vocals), 0.3)
    else:
        page.open_comparison_file(vocals)
    if action == "track":
        page.track_select.setCurrentIndex(1)
    elif action == "seek":
        page.seek(450)
    else:
        getattr(page, f"{action}_button").click()
    before = page.player.plays, page.player.seeks, page.player.position()
    _finish(page)
    page._media_status_changed(page.player.MediaStatus.LoadedMedia)
    assert page.current_audio_path == (instrumental if action == "track" else original)
    assert page.player.property("originalSource") == str(page.current_audio_path)
    assert (page.player.plays, page.player.seeks, page.player.position()) == before
    assert page.summary_for_path(vocals) is not None


def test_previously_queued_imports_cannot_switch_after_editor_play(tracks):
    page, (original, _, vocals, extra) = tracks
    page._enqueue_load(vocals, "Vocals")
    page._enqueue_load(extra, "Extra")
    page.play_from(200)
    _finish(page)
    _finish(page)
    assert page.current_audio_path == original
    assert page.player.position() == 200 and page.player.plays == 1
    assert len(page.project_tracks()) == 4


def test_passive_comparison_load_does_not_replace_playing_original(tracks):
    page, (original, _, vocals, _) = tracks
    page.player.cursor = 1234
    page.player.play()
    before_plays = page.player.plays
    page._enqueue_load(vocals, "Vocals")
    _finish(page)
    assert page.current_audio_path == original
    assert page.player.property("originalSource") == str(original)
    assert page.player.position() == 1234
    assert page.player.plays == before_plays
    assert page.summary_for_path(vocals) is not None


def test_newest_tab_request_wins_and_does_not_release_its_own_loop(tracks):
    page, (original, instrumental, vocals, extra) = tracks
    ownership = []
    page.standalone_playback_requested.connect(lambda: ownership.append(True))
    page.play_source(str(vocals), 0.3)
    page.seek_source(str(extra), 0.6)
    page.play_source(str(extra), 0.7)
    _finish(page)
    assert page.current_audio_path == original and page.player.plays == 0
    _finish(page)
    assert page.current_audio_path == extra and page.player.plays == 1
    assert page.player.position() == 700
    page.play_source(str(instrumental))
    page.pause_playback()
    page.stop_playback()
    assert not ownership
    page.play()
    page.play_from(100)
    page.play_range(20, 300)
    assert len(ownership) == 3


def test_closed_selector_ignores_wheel_but_allows_keyboard(tracks):
    page, (original, instrumental, _, _) = tracks
    wheel = QWheelEvent(
        QPointF(5, 5), QPointF(5, 5), QPoint(), QPoint(0, -120),
        Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.ScrollUpdate, False,
    )
    QApplication.sendEvent(page.track_select, wheel)
    assert page.current_audio_path == original
    QTest.keyClick(page.track_select, Qt.Key.Key_Down)
    assert page.current_audio_path == instrumental


def test_tab_start_waits_for_seekable_media_and_respects_newer_manual_play(tracks, monkeypatch):
    page, (original, instrumental, _, _) = tracks
    status = page.player.MediaStatus
    monkeypatch.setattr(page.player, "mediaStatus", lambda: status.LoadingMedia)
    page.play_source(str(instrumental), 0.71)
    assert page.player.position() == 0
    page._media_status_changed(status.LoadedMedia)
    assert page.player.position() == 710
    page.play_source(str(original), 0.37)
    page.play_from(170)
    page._media_status_changed(status.LoadedMedia)
    assert page.player.position() == 170


def test_tab_seek_and_rate_while_importing_keep_latest_start_request(tracks, monkeypatch):
    page, (original, _, vocals, _) = tracks
    status = page.player.MediaStatus
    monkeypatch.setattr(page.player, "mediaStatus", lambda: status.LoadingMedia)
    page.play_source(str(vocals), 0.1, 0.5)
    page.seek_source(str(vocals), 0.8)
    page.set_playback_speed(0.75)
    page.seek_source(str(vocals), 0.4)
    assert page.has_pending_source_request(vocals)
    assert not page.has_pending_source_request(original)
    assert page.current_audio_path == original
    assert page.player.playbackRate() == 1.0 and page.player.plays == 0
    _finish(page)
    assert page.player.plays == 1 and page.player.playbackRate() == 0.75
    assert page.has_pending_source_request(vocals)
    assert page.player.position() == 0
    page._media_status_changed(status.BufferingMedia)
    assert page.player.position() == 400
    assert not page.has_pending_source_request(vocals)


def test_running_tab_skips_during_buffering_without_restarting_or_replaying_a_stale_seek(tracks, monkeypatch):
    page, (original, _, _, _) = tracks
    status = page.player.MediaStatus
    monkeypatch.setattr(page.player, "mediaStatus", lambda: status.BufferingMedia)
    page.play_source(str(original), 0.2, 0.75)
    page.seek_source(str(original), 0.9)
    assert page.player.position() == 900
    page.seek_source(str(original), 0.1)
    assert page.player.position() == 100
    assert page.player.plays == 1 and page.player.pauses == 0
    assert page.player.playbackRate() == 0.75
    seeks = page.player.seeks
    page._media_status_changed(status.LoadedMedia)
    assert page.player.seeks == seeks
    assert not page.has_pending_source_request(original)


def test_section_only_plays_on_explicit_button_and_is_shared_across_tracks(tracks):
    page, (_, instrumental, _, _) = tracks
    assert not page.section_button.isEnabled()
    page._sync_selection(.15, .55)
    page.seek(60)
    page.play_button.click()
    assert page.player.position() == 60 and page._play_end_ms is None
    page.section_button.click()
    assert page.player.position() == 150 and page._play_end_ms == 550
    page.player.cursor = 555
    page._check_selection_end()
    assert page.player.pauses == 1
    page.play_button.click()
    assert page.player.position() == 555 and page._play_end_ms is None
    page.track_select.setCurrentIndex(1)
    assert page.current_audio_path == instrumental and page.section_button.isEnabled()
    page.section_button.click()
    assert page.player.position() == 150
    page.seek(600)
    assert page._play_end_ms is None
    page.section_button.click()
    page.play()
    assert page._play_end_ms is None and not page._playback_timer.isActive()
    page._sync_selection(0.7, 0.7)
    assert not page.section_button.isEnabled()
