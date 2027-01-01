"""The optional trace must capture both player clocks and a blocked GUI thread."""

from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QApplication

from app.ui.playback_diagnostics import PlaybackDiagnostics


class _Player(QObject):
    sourceChanged = Signal(QUrl)
    mediaStatusChanged = Signal(object)
    playbackStateChanged = Signal(object)
    durationChanged = Signal(int)
    errorOccurred = Signal(object, str)
    positionChanged = Signal(int)

    def __init__(self, path):
        super().__init__()
        self._source = QUrl.fromLocalFile(str(path))
        self._media = QMediaPlayer.MediaStatus.LoadedMedia
        self._state = QMediaPlayer.PlaybackState.PlayingState
        self._duration = 10_000
        self._position = 0

    def source(self):
        return self._source

    def mediaStatus(self):
        return self._media

    def playbackState(self):
        return self._state

    def duration(self):
        return self._duration

    def position(self):
        return self._position

    def advance(self, position):
        self._position = position
        self.positionChanged.emit(position)


def test_trace_records_both_players_and_gui_stack(tmp_path):
    app = QApplication.instance() or QApplication([])
    audio = _Player(tmp_path / "original.wav")
    score = type("Score", (), {"_player": None})()
    trace = PlaybackDiagnostics(audio, score, log_path=tmp_path / "trace.log", register_signal=False)

    def forbidden_getter():
        raise AssertionError("Signal callbacks must not query the native media player")

    for getter in ("position", "duration", "mediaStatus", "playbackState"):
        setattr(audio, getter, forbidden_getter)
    audio.durationChanged.emit(10_000)
    audio.advance(8000)
    audio._media = QMediaPlayer.MediaStatus.BufferingMedia
    audio.mediaStatusChanged.emit(audio._media)
    audio.errorOccurred.emit(QMediaPlayer.Error.ResourceError, "test error")
    score._player = _Player(tmp_path / "violin.wav")
    trace._heartbeat()
    for getter in ("position", "duration", "mediaStatus", "playbackState"):
        setattr(score._player, getter, forbidden_getter)
    score._player.durationChanged.emit(10_000)
    score._player.advance(9000)
    trace._last_gui_tick = time.monotonic() - 3.0
    trace._check_gui_stall()
    trace.stop()
    app.processEvents()
    log = (tmp_path / "trace.log").read_text(encoding="utf-8")
    assert "audio source='original.wav'" in log
    assert "audio snapshot position=0 duration=10000 media=LoadedMedia state=PlayingState" in log
    assert "audio position=8000 duration=10000" in log
    assert "audio media=BufferingMedia" in log
    assert "audio error=ResourceError message='test error'" in log
    assert "violin source='violin.wav'" in log
    assert "violin snapshot position=0 duration=10000 media=LoadedMedia state=PlayingState" in log
    assert "violin position=9000 duration=10000" in log
    assert "gui-heartbeat" in log
    assert "GUI_STALL heartbeat_age=" in log and "main_thread_stack:" in log
