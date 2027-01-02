"""The WSLg audio bridge uses local WAV files for every audible stream."""

from __future__ import annotations

import os
import sys
import threading
import time

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QObject, QUrl, Signal
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QApplication

from app.audio import paplay_player


def _fake_paplay(tmp_path, monkeypatch):
    capture = tmp_path / "captured.wav"
    args = tmp_path / "paplay-args.txt"
    fake_paplay = tmp_path / "paplay"
    fake_paplay.write_text(
        f"#!{sys.executable}\n"
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "Path(os.environ['VIOLINTRANSCRIBER_TEST_CAPTURE']).write_bytes(Path(sys.argv[-1]).read_bytes())\n"
        "Path(os.environ['VIOLINTRANSCRIBER_TEST_ARGS']).write_text('\\n'.join(sys.argv[1:]))\n"
        "if os.environ.get('VIOLINTRANSCRIBER_TEST_HOLD'): time.sleep(10)\n",
        encoding="utf-8",
    )
    fake_paplay.chmod(0o755)
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("VIOLINTRANSCRIBER_TEST_CAPTURE", str(capture))
    monkeypatch.setenv("VIOLINTRANSCRIBER_TEST_ARGS", str(args))
    return capture, args


def test_paplay_player_reports_missing_local_runtime(monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(paplay_player.shutil, "which", lambda command: None if command == "paplay" else "/usr/bin/ffmpeg")
    with pytest.raises(RuntimeError, match="paplay"):
        paplay_player.PaplayMediaPlayer(latency_ms=200)
    assert app is not None


def test_render_command_prepares_timestamped_wav_and_preserves_pitch(tmp_path):
    source = tmp_path / "source.flac"
    output = tmp_path / "segment.wav"
    normal = paplay_player._render_wav_command(source, 1250, 1.0, 44_100, output, 1)
    assert normal[normal.index("-ss") + 1] == "1.250000"
    assert normal[normal.index("-af") + 1] == "pan=stereo|c0=c0|c1=c0,afade=t=in:st=0:d=0.008"
    assert normal[-2:] == ["-y", str(output)]

    slow = paplay_player._render_wav_command(source, 0, 0.25, 44_100, output)
    assert slow[slow.index("-af") + 1] == "atempo=0.5,atempo=0.5,afade=t=in:st=0:d=0.008"


def test_paplay_stream_plays_wav_file_directly_at_normal_speed(tmp_path, monkeypatch):
    source = tmp_path / "source.wav"
    sf.write(source, np.zeros(4410), 44_100)
    capture, args = _fake_paplay(tmp_path, monkeypatch)
    ready = threading.Event()
    finished = threading.Event()
    problems = []

    stream = paplay_player._PulseStream(
        source, 0, 1.0, 44_100, 200, 1.0, 1,
        ready.set, lambda problem: (problems.append(problem), finished.set()),
        direct_wav_start=True,
    )
    stream.start()
    assert ready.wait(2)
    assert not args.exists()  # paplay waits until Qt has aligned its clock.
    assert stream._ffmpeg is None
    stream.release()
    assert finished.wait(5)
    assert problems == [None]
    assert capture.read_bytes() == source.read_bytes()
    assert "--latency-msec=200" in args.read_text()
    assert args.read_text().splitlines()[-1] == str(source)


def test_paplay_seek_renders_segment_to_file_before_playback(tmp_path, monkeypatch):
    source = tmp_path / "source.flac"
    sample_rate = 44_100
    time_axis = np.arange(sample_rate) / sample_rate
    sf.write(source, 0.3 * np.sin(2 * np.pi * 440 * time_axis), sample_rate)
    capture, args = _fake_paplay(tmp_path, monkeypatch)
    ready = threading.Event()
    finished = threading.Event()
    problems = []

    stream = paplay_player._PulseStream(
        source, 250, 1.0, sample_rate, 200, 1.0, 1,
        ready.set, lambda problem: (problems.append(problem), finished.set()),
    )
    stream.start()
    assert ready.wait(10)
    segment_path = stream.paplay_command[-1]
    segment = sf.info(segment_path)
    assert segment.samplerate == sample_rate
    assert segment.channels == 2
    assert segment.subtype == "PCM_16"
    assert 0 < segment.frames < sample_rate
    assert "--raw" not in stream.paplay_command
    assert not args.exists()

    stream.release()
    assert finished.wait(5)
    assert problems == [None]
    captured = sf.info(capture)
    assert captured.frames == segment.frames
    assert captured.channels == 2
    assert str(segment_path) in args.read_text()
    assert not os.path.exists(segment_path)


def test_stopping_prepared_stream_cancels_before_paplay(tmp_path, monkeypatch):
    source = tmp_path / "source.wav"
    sf.write(source, np.zeros(44100), 44_100)
    capture, args = _fake_paplay(tmp_path, monkeypatch)
    ready = threading.Event()
    finished = threading.Event()
    problems = []

    stream = paplay_player._PulseStream(
        source, 0, 1.0, 44_100, 200, 1.0, 1,
        ready.set, lambda problem: (problems.append(problem), finished.set()),
        direct_wav_start=True,
    )
    stream.start()
    assert ready.wait(2)
    stream.stop()
    assert finished.wait(2)
    assert problems == [None]
    assert not args.exists()
    assert not capture.exists()


def test_paplay_transport_aligns_qt_clock_after_each_prepare(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    source = tmp_path / "source.wav"
    sample_rate = 44_100
    time_axis = np.arange(sample_rate * 2) / sample_rate
    sf.write(source, 0.1 * np.sin(2 * np.pi * 440 * time_axis), sample_rate)
    streams = []

    class FakeStream:
        def __init__(self, path, position_ms, rate, actual_rate, latency_ms, gain, channels, ready, finished, *, direct_wav_start=False, windows=False):
            self.arguments = (path, position_ms, rate, actual_rate, latency_ms, gain, channels, direct_wav_start)
            self.position_ms = position_ms
            self._ready = ready
            self.stopped = False
            streams.append(self)

        def start(self):
            self._ready()

        def stop(self):
            self.stopped = True

        def release(self):
            pass

    monkeypatch.setattr(paplay_player, "_PulseStream", FakeStream)
    player = paplay_player.PaplayMediaPlayer(latency_ms=200)
    player.setSource(QUrl.fromLocalFile(str(source)))
    deadline = time.monotonic() + 3
    while player.mediaStatus() not in (
        QMediaPlayer.MediaStatus.LoadedMedia,
        QMediaPlayer.MediaStatus.BufferedMedia,
        QMediaPlayer.MediaStatus.BufferingMedia,
    ) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert player.mediaStatus() in (
        QMediaPlayer.MediaStatus.LoadedMedia,
        QMediaPlayer.MediaStatus.BufferedMedia,
        QMediaPlayer.MediaStatus.BufferingMedia,
    )

    player.play()
    deadline = time.monotonic() + 1
    while not streams and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert len(streams) == 1
    assert streams[0].arguments[3:5] == (sample_rate, 200)
    assert streams[0].arguments[7]
    assert player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
    assert player.audioBufferOutput() is None

    initial_position = player.position()
    deadline = time.monotonic() + 0.4
    while time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert player.position() > initial_position + 100

    player.setPosition(300)
    deadline = time.monotonic() + 1
    while len(streams) < 2 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert streams[0].stopped
    assert len(streams) == 2
    assert streams[1].arguments[1] >= 290
    assert not streams[1].arguments[7]
    assert player.position() == 300
    assert player.playbackState() == QMediaPlayer.PlaybackState.PlayingState

    player.setPlaybackRate(0.75)
    deadline = time.monotonic() + 1
    while len(streams) < 3 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert streams[1].stopped
    assert streams[2].arguments[2] == 0.75

    class Output(QObject):
        volumeChanged = Signal(float)
        mutedChanged = Signal(bool)

        def __init__(self):
            super().__init__()
            self.level = 0.4
            self.muted = False

        def volume(self):
            return self.level

        def isMuted(self):
            return self.muted

    output = Output()
    player.setAudioOutput(output)
    assert player._gain == 0.4
    preparation_states = []
    player.stream_preparing.connect(preparation_states.append)
    output.muted = True
    output.mutedChanged.emit(True)
    assert player._gain == 0.0
    output.muted = False
    output.level = 0.8
    output.mutedChanged.emit(False)
    output.volumeChanged.emit(0.8)
    assert player._gain == 0.8
    deadline = time.monotonic() + 1
    while len(streams) < 4 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert streams[2].stopped
    assert streams[3].arguments[5] == 0.8
    assert True in preparation_states
    assert preparation_states[-1] is False

    player._on_stream_finished(player._stream_serial - 1, "old failure")
    assert player._stream is not None
    player.pause()
    assert streams[3].stopped
    assert player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    player.stop()

    float_source = tmp_path / "float-source.wav"
    sf.write(float_source, np.zeros(sample_rate, dtype=np.float32), sample_rate, subtype="FLOAT")
    player.setSource(QUrl.fromLocalFile(str(float_source)))
    deadline = time.monotonic() + 3
    while player.mediaStatus() not in (
        QMediaPlayer.MediaStatus.LoadedMedia,
        QMediaPlayer.MediaStatus.BufferedMedia,
        QMediaPlayer.MediaStatus.BufferingMedia,
    ) and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    player.play()
    deadline = time.monotonic() + 1
    while len(streams) < 5 and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert len(streams) == 5
    assert not streams[4].arguments[7]
    player.stop()
