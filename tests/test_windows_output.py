"""Exercise WSL transport using a local stdin/stdout host substitute."""

import base64
import os
from pathlib import Path
import threading
import time

import numpy as np
import pytest
import soundfile as sf

from app.audio.paplay_player import _PulseStream
from app.ui.playback import selected_audio_backend


def test_native_output_is_selected_only_for_interactive_wsl(monkeypatch, tmp_path):
    monkeypatch.setenv("PULSE_SERVER", "unix:/mnt/wslg/PulseServer")
    monkeypatch.setenv("WSL_INTEROP", str(tmp_path))
    monkeypatch.delenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.setattr("app.ui.playback.shutil.which", lambda name: name)
    assert selected_audio_backend() == "windows"
    monkeypatch.setenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", "paplay")
    assert selected_audio_backend() == "paplay"
    monkeypatch.setenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", "auto")
    monkeypatch.delenv("WSL_INTEROP")
    assert selected_audio_backend() == "paplay"


def test_windows_worker_prepares_pcm_waits_for_host_and_changes_volume_live(tmp_path, monkeypatch):
    command_log = tmp_path / "commands"
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("TEST_COMMANDS", str(command_log))
    for name, body in (
        ("wslpath", "import sys\nprint(sys.argv[-1])"),
        ("powershell.exe", """
import os, sys
with open(os.environ['TEST_COMMANDS'], 'w', buffering=1) as log:
    log.write(sys.stdin.readline())
    print('READY', flush=True)
    for line in sys.stdin:
        log.write(line)
"""),
    ):
        executable = tmp_path / name
        executable.write_text("#!/usr/bin/python3\n" + body)
        executable.chmod(0o755)
    source = tmp_path / "stück 'probe'.wav"
    sf.write(source, np.zeros(44100), 44100, subtype="FLOAT")
    ready = threading.Event()
    finished = threading.Event()
    problems = []
    worker = _PulseStream(
        source, 200, 1.0, 44100, 200, 0.6, 1, ready.set,
        lambda error: (problems.append(error), finished.set()), windows=True,
    )
    worker.start()
    try:
        assert ready.wait(8), problems
        lines = command_log.read_text().splitlines()
        assert "PLAY" not in lines
        segment = Path(base64.b64decode(lines[0]).decode())
        info = sf.info(segment)
        assert info.subtype == "PCM_16" and info.channels == 2 and info.samplerate == 48000
        assert info.duration == pytest.approx(0.8, abs=0.01)
        worker.release()
        worker.adjust_gain(0.2)
        deadline = time.monotonic() + 2
        while "2000" not in command_log.read_text().splitlines() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert command_log.read_text().splitlines()[1:] == ["6000", "PLAY", "2000"]
    finally:
        worker.stop()
        assert finished.wait(3)
    assert problems == [None]
    assert not segment.exists()


def test_windows_host_failure_retries_once_only_in_automatic_mode(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from app.audio.paplay_player import WindowsMediaPlayer

    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr("app.audio.paplay_player.shutil.which", lambda name: name)
    monkeypatch.delenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", raising=False)
    player = WindowsMediaPlayer()
    player._wants_audio = True
    restarted = []
    errors = []
    changes = []
    player.stream_error.connect(errors.append)
    player.backend_changed.connect(changes.append)
    monkeypatch.setattr(player, "_maybe_start_stream", lambda: restarted.append(player.output_backend))
    player._on_stream_finished(player._stream_serial, "blocked")
    app.processEvents()
    assert changes == restarted == ["paplay"]
    assert errors == []
    player._on_stream_finished(player._stream_serial, "pulse failure")
    assert errors == ["pulse failure"]
    player.stop()

    monkeypatch.setenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", "windows")
    forced = WindowsMediaPlayer()
    forced._wants_audio = True
    forced.stream_error.connect(errors.append)
    forced._on_stream_finished(forced._stream_serial, "no interop")
    assert forced.output_backend == "windows" and errors[-1] == "no interop"
    forced.stop()
