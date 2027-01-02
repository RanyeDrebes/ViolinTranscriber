from __future__ import annotations

import os
from unittest.mock import MagicMock

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QApplication

from app.audio.loader import load_audio_summary
from app.audio.playback import PREVIEW_PEAK, prepare_playback
from app.notation.score_audio import render_score_audio
from app.notation.score_model import ScoreDocument, ScoreNote, ScoreSettings
from app.ui import audio_page, score_page
from app.ui.playback import (
    ProcessAudioOutput, configure_audio_backend, make_audio_output, make_media_player,
    selected_audio_backend, set_player_rate,
)


@pytest.mark.parametrize("source_rate", [44_100, 48_000])
def test_high_float_peaks_are_reduced_without_resampling(tmp_path, source_rate):
    source = tmp_path / "stem.wav"
    # Cross multiple worker block boundaries with a non-integer number of cycles.
    t = np.arange(330_017) / source_rate
    wave = np.sin(2 * np.pi * 1760 * t)
    samples = np.column_stack((1.34 * wave, 0.3 * wave)).astype("float32")
    sf.write(source, samples, source_rate, subtype="FLOAT")
    summary = load_audio_summary(source)
    prepared = prepare_playback(summary)
    assert prepared.path != source and not prepared.warning
    output, actual_rate = sf.read(prepared.path, dtype="float32")
    assert actual_rate == source_rate
    assert len(output) == len(samples)
    assert np.abs(output).max() < 1
    expected = samples * (PREVIEW_PEAK / np.abs(samples).max())
    # Includes the joins, where independently scaling blocks causes clicks.
    np.testing.assert_allclose(output * prepared.volume_scale, expected, atol=1e-6)
    np.testing.assert_array_equal(sf.read(source, dtype="float32")[0], samples)


def test_near_full_scale_pcm_is_attenuated_before_qt_decode(tmp_path):
    source = tmp_path / "loud-pcm.wav"
    sample_rate = 44_100
    time_axis = np.arange(sample_rate) / sample_rate
    samples = (0.99 * np.sin(2 * np.pi * 9_000 * time_axis)).astype("float32")
    sf.write(source, samples, sample_rate, subtype="PCM_16")
    original, _ = sf.read(source, dtype="float32")

    prepared = prepare_playback(load_audio_summary(source))

    assert prepared.path != source and prepared.path.is_file()
    assert prepared.volume_scale == 1.0
    preview, rate = sf.read(prepared.path, dtype="float32")
    assert rate == sample_rate
    assert np.abs(preview).max() <= PREVIEW_PEAK + 1e-6
    np.testing.assert_allclose(preview, original * (PREVIEW_PEAK / np.abs(original).max()), atol=1e-6)
    np.testing.assert_array_equal(sf.read(source, dtype="float32")[0], original)


def test_direct_playback_and_unavailable_temporary_storage(tmp_path, monkeypatch):
    source = tmp_path / "audio.wav"
    sf.write(source, np.full(4410, 0.1), 44_100)
    summary = load_audio_summary(source)
    direct = prepare_playback(summary)
    assert direct.path == source and direct.volume_scale == 1
    overlevel = tmp_path / "overlevel.wav"
    sf.write(overlevel, np.full(4410, 1.2), 44_100, subtype="FLOAT")
    monkeypatch.setattr("app.audio.playback.TemporaryDirectory", MagicMock(side_effect=OSError("full")))
    fallback = prepare_playback(load_audio_summary(overlevel))
    assert fallback.path == overlevel and "full" in fallback.warning


def test_synthetic_violin_suppresses_folded_high_partial(tmp_path, monkeypatch):
    monkeypatch.setattr("app.notation.score_audio.find_default_soundfont", lambda: None)
    doc = ScoreDocument("Test", tmp_path / "test.mid", ScoreSettings(tempo_bpm=60),
                        (ScoreNote("f7", 101, 0, 1),), ())
    audio, rate = sf.read(render_score_audio(doc, tmp_path / "preview.wav"))
    assert np.max(np.abs(audio)) == pytest.approx(PREVIEW_PEAK, abs=1 / 32768)
    assert not audio[rate + 9:].any()
    fundamental = 440 * 2 ** ((101 - 69) / 12)
    # Measure after the attack and before vibrato starts.
    window = audio[int(.05 * rate):int(.17 * rate), 0]
    tapered = window * np.hanning(len(window))
    phase = 2j * np.pi * np.arange(len(window)) / rate

    def magnitude(hz):
        return abs(np.dot(tapered, np.exp(phase * hz)))

    assert magnitude(rate - 10 * fundamental) < 0.001 * magnitude(fundamental)


def test_score_obeys_volume_and_rate_before_and_after_first_play(monkeypatch):
    app = QApplication.instance() or QApplication([])
    output = MagicMock()
    monkeypatch.setattr(score_page, "QAudioOutput", lambda parent: output)

    class SilentPlayer(score_page.QMediaPlayer):
        def setAudioOutput(self, audio_output):
            pass

    monkeypatch.setattr(score_page, "QMediaPlayer", SilentPlayer)
    page = score_page.ScorePage()
    page.set_volume(70)
    page.set_playback_speed(0.75)
    assert page._player is None
    player = page._ensure_player()
    output.setVolume.assert_called_with(0.7)
    assert player.playbackRate() == 0.75
    page.set_volume(45)
    output.setVolume.assert_called_with(0.45)
    page.play_score()
    assert player.playbackRate() == 1.0
    page.close()
    app.processEvents()


def test_pitch_compensation_bypasses_normal_speed_and_follows_rate_changes():
    class RatePlayer:
        def __init__(self):
            self.rate = 1.0
            self.compensation = True  # Qt's FFmpeg backend default.
            self.calls = []

        def pitchCompensation(self):
            return self.compensation

        def setPitchCompensation(self, enabled):
            self.calls.append(("compensation", enabled))
            self.compensation = enabled

        def playbackRate(self):
            return self.rate

        def setPlaybackRate(self, rate):
            self.calls.append(("rate", rate))
            self.rate = rate

    player = RatePlayer()
    set_player_rate(player, 1.0)
    assert player.calls == [("compensation", False)]
    player.calls.clear()

    set_player_rate(player, 0.75)
    assert player.calls == [("compensation", True), ("rate", 0.75)]
    player.calls.clear()

    set_player_rate(player, 1.0)
    assert player.calls == [("rate", 1.0), ("compensation", False)]
    player.calls.clear()
    set_player_rate(player, 1.0)
    assert player.calls == []


def test_wslg_selects_its_pulseaudio_bridge_even_when_pipewire_was_requested(monkeypatch):
    monkeypatch.setenv("PULSE_SERVER", "unix:/mnt/wslg/PulseServer")
    monkeypatch.delenv("QT_AUDIO_BACKEND", raising=False)
    monkeypatch.delenv("PULSE_LATENCY_MSEC", raising=False)
    configure_audio_backend()
    assert os.environ["QT_AUDIO_BACKEND"] == "pulseaudio"
    assert os.environ["PULSE_LATENCY_MSEC"] == "200"

    monkeypatch.setenv("QT_AUDIO_BACKEND", "pipewire")
    monkeypatch.setenv("PULSE_LATENCY_MSEC", "150")
    configure_audio_backend()
    assert os.environ["QT_AUDIO_BACKEND"] == "pulseaudio"
    assert os.environ["PULSE_LATENCY_MSEC"] == "150"

    monkeypatch.setenv("PULSE_SERVER", "unix:/run/user/1000/pulse/native")
    monkeypatch.delenv("QT_AUDIO_BACKEND", raising=False)
    monkeypatch.delenv("PULSE_LATENCY_MSEC", raising=False)
    configure_audio_backend()
    assert "QT_AUDIO_BACKEND" not in os.environ
    assert "PULSE_LATENCY_MSEC" not in os.environ


def test_paplay_output_can_be_selected_without_changing_normal_qt_playback(monkeypatch):
    class QtPlayer:
        def __init__(self, parent):
            self.parent = parent

    parent = object()
    monkeypatch.setenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", "qt")
    qt_player = make_media_player(parent, QtPlayer)
    assert isinstance(qt_player, QtPlayer) and qt_player.parent is parent

    marker = object()
    monkeypatch.setattr("app.audio.paplay_player.PaplayMediaPlayer", lambda owner: marker)
    monkeypatch.setenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", "paplay")
    assert make_media_player(parent, QtPlayer) is marker
    output = make_audio_output(None, lambda _parent: (_ for _ in ()).throw(AssertionError("Qt sink opened")))
    assert isinstance(output, ProcessAudioOutput)
    output.setVolume(0.35)
    assert output.volume() == 0.35
    output.setMuted(True)
    assert output.isMuted()


def test_wslg_automatically_uses_paplay_only_when_local_runtime_is_available(monkeypatch):
    monkeypatch.delenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", raising=False)
    monkeypatch.delenv("QT_QPA_PLATFORM", raising=False)
    monkeypatch.delenv("WSL_INTEROP", raising=False)
    monkeypatch.setenv("PULSE_SERVER", "unix:/mnt/wslg/PulseServer")
    monkeypatch.setattr("app.ui.playback.shutil.which", lambda command: f"/usr/bin/{command}")
    assert selected_audio_backend() == "paplay"

    monkeypatch.setattr("app.ui.playback.shutil.which", lambda command: None if command == "paplay" else "/usr/bin/ffmpeg")
    assert selected_audio_backend() == "qt"
    monkeypatch.setenv("QT_QPA_PLATFORM", "offscreen")
    assert selected_audio_backend() == "qt"
    monkeypatch.setenv("VIOLINTRANSCRIBER_AUDIO_BACKEND", "paplay")
    assert selected_audio_backend() == "paplay"


class _ClockPlayer(QMediaPlayer):
    """Control the audio clock independently of the Qt event loop and hardware."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.state = self.PlaybackState.StoppedState
        self.status = self.MediaStatus.BufferedMedia
        self.cursor = 0
        self.outputs = []
        self.plays = 0

    def setAudioOutput(self, output):
        self.outputs.append(output)

    def audioOutput(self):
        return self.outputs[-1]

    def setSource(self, source):
        self.url = source

    def position(self):
        return self.cursor

    def setPosition(self, value):
        self.cursor = value
        self.positionChanged.emit(value)

    def duration(self):
        return 60000

    def isSeekable(self):
        return True

    def mediaStatus(self):
        return self.status

    def playbackState(self):
        return self.state

    def play(self):
        self.plays += 1
        self.state = self.PlaybackState.PlayingState
        self.playbackStateChanged.emit(self.state)

    def pause(self):
        self.state = self.PlaybackState.PausedState
        self.playbackStateChanged.emit(self.state)

    def stop(self):
        self.state = self.PlaybackState.StoppedState
        self.playbackStateChanged.emit(self.state)


def test_track_and_violin_players_take_turns(monkeypatch, tmp_path):
    from app.main import MainWindow
    from app.ui.tablature_page import TablaturePage

    app = QApplication.instance() or QApplication([])
    for module in (audio_page, score_page):
        monkeypatch.setattr(module, "QMediaPlayer", _ClockPlayer)
        monkeypatch.setattr(module, "QAudioOutput", lambda parent: MagicMock())
    monkeypatch.setattr("app.main.TablaturePage", lambda: TablaturePage(library_path=tmp_path / "tabs.json"))
    monkeypatch.setattr("app.ui.separation_page.load_saved_separations", lambda root: [])
    window = MainWindow()
    window.show()
    app.processEvents()
    audio, score = window.audio_page, window.score_page
    path = tmp_path / "original.wav"
    sf.write(path, np.zeros(16000), 8000)
    audio._summary_loaded(load_audio_summary(path), "Original")
    audio.play_range(400, 1800)
    assert audio._playback_timer.isActive()
    score.document = ScoreDocument("Preview", path, ScoreSettings(), (ScoreNote("n", 69, 0, 1),), ())
    monkeypatch.setattr(score, "_prepare_playback", lambda doc: score._ensure_player())
    score.play_score()
    assert not audio._playback_timer.isActive() and audio._play_end_ms is None
    assert audio.player.playbackState() == QMediaPlayer.PlaybackState.PausedState
    violin = score._player
    violin.setPosition(723)
    score.set_playback_speed(0.75)
    window.note_editor_page.play_requested.emit(819)
    assert violin.playbackState() == QMediaPlayer.PlaybackState.PausedState
    assert audio.player.position() == 819 and audio.player.url.toLocalFile() == str(path)
    assert audio.player.plays == 2 and violin.plays == 1
    audio.pause_playback()
    assert audio.player.plays == 2 and violin.plays == 1
    window.close()
    app.processEvents()
