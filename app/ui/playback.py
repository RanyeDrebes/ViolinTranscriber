"""Shared audio output helpers."""

import os
import shutil

from PySide6.QtCore import QObject, Signal
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer


class ProcessAudioOutput(QObject):
    """Volume and mute state for an external player, without a Qt sink."""

    volumeChanged = Signal(float)
    mutedChanged = Signal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._volume = 1.0
        self._muted = False

    def volume(self) -> float:
        return self._volume

    def setVolume(self, volume: float) -> None:  # noqa: N802 - Qt API
        value = max(0.0, min(1.0, float(volume)))
        if value != self._volume:
            self._volume = value
            self.volumeChanged.emit(value)

    def isMuted(self) -> bool:  # noqa: N802 - Qt API
        return self._muted

    def setMuted(self, muted: bool) -> None:  # noqa: N802 - Qt API
        value = bool(muted)
        if value != self._muted:
            self._muted = value
            self.mutedChanged.emit(value)


def configure_audio_backend() -> None:
    """Select WSLg's PulseAudio bridge and request a steadier output buffer."""
    pulse_server = os.environ.get("PULSE_SERVER", "").removeprefix("unix:")
    if pulse_server == "/mnt/wslg/PulseServer":
        os.environ["QT_AUDIO_BACKEND"] = "pulseaudio"
        # WSLg's audio bridge is less tolerant of short client buffers. Scope
        # the latency request to this app process and let an explicit value win.
        os.environ.setdefault("PULSE_LATENCY_MSEC", "200")


def selected_audio_backend() -> str:
    """Prefer the host sound device when Windows interop is available."""
    requested = os.environ.get("VIOLINTRANSCRIBER_AUDIO_BACKEND", "auto").lower()
    if requested in ("qt", "paplay", "windows"):
        return requested
    if requested not in ("", "auto"):
        raise ValueError("VIOLINTRANSCRIBER_AUDIO_BACKEND muss 'auto', 'windows', 'qt' oder 'paplay' sein.")
    pulse_server = os.environ.get("PULSE_SERVER", "").removeprefix("unix:")
    if (
        pulse_server == "/mnt/wslg/PulseServer"
        and os.environ.get("QT_QPA_PLATFORM", "").lower() != "offscreen"
        and shutil.which("ffmpeg") is not None
    ):
        if (os.environ.get("WSL_INTEROP") and os.path.exists(os.environ["WSL_INTEROP"])
                and shutil.which("powershell.exe") and shutil.which("wslpath")):
            return "windows"
        if shutil.which("paplay"):
            return "paplay"
    return "qt"


def make_media_player(parent, qt_player_class=QMediaPlayer) -> QMediaPlayer:
    """Create the selected local transport player."""
    backend = selected_audio_backend()
    if backend == "windows":
        from app.audio.paplay_player import WindowsMediaPlayer

        return WindowsMediaPlayer(parent)
    if backend == "paplay":
        from app.audio.paplay_player import PaplayMediaPlayer

        return PaplayMediaPlayer(parent)
    return qt_player_class(parent)


def make_audio_output(parent, qt_output_class=QAudioOutput):
    """Avoid opening a second audio device for external playback."""
    if selected_audio_backend() in ("windows", "paplay"):
        return ProcessAudioOutput(parent)
    return qt_output_class(parent)


def set_player_rate(player: QMediaPlayer, speed: float) -> None:
    """Use pitch correction only when practice playback changes the speed.

    At 1× the FFmpeg pitch filter has no work to do, but can still process the
    audio. Bypassing it keeps ordinary playback on the shortest decode path.
    """
    if not 0.25 <= speed <= 1.5:
        raise ValueError("Die Wiedergabegeschwindigkeit muss zwischen 0,25× und 1,5× liegen.")
    has_compensation = hasattr(player, "setPitchCompensation")
    # Enable correction before slowing down; remove it only once 1× is back.
    if speed != 1.0 and has_compensation and not player.pitchCompensation():
        player.setPitchCompensation(True)
    if player.playbackRate() != speed:
        player.setPlaybackRate(speed)
    if speed == 1.0 and has_compensation and player.pitchCompensation():
        player.setPitchCompensation(False)
