"""WSLg playback through PulseAudio's `paplay` with an explicit output buffer.

Qt tracks the file for its transport clock and existing UI signals, but only
paplay is connected to the audible sink. This keeps the established seek,
pause and tab synchronization API while bypassing Qt's audio processing.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory
import threading
from typing import Callable
import soundfile as sf
from PySide6.QtCore import QTimer, QUrl, Signal
from PySide6.QtMultimedia import QMediaPlayer


def _atempo_filter(rate: float) -> str:
    """Keep pitch constant across the app's complete 0.25×–1.5× range."""
    if not 0.25 <= rate <= 1.5:
        raise ValueError("Die Wiedergabegeschwindigkeit muss zwischen 0,25× und 1,5× liegen.")
    pieces: list[float] = []
    while rate < 0.5:
        pieces.append(0.5)
        rate /= 0.5
    pieces.append(rate)
    return ",".join(f"atempo={piece:.8g}" for piece in pieces)


def _render_wav_command(
    path: Path,
    position_ms: int,
    rate: float,
    sample_rate: int,
    output_path: Path,
    source_channels: int = 2,
) -> list[str]:
    """Prepare a seekable WAV segment before handing it to paplay."""
    ffmpeg = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-nostdin",
        "-ss", f"{max(0, position_ms) / 1000.0:.6f}", "-i", str(path),
        "-vn",
    ]
    filters: list[str] = []
    if source_channels == 1:
        # ffmpeg's ordinary mono-to-stereo remix applies a -3 dB pan-law gain.
        # A violin preview should retain its original sample amplitude.
        filters.append("pan=stereo|c0=c0|c1=c0")
    if rate != 1.0:
        filters.append(_atempo_filter(rate))
    if filters:
        ffmpeg.extend(("-af", ",".join(filters)))
    ffmpeg.extend(("-ac", "2", "-ar", str(sample_rate), "-c:a", "pcm_s16le", "-f", "wav", "-y", str(output_path)))
    return ffmpeg


def _direct_wav_command(path: Path, latency_ms: int, gain: float) -> list[str]:
    """Use libsndfile in paplay for ordinary WAV playback without a pipe."""
    return [
        "paplay", f"--latency-msec={latency_ms}",
        f"--volume={round(max(0.0, min(1.0, gain)) * 65536)}",
        "--client-name=ViolinTranscriber", str(path),
    ]


class _PulseStream:
    """One restartable file-backed paplay stream, owned by a GUI player."""

    def __init__(
        self,
        path: Path,
        position_ms: int,
        rate: float,
        sample_rate: int,
        latency_ms: int,
        gain: float,
        source_channels: int,
        ready: Callable[[], None],
        finished: Callable[[str | None], None],
        *,
        direct_wav_start: bool = False,
    ) -> None:
        self.position_ms = position_ms
        self._source = path
        self._rate = rate
        self._sample_rate = sample_rate
        self._source_channels = source_channels
        self._latency_ms = latency_ms
        self._gain = gain
        # Match the user's clean standalone `paplay --latency-msec=200 file.wav`
        # path only for an intentional start at zero. A seek to 25 ms must not
        # replay the file from its beginning.
        self._direct_wav = path.suffix.lower() == ".wav" and rate == 1.0 and direct_wav_start and position_ms == 0
        self.ffmpeg_command: list[str] | None = None
        self.paplay_command = _direct_wav_command(path, latency_ms, gain)
        self._ready = ready
        self._finished = finished
        self._cancel = threading.Event()
        self._release = threading.Event()
        self._lock = threading.Lock()
        self._temp_directory: TemporaryDirectory | None = None
        self._ffmpeg: subprocess.Popen | None = None
        self._paplay: subprocess.Popen | None = None
        self._thread = threading.Thread(target=self._run, name="violintranscriber-paplay", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._cancel.set()
        self._release.set()
        with self._lock:
            processes = (self._paplay, self._ffmpeg)
        for process in processes:
            if process is not None and process.poll() is None:
                process.terminate()

    def release(self) -> None:
        """Start paplay after the Qt transport clock has been positioned."""
        self._release.set()

    def _run(self) -> None:
        problem: str | None = None
        try:
            playback_path = self._source
            if not self._direct_wav:
                self._temp_directory = TemporaryDirectory(prefix="violintranscriber-paplay-", ignore_cleanup_errors=True)
                playback_path = Path(self._temp_directory.name) / "segment.wav"
                self.ffmpeg_command = _render_wav_command(
                    self._source, self.position_ms, self._rate, self._sample_rate,
                    playback_path, self._source_channels,
                )
                ffmpeg = subprocess.Popen(
                    self.ffmpeg_command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                with self._lock:
                    self._ffmpeg = ffmpeg
                while not self._cancel.is_set():
                    try:
                        ffmpeg.wait(timeout=0.1)
                        break
                    except subprocess.TimeoutExpired:
                        continue
                if self._cancel.is_set():
                    return
                if ffmpeg.returncode != 0:
                    raise RuntimeError(f"FFmpeg beendete die Audiovorbereitung mit Fehler {ffmpeg.returncode}.")
                if not playback_path.is_file() or sf.info(playback_path).frames <= 0:
                    raise RuntimeError("Der gewählte Audioabschnitt enthält keine abspielbaren Samples.")
            self.paplay_command = _direct_wav_command(playback_path, self._latency_ms, self._gain)
            if self._cancel.is_set():
                return
            self._ready()
            self._release.wait()
            if self._cancel.is_set():
                return
            paplay = subprocess.Popen(
                self.paplay_command, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            with self._lock:
                self._paplay = paplay
            if self._cancel.is_set():
                return
            # paplay reads a complete local WAV file rather than a live decoder
            # pipe, so a busy decoder cannot starve the PulseAudio client.
            while not self._cancel.is_set():
                try:
                    paplay.wait(timeout=0.25)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if not self._cancel.is_set():
                if paplay.returncode != 0:
                    problem = f"paplay beendete die Audioausgabe mit Fehler {paplay.returncode}."
        except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
            if not self._cancel.is_set():
                problem = f"PulseAudio-Ausgabe fehlgeschlagen: {exc}"
        finally:
            self.stop()
            with self._lock:
                processes = (self._paplay, self._ffmpeg)
            for process in processes:
                if process is not None:
                    try:
                        process.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        process.kill()
                        process.wait()
                    for pipe in (process.stdin, process.stdout, process.stderr):
                        if pipe is not None and not pipe.closed:
                            pipe.close()
            if self._temp_directory is not None:
                self._temp_directory.cleanup()
            self._finished(problem)


class PaplayMediaPlayer(QMediaPlayer):
    """QMediaPlayer transport clock with audible output from file-backed paplay.

    The application can use the same signals and transport methods as before.
    ``setAudioOutput`` keeps the existing volume/mute widget but does not attach
    Qt's audio sink. Only the local paplay process produces sound.
    """

    _stream_ready = Signal(int)
    _stream_finished = Signal(int, object)
    stream_preparing = Signal(bool)
    stream_started = Signal()
    stream_error = Signal(str)

    def __init__(self, parent=None, *, latency_ms: int | None = None) -> None:
        super().__init__(parent)
        value = latency_ms if latency_ms is not None else int(os.environ.get("PULSE_LATENCY_MSEC", "200"))
        if not 20 <= value <= 2000:
            raise ValueError("PulseAudio-Puffer muss zwischen 20 und 2000 ms liegen.")
        missing = [command for command in ("ffmpeg", "paplay") if shutil.which(command) is None]
        if missing:
            raise RuntimeError("Für die WSLg-Audioausgabe fehlen: " + ", ".join(missing))
        self._latency_ms = value
        self._audio_output = None
        self._gain = 1.0
        self._stream: _PulseStream | None = None
        self._stream_serial = 0
        self._wants_audio = False
        self._direct_start_pending = False
        self._gain_restart = QTimer(self)
        self._gain_restart.setSingleShot(True)
        self._gain_restart.setInterval(120)
        self._gain_restart.timeout.connect(self._restart_for_gain)
        self._stream_ready.connect(self._on_stream_ready)
        self._stream_finished.connect(self._on_stream_finished)
        self.mediaStatusChanged.connect(self._on_media_status)

    def setAudioOutput(self, output) -> None:  # noqa: N802 - Qt API
        if self._audio_output is not None:
            try:
                self._audio_output.volumeChanged.disconnect(self._update_gain)
                self._audio_output.mutedChanged.disconnect(self._update_gain)
            except (TypeError, RuntimeError):
                pass
        self._audio_output = output
        if output is not None:
            output.volumeChanged.connect(self._update_gain)
            output.mutedChanged.connect(self._update_gain)
        self._update_gain()

    def _update_gain(self, *_args) -> None:
        output = self._audio_output
        gain = 1.0 if output is None else (
            0.0 if output.isMuted() else float(output.volume())
        )
        if gain != self._gain:
            self._gain = gain
            if self._wants_audio and self._stream is not None:
                self._gain_restart.start()

    def _restart_for_gain(self) -> None:
        if self._wants_audio and self._stream is not None:
            # The replacement WAV is prepared asynchronously. Keep consumers
            # such as the tablature clock attached while Qt is briefly paused.
            self.stream_preparing.emit(True)
            super().pause()
            self._stop_stream()
            self._maybe_start_stream()

    def setSource(self, source: QUrl) -> None:  # noqa: N802 - Qt API
        self._wants_audio = False
        self._direct_start_pending = False
        self._stop_stream()
        self.stream_preparing.emit(False)
        super().setSource(source)

    def play(self) -> None:
        if self._wants_audio and self._stream is not None:
            return
        at_end = self.mediaStatus() == QMediaPlayer.MediaStatus.EndOfMedia
        if at_end:
            self._stop_stream()
            super().setPosition(0)
        if not self._wants_audio:
            self._direct_start_pending = self.position() == 0
        self._wants_audio = True
        # Tell the tab clock to wait even when a direct WAV can start almost
        # immediately. Otherwise its first poll can mistake preparation for a
        # stopped player and detach from playback.
        self.stream_preparing.emit(True)
        # A newly selected source can still be LoadingMedia. The Qt clock
        # starts only after the requested audio file is ready for paplay.
        QTimer.singleShot(0, self._maybe_start_stream)

    def pause(self) -> None:
        self._wants_audio = False
        self._direct_start_pending = False
        self._gain_restart.stop()
        self._stop_stream()
        self.stream_preparing.emit(False)
        super().pause()

    def stop(self) -> None:
        self._wants_audio = False
        self._direct_start_pending = False
        self._gain_restart.stop()
        self._stop_stream()
        self.stream_preparing.emit(False)
        super().stop()

    def setPosition(self, position: int) -> None:  # noqa: N802 - Qt API
        if self._wants_audio:
            super().pause()
        super().setPosition(position)
        if self._wants_audio:
            self.stream_preparing.emit(True)
            self._direct_start_pending = position == 0
            self._stop_stream()
            QTimer.singleShot(0, self._maybe_start_stream)

    def setPlaybackRate(self, rate: float) -> None:  # noqa: N802 - Qt API
        if self._wants_audio:
            super().pause()
        super().setPlaybackRate(rate)
        if self._wants_audio:
            self.stream_preparing.emit(True)
            self._stop_stream()
            QTimer.singleShot(0, self._maybe_start_stream)

    def _on_media_status(self, status: QMediaPlayer.MediaStatus) -> None:
        if status in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
            QMediaPlayer.MediaStatus.BufferingMedia,
        ):
            QTimer.singleShot(0, self._maybe_start_stream)
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            # paplay can still be draining its final buffer. A subsequent play
            # restarts that stream explicitly instead of reusing the old one.
            self._wants_audio = False
            self._direct_start_pending = False

    def _maybe_start_stream(self) -> None:
        if not self._wants_audio or self._stream is not None:
            return
        if self.mediaStatus() not in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
            QMediaPlayer.MediaStatus.BufferingMedia,
        ):
            return
        source = self.source()
        if not source.isLocalFile():
            return
        path = Path(source.toLocalFile())
        if not path.is_file():
            return
        direct_wav_start = self._direct_start_pending and path.suffix.lower() == ".wav" and self.playbackRate() == 1.0
        try:
            info = sf.info(path)
            sample_rate = int(info.samplerate)
            source_channels = int(info.channels)
        except (OSError, RuntimeError):
            sample_rate = 44_100
            source_channels = 2
        self._stream_serial += 1
        serial = self._stream_serial
        stream = _PulseStream(
            path, self.position(), self.playbackRate(), sample_rate, self._latency_ms,
            self._gain, source_channels,
            lambda: self._stream_ready.emit(serial),
            lambda problem: self._stream_finished.emit(serial, problem),
            direct_wav_start=direct_wav_start,
        )
        self._direct_start_pending = False
        self._stream = stream
        self.stream_preparing.emit(True)
        stream.start()

    def _on_stream_ready(self, serial: int) -> None:
        if serial != self._stream_serial or not self._wants_audio:
            return
        stream = self._stream
        if stream is None:
            return
        # Reset after potentially slow decoding, then let the worker launch
        # paplay. The visible cursor and audible segment share one origin.
        super().setPosition(stream.position_ms)
        super().play()
        stream.release()
        self.stream_preparing.emit(False)
        self.stream_started.emit()

    def _stop_stream(self) -> None:
        stream = self._stream
        self._stream = None
        if stream is not None:
            # Ignore a late ready/finished callback from the cancelled worker.
            self._stream_serial += 1
            stream.stop()

    def _on_stream_finished(self, serial: int, problem: str | None) -> None:
        if serial != self._stream_serial:
            return
        self._stream = None
        self.stream_preparing.emit(False)
        if problem:
            self._wants_audio = False
            self.stream_error.emit(problem)
