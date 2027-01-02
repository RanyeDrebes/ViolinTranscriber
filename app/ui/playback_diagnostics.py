"""Opt-in playback trace for distinguishing Qt audio stalls from GUI stalls."""

from __future__ import annotations

from datetime import datetime, timezone
import faulthandler
import os
from pathlib import Path
import signal
import sys
import tempfile
import threading
import time
import traceback

from PySide6.QtCore import QObject, QTimer


class PlaybackDiagnostics(QObject):
    """Record both player clocks and an independent GUI event-loop heartbeat.

    Only the Qt thread calls player methods. The watchdog reads plain Python
    timestamps and captures the main thread stack without touching Qt.
    """

    def __init__(self, audio_player, score_page, parent: QObject | None = None, *,
                 log_path: Path | None = None, stall_seconds: float = 2.0,
                 register_signal: bool = True) -> None:
        super().__init__(parent)
        self.path = log_path or Path(tempfile.gettempdir()) / f"violintranscriber-playback-{os.getpid()}.log"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(self.path, os.O_CREAT | os.O_TRUNC | os.O_WRONLY, 0o600)
        self._file = os.fdopen(descriptor, "w", encoding="utf-8", buffering=1)
        self._lock = threading.Lock()
        self._closed = False
        self._score_page = score_page
        self._players: dict[str, object] = {}
        self._samples: dict[str, dict[str, object]] = {}
        self._last_position: dict[str, tuple[int, float]] = {}
        self._last_gui_tick = time.monotonic()
        self._last_stall_log = 0.0
        self._stall_seconds = stall_seconds
        self._main_thread_ident = threading.main_thread().ident
        self._stop_event = threading.Event()
        self._signal_registered = False
        self._log("trace-start pid=%d backend=%s pulse=%s pulse_latency_ms=%s" % (
            os.getpid(), os.environ.get("QT_AUDIO_BACKEND", "auto"),
            bool(os.environ.get("PULSE_SERVER")),
            os.environ.get("PULSE_LATENCY_MSEC", "default"),
        ))
        self._attach("audio", audio_player)
        self._attach_score_player()
        self._timer = QTimer(self)
        self._timer.setInterval(500)
        self._timer.timeout.connect(self._heartbeat)
        self._timer.start()
        self._watchdog = threading.Thread(target=self._watchdog_loop, name="playback-trace-watchdog", daemon=True)
        self._watchdog.start()
        if register_signal and hasattr(signal, "SIGUSR1"):
            try:
                # This C-level handler can dump stacks even if a Qt callback
                # holds the Python main thread. Use `kill -USR1 <pid>` in WSL.
                faulthandler.register(signal.SIGUSR1, file=self._file, all_threads=True)
                self._signal_registered = True
            except (OSError, RuntimeError, ValueError):
                pass
        print(f"ViolinTranscriber playback trace: {self.path}", file=sys.stderr, flush=True)

    def _log(self, message: str) -> None:
        stamp = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
        with self._lock:
            if not self._closed:
                self._file.write(f"{stamp} mono={time.monotonic():.3f} {message}\n")

    @staticmethod
    def _name(value) -> str:
        return getattr(value, "name", str(value))

    def _attach(self, label: str, player) -> None:
        if player is None or self._players.get(label) is player:
            return
        self._players[label] = player
        self._log(f"{label} player-attached transport={type(player).__name__}")
        if hasattr(player, "backend_changed"):
            player.backend_changed.connect(lambda backend: self._log(f"{label} fallback={backend}"))
        player.sourceChanged.connect(lambda source, name=label: self._source_changed(name, source))
        player.mediaStatusChanged.connect(lambda status, name=label: self._media_changed(name, status))
        player.playbackStateChanged.connect(lambda state, name=label: self._state_changed(name, state))
        player.durationChanged.connect(lambda duration, name=label: self._duration_changed(name, duration))
        player.errorOccurred.connect(lambda error, message, name=label: self._log(
            f"{name} error={self._name(error)} message={message!r}"
        ))
        player.positionChanged.connect(lambda position, name=label: self._position_changed(name, position))
        self._source_changed(label, player.source())
        # A lazy violin player can begin loading before the heartbeat discovers
        # it. Sample its current state once here, outside signal delivery.
        try:
            sample = self._samples[label]
            sample.update(
                position=player.position(), duration=player.duration(),
                media=self._name(player.mediaStatus()), state=self._name(player.playbackState()),
            )
            self._log(f"{label} snapshot position={sample['position']} duration={sample['duration']} "
                      f"media={sample['media']} state={sample['state']}")
        except RuntimeError as exc:
            self._log(f"{label} snapshot-unavailable error={exc!r}")

    def _source_changed(self, label: str, source) -> None:
        self._last_position.pop(label, None)
        self._samples[label] = {"position": None, "duration": None, "media": "?", "state": "?"}
        name = Path(source.toLocalFile()).name if source.isLocalFile() else source.toString()
        self._log(f"{label} source={name!r}")

    def _media_changed(self, label: str, status) -> None:
        sample = self._samples[label]
        sample["media"] = self._name(status)
        self._log(f"{label} media={sample['media']} pos={sample['position']} duration={sample['duration']}")

    def _state_changed(self, label: str, state) -> None:
        sample = self._samples[label]
        sample["state"] = self._name(state)
        self._log(f"{label} state={sample['state']} pos={sample['position']} duration={sample['duration']}")

    def _duration_changed(self, label: str, duration: int) -> None:
        sample = self._samples[label]
        sample["duration"] = duration
        self._log(f"{label} duration={duration} pos={sample['position']}")

    def _position_changed(self, label: str, position: int) -> None:
        now = time.monotonic()
        sample = self._samples[label]
        sample["position"] = position
        previous = self._last_position.get(label)
        duration = sample["duration"]
        near_end = isinstance(duration, int) and duration > 0 and position >= duration - 3000
        interval = 0.25 if near_end else 1.0
        if previous is not None and now - previous[1] < interval and abs(position - previous[0]) < 2000:
            return
        self._last_position[label] = (position, now)
        self._log(f"{label} position={position} duration={duration} media={sample['media']} "
                  f"state={sample['state']}")

    def _attach_score_player(self) -> None:
        self._attach("violin", getattr(self._score_page, "_player", None))

    def _heartbeat(self) -> None:
        self._last_gui_tick = time.monotonic()
        self._attach_score_player()
        self._log("gui-heartbeat")

    def _watchdog_loop(self) -> None:
        while not self._stop_event.wait(0.5):
            self._check_gui_stall()

    def _check_gui_stall(self) -> None:
        now = time.monotonic()
        age = now - self._last_gui_tick
        if age <= self._stall_seconds or now - self._last_stall_log < self._stall_seconds:
            return
        self._last_stall_log = now
        frame = sys._current_frames().get(self._main_thread_ident)
        stack = "".join(traceback.format_stack(frame, limit=20))[-6000:] if frame is not None else "unavailable"
        self._log(f"GUI_STALL heartbeat_age={age:.2f}s main_thread_stack:\n{stack}")

    def stop(self) -> None:
        if self._closed:
            return
        self._timer.stop()
        self._stop_event.set()
        self._log("trace-stop")
        if self._signal_registered:
            faulthandler.unregister(signal.SIGUSR1)
            self._signal_registered = False
        with self._lock:
            self._closed = True
            self._file.close()
