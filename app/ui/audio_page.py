"""Audio import, waveform preview, playback and A/B source selection."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QObject, QPoint, QSignalBlocker, QThread, QTimer, QUrl, Qt, Signal, Slot
from PySide6.QtGui import QColor, QPainter, QPen, QPixmap, QPolygon
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QProgressBar,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.ui.design import ElidedLabel, icon
from app.ui.import_surface import ImportSurface
from app.ui.playback import make_audio_output, make_media_player, set_player_rate
from app.audio.loader import AudioLoadError, AudioSummary, load_audio_summary
from app.audio.playback import PlaybackSource, prepare_playback


class _SummaryWorker(QObject):
    completed = Signal(object, str, object)
    failed = Signal(str)
    finished = Signal()

    def __init__(self, path: Path, label: str) -> None:
        super().__init__()
        self.path = path
        self.label = label

    @Slot()
    def run(self) -> None:
        try:
            summary = load_audio_summary(self.path)
            playback = prepare_playback(summary)
            self.completed.emit(summary, self.label, playback)
        except (AudioLoadError, OSError, ValueError) as exc:
            self.failed.emit(str(exc))
        finally:
            self.finished.emit()


class WaveformWidget(QWidget):
    seek_requested = Signal(int)
    selection_changed = Signal(float, float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(82)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.tint = "#b8a1ff"
        self.setCursor(Qt.CursorShape.CrossCursor)
        self._mins: tuple[float, ...] = ()
        self._maxs: tuple[float, ...] = ()
        self._duration = 0.0
        self._timeline_duration = 0.0
        self._position = 0.0
        self._drag_origin: float | None = None
        self._selection: tuple[float, float] | None = None
        self._waveform_cache: QPixmap | None = None

    def set_audio(self, summary: AudioSummary, timeline_duration: float | None = None) -> None:
        self._mins = summary.waveform_min
        self._maxs = summary.waveform_max
        self._duration = summary.duration_seconds
        self._timeline_duration = max(self._duration, timeline_duration or self._duration)
        self._position = 0.0
        self._selection = None
        self._waveform_cache = None
        self.update()

    def set_position(self, milliseconds: int) -> None:
        self._position = max(0.0, min(self._timeline_duration, milliseconds / 1000.0))
        self.update()

    def set_selection(self, selection: tuple[float, float] | None) -> None:
        self._selection = selection
        self.update()

    def selection(self) -> tuple[float, float] | None:
        return self._selection

    def _time_at(self, x: float) -> float:
        usable = max(1.0, self.width() - 32.0)
        fraction = max(0.0, min(1.0, (x - 16.0) / usable))
        return fraction * self._timeline_duration

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() == Qt.MouseButton.LeftButton and self._duration > 0:
            self._drag_origin = self._time_at(event.position().x())
            self._selection = (self._drag_origin, self._drag_origin)
            self.selection_changed.emit(*self._selection)
            self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag_origin is not None:
            end = self._time_at(event.position().x())
            self._selection = (min(self._drag_origin, end), max(self._drag_origin, end))
            self.selection_changed.emit(*self._selection)
            self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._drag_origin is None:
            return
        end = self._time_at(event.position().x())
        start = self._drag_origin
        self._drag_origin = None
        if abs(end - start) < 0.08:
            self._selection = (end, end)
            self.selection_changed.emit(*self._selection)
            self.seek_requested.emit(round(end * 1000))
        else:
            self._selection = (min(start, end), max(start, end))
            self.selection_changed.emit(*self._selection)
        self.update()

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._waveform_cache = None
        super().resizeEvent(event)

    def _render_waveform_cache(self) -> None:
        if self.width() <= 0 or self.height() <= 0:
            return
        cache = QPixmap(self.size() * self.devicePixelRatioF())
        cache.setDevicePixelRatio(self.devicePixelRatioF())
        cache.fill(QColor("#15151f"))
        painter = QPainter(cache)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        plot_left, plot_right = 16, max(17, self.width() - 16)
        mid = (self.height() + 19) // 2
        self._draw_scale(painter, plot_left, plot_right)
        painter.setPen(QPen(QColor("#434253"), 1))
        painter.drawLine(plot_left, mid, plot_right, mid)
        if self._mins and self._timeline_duration > 0:
            bins = len(self._mins)
            amplitude_scale = max(1.0, (self.height() - 36) / 2.0)
            painter.setPen(QPen(QColor(self.tint), 1))
            width = max(1, plot_right - plot_left)
            audio_width = round(width * min(1.0, self._duration / self._timeline_duration))
            for index, (low, high) in enumerate(zip(self._mins, self._maxs)):
                x = plot_left + round(index * audio_width / bins)
                y1 = mid - round(high * amplitude_scale)
                y2 = mid - round(low * amplitude_scale)
                painter.drawLine(x, y1, x, y2)
        painter.end()
        self._waveform_cache = cache

    def _draw_scale(self, painter: QPainter, left: int, right: int) -> None:
        if self._timeline_duration <= 0:
            return
        interval = self._timeline_duration * 80 / (right - left)
        steps = (0.1, 0.25, 0.5, 1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800, 3600)
        step = next((value for value in steps if value >= interval), interval)
        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        for index in range(int(self._timeline_duration / step) + 1):
            t = index * step
            x = left + round(t * (right - left) / self._timeline_duration)
            painter.setPen(QColor("#2b2c3b"))
            painter.drawLine(x, 20, x, self.height() - 5)
            label = f"{t:g} s" if step < 1 else AudioPage._format_time(round(t * 1000))
            if x + painter.fontMetrics().horizontalAdvance(label) < self.width() - 4:
                painter.setPen(QColor("#a4a4b9"))
                painter.drawText(x, 14, label)

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        del event
        if self._waveform_cache is None or self._waveform_cache.deviceIndependentSize().toSize() != self.size():
            self._render_waveform_cache()
        painter = QPainter(self)
        if self._waveform_cache is not None:
            painter.drawPixmap(0, 0, self._waveform_cache)

        plot_left, plot_right = 16, max(17, self.width() - 16)
        if self._selection and self._timeline_duration > 0:
            scale = (plot_right - plot_left) / self._timeline_duration
            x1 = plot_left + round(self._selection[0] * scale)
            x2 = plot_left + round(self._selection[1] * scale)
            if x2 > x1:
                painter.fillRect(x1, 20, x2 - x1, self.height() - 25, QColor(184, 161, 255, 54))
                painter.setPen(QColor("#d9c8ff"))
                for edge in (x1, x2):
                    painter.drawLine(edge, 20, edge, self.height() - 5)
        if self._timeline_duration > 0:
            x = plot_left + round(self._position / self._timeline_duration * (plot_right - plot_left))
            painter.setPen(QPen(QColor("#ffc278"), 1))
            painter.drawLine(x, 20, x, self.height() - 5)
            painter.setBrush(QColor("#ffc278"))
            painter.drawPolygon(QPolygon([QPoint(x - 4, 20), QPoint(x + 4, 20), QPoint(x, 25)]))
        painter.end()


class TrackWaveformRow(QFrame):
    active_requested = Signal(str)

    def __init__(
        self,
        label: str,
        summary: AudioSummary,
        active: bool,
        timeline_duration: float,
        parent: QWidget | None = None,
        *,
        number: int = 0,
    ) -> None:
        super().__init__(parent)
        self.setObjectName("activeTrack" if active else "infoCard")
        self.setMinimumHeight(124)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(15, 8, 8, 8)
        layout.setSpacing(12)
        labels_widget = QWidget(self)
        labels_widget.setFixedWidth(164)
        labels = QVBoxLayout(labels_widget)
        labels.setContentsMargins(0, 0, 0, 0)
        labels.setSpacing(5)
        labels.addStretch()
        name = f"Vergleich {number}" if label.startswith("Vergleich: ") else label
        title = ElidedLabel(name)
        title.setObjectName("metricValue")
        title.setToolTip(label)
        filename = ElidedLabel(summary.path.name)
        filename.setObjectName("mutedText")
        filename.setToolTip(str(summary.path))
        labels.addWidget(title)
        labels.addWidget(filename)
        labels.addSpacing(3)
        self.active_button = QPushButton(" Aktiv" if active else " Auswählen")
        self.active_button.setIcon(icon("headphones", "#d9c8ff" if active else "#c4c4d6", 15))
        self.active_button.setObjectName("audible")
        self.active_button.setEnabled(not active)
        self.active_button.setToolTip("Aktive Spur" if active else "Für Wiedergabe und Analyse auswählen")
        self.active_button.clicked.connect(lambda: self.active_requested.emit(label))
        labels.addWidget(self.active_button, 0, Qt.AlignmentFlag.AlignLeft)
        labels.addStretch()
        layout.addWidget(labels_widget)
        self.waveform = WaveformWidget(self)
        tints = ("#b8a1ff", "#62dfc0", "#ffba85", "#91cfff", "#e4a4d5")
        self.waveform.tint = tints[number % len(tints)]
        self.waveform.set_audio(summary, timeline_duration)
        layout.addWidget(self.waveform, 1)


class _TrackSelector(QComboBox):
    def wheelEvent(self, event) -> None:  # noqa: N802 - Qt API
        # Scrolling past the transport must never silently change the source.
        if self.view().isVisible():
            super().wheelEvent(event)
        else:
            event.ignore()


class AudioPage(QWidget):
    summary_changed = Signal(object)
    position_changed = Signal(int)
    playback_state_changed = Signal(bool)
    tracks_restored = Signal(str)
    score_import_requested = Signal()
    project_open_requested = Signal()
    analysis_requested = Signal()
    separation_requested = Signal()
    volume_changed = Signal(int)
    standalone_playback_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summaries: dict[str, AudioSummary] = {}
        self._playback_sources: dict[str, PlaybackSource] = {}
        self._volume_scale = 1.0
        self._pending_label = "Original"
        self._load_queue: list[tuple[Path, str]] = []
        self._activate_on_load: set[Path] = set()
        self._loading_path: Path | None = None
        self._load_thread: QThread | None = None
        self._load_worker: _SummaryWorker | None = None
        self._play_end_ms: int | None = None
        self._selection: tuple[float, float] | None = None
        self._track_rows: dict[str, TrackWaveformRow] = {}
        self._restore_active_label: str | None = None
        self._pending_play_source: tuple[Path, float, float] | None = None
        self._pending_seek_source: tuple[Path, float] | None = None
        self._pending_seek_ms: int | None = None

        self.player = make_media_player(self, QMediaPlayer)
        if hasattr(self.player, "stream_error"):
            self.player.stream_error.connect(
                lambda message: QMessageBox.warning(self, "Audioausgabe fehlgeschlagen", message)
            )
        self.audio_output = make_audio_output(self, QAudioOutput)
        self.player.setAudioOutput(self.audio_output)
        self.audio_output.setVolume(0.85)
        set_player_rate(self.player, 1.0)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        heading = QHBoxLayout()
        title_block = QVBoxLayout()
        title_block.setSpacing(4)
        self.title = QLabel("Audio importieren")
        self.title.setObjectName("pageTitle")
        self.filename_label = ElidedLabel()
        self.filename_label.setTextFormat(Qt.TextFormat.PlainText)
        self.filename_label.setObjectName("mutedText")
        self.filename_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        title_block.addWidget(self.title)
        title_block.addWidget(self.filename_label)
        heading.addLayout(title_block, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setTextVisible(False)
        self.progress.setFixedSize(100, 7)
        self.progress.hide()
        heading.addWidget(self.progress)
        self.youtube_button = QPushButton(icon("download"), " YouTube → WAV")
        self.youtube_button.setToolTip("Berechtigtes Video als WAV speichern und als Original laden")
        self.youtube_button.clicked.connect(self.open_video_import)
        heading.addWidget(self.youtube_button)
        self.open_button = QPushButton(icon("folder"), " Original öffnen")
        self.open_button.clicked.connect(self.open_original)
        heading.addWidget(self.open_button)
        self.compare_button = QPushButton(icon("plus", "#1a1230"), " Vergleichsspuren")
        self.compare_button.setObjectName("primaryButton")
        self.compare_button.setToolTip("Eine oder mehrere Vergleichsspuren hinzufügen")
        self.compare_button.clicked.connect(self.open_comparison)
        heading.addWidget(self.compare_button)
        root.addLayout(heading)

        self.welcome = ImportSurface()
        self.welcome.drop.choose.clicked.connect(self.open_original)
        self.welcome.drop.files_dropped.connect(self._drop_audio)
        self.welcome.notes.clicked.connect(self.score_import_requested)
        self.welcome.project.clicked.connect(self.project_open_requested)
        root.addWidget(self.welcome, 1)

        self.studio = QWidget()
        studio = QVBoxLayout(self.studio)
        studio.setContentsMargins(0, 0, 0, 0)
        studio.setSpacing(12)
        file_row = QHBoxLayout()
        file_row.addWidget(QLabel("Aktive Spur"))
        self.track_select = _TrackSelector()
        self.track_select.setAccessibleName("Aktive Spur")
        self.track_select.setMinimumContentsLength(12)
        self.track_select.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.track_select.setMaximumWidth(360)
        self.track_select.currentTextChanged.connect(self._select_track)
        file_row.addWidget(self.track_select, 1)
        self.remove_track_button = QPushButton(icon("trash", "#ffafb6"), "")
        self.remove_track_button.setObjectName("dangerButton")
        self.remove_track_button.setToolTip("Aktive Vergleichsspur entfernen")
        self.remove_track_button.setAccessibleName("Vergleichsspur entfernen")
        self.remove_track_button.clicked.connect(self._remove_comparison)
        self.remove_track_button.setEnabled(False)
        file_row.addWidget(self.remove_track_button)
        self.track_count_label = QLabel()
        self.track_count_label.setObjectName("mutedText")
        file_row.addWidget(self.track_count_label)
        file_row.addStretch()
        analyze = QPushButton(icon("analysis"), " Audioanalyse")
        analyze.clicked.connect(self.analysis_requested)
        file_row.addWidget(analyze)
        separate = QPushButton(icon("separation"), " Spurtrennung")
        separate.clicked.connect(self.separation_requested)
        file_row.addWidget(separate)
        studio.addLayout(file_row)

        self.track_view = QScrollArea()
        self.track_view.setWidgetResizable(True)
        self.track_view.setMinimumHeight(155)
        self.track_view.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.track_view_content = QWidget()
        self.track_view_layout = QVBoxLayout(self.track_view_content)
        self.track_view_layout.setContentsMargins(0, 0, 0, 0)
        self.track_view_layout.setSpacing(9)
        self.track_view.setWidget(self.track_view_content)
        studio.addWidget(self.track_view, 1)

        selection_row = QHBoxLayout()
        self.selection_label = QLabel()
        self.selection_label.setObjectName("mutedText")
        selection_row.addWidget(self.selection_label, 1)
        self.section_button = QPushButton(icon("play"), " Abschnitt")
        self.section_button.setToolTip("Nur den markierten Abschnitt auf der aktiven Spur abspielen")
        self.section_button.clicked.connect(self._play_section)
        selection_row.addWidget(self.section_button)
        studio.addLayout(selection_row)
        dock = QFrame()
        dock.setObjectName("panel")
        transport = QHBoxLayout(dock)
        transport.setContentsMargins(14, 11, 14, 11)
        transport.setSpacing(8)
        self.play_button = QPushButton(icon("play", "#1a1230"), "")
        self.play_button.setObjectName("primaryButton")
        self.play_button.clicked.connect(self.play)
        self.pause_button = QPushButton(icon("pause"), "")
        self.pause_button.clicked.connect(self._take_transport)
        self.pause_button.clicked.connect(self.player.pause)
        self.stop_button = QPushButton(icon("stop"), "")
        self.stop_button.clicked.connect(self.stop)
        for button, label in (
            (self.play_button, "Wiedergabe"), (self.pause_button, "Pause"), (self.stop_button, "Stopp"),
        ):
            button.setAccessibleName(label)
            button.setToolTip(label)
            transport.addWidget(button)
        self.play_button.setToolTip("Aktive Spur ab der aktuellen Position abspielen")
        transport.addSpacing(6)
        self.position_label = QLabel("00:00")
        self.duration_label = QLabel("00:00")
        for clock in (self.position_label, self.duration_label):
            clock.setObjectName("time")
        transport.addWidget(self.position_label)
        self.position_slider = QSlider(Qt.Orientation.Horizontal)
        self.position_slider.setAccessibleName("Wiedergabeposition")
        self.position_slider.setRange(0, 1000)
        self.position_slider.sliderMoved.connect(self._seek_slider)
        self.position_slider.sliderPressed.connect(self._begin_slider_seek)
        self.position_slider.sliderReleased.connect(self._finish_slider_seek)
        transport.addWidget(self.position_slider, 1)
        transport.addWidget(self.duration_label)
        transport.addSpacing(9)
        self.volume_button = QPushButton(icon("volume"), "")
        self.volume_button.setObjectName("toolbarIcon")
        self.volume_button.setFlat(True)
        self.volume_button.setAccessibleName("Stummschaltung")
        self.volume_button.clicked.connect(self._toggle_mute)
        self.volume_button.setToolTip("Ton ein- oder ausschalten")
        transport.addWidget(self.volume_button)
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setAccessibleName("Lautstärke")
        self.volume_slider.setFixedWidth(88)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(85)
        self.volume_slider.valueChanged.connect(self._volume_changed)
        transport.addWidget(self.volume_slider)
        studio.addWidget(dock)

        panel = QFrame()
        panel.setObjectName("panel")
        cards = QGridLayout(panel)
        cards.setContentsMargins(18, 12, 18, 12)
        cards.setHorizontalSpacing(12)
        cards.setVerticalSpacing(4)
        self.info_labels: dict[str, QLabel] = {}
        for index, (caption, key) in enumerate((
            ("Dauer", "duration"), ("Abtastrate", "sample_rate"), ("Kanäle / Tiefe", "format"),
            ("RMS", "rms"), ("Peak", "peak"), ("Korrelation", "correlation"),
        )):
            small = QLabel(caption)
            small.setObjectName("mutedText")
            value = QLabel("—")
            value.setObjectName("metricValue")
            cards.addWidget(small, 0, index)
            cards.addWidget(value, 1, index)
            cards.setColumnStretch(index, 1)
            self.info_labels[key] = value
        studio.addWidget(panel)
        root.addWidget(self.studio, 1)

        self.player.positionChanged.connect(self._position_changed)
        self.player.durationChanged.connect(self._duration_changed)
        self.player.playbackStateChanged.connect(self._playback_state_changed)
        self.player.mediaStatusChanged.connect(self._media_status_changed)
        self._playback_timer = QTimer(self)
        self._playback_timer.setInterval(20)
        self._playback_timer.timeout.connect(self._check_selection_end)
        self._refresh_track_view()

    def cancel_pending_playback(self) -> None:
        """Let imports finish, but revoke earlier requests to switch, seek or play."""
        self._activate_on_load.clear()
        self._pending_play_source = None
        self._pending_seek_source = None
        self._pending_seek_ms = None
        self._playback_timer.stop()
        self._play_end_ms = None
        if self._restore_active_label is not None:
            # Keep the project completion signal, without overriding the new choice.
            self._restore_active_label = ""

    def _take_transport(self) -> None:
        self.cancel_pending_playback()
        self.standalone_playback_requested.emit()

    def _drop_audio(self, paths: list[Path]) -> None:
        self._take_transport()
        for index, path in enumerate(paths):
            label = f"Vergleich: {path.name} · {path.parent.name}" if index else "Original"
            self._enqueue_load(path.resolve(), label, activate=index == 0)

    def open_video_import(self) -> None:
        from app.ui.video_import_dialog import VideoImportDialog

        dialog = VideoImportDialog(self)
        try:
            if dialog.exec() and dialog.output is not None:
                self._take_transport()
                self._enqueue_load(dialog.output.resolve(), "Original", activate=True)
        finally:
            dialog.deleteLater()

    def open_original(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Audiodatei öffnen",
            "",
            "Audiodateien (*.wav *.mp3 *.flac *.ogg);;Alle Dateien (*)",
        )
        if path:
            self._take_transport()
            self._enqueue_load(Path(path).expanduser().resolve(), "Original", activate=True)

    def open_comparison(self) -> None:
        if "Original" not in self._summaries:
            QMessageBox.information(self, "Erst Original laden", "Lade zuerst die Originaldatei.")
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Eine oder mehrere Vergleichsspuren öffnen",
            "",
            "Audiodateien (*.wav *.mp3 *.flac *.ogg);;Alle Dateien (*)",
        )
        if paths:
            self._take_transport()
        for selected_path in paths:
            path = Path(selected_path).expanduser().resolve()
            label = f"Vergleich: {path.name} · {path.parent.name}"
            self._enqueue_load(path, label)

    def open_comparison_file(self, path: str | Path, label: str | None = None) -> None:
        """Load a local stem into the existing A/B player."""
        audio_path = Path(path).expanduser().resolve()
        self._take_transport()
        self._enqueue_load(audio_path, label or f"Vergleich: {audio_path.name}", activate=True)

    def project_tracks(self) -> list[dict[str, str]]:
        return [{"label": label, "path": str(summary.path)} for label, summary in self._summaries.items()]

    def summary_for_path(self, path: str | Path) -> AudioSummary | None:
        resolved = Path(path).expanduser().resolve()
        return next((summary for summary in self._summaries.values() if summary.path.resolve() == resolved), None)

    @property
    def current_audio_path(self) -> Path | None:
        summary = self._summaries.get(self.track_select.currentText())
        return summary.path.resolve() if summary is not None else None

    def play_source(self, path: str, position_seconds: float = 0.0, speed: float = 1.0) -> None:
        """Select, load when needed, and play a local track at the requested time."""
        source = Path(path).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(source)
        if source.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg"}:
            raise ValueError("The selected tab source is not a supported audio file.")
        if not 0.25 <= speed <= 1.5 or position_seconds < 0:
            raise ValueError("Playback speed or seek time is outside the supported range.")
        self.cancel_pending_playback()
        summary = self.summary_for_path(source)
        if summary is None:
            self._pending_play_source = (source, position_seconds, speed)
            self._enqueue_load(source, f"Tabulatur: {source.name}", activate=True)
            return
        label = next(name for name, item in self._summaries.items() if item.path.resolve() == source)
        if self.track_select.currentText() != label:
            self._select_loaded_track(label)
        self._start_source_playback(position_seconds, speed)

    def _start_source_playback(self, position_seconds: float, speed: float) -> None:
        self._pending_seek_ms = None
        self._playback_timer.stop()
        self._play_end_ms = None
        self.set_playback_speed(speed)
        target = max(0, round(position_seconds * 1000))
        if self.player.mediaStatus() == QMediaPlayer.MediaStatus.LoadingMedia:
            # A newly selected tab source may not yet be seekable.
            self._pending_seek_ms = target
        else:
            self.player.setPosition(target)
        self.player.play()

    def seek_source(self, path: str, position_seconds: float) -> None:
        source = Path(path).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg"}:
            raise ValueError("The selected tab source is not an available audio file.")
        if position_seconds < 0:
            raise ValueError("Seek time must not be negative.")
        pending = self._pending_play_source
        if pending is not None and pending[0] == source:
            # A skip during import updates the requested start, retaining play
            # intent and rate without taking over the currently loaded track.
            self._pending_play_source = (source, position_seconds, pending[2])
            return
        self.cancel_pending_playback()
        summary = self.summary_for_path(source)
        if summary is None:
            self._pending_seek_source = (source, position_seconds)
            self._enqueue_load(source, f"Tabulatur: {source.name}", activate=True)
            return
        if self.current_audio_path != source:
            label = next(name for name, item in self._summaries.items() if item.path.resolve() == source)
            self._select_loaded_track(label)
        summary = self._summaries.get(self.track_select.currentText())
        limit = summary.duration_seconds if summary is not None else self.player.duration() / 1000
        target = round(min(max(0.0, position_seconds), limit) * 1000)
        self._pending_seek_ms = target
        self._media_status_changed(self.player.mediaStatus())

    @Slot(QMediaPlayer.MediaStatus)
    def _media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if status in (QMediaPlayer.MediaStatus.InvalidMedia, QMediaPlayer.MediaStatus.NoMedia):
            self._pending_seek_ms = None
            return
        # With an external audio sink the Qt clock can stay in BufferingMedia
        # for the entire track. Waiting for BufferedMedia would lose live skips.
        if self._pending_seek_ms is None or status not in (
            QMediaPlayer.MediaStatus.LoadedMedia,
            QMediaPlayer.MediaStatus.BufferingMedia,
            QMediaPlayer.MediaStatus.BufferedMedia,
            QMediaPlayer.MediaStatus.EndOfMedia,
        ):
            return
        target = self._pending_seek_ms
        self._pending_seek_ms = None
        self.player.setPosition(target)

    def set_playback_speed(self, speed: float) -> None:
        if self._pending_play_source is not None:
            if not 0.25 <= speed <= 1.5:
                raise ValueError("Die Wiedergabegeschwindigkeit muss zwischen 0,25× und 1,5× liegen.")
            source, seconds, _ = self._pending_play_source
            self._pending_play_source = (source, seconds, speed)
            return
        set_player_rate(self.player, speed)

    def has_pending_source_request(self, path: Path) -> bool:
        """Check whether the requested tab source is still being imported or positioned."""
        if self._pending_play_source is None and self._pending_seek_source is None and self._pending_seek_ms is None:
            return False
        source = path.expanduser().resolve()
        return (
            (self._pending_play_source is not None and self._pending_play_source[0] == source)
            or (self._pending_seek_source is not None and self._pending_seek_source[0] == source)
            or (self._pending_seek_ms is not None and self.current_audio_path == source)
        )

    def has_pending_load(self) -> bool:
        return self._load_thread is not None or bool(self._load_queue)

    def restore_project_tracks(self, tracks: list[dict[str, str]], active_label: str) -> None:
        """Clear current tracks and asynchronously restore project-owned audio assets."""
        if self.has_pending_load():
            raise RuntimeError("Warte, bis der aktuelle Audioimport abgeschlossen ist.")
        self._take_transport()
        self.player.stop()
        self.player.setSource(QUrl())
        self._summaries.clear()
        self._playback_sources.clear()
        self._selection = None
        self._restore_active_label = active_label
        self.track_select.blockSignals(True)
        self.track_select.clear()
        self.track_select.blockSignals(False)
        self._refresh_track_view()
        ordered = sorted(tracks, key=lambda track: (track.get("label") != "Original", track.get("label", "")))
        valid = [track for track in ordered if Path(track.get("path", "")).is_file()]
        for track in valid:
            self._enqueue_load(Path(track["path"]).resolve(), str(track.get("label") or "Vergleichsspur"))
        if not valid:
            self._restore_active_label = None
            self.tracks_restored.emit("")

    def _enqueue_load(self, path: Path, label: str, *, activate: bool = False) -> None:
        for known_label, summary in self._summaries.items():
            if summary.path.resolve() == path:
                if activate and self.track_select.currentText() != known_label:
                    self._select_loaded_track(known_label)
                return
        if activate:
            self._activate_on_load.add(path)
        if self._loading_path == path or any(queued_path == path for queued_path, _ in self._load_queue):
            return
        occupied = set(self._summaries)
        if label == "Original":
            occupied.discard("Original")
        if self._load_thread is not None:
            occupied.add(self._pending_label)
        occupied.update(queued_label for _queued_path, queued_label in self._load_queue)
        base_label = label
        suffix = 2
        while label in occupied:
            label = f"{base_label} ({suffix})"
            suffix += 1
        self._load_queue.append((path, label))
        if self._load_thread is None:
            self._start_next_load()

    def _start_next_load(self) -> None:
        if self._load_thread is not None or not self._load_queue:
            return
        path, label = self._load_queue.pop(0)
        self._loading_path = path
        self._pending_label = label
        self.youtube_button.setEnabled(False)
        self.open_button.setEnabled(False)
        self.compare_button.setEnabled(False)
        self.progress.setVisible(True)
        self.welcome.drop.set_loading(True)
        thread = QThread(self)
        worker = _SummaryWorker(path, label)
        worker.moveToThread(thread)
        thread.started.connect(worker.run)
        worker.completed.connect(self._summary_loaded)
        worker.failed.connect(self._show_load_error)
        worker.finished.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        thread.finished.connect(self._load_finished)
        thread.finished.connect(thread.deleteLater)
        self._load_thread = thread
        self._load_worker = worker
        thread.start()

    @Slot(object, str, object)
    def _summary_loaded(
        self, summary: AudioSummary, label: str, playback: PlaybackSource | None = None,
    ) -> None:
        activate = self._loading_path is None or summary.path in self._activate_on_load
        self._activate_on_load.discard(summary.path)
        if not activate and (
            label in self._summaries or (not self._summaries and self._restore_active_label is None)
        ):
            # A cancelled replacement must not overwrite the current track or
            # create an invisible first import. Project restore loads passively.
            return
        if activate and label == "Original":
            self._selection = None
        if playback is None:
            playback = prepare_playback(summary)
        self._summaries[label] = summary
        self._playback_sources[label] = playback
        with QSignalBlocker(self.track_select):
            if self.track_select.findText(label) < 0:
                self.track_select.addItem(label)
            if activate:
                self.track_select.setCurrentText(label)
        if not activate:
            self._refresh_track_view()
            self._update_track_controls()
            return
        self._display_summary(summary)
        self._set_source(summary, playback)
        pending_seek = self._pending_seek_source
        if pending_seek is not None and pending_seek[0] == summary.path.resolve():
            self._pending_seek_source = None
            self.seek_source(str(summary.path), pending_seek[1])
        pending = self._pending_play_source
        if pending is not None and pending[0] == summary.path.resolve():
            self._pending_play_source = None
            self._start_source_playback(pending[1], pending[2])
        self._update_track_controls()

    @Slot(str)
    def _show_load_error(self, message: str) -> None:
        if self._loading_path is not None:
            self._activate_on_load.discard(self._loading_path)
            if self._pending_play_source and self._pending_play_source[0] == self._loading_path:
                self._pending_play_source = None
                self.standalone_playback_requested.emit()
            if self._pending_seek_source and self._pending_seek_source[0] == self._loading_path:
                self._pending_seek_source = None
        QMessageBox.critical(self, "Audioimport fehlgeschlagen", message)

    @Slot()
    def _load_finished(self) -> None:
        self._load_thread = None
        self._load_worker = None
        self._loading_path = None
        self.progress.setVisible(False)
        self.welcome.drop.set_loading(False)
        if self._load_queue:
            self._start_next_load()
        else:
            self.youtube_button.setEnabled(True)
            self.open_button.setEnabled(True)
            self.compare_button.setEnabled(True)
            if self._restore_active_label is not None:
                target_label = self._restore_active_label
                self._restore_active_label = None
                if self._summaries:
                    selected_label = target_label if target_label in self._summaries else next(iter(self._summaries))
                    self._select_loaded_track(selected_label)
                self.tracks_restored.emit(self.track_select.currentText())

    def _remove_comparison(self) -> None:
        label = self.track_select.currentText()
        if not label or label == "Original":
            return
        self._summaries.pop(label, None)
        index = self.track_select.findText(label)
        if index >= 0:
            self.track_select.removeItem(index)
        if "Original" in self._summaries:
            self.track_select.setCurrentText("Original")
        self._playback_sources.pop(label, None)
        self._refresh_track_view()
        self._update_track_controls()

    @Slot(str)
    def remove_comparisons_from_folder(self, folder_path: str) -> None:
        folder = Path(folder_path).expanduser().resolve()
        current_was_removed = False
        for label, summary in tuple(self._summaries.items()):
            path = summary.path.resolve()
            if label == "Original" or (path != folder and folder not in path.parents):
                continue
            if self.track_select.currentText() == label:
                current_was_removed = True
                self.player.stop()
            self._summaries.pop(label, None)
            index = self.track_select.findText(label)
            if index >= 0:
                self.track_select.removeItem(index)
            self._playback_sources.pop(label, None)
        if current_was_removed and "Original" in self._summaries:
            self.track_select.setCurrentText("Original")
        self._refresh_track_view()
        self._update_track_controls()

    def _update_track_controls(self) -> None:
        count = sum(1 for label in self._summaries if label != "Original")
        self.track_count_label.setText(f"{count} Vergleichsspur{'en' if count != 1 else ''}")
        self.remove_track_button.setEnabled(
            bool(self.track_select.currentText()) and self.track_select.currentText() != "Original"
        )

    def _select_track(self, label: str) -> None:
        self._take_transport()
        self._select_loaded_track(label)

    def _select_loaded_track(self, label: str) -> None:
        # A tab or project may select a track internally. This must not release
        # its own transport or invalidate the rest of a multi-file import.
        if self.track_select.currentText() != label:
            with QSignalBlocker(self.track_select):
                self.track_select.setCurrentText(label)
        summary = self._summaries.get(label)
        if summary is None:
            if not self._summaries:
                self.player.stop()
                self.player.setSource(QUrl())
            self._update_track_controls()
            return
        self._display_summary(summary)
        self._set_source(summary, self._playback_sources[label])
        self._update_track_controls()

    def _set_source(self, summary: AudioSummary, playback: PlaybackSource) -> None:
        self._pending_seek_ms = None
        self.player.stop()
        self._playback_timer.stop()
        # Reset the player without overwriting the tab's queued practice rate.
        set_player_rate(self.player, 1.0)
        self._play_end_ms = None
        self._volume_scale = playback.volume_scale
        self.set_volume(self.volume_slider.value())
        self.player.setProperty("originalSource", str(summary.path))
        self.player.setSource(QUrl.fromLocalFile(str(playback.path)))
        if playback.warning:
            self.filename_label.setToolTip(f"{summary.path}\n{playback.warning}")
        elif playback.directory is not None:
            self.filename_label.setToolTip(f"{summary.path}\nTemporäre WAV-Kopie für die Wiedergabe")
        self.position_slider.setValue(0)
        self._set_waveforms_position(0)

    def _toggle_mute(self) -> None:
        muted = not self.audio_output.isMuted()
        self.audio_output.setMuted(muted)
        self.volume_button.setIcon(icon("mute" if muted else "volume"))

    def _volume_changed(self, percentage: int) -> None:
        if self.audio_output.isMuted():
            self._toggle_mute()
        self.set_volume(percentage)
        self.volume_changed.emit(percentage)

    def set_volume(self, percentage: int) -> None:
        percentage = max(0, min(100, int(percentage)))
        self.audio_output.setVolume(percentage / 100.0 * self._volume_scale)
        with QSignalBlocker(self.volume_slider):
            self.volume_slider.setValue(percentage)
        self.volume_slider.setToolTip(f"Lautstärke · {percentage} %")

    def _display_summary(self, summary: AudioSummary) -> None:
        self.summary_changed.emit(summary)
        self.filename_label.setText(summary.path.name)
        self.filename_label.setToolTip(str(summary.path))
        self._refresh_track_view()
        self.position_label.setText("00:00")
        self.duration_label.setText(self._format_time(round(summary.duration_seconds * 1000)))
        self.info_labels["duration"].setText(self._format_time(round(summary.duration_seconds * 1000)))
        self.info_labels["sample_rate"].setText(f"{summary.sample_rate / 1000:g} kHz")
        bit_depth = f"{summary.bit_depth} Bit" if summary.bit_depth else "unbekannt"
        self.info_labels["format"].setText(f"{summary.channels} · {bit_depth}")
        self.info_labels["rms"].setText(self._format_db(summary.rms_dbfs))
        self.info_labels["peak"].setText(self._format_db(summary.peak_dbfs))
        correlation = "Mono" if summary.channels == 1 else (
            "—" if summary.stereo_correlation is None else f"{summary.stereo_correlation:+.3f}"
        )
        self.info_labels["correlation"].setText(correlation)

    def _refresh_track_view(self) -> None:
        while self.track_view_layout.count():
            item = self.track_view_layout.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self._track_rows.clear()
        loaded = bool(self._summaries)
        self.welcome.setVisible(not loaded)
        self.studio.setVisible(loaded)
        self.open_button.setVisible(loaded)
        self.compare_button.setVisible(loaded)
        self.title.setText("Audiospuren" if loaded else "Audio importieren")
        self.section_button.setEnabled(False)
        if not loaded:
            self.filename_label.setText("Lade eine Aufnahme, um Spuren zu trennen und Noten zu erkennen.")
            self.filename_label.setToolTip("")
            return
        if not self._selection:
            self.selection_label.setText("In die Wellenform klicken zum Springen oder ziehen, um einen Abschnitt zu markieren.")
        else:
            self._show_selection(*self._selection)

        timeline_duration = max(summary.duration_seconds for summary in self._summaries.values())
        active_label = self.track_select.currentText()
        for number, (label, summary) in enumerate(self._summaries.items()):
            row = TrackWaveformRow(
                label,
                summary,
                label == active_label,
                timeline_duration,
                self.track_view_content,
                number=number,
            )
            row.active_requested.connect(self._activate_track)
            row.waveform.seek_requested.connect(self.seek)
            row.waveform.selection_changed.connect(
                lambda start, end: self._sync_selection(start, end)
            )
            row.waveform.set_position(self.player.position())
            if self._selection is not None:
                row.waveform.set_selection(self._selection)
            self._track_rows[label] = row
            self.track_view_layout.addWidget(row)

    def _activate_track(self, label: str) -> None:
        self.track_select.setCurrentText(label)

    def _sync_selection(self, start: float, end: float) -> None:
        self._selection = (min(start, end), max(start, end))
        for row in self._track_rows.values():
            row.waveform.set_selection(self._selection)
        self._show_selection(*self._selection)

    def _set_waveforms_position(self, milliseconds: int) -> None:
        for row in self._track_rows.values():
            row.waveform.set_position(milliseconds)

    def play(self) -> None:
        if self.track_select.currentText() not in self._summaries:
            self.open_original()
            return
        self._take_transport()
        self.set_playback_speed(1.0)
        self.player.play()

    def _play_section(self) -> None:
        if self._selection is not None and self.section_button.isEnabled():
            start, end = self._selection
            self.play_range(round(start * 1000), round(end * 1000))

    def stop(self) -> None:
        self._take_transport()
        self.player.stop()

    def seek(self, milliseconds: int) -> None:
        self._take_transport()
        summary = self._summaries.get(self.track_select.currentText())
        duration_ms = round(summary.duration_seconds * 1000) if summary is not None else self.player.duration()
        position_ms = max(0, int(milliseconds))
        if duration_ms > 0:
            position_ms = min(position_ms, duration_ms)
        self.player.setPosition(position_ms)

    def play_from(self, milliseconds: int) -> None:
        """Stop section-limited playback and start the active track at a position."""
        self._take_transport()
        self.set_playback_speed(1.0)
        self.player.setPosition(max(0, milliseconds))
        self.player.play()

    def play_range(self, start_ms: int, end_ms: int) -> None:
        """Audition a note or marked section and pause at its end."""
        summary = self._summaries.get(self.track_select.currentText())
        if summary is None:
            return
        duration_ms = round(summary.duration_seconds * 1000)
        start = min(max(0, start_ms), duration_ms)
        end = min(max(start, end_ms), duration_ms)
        if end - start < 20:
            return
        self._take_transport()
        self.set_playback_speed(1.0)
        self._play_end_ms = end
        self.player.setPosition(start)
        self._playback_timer.start()
        self.player.play()

    def pause_playback(self) -> None:
        self.cancel_pending_playback()
        if hasattr(self.player, "stream_preparing") or self.player.playbackState() == QMediaPlayer.PlaybackState.PlayingState:
            self.player.pause()

    def stop_playback(self) -> None:
        self.cancel_pending_playback()
        self.player.stop()

    def _playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        self.playback_state_changed.emit(state == QMediaPlayer.PlaybackState.PlayingState)

    def _position_changed(self, milliseconds: int) -> None:
        self.position_changed.emit(milliseconds)
        self._set_waveforms_position(milliseconds)
        self.position_label.setText(self._format_time(milliseconds))
        summary = self._summaries.get(self.track_select.currentText())
        duration = round(summary.duration_seconds * 1000) if summary else self.player.duration()
        if duration > 0 and not self.position_slider.isSliderDown():
            self.position_slider.setValue(round(milliseconds / duration * 1000))

    def _duration_changed(self, milliseconds: int) -> None:
        self.duration_label.setText(self._format_time(milliseconds))

    def _seek_slider(self, value: int) -> None:
        if self.position_slider.isSliderDown():
            summary = self._summaries.get(self.track_select.currentText())
            if summary:
                self.position_label.setText(
                    self._format_time(round(value / 1000 * summary.duration_seconds * 1000))
                )

    def _begin_slider_seek(self) -> None:
        self._take_transport()

    def _finish_slider_seek(self) -> None:
        summary = self._summaries.get(self.track_select.currentText())
        if summary:
            self.seek(round(self.position_slider.value() / 1000 * summary.duration_seconds * 1000))

    def _check_selection_end(self) -> None:
        if self._play_end_ms is not None and self.player.position() >= self._play_end_ms:
            self._playback_timer.stop()
            self._play_end_ms = None
            self.player.pause()

    def _show_selection(self, start: float, end: float) -> None:
        def timestamp(seconds: float) -> str:
            ms = round(seconds * 1000)
            return f"{self._format_time(ms)}.{ms % 1000:03d}"

        summary = self._summaries.get(self.track_select.currentText())
        limit = summary.duration_seconds if summary is not None else 0.0
        self.section_button.setEnabled(min(end, limit) - start >= 0.08)
        if end - start >= 0.08:
            caption = f"Markiert {timestamp(start)} – {timestamp(end)}"
            if not self.section_button.isEnabled():
                caption += " · Außerhalb der aktiven Spur"
        else:
            caption = f"Position {timestamp(start)} · Ziehen, um einen Abschnitt zu markieren."
        self.selection_label.setText(caption)

    @staticmethod
    def _format_db(value: float) -> str:
        return "−∞ dBFS" if value == float("-inf") else f"{value:.1f} dBFS"

    @staticmethod
    def _format_time(milliseconds: int) -> str:
        seconds = max(0, milliseconds // 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"
