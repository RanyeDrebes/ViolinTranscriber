"""Background MP4 export for the score, violin tab and selected source audio."""

from __future__ import annotations

from math import ceil
from pathlib import Path

from PySide6.QtCore import QRectF, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QColor, QIcon, QImage, QPainter, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QColorDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.notation.score_model import ScoreDocument
from app.tablature.events import events_from_document
from app.tablature.timing import EventTimeline
from app.ui.design import icon
from app.video.playalong import export_playalong_video, render_playalong_frame


class _VideoPreview(QWidget):
    """Letterbox one rendered export frame as the workspace changes size."""

    def __init__(self) -> None:
        super().__init__()
        self.setMinimumSize(250, 168)
        self.image = QImage()
        self.message = "Wähle eine Tabulatur für dein Video."
        self._icon = icon("video", "#b8a1ff", 34)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#0c0d13"))
        painter.drawRoundedRect(self.rect(), 10, 10)
        if self.image.isNull():
            center = self.rect().center()
            self._icon.paint(painter, center.x() - 17, center.y() - 42, 34, 34)
            painter.setPen(QColor("#c4c4d6"))
            painter.drawText(
                self.rect().adjusted(12, center.y() + 10, -12, -6),
                Qt.AlignmentFlag.AlignHCenter | Qt.TextFlag.TextWordWrap, self.message,
            )
        else:
            size = self.image.size().scaled(self.size(), Qt.AspectRatioMode.KeepAspectRatio)
            box = QRectF(0, 0, size.width(), size.height())
            box.moveCenter(QRectF(self.rect()).center())
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            painter.drawImage(box, self.image)
        painter.end()


class _VideoExportThread(QThread):
    progress_changed = Signal(int)
    completed = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        document: ScoreDocument,
        destination: Path,
        speed: float,
        width: int,
        height: int,
        fps: int,
        options: dict[str, object],
    ) -> None:
        super().__init__()
        self.document = document
        self.destination = destination
        self.speed = speed
        self.width = width
        self.height = height
        self.fps = fps
        self.options = options
        self.cancel_requested = False

    def request_cancel(self) -> None:
        self.cancel_requested = True

    def run(self) -> None:
        try:
            path = export_playalong_video(
                self.document,
                self.destination,
                speed=self.speed,
                width=self.width,
                height=self.height,
                fps=self.fps,
                **self.options,
                progress=self.progress_changed.emit,
                cancelled=lambda: self.cancel_requested,
            )
        except (OSError, RuntimeError, ValueError, InterruptedError) as exc:
            self.failed.emit(str(exc))
        else:
            self.completed.emit(str(path))


class PlayAlongPage(QWidget):
    defaults_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document: ScoreDocument | None = None
        self.worker: _VideoExportThread | None = None
        self._pending_status = "Bereit"
        self.last_export_path: Path | None = None
        self.last_export_options: dict[str, object] = {}
        self.background_color = "#111218"

        self._preview_timeline: EventTimeline | None = None
        self._preview_timer = QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(45)
        self._preview_timer.timeout.connect(self._render_preview)
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        heading = QHBoxLayout()
        title = QLabel("Play-Along-Video")
        title.setObjectName("pageTitle")
        heading.addWidget(title)
        heading.addStretch()
        self.cancel_button = QPushButton("Abbrechen")
        self.cancel_button.setObjectName("dangerButton")
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self.request_cancel)
        heading.addWidget(self.cancel_button)
        self.export_button = QPushButton(icon("download", "#1a1230"), "MP4 exportieren")
        self.export_button.setObjectName("primaryButton")
        self.export_button.clicked.connect(self._choose_destination)
        heading.addWidget(self.export_button)
        root.addLayout(heading)

        workspace = QHBoxLayout()
        workspace.setSpacing(14)
        root.addLayout(workspace, 1)
        preview_panel = QFrame()
        preview_panel.setObjectName("panel")
        preview = QVBoxLayout(preview_panel)
        preview.setContentsMargins(16, 16, 16, 16)
        preview.setSpacing(12)
        preview_title = QHBoxLayout()
        label = QLabel("Videovorschau")
        label.setObjectName("sectionTitle")
        preview_title.addWidget(label)
        self.format_label = QLabel()
        self.format_label.setObjectName("mutedText")
        preview_title.addStretch()
        preview_title.addWidget(self.format_label)
        preview.addLayout(preview_title)
        self.preview = _VideoPreview()
        preview.addWidget(self.preview, 1)
        timeline = QHBoxLayout()
        self.preview_slider = QSlider(Qt.Orientation.Horizontal)
        self.preview_slider.setAccessibleName("Vorschaubild auswählen")
        self.preview_slider.setToolTip("Zum gewünschten Videobild ziehen")
        self.preview_slider.valueChanged.connect(self._schedule_preview)
        timeline.addWidget(self.preview_slider, 1)
        self.preview_clock = QLabel()
        self.preview_clock.setObjectName("mutedText")
        timeline.addWidget(self.preview_clock)
        preview.addLayout(timeline)
        self.source_label = QLabel()
        self.source_label.setWordWrap(True)
        self.source_label.setTextFormat(Qt.TextFormat.PlainText)
        self.source_label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        preview.addWidget(self.source_label)
        workspace.addWidget(preview_panel, 1)

        self.settings = QScrollArea()
        self.settings.setFrameShape(QFrame.Shape.NoFrame)
        self.settings.setFixedWidth(304)
        self.settings.setWidgetResizable(True)
        self.settings.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        settings_panel = QFrame()
        settings_panel.setObjectName("panel")
        self.settings.setWidget(settings_panel)
        workspace.addWidget(self.settings)
        settings = QVBoxLayout(settings_panel)
        settings.setContentsMargins(16, 16, 16, 16)
        settings.setSpacing(10)
        self.resolution_select = QComboBox()
        self.resolution_select.addItem("HD  ·  720p", (1280, 720))
        self.resolution_select.addItem("Full HD  ·  1080p", (1920, 1080))
        self.resolution_select.addItem("4K  ·  2160p", (3840, 2160))
        self.fps_select = QComboBox()
        for fps in (24, 30, 60):
            self.fps_select.addItem(f"{fps} FPS", fps)
        self.fps_select.setCurrentIndex(1)
        self.speed_select = QComboBox()
        for label, speed in (("25 %", 0.25), ("50 %", 0.5), ("75 %", 0.75),
                             ("100 %", 1.0), ("125 %", 1.25), ("150 %", 1.5)):
            self.speed_select.addItem(label, speed)
        self.speed_select.setCurrentIndex(self.speed_select.findData(1.0))
        for control in (self.resolution_select, self.fps_select, self.speed_select):
            control.currentIndexChanged.connect(self._defaults_changed)

        self.include_audio = QCheckBox("Quell-Audio einbetten")
        self.scroll_speed = QDoubleSpinBox()
        self.scroll_speed.setRange(20.0, 400.0)
        self.scroll_speed.setValue(82.0)
        self.scroll_speed.setSuffix(" px/s")
        self.look_ahead = QDoubleSpinBox()
        self.look_ahead.setRange(1.0, 20.0)
        self.look_ahead.setValue(5.2)
        self.look_ahead.setSuffix(" s")
        self.string_order = QComboBox()
        self.string_order.addItem("G · D · A · E", ("G", "D", "A", "E"))
        self.string_order.addItem("E · A · D · G", ("E", "A", "D", "G"))
        self.color_scheme = QComboBox()
        for label, scheme in (("Studio", "Studio"), ("Blau", "Blue"), ("Pastell", "Pastel"), ("Kontrast", "High contrast")):
            self.color_scheme.addItem(label, scheme)
        self.fingerboard_overlay = QCheckBox("Griffbrett")
        self.note_names = QCheckBox("Notennamen")
        self.note_names.setChecked(True)
        self.midi_labels = QCheckBox("MIDI")
        self.background_button = QPushButton("Hintergrundfarbe…")
        self.background_button.clicked.connect(self._choose_background)

        self._update_swatch()
        for title, controls, extras in (
            ("Video & Ton", (
                ("Auflösung", self.resolution_select), ("Bildrate", self.fps_select),
                ("Tempo", self.speed_select),
            ), (self.include_audio,)),
            ("Darstellung", (
                ("Scrolltempo", self.scroll_speed), ("Vorlauf", self.look_ahead),
                ("Saiten", self.string_order), ("Farbschema", self.color_scheme),
                ("Hintergrund", self.background_button),
            ), (self.fingerboard_overlay, self.note_names, self.midi_labels)),
        ):
            label = QLabel(title)
            label.setObjectName("sectionTitle")
            settings.addWidget(label)
            grid = QGridLayout()
            grid.setSpacing(8)
            grid.setColumnStretch(1, 1)
            settings.addLayout(grid)
            for row, (caption, control) in enumerate(controls):
                grid.addWidget(QLabel(caption), row, 0)
                grid.addWidget(control, row, 1)
            for index, control in enumerate(extras):
                grid.addWidget(control, len(controls) + index // 2, index % 2, 1, 2 if len(extras) == 1 else 1)
        self.include_audio.setToolTip("Nur für Tabulaturen aus Audiodateien verfügbar.")
        for control in (self.scroll_speed, self.look_ahead):
            control.valueChanged.connect(self._schedule_preview)
        for control in (self.string_order, self.color_scheme):
            control.currentIndexChanged.connect(self._schedule_preview)
        for control in (self.fingerboard_overlay, self.note_names, self.midi_labels):
            control.toggled.connect(self._schedule_preview)
        settings.addStretch()

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setTextVisible(False)
        self.progress.setValue(0)
        self.progress.hide()
        root.addWidget(self.progress)
        self.status = QLabel("Für den Export wird die aktive Tabulatur mit allen Änderungen verwendet.")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setObjectName("mutedText")
        root.addWidget(self.status)
        self.set_document(None)

    def _update_swatch(self) -> None:
        swatch = QPixmap(16, 16)
        swatch.fill(QColor(self.background_color))
        self.background_button.setIcon(QIcon(swatch))
        self.background_button.setText(self.background_color.upper())

    @Slot()
    def _choose_background(self) -> None:
        selected = QColorDialog.getColor(QColor(self.background_color), self, "Video-Hintergrundfarbe")
        if selected.isValid():
            self.background_color = selected.name(QColor.NameFormat.HexRgb)
            self._update_swatch()
            self._schedule_preview()

    def _visual_options(self) -> dict[str, object]:
        return {
            "scroll_speed": self.scroll_speed.value(),
            "look_ahead": self.look_ahead.value(),
            "string_order": self.string_order.currentData(),
            "color_scheme": self.color_scheme.currentData(),
            "show_fingerboard": self.fingerboard_overlay.isChecked(),
            "show_note_names": self.note_names.isChecked(),
            "show_midi": self.midi_labels.isChecked(),
            "background_color": self.background_color,
        }

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self._schedule_preview()

    def _set_preview_range(self, *, reset: bool = False) -> None:
        width, height = self.resolution_select.currentData()
        fps = self.fps_select.currentData()
        self.format_label.setText(f"{width} × {height}   ·   {fps} FPS")
        ready = bool(self.document and self.document.notes)
        self.preview_slider.setEnabled(ready)
        frame = 0
        if ready:
            scale = 60.0 * fps / (self.document.settings.tempo_bpm * self.speed_select.currentData())
            seconds = max(note.end_beat for note in self.document.notes) * 60 / self.document.settings.tempo_bpm
            count = ceil(max(0.1, seconds) / self.speed_select.currentData() * fps)
            if reset:
                frame = round(min(note.start_beat for note in self.document.notes) * scale)
            else:
                frame = round(count * self.preview_slider.value() / max(1, self.preview_slider.maximum() + 1))
            self.preview_slider.setRange(0, max(0, count - 1))
        else:
            self.preview_slider.setRange(0, 0)
        self.preview_slider.setValue(frame)
        self._schedule_preview()

    def _schedule_preview(self, *_args) -> None:
        def clock(seconds: float) -> str:
            return f"{int(seconds) // 60:02}:{int(seconds) % 60:02}"

        ready = bool(self.document and self.document.notes)
        fps = self.fps_select.currentData()
        current = self.preview_slider.value() / fps
        duration = (self.preview_slider.maximum() + 1) / fps if ready else 0
        self.preview_clock.setText(f"{clock(current)} / {clock(ceil(duration))}")
        # Hidden export pages receive every tab edit. Render only on demand.
        if self.isVisible() and not self._preview_timer.isActive():
            self._preview_timer.start()

    def _render_preview(self) -> None:
        if not self.isVisible():
            return
        self.preview.image = QImage()
        self.preview.message = "Wähle eine Tabulatur für dein Video."
        if self.document and self.document.notes:
            width, height = self.resolution_select.currentData()
            position = self.preview_slider.value() / self.fps_select.currentData()
            try:
                if self._preview_timeline is None:
                    self._preview_timeline = EventTimeline(events_from_document(self.document))
                pixels = render_playalong_frame(
                    self.document, position * self.speed_select.currentData(),
                    width=width, height=height, timeline=self._preview_timeline, **self._visual_options(),
                )
                self.preview.image = QImage(pixels, width, height, 3 * width, QImage.Format.Format_RGB888).copy()
            except ValueError as exc:
                self.preview.message = f"Keine Vorschau verfügbar. {exc}"
        self.preview.update()

    def set_document(self, document: ScoreDocument | None) -> None:
        changed = document != self.document
        if changed:
            self._preview_timeline = None
            self.last_export_path = None
            self.last_export_options = {}
        self.document = document
        ready = document is not None and bool(document.notes)
        has_audio = bool(document and document.source_path.is_file() and document.source_path.suffix.lower() in (
            ".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus",
        ))
        self.include_audio.setEnabled(has_audio)
        if changed or not has_audio:
            self.include_audio.setChecked(has_audio)
        self._set_preview_range(reset=changed)
        self.export_button.setEnabled(ready and not self.has_running_job())
        if document is None:
            self.source_label.setText("Importiere MIDI oder MusicXML in der Tabulatur oder verwende deine Partitur.")
        elif document.source_path.is_file():
            if document.notes:
                self.source_label.setText(
                    f"Aktive Tabulatur · {document.title}\n"
                    f"{document.source_path.name} · {len(document.notes)} Noten · {document.settings.tempo_bpm:g} BPM"
                )
            else:
                self.source_label.setText(f"Die Spur „{document.title}“ enthält keine Noten. Füge eine Note hinzu oder wähle eine andere Spur.")
        else:
            self.source_label.setText(f"„{document.title}“ · Quelldatei fehlt. Der Export enthält nur das Bild.")

    def apply_defaults(self, values: dict[str, object]) -> None:
        controls = (self.resolution_select, self.fps_select, self.speed_select)
        for control in controls:
            control.blockSignals(True)
        self.resolution_select.setCurrentIndex(
            max(0, self.resolution_select.findData((int(values.get("width", 1280)), int(values.get("height", 720)))))
        )
        self.fps_select.setCurrentIndex(max(0, self.fps_select.findData(int(values.get("fps", 30)))))
        self.speed_select.setCurrentIndex(max(0, self.speed_select.findData(float(values.get("speed", 1.0)))))
        for control in controls:
            control.blockSignals(False)
        self._set_preview_range()

    @Slot()
    def _defaults_changed(self, *_args) -> None:
        width, height = self.resolution_select.currentData()
        self._set_preview_range()
        self.defaults_changed.emit(
            {
                "width": int(width),
                "height": int(height),
                "fps": int(self.fps_select.currentData()),
                "speed": float(self.speed_select.currentData()),
            }
        )

    def has_running_job(self) -> bool:
        return self.worker is not None and self.worker.isRunning()

    def request_cancel(self) -> None:
        if self.worker is not None and self.worker.isRunning():
            self.worker.request_cancel()
            self.cancel_button.setEnabled(False)
            self.status.setText("Der Export endet nach dem aktuellen Bild.")

    @Slot()
    def _choose_destination(self) -> None:
        if self.document is None:
            return
        default = Path.home() / f"{Path(self.document.title).name}-playalong.mp4"
        filename, _selected_filter = QFileDialog.getSaveFileName(
            self, "Play-Along-Video speichern", str(default), "MP4-Video (*.mp4)"
        )
        if not filename:
            return
        destination = Path(filename)
        if destination.suffix.lower() != ".mp4":
            destination = destination.with_suffix(".mp4")
        width, height = self.resolution_select.currentData()
        self.worker = _VideoExportThread(
            self.document,
            destination,
            float(self.speed_select.currentData()),
            int(width),
            int(height),
            int(self.fps_select.currentData()),
            {
                **self._visual_options(),
                "audio_source": self.document.source_path,
                "include_source_audio": self.include_audio.isChecked(),
            },
        )
        self.last_export_options = {
            "speed": float(self.speed_select.currentData()),
            "width": int(width),
            "height": int(height),
            "fps": int(self.fps_select.currentData()),
            **self._visual_options(),
            "include_source_audio": self.include_audio.isChecked(),
        }
        self.worker.progress_changed.connect(self.progress.setValue)
        self.worker.completed.connect(self._export_completed)
        self.worker.failed.connect(self._export_failed)
        self.worker.finished.connect(self._export_finished)
        self.progress.setValue(0)
        self.status.setText("Video wird erstellt …")
        self.export_button.setEnabled(False)
        self.settings.setEnabled(False)
        self.progress.show()
        self.cancel_button.show()
        self.cancel_button.setEnabled(True)
        self.worker.start()

    @Slot(str)
    def _export_completed(self, filename: str) -> None:
        self.progress.setValue(100)
        if self.worker and self.worker.document == self.document:
            self.last_export_path = Path(filename).resolve()
        self._pending_status = f"Play-Along gespeichert: {filename}"

    @Slot(str)
    def _export_failed(self, error: str) -> None:
        self._pending_status = f"Videoexport fehlgeschlagen: {error}"

    @Slot()
    def _export_finished(self) -> None:
        self.status.setText(self._pending_status)
        self.cancel_button.setEnabled(False)
        self.worker = None
        self.settings.setEnabled(True)
        self.cancel_button.hide()
        self.progress.hide()
        self.set_document(self.document)

