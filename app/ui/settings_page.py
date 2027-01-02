"""Persistent local playback and Play-Along defaults."""

from __future__ import annotations

import os
from pathlib import Path
from shutil import which

from PySide6.QtCore import QSettings, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.notation.score_audio import find_default_soundfont, fluidsynth_status
from app.ui.design import icon
from app.ui.playback import selected_audio_backend


def _settings_section(layout: QVBoxLayout, image: str, heading: str) -> QVBoxLayout:
    panel = QFrame()
    panel.setObjectName("panel")
    body = QVBoxLayout(panel)
    body.setContentsMargins(17, 14, 17, 15)
    body.setSpacing(9)
    title = QHBoxLayout()
    mark = QLabel()
    mark.setPixmap(icon(image, "#b8a1ff").pixmap(18, 18))
    title.addWidget(mark)
    label = QLabel(heading)
    label.setObjectName("sectionTitle")
    title.addWidget(label, 1)
    body.addLayout(title)
    layout.addWidget(panel)
    return body


class SettingsPage(QWidget):
    playback_volume_changed = Signal(int)
    playalong_defaults_changed = Signal(object)
    violin_soundfont_changed = Signal(str)

    def __init__(self, settings: QSettings | None = None, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.settings = settings or QSettings("ViolinTranscriber", "ViolinTranscriber")
        self._loading = True
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        top = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(4)
        title = QLabel("Einstellungen")
        title.setObjectName("pageTitle")
        titles.addWidget(title)
        self.status = QLabel("Änderungen werden automatisch auf diesem Gerät gespeichert.")
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        titles.addWidget(self.status)
        top.addLayout(titles, 1)
        self.reset_button = QPushButton("Standardwerte wiederherstellen")
        self.reset_button.setIcon(icon("undo"))
        self.reset_button.clicked.connect(self.reset_defaults)
        top.addWidget(self.reset_button)
        root.addLayout(top)

        sound = _settings_section(root, "volume", "Wiedergabe")
        volume_row = QHBoxLayout()
        volume_row.setSpacing(14)
        volume_row.addWidget(QLabel("Lautstärke"))
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setAccessibleName("Lautstärke")
        self.volume_spin = QSpinBox()
        self.volume_spin.setRange(0, 100)
        self.volume_spin.setSuffix(" %")
        self.volume_spin.setAccessibleName("Lautstärke in Prozent")
        volume_row.addWidget(self.volume_slider, 1)
        volume_row.addWidget(self.volume_spin)
        sound.addLayout(volume_row)
        violin_row = QHBoxLayout()
        violin_row.addWidget(QLabel("Violinklang"))
        self.soundfont_path_label = QLabel()
        self.soundfont_path_label.setWordWrap(True)
        self.soundfont_path_label.setTextFormat(Qt.TextFormat.PlainText)
        self.soundfont_path_label.setObjectName("mutedText")
        violin_row.addWidget(self.soundfont_path_label, 1)
        self.soundfont_button = QPushButton("SoundFont wählen")
        self.soundfont_button.setIcon(icon("folder"))
        self.soundfont_button.clicked.connect(self._choose_soundfont)
        violin_row.addWidget(self.soundfont_button)
        self.soundfont_auto_button = QPushButton("Automatisch")
        self.soundfont_auto_button.setToolTip("System-SoundFont verwenden")
        self.soundfont_auto_button.clicked.connect(self._use_automatic_soundfont)
        violin_row.addWidget(self.soundfont_auto_button)
        sound.addLayout(violin_row)
        self.soundfont_status_label = QLabel()
        self.soundfont_status_label.setObjectName("mutedText")
        self.soundfont_status_label.setWordWrap(True)
        sound.addWidget(self.soundfont_status_label)

        video = _settings_section(root, "video", "Play-Along-Export")
        video_form = QGridLayout()
        video_form.setHorizontalSpacing(14)
        video_form.setVerticalSpacing(5)
        self.resolution_select = QComboBox()
        self.resolution_select.addItem("720p · 1280 × 720", (1280, 720))
        self.resolution_select.addItem("1080p · 1920 × 1080", (1920, 1080))
        self.resolution_select.addItem("4K · 3840 × 2160", (3840, 2160))
        self.fps_select = QComboBox()
        for fps in (24, 30, 60):
            self.fps_select.addItem(f"{fps} FPS", fps)
        self.speed_select = QComboBox()
        for label, speed in (("25 %", 0.25), ("50 %", 0.5), ("75 %", 0.75),
                             ("100 %", 1.0), ("125 %", 1.25), ("150 %", 1.5)):
            self.speed_select.addItem(label, speed)
        for column, (name, combo) in enumerate((
            ("Auflösung", self.resolution_select),
            ("Bildrate", self.fps_select),
            ("Geschwindigkeit", self.speed_select),
        )):
            caption = QLabel(name)
            caption.setObjectName("mutedText")
            combo.setAccessibleName(name)
            video_form.addWidget(caption, 0, column)
            video_form.addWidget(combo, 1, column)
            video_form.setColumnStretch(column, 1)
        video.addLayout(video_form)

        tools = _settings_section(root, "folder", "Lokale Dateien")
        paths = QGridLayout()
        paths.setHorizontalSpacing(16)
        paths.setVerticalSpacing(8)
        self.ffmpeg_label = QLabel(which("ffmpeg") or "Nicht gefunden")
        self.audio_backend_label = QLabel()
        self.set_audio_backend(selected_audio_backend())
        self.settings_path_label = QLabel(self.settings.fileName())
        for row, (name, path) in enumerate((
            ("Audioausgabe", self.audio_backend_label),
            ("FFmpeg", self.ffmpeg_label), ("Einstellungsdatei", self.settings_path_label),
        )):
            path.setWordWrap(True)
            path.setObjectName("mutedText")
            path.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            paths.addWidget(QLabel(name), row, 0)
            paths.addWidget(path, row, 1)
        paths.setColumnStretch(1, 1)
        tools.addLayout(paths)
        root.addStretch(1)

        self.volume_slider.valueChanged.connect(self._volume_slider_changed)
        self.volume_spin.valueChanged.connect(self._volume_spin_changed)
        self.resolution_select.currentIndexChanged.connect(self._save_and_emit)
        self.fps_select.currentIndexChanged.connect(self._save_and_emit)
        self.speed_select.currentIndexChanged.connect(self._save_and_emit)
        self._load_values()

    @Slot(str)
    def set_audio_backend(self, backend: str) -> None:
        labels = {
            "paplay": f"paplay · {os.environ.get('PULSE_LATENCY_MSEC', '200')} ms",
            "windows": "Windows · lokal",
            "qt": "Qt Multimedia",
        }
        self.audio_backend_label.setText(labels[backend])

    def _load_values(self) -> None:
        self.volume_spin.setValue(self.settings.value("audio/volume", 85, type=int))
        self.volume_slider.setValue(self.volume_spin.value())
        resolution = (
            self.settings.value("playalong/width", 1280, type=int),
            self.settings.value("playalong/height", 720, type=int),
        )
        self.resolution_select.setCurrentIndex(max(0, self.resolution_select.findData(resolution)))
        self.fps_select.setCurrentIndex(max(0, self.fps_select.findData(self.settings.value("playalong/fps", 30, type=int))))
        speed = float(self.settings.value("playalong/speed", 1.0, type=float))
        speed_index = self.speed_select.findData(speed)
        self.speed_select.setCurrentIndex(max(0, speed_index))
        self._refresh_soundfont_status()
        self._loading = False

    def playback_volume(self) -> int:
        return self.volume_spin.value()

    def playalong_defaults(self) -> dict[str, object]:
        width, height = self.resolution_select.currentData()
        return {
            "width": int(width),
            "height": int(height),
            "fps": int(self.fps_select.currentData()),
            "speed": float(self.speed_select.currentData()),
        }

    def violin_soundfont_path(self) -> str:
        """Return the explicit local SoundFont path, or empty for auto-detection."""
        return str(self.settings.value("audio/violin_soundfont", "", type=str)).strip()

    @Slot()
    def _choose_soundfont(self) -> None:
        current = self.violin_soundfont_path()
        start_path = str(Path(current).parent) if current else ""
        path, _filter = QFileDialog.getOpenFileName(
            self,
            "Lokalen Violin-SoundFont auswählen",
            start_path,
            "SoundFonts (*.sf2 *.sf3)",
        )
        if not path:
            return
        if Path(path).suffix.lower() not in {".sf2", ".sf3"}:
            self.status.setText("Bitte eine SF2- oder SF3-Datei auswählen.")
            return
        self.settings.setValue("audio/violin_soundfont", str(Path(path).expanduser().resolve()))
        self.settings.sync()
        self._refresh_soundfont_status()
        self.violin_soundfont_changed.emit(self.violin_soundfont_path())
        self.status.setText("Lokaler Violin-SoundFont gespeichert.")

    @Slot()
    def _use_automatic_soundfont(self) -> None:
        self.settings.remove("audio/violin_soundfont")
        self.settings.sync()
        self._refresh_soundfont_status()
        self.violin_soundfont_changed.emit("")
        self.status.setText("Automatische Erkennung lokaler SoundFonts aktiviert.")

    def _refresh_soundfont_status(self) -> None:
        explicit_path = self.violin_soundfont_path()
        selected = Path(explicit_path).expanduser() if explicit_path else find_default_soundfont()
        self.soundfont_path_label.setText(selected.name if selected else "Synthetische Violine")
        self.soundfont_path_label.setToolTip(str(selected) if selected else "")
        runtime_ready, runtime_message = fluidsynth_status()
        self.soundfont_status_label.setToolTip(runtime_message)
        if selected and not selected.is_file():
            message = "Datei fehlt. Wähle eine lokale SF2- oder SF3-Datei."
        elif selected and runtime_ready:
            message = "FluidSynth ist bereit. Für die Partitur wird die GM-Violine des SoundFonts verwendet."
        elif selected:
            message = "Installiere FluidSynth und starte die App neu, um den gewählten SoundFont zu hören."
        elif runtime_ready:
            message = "Wähle eine lokale SF2- oder SF3-Datei für eine gesampelte Violine."
        else:
            message = "Für eine gesampelte Violine brauchst du FluidSynth und einen lokalen SF2- oder SF3-SoundFont."
        self.soundfont_status_label.setText(message)

    @Slot(int)
    def _volume_slider_changed(self, value: int) -> None:
        self.volume_spin.blockSignals(True)
        self.volume_spin.setValue(value)
        self.volume_spin.blockSignals(False)
        self._save_and_emit()

    @Slot(int)
    def _volume_spin_changed(self, value: int) -> None:
        self.volume_slider.blockSignals(True)
        self.volume_slider.setValue(value)
        self.volume_slider.blockSignals(False)
        self._save_and_emit()

    @Slot()
    def _save_and_emit(self, *_args) -> None:
        if self._loading:
            return
        self.settings.setValue("audio/volume", self.volume_spin.value())
        for key, value in self.playalong_defaults().items():
            self.settings.setValue(f"playalong/{key}", value)
        self.settings.sync()
        self.playback_volume_changed.emit(self.volume_spin.value())
        self.playalong_defaults_changed.emit(self.playalong_defaults())
        self.status.setText("Einstellungen lokal gespeichert.")

    def set_playalong_defaults(self, values: dict[str, object]) -> None:
        self._loading = True
        self.resolution_select.setCurrentIndex(
            max(0, self.resolution_select.findData((int(values.get("width", 1280)), int(values.get("height", 720)))))
        )
        self.fps_select.setCurrentIndex(max(0, self.fps_select.findData(int(values.get("fps", 30)))))
        self.speed_select.setCurrentIndex(
            max(0, self.speed_select.findData(float(values.get("speed", 1.0))))
        )
        self._loading = False
        self._save_and_emit()

    @Slot()
    def reset_defaults(self) -> None:
        self._loading = True
        self.volume_spin.setValue(85)
        self.volume_slider.setValue(85)
        self.resolution_select.setCurrentIndex(0)
        self.fps_select.setCurrentIndex(self.fps_select.findData(30))
        self.speed_select.setCurrentIndex(self.speed_select.findData(1.0))
        self.settings.remove("audio/violin_soundfont")
        self._loading = False
        self._save_and_emit()
        self._refresh_soundfont_status()
        self.violin_soundfont_changed.emit("")
