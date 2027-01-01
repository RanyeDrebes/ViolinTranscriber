"""Controls for optional DSP operations on a saved separation stem."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)
import soundfile as sf

from app.audio.dsp import DSPSettings
from app.separation.pipeline import SavedSeparation, process_saved_stem
from app.ui.design import icon


class _DSPThread(QThread):
    progress_changed = Signal(float, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        audio_path: Path,
        stem_name: str,
        parent_result: SavedSeparation,
        output_root: Path,
        settings: DSPSettings,
    ) -> None:
        super().__init__()
        self.audio_path = audio_path
        self.stem_name = stem_name
        self.parent_result = parent_result
        self.output_root = output_root
        self.settings = settings

    def run(self) -> None:
        try:
            result = process_saved_stem(
                self.audio_path,
                self.stem_name,
                self.parent_result,
                self.output_root,
                self.settings,
                progress=lambda fraction, label: self.progress_changed.emit(fraction, label),
            )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class DSPDialog(QDialog):
    result_created = Signal(object)

    def __init__(
        self,
        audio_path: Path,
        stem_name: str,
        parent_result: SavedSeparation,
        output_root: Path,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.audio_path = audio_path
        self.stem_name = stem_name
        self.parent_result = parent_result
        self.output_root = output_root
        self._thread: _DSPThread | None = None
        self._result: SavedSeparation | None = None
        self._error: str | None = None

        info = sf.info(audio_path)
        nyquist = max(1.0, info.samplerate / 2.0 - 1.0)
        self.setWindowTitle("DSP-Nachbearbeitung")
        self.resize(790, 594)
        self.setMinimumSize(585, 470)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(10)
        title = QLabel(f"DSP für {stem_name}")
        title.setObjectName("pageTitle")
        title.setWordWrap(True)
        title.setTextFormat(Qt.TextFormat.PlainText)
        root.addWidget(title)
        channels = {1: "Mono", 2: "Stereo"}.get(info.channels, f"{info.channels} Kanäle")
        source = QLabel(f"{audio_path.name}  ·  {info.samplerate / 1000:g} kHz  ·  {channels}")
        source.setObjectName("mutedText")
        source.setTextFormat(Qt.TextFormat.PlainText)
        source.setWordWrap(True)
        root.addWidget(source)

        self.options_area = QScrollArea()
        self.options_area.setWidgetResizable(True)
        self.options_area.setFrameShape(QScrollArea.Shape.NoFrame)
        options_widget = QWidget()
        options = QVBoxLayout(options_widget)
        options.setContentsMargins(0, 0, 0, 0)
        options.setSpacing(10)

        self.filter_parameters = QFrame()
        self.filter_parameters.setObjectName("panel")
        filters = QGridLayout(self.filter_parameters)
        filters.setContentsMargins(16, 13, 16, 14)
        filters.setHorizontalSpacing(12)
        filters.setVerticalSpacing(9)
        filters.setColumnStretch(1, 1)
        title = QLabel("Frequenz und Rauschen")
        title.setObjectName("sectionTitle")
        filters.addWidget(title, 0, 0, 1, 3)
        self.low_cut = self._frequency_control(nyquist)
        self.high_cut = self._frequency_control(nyquist)
        self.highpass_check = QCheckBox("Hochpass")
        self.lowpass_check = QCheckBox("Tiefpass")
        self.spectral_check = QCheckBox("Spektrale Maske")
        self.spectral_threshold = QDoubleSpinBox()
        self.spectral_threshold.setRange(-100.0, -6.0)
        self.spectral_threshold.setDecimals(1)
        self.spectral_threshold.setSingleStep(1.0)
        self.spectral_threshold.setSuffix(" dB")
        self.spectral_threshold.setValue(-48.0)
        self.noise_check = QCheckBox("Rauschreduktion")
        self.noise_strength = QDoubleSpinBox()
        self.noise_strength.setRange(0.0, 2.0)
        self.noise_strength.setSingleStep(0.1)
        self.noise_strength.setDecimals(1)
        self.noise_strength.setValue(0.8)
        self.spectral_parameters = self.spectral_threshold
        self.noise_parameters = self.noise_strength
        for row, (check, help_text, field, name) in enumerate((
            (self.highpass_check, "Entfernt tiefe Anteile unter der Grenze.", self.low_cut, "Hochpass-Grenze"),
            (self.lowpass_check, "Entfernt hohe Anteile über der Grenze.", self.high_cut, "Tiefpass-Grenze"),
            (self.spectral_check, "Dämpft schwache Anteile relativ zum lautesten Signal je Zeitfenster.",
             self.spectral_threshold, "Schwelle für spektrale Maske"),
            (self.noise_check, "Reduziert konstantes Rauschen. Hohe Werte können leise Töne dämpfen.",
             self.noise_strength, "Stärke der Rauschreduktion"),
        ), 1):
            help_label = QLabel(help_text)
            help_label.setObjectName("mutedText")
            help_label.setWordWrap(True)
            field.setAccessibleName(name)
            field.setToolTip(name)
            field.setMinimumWidth(120)
            filters.addWidget(check, row, 0)
            filters.addWidget(help_label, row, 1)
            filters.addWidget(field, row, 2)
        options.addWidget(self.filter_parameters)

        split_group = QFrame()
        split_group.setObjectName("panel")
        split = QGridLayout(split_group)
        split.setContentsMargins(16, 13, 16, 14)
        split.setVerticalSpacing(10)
        split.setHorizontalSpacing(15)
        split.setColumnStretch(1, 1)
        title = QLabel("Neue Spuren erstellen")
        title.setObjectName("sectionTitle")
        split.addWidget(title, 0, 0, 1, 2)
        self.hpss_check = QCheckBox("HPSS")
        self.phase_cancel_check = QCheckBox("Phasenauslöschung")
        self.mid_side_check = QCheckBox("Mid / Side")
        for row, (check, hint) in enumerate((
            (self.hpss_check, "Trennt harmonische und perkussive Anteile. HPSS entfernt keinen Gesang."),
            (self.phase_cancel_check, "L − R schwächt mittige Signale ab. Das kann auch Instrumente betreffen."),
            (self.mid_side_check, "Erzeugt je eine Spur für die Stereomitte und die Seitenanteile."),
        ), 1):
            if check is not self.hpss_check and info.channels != 2:
                check.setEnabled(False)
                check.setToolTip(hint)
                hint = "Nur für Stereospuren verfügbar."
            help_label = QLabel(hint)
            help_label.setWordWrap(True)
            help_label.setObjectName("mutedText")
            split.addWidget(check, row, 0)
            split.addWidget(help_label, row, 1)
        options.addWidget(split_group)
        options.addStretch(1)
        self.options_area.setWidget(options_widget)
        root.addWidget(self.options_area, 1)

        self.highpass_check.toggled.connect(self.low_cut.setEnabled)
        self.lowpass_check.toggled.connect(self.high_cut.setEnabled)
        self.spectral_check.toggled.connect(self.spectral_parameters.setEnabled)
        self.noise_check.toggled.connect(self.noise_parameters.setEnabled)
        self.low_cut.setEnabled(False)
        self.high_cut.setEnabled(False)
        self.spectral_parameters.setEnabled(False)
        self.noise_parameters.setEnabled(False)

        self.status = QLabel("Filter → Maske → Rauschreduktion → Aufteilung. Die Originalspur bleibt erhalten.")
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setVisible(False)
        root.addWidget(self.progress)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        self.cancel_button = QPushButton("Schließen")
        self.cancel_button.clicked.connect(self.reject)
        buttons.addWidget(self.cancel_button)
        self.apply_button = QPushButton("DSP anwenden und speichern")
        self.apply_button.setIcon(icon("save", "#1a1230"))
        self.apply_button.setObjectName("primaryButton")
        self.apply_button.clicked.connect(self._start_processing)
        buttons.addWidget(self.apply_button)
        root.addLayout(buttons)

    @staticmethod
    def _frequency_control(nyquist: float) -> QDoubleSpinBox:
        control = QDoubleSpinBox()
        control.setRange(0.0, nyquist)
        control.setDecimals(0)
        control.setSingleStep(50.0)
        control.setSpecialValueText("Aus")
        control.setSuffix(" Hz")
        return control

    def _settings(self) -> DSPSettings:
        return DSPSettings(
            frequency_filter_enabled=self.highpass_check.isChecked() or self.lowpass_check.isChecked(),
            low_cut_hz=self.low_cut.value() if self.highpass_check.isChecked() else 0.0,
            high_cut_hz=self.high_cut.value() if self.lowpass_check.isChecked() else 0.0,
            spectral_mask_enabled=self.spectral_check.isChecked(),
            spectral_threshold_db=self.spectral_threshold.value(),
            noise_reduction_enabled=self.noise_check.isChecked(),
            noise_strength=self.noise_strength.value(),
            hpss_enabled=self.hpss_check.isChecked(),
            phase_cancel_enabled=self.phase_cancel_check.isChecked(),
            mid_side_enabled=self.mid_side_check.isChecked(),
        )

    @Slot()
    def _start_processing(self) -> None:
        try:
            settings = self._settings()
        except ValueError as exc:
            QMessageBox.warning(self, "DSP-Einstellungen prüfen", str(exc))
            return
        if not (
            settings.has_linear_processing
            or settings.hpss_enabled
            or settings.phase_cancel_enabled
            or settings.mid_side_enabled
        ):
            QMessageBox.information(self, "Kein DSP-Schritt gewählt", "Aktiviere mindestens einen Schritt.")
            return
        self._result = None
        self._error = None
        self.apply_button.setEnabled(False)
        self.cancel_button.setEnabled(False)
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.status.setText("DSP-Nachbearbeitung läuft …")
        self._thread = _DSPThread(
            self.audio_path,
            self.stem_name,
            self.parent_result,
            self.output_root,
            settings,
        )
        self._thread.progress_changed.connect(self._on_progress)
        self._thread.completed.connect(self._on_completed)
        self._thread.failed.connect(self._on_failed)
        self._thread.finished.connect(self._on_finished)
        self._thread.finished.connect(self._thread.deleteLater)
        self.options_area.setEnabled(False)
        self._thread.start()

    @Slot(float, str)
    def _on_progress(self, fraction: float, message: str) -> None:
        self.progress.setValue(round(max(0.0, min(1.0, fraction)) * 1000))
        self.status.setText(message)

    @Slot(object)
    def _on_completed(self, result: SavedSeparation) -> None:
        self._result = result

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self._error = message

    @Slot()
    def _on_finished(self) -> None:
        self._thread = None
        self.progress.setVisible(False)
        if self._result is not None:
            self.result_created.emit(self._result)
            super().accept()
            return
        self.apply_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.options_area.setEnabled(True)
        self.status.setText("DSP-Nachbearbeitung fehlgeschlagen.")
        if self._error:
            QMessageBox.critical(self, "DSP fehlgeschlagen", self._error)

    def reject(self) -> None:
        if self._thread is not None and self._thread.isRunning():
            return
        super().reject()
