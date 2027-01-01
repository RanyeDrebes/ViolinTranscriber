"""Local vocal/instrumental separation workflow and stem comparison entry points."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QStandardPaths, QThread, Qt, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QFileDialog,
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

from app.audio.loader import AudioSummary
from app.separation.base_separator import ModelInfo
from app.separation.model_manager import LocalModelManager
from app.separation.model_registry import INST_HQ_4_MODEL, VOC_FT_MODEL
from app.separation.pipeline import (
    SavedSeparation,
    create_vocal_cancelled_instrumental,
    delete_saved_separation,
    export_saved_separation,
    load_saved_separations,
    separate_file,
    separate_file_independent,
)
from app.ui.design import ElidedLabel, EmptyState, icon
from app.ui.dsp_dialog import DSPDialog
from app.ui.model_manager_dialog import ModelManagerDialog


class _SeparationThread(QThread):
    progress_changed = Signal(float, str)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(
        self,
        source: Path,
        model: ModelInfo,
        output_root: Path,
        device: str,
        instrumental_model: ModelInfo | None = None,
    ) -> None:
        super().__init__()
        self.source = source
        self.model = model
        self.output_root = output_root
        self.device = device
        self.instrumental_model = instrumental_model

    def run(self) -> None:
        try:
            progress = lambda fraction, label: self.progress_changed.emit(fraction, label)
            if self.instrumental_model is None:
                result = separate_file(
                    self.source,
                    self.model,
                    self.output_root,
                    device=self.device,
                    progress=progress,
                    cancelled=self.isInterruptionRequested,
                )
            else:
                result = separate_file_independent(
                    self.source,
                    self.model,
                    self.instrumental_model,
                    self.output_root,
                    device=self.device,
                    progress=progress,
                    cancelled=self.isInterruptionRequested,
                )
            self.completed.emit(result)
        except Exception as exc:
            self.failed.emit(str(exc))


class SeparationPage(QWidget):
    import_requested = Signal()
    stem_selected = Signal(str, str)
    result_removed = Signal(str)
    models_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summary: AudioSummary | None = None
        self._thread: _SeparationThread | None = None
        app_data = Path(QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation))
        self.model_manager = LocalModelManager(app_data / "models")
        self.output_root = app_data / "separated"
        self._saved_results = load_saved_separations(self.output_root)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        heading = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(4)
        title = QLabel("Spurtrennung")
        title.setObjectName("pageTitle")
        self.source_label = ElidedLabel("Gesang und Begleitung mit lokalen Modellen trennen")
        self.source_label.setObjectName("mutedText")
        titles.addWidget(title)
        titles.addWidget(self.source_label)
        heading.addLayout(titles, 1)
        self.import_button = QPushButton("Audio importieren")
        self.import_button.setIcon(icon("upload"))
        self.import_button.clicked.connect(self.import_requested)
        heading.addWidget(self.import_button)
        self.manage_button = QPushButton("Modelle verwalten")
        self.manage_button.setIcon(icon("models"))
        self.manage_button.clicked.connect(self._manage_models)
        heading.addWidget(self.manage_button)
        root.addLayout(heading)

        controls = QFrame()
        controls.setObjectName("panel")
        control_layout = QGridLayout(controls)
        control_layout.setContentsMargins(16, 14, 16, 15)
        control_layout.setHorizontalSpacing(14)
        control_layout.setVerticalSpacing(8)
        self.workflow_select = QComboBox()
        self.workflow_select.addItem("Ein Modell", "single")
        self.workflow_select.addItem("Zwei unabhängige Modelle", "independent-voc-inst")
        self.workflow_select.currentIndexChanged.connect(self._update_model_details)
        self.model_select = QComboBox()
        self.model_select.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.model_select.setMinimumContentsLength(12)
        self.model_select.currentIndexChanged.connect(self._update_model_details)
        self.device_select = QComboBox()
        self.device_select.addItem("Automatisch", "auto")
        self.device_select.setToolTip("Die lokale Laufzeit wählt zwischen CPU und CUDA.")
        for column, (name, combo) in enumerate((
            ("Modus", self.workflow_select), ("Modell", self.model_select), ("Hardware", self.device_select),
        )):
            caption = QLabel(name)
            caption.setObjectName("mutedText")
            caption.setBuddy(combo)
            combo.setAccessibleName(name)
            control_layout.addWidget(caption, 0, column)
            control_layout.addWidget(combo, 1, column)
        control_layout.setColumnStretch(1, 1)
        self.model_pair = QLabel("Voc_FT  +  Inst_HQ_4")
        self.model_pair.setObjectName("metricValue")
        control_layout.addWidget(self.model_pair, 1, 1)
        self.model_details = QLabel()
        self.model_details.setWordWrap(True)
        self.model_details.setObjectName("mutedText")
        self.model_details.setTextFormat(Qt.TextFormat.PlainText)
        control_layout.addWidget(self.model_details, 2, 0, 1, 3)

        action_row = QHBoxLayout()
        self.status = QLabel()
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        action_row.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(150)
        self.progress.setVisible(False)
        action_row.addWidget(self.progress)
        self.cancel_button = QPushButton("Abbrechen")
        self.cancel_button.setIcon(icon("stop"))
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self._cancel_separation)
        action_row.addWidget(self.cancel_button)
        self.separate_button = QPushButton("Spuren trennen")
        self.separate_button.setIcon(icon("separation", "#1a1230"))
        self.separate_button.setObjectName("primaryButton")
        self.separate_button.clicked.connect(self._start_separation)
        action_row.addWidget(self.separate_button)
        control_layout.addLayout(action_row, 3, 0, 1, 3)
        root.addWidget(controls)

        result_header = QHBoxLayout()
        self.result_heading = QLabel()
        self.result_heading.setObjectName("sectionTitle")
        result_header.addWidget(self.result_heading, 1)
        self.clear_results_button = QPushButton("Alle löschen")
        self.clear_results_button.setIcon(icon("trash", "#ff9b9b"))
        self.clear_results_button.setObjectName("dangerButton")
        self.clear_results_button.clicked.connect(self._clear_results)
        result_header.addWidget(self.clear_results_button)
        root.addLayout(result_header)
        self.results_area = QScrollArea()
        self.results_area.setWidgetResizable(True)
        self.results_area.setFrameShape(QFrame.Shape.NoFrame)
        self.results_widget = QWidget()
        self.results = QVBoxLayout(self.results_widget)
        self.results.setContentsMargins(0, 0, 0, 0)
        self.results.setSpacing(10)
        self.results_area.setWidget(self.results_widget)
        root.addWidget(self.results_area, 1)
        self._render_results()
        self._refresh_models()

    @Slot(object)
    def set_audio(self, summary: AudioSummary) -> None:
        self._summary = summary
        self.import_button.hide()
        self.source_label.setText(summary.path.name)
        self.source_label.setToolTip(
            f"{summary.path}  ·  {summary.sample_rate / 1000:g} kHz  ·  {summary.duration_seconds:.1f} s"
        )
        self._update_model_details()

    def _refresh_models(self) -> None:
        selected = self.model_select.currentData()
        self.model_select.blockSignals(True)
        self.model_select.clear()
        installed = self.model_manager.installed_models()
        if installed:
            for model in installed:
                self.model_select.addItem(model.name, model.model_id)
        else:
            self.model_select.addItem("Kein aktives Modell", None)
        target = self.model_select.findData(selected) if selected else -1
        if target >= 0:
            self.model_select.setCurrentIndex(target)
        self.model_select.blockSignals(False)
        self._update_model_details()

    def _selected_model(self) -> ModelInfo | None:
        model_id = self.model_select.currentData()
        if not model_id:
            return None
        try:
            return self.model_manager.get(model_id)
        except Exception:
            return None

    def _update_model_details(self, *_args) -> None:
        self.model_details.setToolTip("")
        independent = self.workflow_select.currentData() == "independent-voc-inst"
        self.model_pair.setVisible(independent)
        self.model_select.setVisible(not independent)
        if independent:
            vocal = self._installed_model(VOC_FT_MODEL.model_id)
            instrumental = self._installed_model(INST_HQ_4_MODEL.model_id)
            vocal_state = "installiert" if vocal else "fehlt"
            instrumental_state = "installiert" if instrumental else "fehlt"
            self.model_select.setEnabled(False)
            self.model_details.setText(
                f"Gesang mit Voc_FT ({vocal_state})  ·  Begleitung mit Inst_HQ_4 ({instrumental_state})\n"
                "Beide Modelle verarbeiten die Originalaufnahme getrennt."
            )
            self.separate_button.setEnabled(
                self._summary is not None and vocal is not None and instrumental is not None and self._thread is None
            )
            return
        model = self._selected_model()
        self.model_select.setEnabled(model is not None and self._thread is None)
        self.model_select.setToolTip(self.model_select.currentText())
        if model is None:
            self.model_details.setText("Öffne „Modelle verwalten“, um ein Modell zu installieren oder zu aktivieren.")
            self.separate_button.setEnabled(False)
            return
        size = f"{model.size_bytes / 1_000_000:.1f} MB" if model.size_bytes else "Größe unbekannt"
        output_note = {
            "Vocals": "Die Begleitung entsteht durch Abzug der geschätzten Stimme. Die Modellspur bleibt separat.",
            "Instrumental": "Das Modell isoliert die Begleitung. Zusätzlich steht ein DSP-Vergleich bereit.",
        }.get(model.primary_stem, "Modellspuren und DSP-Vergleiche werden getrennt angezeigt.")
        self.model_details.setText(
            f"{model.family}  ·  Primärspur {model.primary_stem or 'unbekannt'}  ·  {size}  ·  "
            f"Lizenz {model.license_status}\n{output_note}"
        )
        self.model_details.setToolTip(f"SHA-256  {model.sha256 or 'nicht angegeben'}")
        self.separate_button.setEnabled(self._summary is not None and self._thread is None)

    def _installed_model(self, model_id: str) -> ModelInfo | None:
        try:
            model = self.model_manager.get(model_id)
            if model.enabled and model.installed_path and model.installed_path.is_file():
                return model
            return None
        except Exception:
            return None

    def _manage_models(self) -> None:
        dialog = ModelManagerDialog(self.model_manager, self)
        dialog.model_changed.connect(self._model_inventory_changed)
        dialog.exec()
        self._model_inventory_changed()

    @Slot()
    def _model_inventory_changed(self) -> None:
        self._refresh_models()
        self.models_changed.emit()

    def _start_separation(self) -> None:
        if self._summary is None:
            QMessageBox.information(self, "Audio fehlt", "Importiere zuerst eine Audiodatei.")
            return
        instrumental_model = None
        if self.workflow_select.currentData() == "independent-voc-inst":
            model = self._installed_model(VOC_FT_MODEL.model_id)
            instrumental_model = self._installed_model(INST_HQ_4_MODEL.model_id)
            if model is None or instrumental_model is None:
                QMessageBox.information(
                    self,
                    "Beide Modelle erforderlich",
                    "Installiere Voc_FT und Inst_HQ_4 über Modelle verwalten. "
                    "Der Modelldownload startet erst nach deiner Bestätigung.",
                )
                self._manage_models()
                self._refresh_models()
                return
        else:
            model = self._selected_model()
        if model is None or model.installed_path is None:
            self._manage_models()
            self._refresh_models()
            return
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.progress.setValue(0)
        self.status.setToolTip("")
        self.progress.setVisible(True)
        self.status.setText("Separation wird vorbereitet …")
        self.separate_button.setEnabled(False)
        self.manage_button.setEnabled(False)
        self.cancel_button.setEnabled(True)
        self.cancel_button.show()
        self.separate_button.hide()
        self.workflow_select.setEnabled(False)
        self.model_select.setEnabled(False)
        thread = _SeparationThread(
            self._summary.path,
            model,
            self.output_root,
            str(self.device_select.currentData()),
            instrumental_model=instrumental_model,
        )
        thread.progress_changed.connect(self._on_progress)
        thread.completed.connect(self._on_completed)
        thread.failed.connect(self._on_failed)
        thread.finished.connect(self._on_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        thread.start()

    @Slot(float, str)
    def _on_progress(self, fraction: float, label: str) -> None:
        self.progress.setValue(round(max(0.0, min(1.0, fraction)) * 1000))
        self.status.setText(label)

    @Slot(object)
    def _on_completed(self, result: SavedSeparation) -> None:
        self._saved_results.insert(0, result)
        self._render_results()
        self.status.setText(f"Lokal gespeichert · {result.processing_seconds:.1f} s")
        self.status.setToolTip(str(result.folder))

    def _render_results(self) -> None:
        while self.results.count() > 0:
            item = self.results.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.clear_results_button.setVisible(bool(self._saved_results))
        self.result_heading.setText(f"Gespeicherte Ergebnisse  ·  {len(self._saved_results)}")
        if not self._saved_results:
            self.results.addWidget(EmptyState(
                "separation", "Noch keine getrennten Spuren",
                "Hier kannst du deine Ergebnisse vergleichen, nachbearbeiten und exportieren.",
            ), 1)
            return
        for result in self._saved_results:
            card = QFrame()
            card.setObjectName("infoCard")
            card_layout = QVBoxLayout(card)
            card_layout.setContentsMargins(16, 12, 16, 14)
            card_layout.setSpacing(8)
            heading = QHBoxLayout()
            source_name = result.source_path.name if result.source_path else result.folder.name
            description = ElidedLabel(source_name)
            description.setObjectName("metricValue")
            description.setTextFormat(Qt.TextFormat.PlainText)
            description.setToolTip(str(result.folder))
            heading.addWidget(description, 1)
            if (
                result.model_primary_stem != "Instrumental"
                and "Instrumental" not in result.derived_stems
                and any(name.casefold() == "vocals" for name in result.stem_paths)
                and (
                    result.source_path is not None
                    or "Instrumental (Mix - Vocals)" in result.stem_paths
                )
            ):
                residual_button = QPushButton("Begleitung bereinigen")
                residual_button.setToolTip("DSP-Begleitung erstellen und als Standard setzen")
                residual_button.clicked.connect(
                    lambda _checked=False, saved=result: self._add_dsp_instrumental(saved)
                )
                heading.addWidget(residual_button)
            export_button = QPushButton("Spuren exportieren")
            export_button.setIcon(icon("download"))
            export_button.clicked.connect(
                lambda _checked=False, saved=result: self._export_result(saved)
            )
            heading.addWidget(export_button)
            delete_button = QPushButton()
            delete_button.setIcon(icon("trash", "#ff9b9b"))
            delete_button.setToolTip("Diesen Lauf löschen")
            delete_button.setAccessibleName("Diesen Lauf löschen")
            delete_button.setObjectName("dangerButton")
            delete_button.clicked.connect(
                lambda _checked=False, saved=result: self._delete_result(saved)
            )
            heading.addWidget(delete_button)
            card_layout.addLayout(heading)
            info = QLabel(
                f"{result.model_name}  ·  {result.model_version}  ·  {result.backend}  ·  {result.processing_seconds:.1f} s"
            )
            info.setWordWrap(True)
            info.setTextFormat(Qt.TextFormat.PlainText)
            info.setObjectName("mutedText")
            card_layout.addWidget(info)
            stem_rows = sorted(
                result.stem_paths.items(),
                key=lambda item: (item[0] != "Instrumental", item[0].casefold()),
            )
            for stem_name, stem_path in stem_rows:
                row = QHBoxLayout()
                label_text = stem_name
                if stem_name in result.derived_stems:
                    label_text += " · Geschätzter Gesang abgezogen"
                elif stem_name == "Instrumental" and result.model_primary_stem == "Instrumental":
                    label_text += " · Primärspur des Modells"
                elif stem_name.casefold().startswith("instrumental"):
                    label_text += " · Gesangsreste möglich"
                label = QLabel(label_text)
                label.setTextFormat(Qt.TextFormat.PlainText)
                label.setToolTip(str(stem_path))
                label.setWordWrap(True)
                row.addWidget(label, 1)
                dsp_button = QPushButton("DSP bearbeiten")
                dsp_button.setIcon(icon("settings"))
                dsp_button.clicked.connect(
                    lambda _checked=False, saved=result, path=stem_path, name=stem_name: self._open_dsp_dialog(
                        saved, path, name
                    )
                )
                row.addWidget(dsp_button)
                open_button = QPushButton("Vergleichen")
                open_button.setIcon(icon("audio", "#b8a1ff"))
                open_button.clicked.connect(
                    lambda _checked=False, path=stem_path, name=stem_name, folder=result.folder.name: self.stem_selected.emit(
                        str(path), f"Separation: {name} · {folder}"
                    )
                )
                row.addWidget(open_button)
                card_layout.addLayout(row)
            self.results.addWidget(card)
        self.results.addStretch(1)

    def _open_dsp_dialog(self, result: SavedSeparation, audio_path: Path, stem_name: str) -> None:
        dialog = DSPDialog(audio_path, stem_name, result, self.output_root, self)
        dialog.result_created.connect(self._on_dsp_result_created)
        dialog.exec()

    @Slot(object)
    def _on_dsp_result_created(self, result: SavedSeparation) -> None:
        self._saved_results.insert(0, result)
        self._render_results()
        self.status.setText(f"DSP-Ergebnis gespeichert · {result.processing_seconds:.1f} s")
        self.status.setToolTip(str(result.folder))

    def _export_result(self, result: SavedSeparation) -> None:
        destination = QFileDialog.getExistingDirectory(
            self,
            "Zielordner für Separation-Stems auswählen",
            str(Path.home()),
        )
        if not destination:
            return
        try:
            exported = export_saved_separation(result, destination)
        except Exception as exc:
            QMessageBox.critical(self, "Export fehlgeschlagen", str(exc))
            return
        self.status.setText(f"Stems und separation.json exportiert nach {exported}")

    def _add_dsp_instrumental(self, result: SavedSeparation) -> None:
        try:
            updated = create_vocal_cancelled_instrumental(result)
        except Exception as exc:
            QMessageBox.critical(self, "DSP-Instrumental konnte nicht berechnet werden", str(exc))
            return
        self._saved_results = [updated if saved is result else saved for saved in self._saved_results]
        self._render_results()
        self.status.setText(f"DSP-Instrumental als Standard gesetzt · {updated.folder}")

    def _delete_result(self, result: SavedSeparation) -> None:
        answer = QMessageBox.question(
            self,
            "Separation-Lauf löschen",
            f"Diesen Lauf samt gespeicherten Stems löschen?\n\n{result.folder.name}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.result_removed.emit(str(result.folder))
        try:
            delete_saved_separation(result, self.output_root)
        except Exception as exc:
            QMessageBox.critical(self, "Löschen fehlgeschlagen", str(exc))
            self._saved_results = load_saved_separations(self.output_root)
            self._render_results()
            return
        self._saved_results = [saved for saved in self._saved_results if saved.folder != result.folder]
        self._render_results()
        self.status.setText(f"Separation-Lauf gelöscht · {result.folder.name}")

    def _clear_results(self) -> None:
        if not self._saved_results:
            return
        answer = QMessageBox.question(
            self,
            "Alle Separation-Ergebnisse löschen",
            f"Alle {len(self._saved_results)} gespeicherten Separation-Läufe samt Stems löschen? "
            "Exportierte Kopien außerhalb des App-Datenordners bleiben erhalten.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        failed: list[str] = []
        for result in tuple(self._saved_results):
            self.result_removed.emit(str(result.folder))
            try:
                delete_saved_separation(result, self.output_root)
            except Exception as exc:
                failed.append(f"{result.folder.name}: {exc}")
        self._saved_results = load_saved_separations(self.output_root)
        self._render_results()
        if failed:
            QMessageBox.critical(self, "Nicht alle Läufe konnten gelöscht werden", "\n".join(failed))
        else:
            self.status.setText("Alle Separation-Ergebnisse gelöscht.")

    @Slot(str)
    def _on_failed(self, message: str) -> None:
        self.status.setText("Separation fehlgeschlagen")
        QMessageBox.critical(self, "Separation fehlgeschlagen", message)

    @Slot()
    def _on_finished(self) -> None:
        self._thread = None
        self.progress.setVisible(False)
        self.cancel_button.hide()
        self.separate_button.show()
        self.workflow_select.setEnabled(True)
        self.manage_button.setEnabled(True)
        self._update_model_details()

    def _cancel_separation(self) -> None:
        if self._thread is not None:
            self._thread.requestInterruption()
            self.cancel_button.setEnabled(False)
            self.status.setText("Abbruch vorgemerkt; aktueller Modellabschnitt wird beendet …")

    def has_running_job(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def request_cancel(self) -> None:
        self._cancel_separation()
