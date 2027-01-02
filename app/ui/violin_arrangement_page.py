"""Violin position/fingering view with alternative and manual choices."""

from __future__ import annotations

from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path

from PySide6.QtCore import QStandardPaths, QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHeaderView,
    QStackedWidget,
    QTabWidget,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.arrangement.violin_fingering import (
    FINGER_LABELS,
    MAX_POSITION,
    ROMAN_POSITIONS,
    VIOLIN_STRINGS,
    FingeringAssignment,
    FingeringOption,
    ViolinFingeringPath,
    ViolinFingeringResult,
    enumerate_fingerings,
    find_fingering,
    optimize_fingering,
)
from app.detection.basic_pitch_match import (
    MODEL_SIZE_BYTES,
    BasicPitchMatch,
    BasicPitchModelStore,
    match_sequence_with_basic_pitch,
)
from app.detection.dettato_match import (
    DETTATO_DOWNLOAD_BYTES_APPROX,
    DettatoEvent,
    DettatoMatch,
    DettatoModelStore,
    match_sequence_with_dettato,
)
from app.models.note_sequence import NoteEvent, NoteSequence
from app.tablature.events import finger_symbol_for_grip
from app.ui.design import EmptyState
from app.ui.editor_widgets import EditorHeader, Inspector, icon_button


class _AIMatchThread(QThread):
    progress_changed = Signal(float, str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(
        self,
        sequence: NoteSequence,
        model_id: str,
        model_store: BasicPitchModelStore,
        dettato_store: DettatoModelStore,
        *,
        download_approved: bool,
        minimum_duration_seconds: float,
    ) -> None:
        super().__init__()
        self.sequence = sequence
        self.model_id = model_id
        self.model_store = model_store
        self.dettato_store = dettato_store
        self.download_approved = download_approved
        self.minimum_duration_seconds = minimum_duration_seconds

    def run(self) -> None:
        try:
            progress = lambda fraction, label: self.progress_changed.emit(fraction, label)
            if self.model_id in ("dettato", "dettato_melody"):
                weights_directory = self.dettato_store.ensure_installed(
                    approved=self.download_approved,
                    progress=progress,
                    cancelled=self.isInterruptionRequested,
                )
                result = match_sequence_with_dettato(
                    self.sequence,
                    weights_directory,
                    minimum_duration_seconds=self.minimum_duration_seconds,
                    follow_melody=self.model_id == "dettato_melody",
                    progress=progress,
                    cancelled=self.isInterruptionRequested,
                )
            else:
                model_path = self.model_store.ensure_installed(
                    approved=self.download_approved,
                    progress=progress,
                    cancelled=self.isInterruptionRequested,
                )
                result = match_sequence_with_basic_pitch(
                    self.sequence,
                    model_path,
                    progress=progress,
                    cancelled=self.isInterruptionRequested,
                )
            self.completed.emit(result)
        except InterruptedError:
            self.failed.emit(str(self.sequence.source_path), "KI-Abgleich abgebrochen.")
        except Exception as exc:
            self.failed.emit(str(self.sequence.source_path), str(exc))


class _FingeringThread(QThread):
    progress_changed = Signal(float)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, sequence: NoteSequence) -> None:
        super().__init__()
        self.sequence = sequence

    def _progress(self, fraction: float) -> None:
        if self.isInterruptionRequested():
            raise InterruptedError("Fingersatzberechnung abgebrochen.")
        self.progress_changed.emit(fraction)

    def run(self) -> None:
        try:
            result = optimize_fingering(
                self.sequence,
                maximum_paths=3,
                maximum_position=MAX_POSITION,
                progress=self._progress,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.completed.emit(result)


class ViolinArrangementPage(QWidget):
    """Map a selected melody to playable strings, positions and fingers."""

    edit_requested = Signal()
    sequence_changed = Signal(object)
    arrangement_changed = Signal(object, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sequence: NoteSequence | None = None
        self.result: ViolinFingeringResult | None = None
        self.selected_note_id: str | None = None
        self._ai_thread: _AIMatchThread | None = None
        self._ai_sequence_snapshot: NoteSequence | None = None
        self._ai_suggestions: tuple[DettatoEvent, ...] = ()
        self._fingering_thread: _FingeringThread | None = None
        self._fingering_sequence_snapshot: NoteSequence | None = None
        app_data = Path(
            QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        )
        self._ai_model_store = BasicPitchModelStore(app_data / "models" / "transcription")
        self._dettato_model_store = DettatoModelStore(app_data / "models" / "dettato")

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        header = EditorHeader("Geigenarrangement", "Saiten und Fingersätze für die Melodie wählen.")
        self.source_label = header.source
        self.calculate_button = icon_button("violin", "Fingersatz berechnen", primary=True)
        self.calculate_button.setText("Fingersatz berechnen")
        self.calculate_button.setToolTip(
            "Berechnet Varianten in den Lagen I bis XI für die Stimmung G3–D4–A4–E5. "
            "Bevorzugt kleine Bewegungen und wenige Saitenwechsel."
        )
        self.calculate_button.setEnabled(False)
        self.calculate_button.clicked.connect(self.calculate_fingering)
        header.addWidget(self.calculate_button)
        root.addLayout(header)

        self.workspace = QStackedWidget()
        empty = EmptyState(
            "violin", "Melodie vorbereiten",
            "Öffne eine Melodielinie im Noteneditor. Danach kannst du hier Fingersätze berechnen und vergleichen.",
            "Zum Noteneditor",
        )
        empty.action.clicked.connect(self.edit_requested)
        self.workspace.addWidget(empty)
        editing = QWidget()
        self.workspace.addWidget(editing)
        root.addWidget(self.workspace, 1)
        layout = QHBoxLayout(editing)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)
        results = QVBoxLayout()
        results.setSpacing(10)
        layout.addLayout(results, 1)
        actions = QHBoxLayout()
        actions.addWidget(QLabel("Variante"))
        self.path_select = QComboBox()
        self.path_select.setPlaceholderText("Noch kein Fingersatz berechnet")
        self.path_select.setEnabled(False)
        self.path_select.currentIndexChanged.connect(self._show_path)
        actions.addWidget(self.path_select, 1)
        results.addLayout(actions)

        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(("Start", "Note", "MIDI", "Saite", "Lage", "Finger", "Alternativen"))
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.table.setAlternatingRowColors(True)
        self.table.setShowGrid(False)
        self.table.verticalHeader().hide()
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(6, QHeaderView.ResizeMode.Stretch)
        self.table.horizontalHeader().setMinimumSectionSize(54)
        self.table.itemSelectionChanged.connect(self._selection_changed)
        results.addWidget(self.table, 1)
        self.summary_label = QLabel()
        self.summary_label.setObjectName("mutedText")
        self.summary_label.setWordWrap(True)
        results.addWidget(self.summary_label)

        tools = QTabWidget()
        tools.setMaximumWidth(260)
        layout.addWidget(tools)
        manual = Inspector("Griffposition")
        tools.addTab(manual, "Griff")
        self.selected_note_label = QLabel("Wähle eine Note in der Tabelle aus.")
        self.selected_note_label.setObjectName("mutedText")
        self.selected_note_label.setWordWrap(True)
        manual.body.addWidget(self.selected_note_label)
        self.free_grip = QCheckBox("Freie Wahl")
        self.free_grip.setToolTip(
            "Alle Saiten, Lagen und Finger 0–4 zulassen. Der MIDI-Ton bleibt gleich. "
            "Prüfe selbst, ob der gewählte Griff spielbar ist."
        )
        self.free_grip.clicked.connect(lambda: self._load_manual_controls(selection_changed=False))

        self.string_select = QComboBox()
        self.string_select.setToolTip("Saite für die ausgewählte Note")
        self.string_select.currentIndexChanged.connect(lambda _index: self._refresh_position_choices())
        manual.field("Saite", self.string_select)
        self.position_select = QComboBox()
        self.position_select.setToolTip("Handlage für die ausgewählte Note")
        self.position_select.currentIndexChanged.connect(lambda _index: self._refresh_finger_choices())
        manual.field("Lage", self.position_select)
        self.finger_select = QComboBox()
        self.finger_select.setToolTip("Finger für die ausgewählte Note")
        manual.field("Finger", self.finger_select)
        manual.body.addWidget(self.free_grip)
        self.apply_button = QPushButton("Griff übernehmen")
        self.apply_button.clicked.connect(self._apply_manual_choice)
        manual.body.addWidget(self.apply_button)
        manual.body.addStretch()
        octave_row = QHBoxLayout()
        self.octave_down_button = QPushButton("−1 Oktave")
        self.octave_down_button.setToolTip("Verschiebt die ausgewählte Note genau eine Oktave nach unten.")
        self.octave_down_button.clicked.connect(lambda: self._shift_octave(-12))
        octave_row.addWidget(self.octave_down_button)
        self.octave_up_button = QPushButton("+1 Oktave")
        self.octave_up_button.setToolTip("Verschiebt die ausgewählte Note genau eine Oktave nach oben.")
        self.octave_up_button.clicked.connect(lambda: self._shift_octave(12))
        octave_row.addWidget(self.octave_up_button)
        manual.body.addLayout(octave_row)

        ai = Inspector("Audioabgleich")
        tools.addTab(ai, "Audioabgleich")
        ai_info = QLabel(
            "Prüft die Melodie anhand der Aufnahme. Kontrolliere danach die neu berechneten Griffe."
        )
        ai_info.setToolTip(
            "Dettato nutzt Notennachbarschaft, Beatposition und Audioevidenz für Korrekturen und Ausreißer. "
            "Der Abgleich verwendet die bearbeitete Geigenmelodie aus dieser Ansicht und gleicht ihre Noten "
            "in zeitlicher Reihenfolge mit der Audiodatei ab. Schwache, sehr kurze und nicht passende Ereignisse "
            "werden verworfen; starke Dettato-Zusatznoten erscheinen anschließend einzeln zum Prüfen. "
            "Das Modell hört die verknüpfte Spur "
            "und kann daher die ursprüngliche Instrumentenstimme nicht sicher isolieren. Erkannte Korrekturen "
            "und entfernte Töne werden danach mit neuen spielbaren Saiten- und Fingersatzpfaden arrangiert. "
            "Manuelle Griffänderungen bitte anschließend prüfen, da die Griffpfade neu optimiert werden."
        )
        ai_info.setObjectName("mutedText")
        ai_info.setWordWrap(True)
        ai.body.addWidget(ai_info)
        self.ai_model_select = QComboBox()
        self.ai_model_select.addItem("Dettato", "dettato")
        self.ai_model_select.addItem("Dettato · Melodie", "dettato_melody")
        self.ai_model_select.addItem("Basic Pitch", "basic_pitch")
        self.ai_model_select.setToolTip(
            "Dettato prüft Tonhöhe und Oktave. Melodie prüft zusätzlich Tonhöhen zwischen zwei "
            "bestätigten Nachbarn. Basic Pitch benötigt weniger Speicher."
        )
        self.ai_model_select.currentIndexChanged.connect(self._refresh_ai_model_status)
        ai.field("Modell", self.ai_model_select)
        self.minimum_duration_select = QComboBox()
        for seconds, label in (
            (0.05, "50 ms"),
            (0.08, "80 ms"),
            (0.12, "120 ms"),
            (0.16, "160 ms"),
            (0.20, "200 ms"),
        ):
            self.minimum_duration_select.addItem(label, seconds)
        self.minimum_duration_select.setCurrentIndex(2)
        self.minimum_duration_select.setToolTip(
            "Dettato-Ergebnisse unter dieser Dauer werden aus dem Arrangement entfernt."
        )
        ai.field("Minimale Dauer", self.minimum_duration_select)
        self.ai_model_status = QLabel()
        self.ai_model_status.setObjectName("mutedText")
        self.ai_model_status.setWordWrap(True)
        ai.body.addWidget(self.ai_model_status)
        self._refresh_ai_model_status()
        self.ai_match_button = QPushButton("Mit Audio abgleichen")
        self.ai_match_button.setToolTip(
            "Prüft die arrangierten Noten anhand ihrer Audiodatei und berechnet die Fingersätze neu."
        )
        self.ai_match_button.setEnabled(False)
        self.ai_match_button.clicked.connect(self._start_ai_match)
        ai.body.addWidget(self.ai_match_button)
        self.ai_cancel_button = QPushButton("Abbrechen")
        self.ai_cancel_button.setEnabled(False)
        self.ai_cancel_button.setVisible(False)
        self.ai_cancel_button.clicked.connect(self._cancel_ai_match)
        ai.body.addWidget(self.ai_cancel_button)
        self.ai_suggestion_panel = QFrame()
        self.ai_suggestion_panel.setObjectName("infoCard")
        self.ai_suggestion_panel.setVisible(False)
        suggestion_layout = QVBoxLayout(self.ai_suggestion_panel)
        suggestion_layout.setContentsMargins(10, 9, 10, 10)
        suggestion_layout.setSpacing(6)
        self.ai_suggestion_label = QLabel("Dettato schlägt zusätzliche Noten in freien Stellen vor.")
        self.ai_suggestion_label.setObjectName("mutedText")
        self.ai_suggestion_label.setWordWrap(True)
        suggestion_layout.addWidget(self.ai_suggestion_label)
        self.ai_suggestion_table = QTableWidget(0, 2)
        self.ai_suggestion_table.setHorizontalHeaderLabels(("", "Note · Zeit · Länge · Sicherheit"))
        self.ai_suggestion_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.ai_suggestion_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.ai_suggestion_table.setMaximumHeight(150)
        self.ai_suggestion_table.verticalHeader().hide()
        self.ai_suggestion_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        self.ai_suggestion_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        self.ai_suggestion_table.itemChanged.connect(self._update_ai_suggestion_controls)
        suggestion_layout.addWidget(self.ai_suggestion_table)
        self.apply_ai_suggestions_button = QPushButton("Ausgewählte Noten einfügen")
        self.apply_ai_suggestions_button.setToolTip(
            "Fügt nur angehakte, hoch bewertete Dettato-Vorschläge ein, die keine vorhandene Note überlappen."
        )
        self.apply_ai_suggestions_button.setEnabled(False)
        self.apply_ai_suggestions_button.clicked.connect(self._apply_ai_suggestions)
        suggestion_layout.addWidget(self.apply_ai_suggestions_button)
        ai.body.addWidget(self.ai_suggestion_panel)
        ai.body.addStretch()

        self.fingering_progress = QProgressBar()
        self.fingering_progress.setRange(0, 1000)
        self.fingering_progress.setVisible(False)
        root.addWidget(self.fingering_progress)
        self.ai_progress = QProgressBar()
        self.ai_progress.setRange(0, 1000)
        self.ai_progress.setVisible(False)
        root.addWidget(self.ai_progress)
        self.status = QLabel()
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self._set_manual_controls_enabled(False)
        self._show_sequence()

    def _show_sequence(self) -> None:
        """Show pitches immediately, even before the first fingering calculation."""
        ready = bool(self.sequence and self.sequence.events)
        self.workspace.setCurrentIndex(1 if ready else 0)
        self.status.setVisible(ready)
        self.calculate_button.setVisible(ready)
        if not ready:
            return
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.sequence.events))
        for row, note in enumerate(self.sequence.events):
            values = (f"{note.start_seconds:.2f}", note.note_name, str(note.midi_note), "—", "—", "—", "—")
            for column, value in enumerate(values):
                self.table.setItem(row, column, QTableWidgetItem(value))
            self.table.item(row, 0).setData(Qt.ItemDataRole.UserRole, note.note_id)
        self.table.blockSignals(False)
        self.summary_label.setText("Standardstimmung G3 · D4 · A4 · E5    /    Lagen I bis XI")

    @Slot(int)
    def _refresh_ai_model_status(self, _index: int = -1) -> None:
        model_id = self.ai_model_select.currentData()
        self.minimum_duration_select.setEnabled(model_id != "basic_pitch" and self._ai_thread is None)
        if model_id != "basic_pitch":
            if find_spec("dettato") is None:
                status = "Dettato-Laufzeit fehlt · Installationsbefehl steht im Hinweis beim Start"
            elif self._dettato_model_store.has_local_files():
                status = "Dettato lokal vorhanden · Überprüfung vor der Analyse"
            else:
                status = f"Dettato-Modellgewichte · Download nach Bestätigung (ca. {DETTATO_DOWNLOAD_BYTES_APPROX / 1_000_000:.0f} MB)"
        elif find_spec("onnxruntime") is None:
            status = "ONNX Runtime fehlt · Basic Pitch kann optional installiert werden"
        elif self._ai_model_store.is_installed():
            status = "Basic Pitch bereit · lokale Inferenz"
        else:
            status = "Basic-Pitch-Modell · Download nach Bestätigung (ca. 0,23 MB)"
        if model_id == "dettato_melody":
            status += " · Prüft auch abweichende Tonhöhen anhand beider Nachbartöne."
        self.ai_model_status.setText(status)

    @staticmethod
    def _note_name(midi_note: int) -> str:
        names = ("C", "Cis", "D", "Dis", "E", "F", "Fis", "G", "Gis", "A", "B", "H")
        return f"{names[midi_note % 12]}{midi_note // 12 - 1}"

    @Slot(object)
    def set_sequence(self, sequence: NoteSequence | None) -> None:
        self.sequence = sequence
        self.result = None
        self._show_dettato_suggestions(())
        self.selected_note_id = None
        self.selected_note_label.setText("Wähle eine Note in der Tabelle aus.")
        self.table.setRowCount(0)
        self.path_select.clear()
        self.path_select.setEnabled(False)
        self.calculate_button.setEnabled(
            sequence is not None and self._ai_thread is None and self._fingering_thread is None
        )
        self.ai_match_button.setEnabled(False)
        if sequence is not None:
            self.source_label.setText(
                f"{sequence.source_path.name} · {len(sequence.events)} Noten · Revision {sequence.revision}"
            )
            self.summary_label.setText("Neu berechnen, wenn die Melodie geändert wurde.")
            self.status.setText("Bereit für die Fingersatzoptimierung.")
        else:
            self.source_label.setText("Saiten und Fingersätze für die Melodie wählen.")
            self.summary_label.setText("Kein Fingersatz berechnet.")
            self.status.setText("Bereit")
        self._set_manual_controls_enabled(False)
        self._show_sequence()
        self.arrangement_changed.emit(sequence, None)

    def restore_project_arrangement(self, sequence: NoteSequence | None, payload: dict | None) -> None:
        """Restore saved fingering alternatives, including manual assignments."""
        self.set_sequence(sequence)
        if sequence is None or not payload:
            return
        paths: list[ViolinFingeringPath] = []
        for path_record in payload.get("paths", []):
            assignments: list[FingeringAssignment] = []
            for record in path_record.get("assignments", []):
                option_record = record.get("option")
                option = FingeringOption(**option_record) if option_record is not None else None
                assignments.append(
                    FingeringAssignment(
                        note_id=str(record["note_id"]),
                        midi_note=int(record["midi_note"]),
                        option=option,
                        is_manual=bool(record.get("is_manual", False)),
                    )
                )
            paths.append(
                ViolinFingeringPath(
                    label=str(path_record["label"]),
                    cost=float(path_record["cost"]),
                    assignments=tuple(assignments),
                    has_manual_overrides=bool(path_record.get("has_manual_overrides", False)),
                )
            )
        if not paths:
            return
        if any(tuple(item.note_id for item in path.assignments) != tuple(note.note_id for note in sequence.events) for path in paths):
            raise ValueError("Gespeicherte Fingersätze passen nicht zur gespeicherten Notenfolge.")
        unplayable = tuple(
            assignment.note_id
            for assignment in paths[0].assignments
            if assignment.option is None
        )
        self.result = ViolinFingeringResult(
            source_revision=int(payload.get("source_revision", sequence.revision)),
            paths=tuple(paths),
            unplayable_note_ids=unplayable,
        )
        self.path_select.blockSignals(True)
        self.path_select.clear()
        for path in paths:
            self.path_select.addItem(f"{path.label} · Kosten {path.cost:.2f}")
        selected = max(0, min(int(payload.get("selected_index", 0)), len(paths) - 1))
        self.path_select.setCurrentIndex(selected)
        self.path_select.setEnabled(True)
        self.path_select.blockSignals(False)
        self.calculate_button.setEnabled(True)
        self.ai_match_button.setEnabled(self._ai_thread is None)
        self._render_path(paths[selected])
        self.status.setText("Gespeicherte Fingersatzalternativen aus dem Projekt geladen.")

    def calculate_fingering(self) -> None:
        if self.sequence is None or self._fingering_thread is not None:
            return
        sequence = self.sequence
        self._fingering_sequence_snapshot = sequence
        self.fingering_progress.setValue(0)
        self.fingering_progress.setVisible(True)
        self.status.setText("Fingersatz wird berechnet · 0 %")
        self.calculate_button.setEnabled(False)
        self.path_select.setEnabled(False)
        self.table.setEnabled(False)
        self.ai_match_button.setEnabled(False)
        self._set_manual_controls_enabled(False)

        thread = _FingeringThread(sequence)
        thread.progress_changed.connect(self._on_fingering_progress)
        thread.completed.connect(self._on_fingering_completed)
        thread.failed.connect(self._on_fingering_failed)
        thread.finished.connect(self._on_fingering_finished)
        thread.finished.connect(thread.deleteLater)
        self._fingering_thread = thread
        thread.start()

    @Slot(float)
    def _on_fingering_progress(self, fraction: float) -> None:
        value = round(max(0.0, min(1.0, fraction)) * 1000)
        self.fingering_progress.setValue(value)
        self.status.setText(f"Fingersatz wird berechnet · {round(value / 10)} %")

    @Slot(object)
    def _on_fingering_completed(self, result: ViolinFingeringResult) -> None:
        sequence = self._fingering_sequence_snapshot
        if self.sequence is None or sequence is None or self.sequence != sequence:
            self.status.setText("Die Notenfolge wurde während der Berechnung geändert. Ergebnis verworfen.")
            return
        self.result = result
        self.path_select.blockSignals(True)
        self.path_select.clear()
        for path in self.result.paths:
            self.path_select.addItem(f"{path.label} · Kosten {path.cost:.2f}")
        if self.result.paths:
            self.path_select.setCurrentIndex(0)
        self.path_select.blockSignals(False)
        self.path_select.setEnabled(bool(self.result.paths))
        self.ai_match_button.setEnabled(bool(self.result.paths) and self._ai_thread is None)
        if self.result.paths:
            self._render_path(self.result.paths[0])
            self.status.setText("Fingersatz berechnet. Niedrigere Kosten bedeuten weniger Griffbewegung und Saitenwechsel.")
        else:
            self.table.setRowCount(0)
            self.summary_label.setText("Keine Noten zum Arrangieren vorhanden.")
            self.status.setText("Die Notenfolge ist leer.")
            self.arrangement_changed.emit(self.sequence, None)

    @Slot(str)
    def _on_fingering_failed(self, message: str) -> None:
        self.status.setText(f"Fingersatzberechnung fehlgeschlagen: {message}")

    @Slot()
    def _on_fingering_finished(self) -> None:
        if self.sender() is self._fingering_thread:
            self._fingering_thread = None
        self._fingering_sequence_snapshot = None
        self.fingering_progress.setVisible(False)
        self.calculate_button.setEnabled(self.sequence is not None and self._ai_thread is None)
        self.table.setEnabled(self.result is not None and self._ai_thread is None)
        self.path_select.setEnabled(bool(self.result and self.result.paths) and self._ai_thread is None)
        self.ai_match_button.setEnabled(
            bool(self.sequence and self.result and self.result.paths)
            and self._ai_thread is None
        )
        self._set_manual_controls_enabled(self.result is not None and self._ai_thread is None)
        self._update_ai_suggestion_controls()

    @Slot()
    def _start_ai_match(self) -> None:
        if self.sequence is None or self.result is None or not self.result.paths:
            QMessageBox.information(
                self,
                "Geigenarrangement fehlt",
                "Öffne zuerst eine Melodielinie und berechne den Fingersatz. Danach kannst du das Arrangement prüfen.",
            )
            return
        if self._ai_thread is not None:
            return
        self._show_dettato_suggestions(())
        model_id = str(self.ai_model_select.currentData())
        use_dettato = model_id != "basic_pitch"
        package_name = "dettato" if use_dettato else "onnxruntime"
        if find_spec(package_name) is None:
            extra = "transcription-dettato" if use_dettato else "transcription-ai"
            QMessageBox.warning(
                self,
                "KI-Laufzeit fehlt",
                f"Installiere die optionale lokale Laufzeit im Projektordner mit:\n\n"
                f"uv sync --extra dev --extra separation-cpu --extra {extra}\n\n"
                "Danach ViolinTranscriber neu starten.",
            )
            return

        store = self._dettato_model_store if use_dettato else self._ai_model_store
        download_approved = store.is_installed()
        if not download_approved:
            model_details = (
                f"KobiMusic Dettato (Transcriber + Evidence Repairer, ca. "
                f"{DETTATO_DOWNLOAD_BYTES_APPROX / 1_000_000:.0f} MB, Apache-2.0)"
                if use_dettato
                else f"Spotify Basic Pitch ({MODEL_SIZE_BYTES / 1000:.0f} KB, Apache-2.0)"
            )
            answer = QMessageBox.question(
                self,
                "Lokales KI-Modell laden",
                f"Für den Arrangement-Abgleich wird {model_details} lokal gespeichert. "
                "Die Audiodatei bleibt auf diesem Gerät. "
                "Soll das Modell jetzt geladen und geprüft werden?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            download_approved = True

        sequence = self.sequence
        self._ai_sequence_snapshot = sequence
        self.status.setText(f"Geigenarrangement wird mit {sequence.source_path.name} abgeglichen …")
        self.ai_model_status.setText("Lokaler KI-Abgleich läuft")
        self.ai_progress.setValue(0)
        self.ai_progress.setVisible(True)
        self.ai_match_button.setEnabled(False)
        self.ai_model_select.setEnabled(False)
        self.minimum_duration_select.setEnabled(False)
        self.ai_cancel_button.setEnabled(True)
        self.ai_cancel_button.show()
        self.calculate_button.setEnabled(False)
        self.path_select.setEnabled(False)
        self.table.setEnabled(False)
        self._set_manual_controls_enabled(False)

        thread = _AIMatchThread(
            sequence,
            model_id,
            self._ai_model_store,
            self._dettato_model_store,
            download_approved=download_approved,
            minimum_duration_seconds=float(self.minimum_duration_select.currentData()),
        )
        thread.progress_changed.connect(self._on_ai_progress)
        thread.completed.connect(self._on_ai_completed)
        thread.failed.connect(self._on_ai_failed)
        thread.finished.connect(self._on_ai_finished)
        thread.finished.connect(thread.deleteLater)
        self._ai_thread = thread
        thread.start()

    @Slot()
    def _cancel_ai_match(self) -> None:
        if self._ai_thread is not None:
            self._ai_thread.requestInterruption()
            self.ai_cancel_button.setEnabled(False)
            self.status.setText("Abbruch des KI-Abgleichs vorgemerkt …")

    @Slot(float, str)
    def _on_ai_progress(self, fraction: float, label: str) -> None:
        self.ai_progress.setValue(round(max(0.0, min(1.0, fraction)) * 1000))
        self.status.setText(label)

    @Slot(object)
    def _on_ai_completed(self, match: BasicPitchMatch | DettatoMatch) -> None:
        original_sequence = self._ai_sequence_snapshot
        if self.sequence is None or original_sequence is None or self.sequence != original_sequence:
            self.status.setText("Das Arrangement wurde während des Abgleichs geändert. Dieses Ergebnis wurde verworfen.")
            return
        if match.source_path != self.sequence.source_path or match.sequence is None:
            self.status.setText("Der KI-Abgleich lieferte kein passendes Arrangement; vorhandene Noten bleiben erhalten.")
            return

        self.sequence = match.sequence
        if isinstance(match, DettatoMatch):
            self._show_dettato_suggestions(match.suggested_notes)
        self.sequence_changed.emit(self.sequence)
        self.source_label.setText(
            f"{self.sequence.source_path.name} · {len(self.sequence.events)} Noten · "
            f"Revision {self.sequence.revision}"
        )
        self.calculate_fingering()
        self.ai_model_status.setText(
            f"{match.model_version} · {match.execution_provider} · "
            f"{match.matched_notes} bestätigt, {match.corrected_notes} korrigiert, "
            f"{match.removed_notes} entfernt"
            + (
                f" · {match.model_inserted_notes} KI-Inserts, {len(match.suggested_notes)} frei platzierte Vorschläge"
                if isinstance(match, DettatoMatch)
                else ""
            )
        )
        self.status.setText(
            f"Abgleich fertig: {len(match.sequence.events)} von {match.original_note_count} Noten übernommen; "
            f"{match.kept_unconfirmed_notes} nicht modellbestätigte oder manuelle Note(n) behalten. "
            + (
                f"{len(match.suggested_notes)} zusätzliche Note(n) zum Prüfen unten vorgeschlagen. "
                if isinstance(match, DettatoMatch) and match.suggested_notes
                else ""
            )
            + "Fingersatz wird neu berechnet."
        )

    def _show_dettato_suggestions(self, suggestions: tuple[DettatoEvent, ...]) -> None:
        self._ai_suggestions = tuple(suggestions)
        self.ai_suggestion_table.blockSignals(True)
        self.ai_suggestion_table.setRowCount(len(self._ai_suggestions))
        for row, event in enumerate(self._ai_suggestions):
            check = QTableWidgetItem()
            check.setFlags(
                Qt.ItemFlag.ItemIsEnabled
                | Qt.ItemFlag.ItemIsSelectable
                | Qt.ItemFlag.ItemIsUserCheckable
            )
            check.setCheckState(Qt.CheckState.Unchecked)
            values = (
                check,
                QTableWidgetItem(
                    f"{self._note_name(event.midi_note)} · {event.start_seconds:.2f} s · "
                    f"{event.duration_seconds:.2f} s · {event.confidence:.0%}"
                ),
            )
            for column, item in enumerate(values):
                if column:
                    item.setFlags(Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable)
                self.ai_suggestion_table.setItem(row, column, item)
        self.ai_suggestion_table.blockSignals(False)
        self.ai_suggestion_panel.setVisible(bool(self._ai_suggestions))
        self.ai_suggestion_label.setText(
            f"{len(self._ai_suggestions)} zusätzliche Dettato-Note(n) in freien Stellen. "
            "Höre die Stelle an und hake nur passende Melodienoten an."
        )
        self.apply_ai_suggestions_button.setEnabled(False)

    @Slot()
    def _update_ai_suggestion_controls(self, *_args) -> None:
        selected = any(
            self.ai_suggestion_table.item(row, 0).checkState() == Qt.CheckState.Checked
            for row in range(self.ai_suggestion_table.rowCount())
            if self.ai_suggestion_table.item(row, 0) is not None
        )
        self.apply_ai_suggestions_button.setEnabled(selected and self._fingering_thread is None)

    @Slot()
    def _apply_ai_suggestions(self) -> None:
        if self.sequence is None:
            return
        selected = [
            self._ai_suggestions[row]
            for row in range(min(self.ai_suggestion_table.rowCount(), len(self._ai_suggestions)))
            if self.ai_suggestion_table.item(row, 0) is not None
            and self.ai_suggestion_table.item(row, 0).checkState() == Qt.CheckState.Checked
        ]
        if not selected:
            return
        existing = list(self.sequence.events)
        inserted = 0
        for event in selected:
            note = NoteEvent.create(
                event.midi_note,
                event.start_seconds,
                min(self.sequence.duration_seconds, event.end_seconds),
                confidence=event.confidence,
                is_manual=True,
            )
            if any(
                min(note.end_seconds, current.end_seconds) - max(note.start_seconds, current.start_seconds) > 1e-7
                for current in existing
            ):
                continue
            existing.append(note)
            inserted += 1
        if not inserted:
            self.status.setText("Die ausgewählten Vorschläge überlappen vorhandene Noten und wurden nicht eingefügt.")
            return
        updated = replace(
            self.sequence,
            events=tuple(sorted(existing, key=lambda note: (note.start_seconds, note.end_seconds))),
            revision=self.sequence.revision + 1,
        )
        self.set_sequence(updated)
        self.sequence_changed.emit(updated)
        self.calculate_fingering()
        self.status.setText(f"{inserted} geprüfte Dettato-Note(n) eingefügt. Fingersätze werden neu berechnet.")

    @Slot(str, str)
    def _on_ai_failed(self, path: str, message: str) -> None:
        if self.sequence is not None and Path(path) == self.sequence.source_path:
            self.status.setText(message)
            self._refresh_ai_model_status()

    @Slot()
    def _on_ai_finished(self) -> None:
        if self.sender() is self._ai_thread:
            self._ai_thread = None
        self._ai_sequence_snapshot = None
        self.ai_progress.setVisible(False)
        self.ai_cancel_button.hide()
        self.ai_cancel_button.setEnabled(False)
        self.ai_model_select.setEnabled(True)
        self._refresh_ai_model_status()
        self.table.setEnabled(True)
        calculating = self._fingering_thread is not None
        self.calculate_button.setEnabled(self.sequence is not None and not calculating)
        self.path_select.setEnabled(bool(self.result and self.result.paths) and not calculating)
        self.table.setEnabled(not calculating)
        self.ai_match_button.setEnabled(
            bool(self.sequence and self.result and self.result.paths) and not calculating
        )
        self._set_manual_controls_enabled(bool(self.result and not calculating))
        self._update_ai_suggestion_controls()

    def has_running_job(self) -> bool:
        return self._ai_thread is not None or self._fingering_thread is not None

    def request_cancel(self) -> None:
        self._cancel_ai_match()
        if self._fingering_thread is not None:
            self._fingering_thread.requestInterruption()

    @Slot(int)
    def _show_path(self, index: int) -> None:
        if self.result is None or index < 0 or index >= len(self.result.paths):
            return
        self.selected_note_id = None
        self._render_path(self.result.paths[index])

    def _current_path(self) -> ViolinFingeringPath | None:
        if self.result is None:
            return None
        index = self.path_select.currentIndex()
        if index < 0 or index >= len(self.result.paths):
            return None
        return self.result.paths[index]

    def _render_path(self, path: ViolinFingeringPath) -> None:
        self.table.blockSignals(True)
        self.table.setRowCount(len(path.assignments))
        self.table.clearSelection()
        suggested = 0
        free = 0
        for row, assignment in enumerate(path.assignments):
            event = self.sequence.get(assignment.note_id) if self.sequence else None
            option = assignment.option
            if option is not None:
                options = enumerate_fingerings(assignment.midi_note, maximum_position=MAX_POSITION)
                is_free = option not in options
                if is_free:
                    free += 1
                else:
                    suggested += 1
                other_options = [
                    f"{candidate.string} {ROMAN_POSITIONS[candidate.position - 1]} "
                    + finger_symbol_for_grip(
                        candidate.midi_note, candidate.string, candidate.finger, candidate.position,
                    )
                    for candidate in sorted(options, key=lambda item: item.position) if candidate != option
                ]
                string_text = f"{option.string}-Saite"
                position_text = (
                    ROMAN_POSITIONS[option.position - 1]
                    if option.position <= len(ROMAN_POSITIONS)
                    else str(option.position)
                )
                finger_text = finger_symbol_for_grip(
                    option.midi_note, option.string, option.finger, option.position,
                ) + (" · frei" if is_free else "")
                alternatives = other_options[0] if other_options else "—"
                if len(other_options) > 1:
                    alternatives += f"   +{len(other_options) - 1}"
                details = "\n".join(other_options)
            else:
                string_text, position_text, finger_text, alternatives = "Nicht spielbar", "—", "—", "Oktavierung nötig"
                details = "Wähle die Note und verschiebe sie um eine Oktave."
            values = (
                f"{event.start_seconds:.2f}" if event else "—",
                self._note_name(assignment.midi_note),
                str(assignment.midi_note),
                string_text,
                position_text,
                finger_text,
                alternatives,
            )
            first = QTableWidgetItem(values[0])
            first.setData(Qt.ItemDataRole.UserRole, assignment.note_id)
            self.table.setItem(row, 0, first)
            for column, value in enumerate(values[1:], start=1):
                self.table.setItem(row, column, QTableWidgetItem(value))
            self.table.item(row, 6).setToolTip(details)
            if option is not None:
                self.table.item(row, 5).setForeground(QColor("#62dfc0" if assignment.is_manual else "#c5afff"))
            else:
                for column in range(self.table.columnCount()):
                    self.table.item(row, column).setForeground(QColor("#ff909c"))
        self.table.blockSignals(False)
        self.selected_note_id = None
        self.selected_note_label.setText("Wähle eine Note in der Tabelle aus.")
        self._set_manual_controls_enabled(False)
        self.summary_label.setText(
            f"{suggested}/{len(path.assignments)} Griffe im Modell"
            + (f" · {free} frei gewählt" if free else "")
            + f" · Berechnete Kosten {path.cost:.2f}"
            + (" · manuell angepasst" if path.has_manual_overrides else "")
        )
        if self.sequence is not None:
            self.arrangement_changed.emit(self.sequence, path)

    @Slot()
    def _selection_changed(self) -> None:
        indexes = self.table.selectionModel().selectedRows()
        if not indexes:
            self.selected_note_id = None
            self.selected_note_label.setText("Wähle eine Note in der Tabelle aus.")
            self._set_manual_controls_enabled(False)
            return
        item = self.table.item(indexes[0].row(), 0)
        self.selected_note_id = item.data(Qt.ItemDataRole.UserRole) if item else None
        if self.selected_note_id is not None and self.sequence is not None:
            note = self.sequence.get(self.selected_note_id)
            self.selected_note_label.setText(f"Ausgewählt: {note.note_name} · MIDI {note.midi_note}")
        else:
            self.selected_note_label.setText("Wähle eine Note in der Tabelle aus.")
        self._load_manual_controls()

    def _load_manual_controls(self, *, selection_changed: bool = True) -> None:
        path = self._current_path()
        if not path or not self.selected_note_id:
            self._set_manual_controls_enabled(False)
            return
        assignment = next((item for item in path.assignments if item.note_id == self.selected_note_id), None)
        if assignment is None:
            self._set_manual_controls_enabled(False)
            return
        options = enumerate_fingerings(assignment.midi_note, maximum_position=MAX_POSITION)
        self._set_manual_controls_enabled(True)
        if not options or (selection_changed and assignment.option is not None and assignment.option not in options):
            self.free_grip.setChecked(True)
        self.free_grip.setEnabled(bool(options))
        if self.free_grip.isChecked():
            current = assignment.option
            for control, entries, value in (
                (self.string_select, [(f"{s}-Saite", s) for s, _ in VIOLIN_STRINGS], current.string if current else "G"),
                (self.position_select, [(f"{p}. Lage", i) for i, p in enumerate(ROMAN_POSITIONS, 1)],
                 current.position if current else 1),
                (self.finger_select, [(label, i) for i, label in FINGER_LABELS.items()], current.finger if current else 0),
            ):
                if not selection_changed and control.currentData() is not None:
                    value = control.currentData()
                control.clear()
                for label, data in entries:
                    control.addItem(label, data)
                control.setCurrentIndex(control.findData(value))
            self.status.setText("Freie Griffwahl · Die Tonhöhe bleibt gleich. Prüfe die Spielbarkeit selbst.")
            return
        current = assignment.option if assignment.option in options else options[0]
        if not selection_changed:
            self.status.setText("Die Auswahl zeigt die berechneten Griffmöglichkeiten.")
        self.string_select.blockSignals(True)
        self.string_select.clear()
        available_strings = {option.string for option in options}
        for string, open_midi in VIOLIN_STRINGS:
            if string in available_strings:
                self.string_select.addItem(f"{string} · {self._note_name(open_midi)}", string)
        self.string_select.setCurrentIndex(self.string_select.findData(current.string))
        self.string_select.blockSignals(False)
        self._refresh_position_choices(current.position, current.finger)

    def _refresh_position_choices(
        self,
        selected_position: int | None = None,
        selected_finger: int | None = None,
    ) -> None:
        path = self._current_path()
        if self.free_grip.isChecked() or not path or not self.selected_note_id:
            return
        assignment = next((item for item in path.assignments if item.note_id == self.selected_note_id), None)
        if assignment is None:
            return
        string = self.string_select.currentData()
        options = [
            option
            for option in enumerate_fingerings(assignment.midi_note, maximum_position=MAX_POSITION)
            if option.string == string
        ]
        self.position_select.blockSignals(True)
        self.position_select.clear()
        positions = sorted({option.position for option in options})
        for position in positions:
            name = ROMAN_POSITIONS[position - 1] if position <= len(ROMAN_POSITIONS) else str(position)
            self.position_select.addItem(f"{name}. Lage", position)
        chosen = selected_position
        if chosen is None and assignment.option is not None and assignment.option.string == string:
            chosen = assignment.option.position
        index = self.position_select.findData(chosen) if chosen is not None else -1
        self.position_select.setCurrentIndex(index if index >= 0 else 0)
        self.position_select.blockSignals(False)
        self._refresh_finger_choices(selected_finger)

    def _refresh_finger_choices(self, selected_finger: int | None = None) -> None:
        if self.free_grip.isChecked() or not self.sequence or not self.selected_note_id:
            return
        path = self._current_path()
        assignment = next((item for item in path.assignments if item.note_id == self.selected_note_id), None) if path else None
        if assignment is None:
            return
        string = self.string_select.currentData()
        position = self.position_select.currentData()
        options = [
            option
            for option in enumerate_fingerings(assignment.midi_note, maximum_position=MAX_POSITION)
            if option.string == string and option.position == position
        ]
        self.finger_select.blockSignals(True)
        self.finger_select.clear()
        for option in options:
            self.finger_select.addItem(FINGER_LABELS[option.finger], option.finger)
        chosen = assignment.option.finger if selected_finger is None and assignment.option else selected_finger
        chosen_index = self.finger_select.findData(chosen) if chosen is not None else -1
        if chosen_index < 0 and options:
            chosen_index = 0
        self.finger_select.setCurrentIndex(chosen_index)
        self.finger_select.blockSignals(False)

    def _set_manual_controls_enabled(self, enabled: bool) -> None:
        self.free_grip.setEnabled(enabled)
        self.string_select.setEnabled(enabled)
        self.position_select.setEnabled(enabled)
        self.finger_select.setEnabled(enabled)
        self.apply_button.setEnabled(enabled)
        selected = self.sequence.get(self.selected_note_id) if self.sequence and self.selected_note_id else None
        editable = self.table.isEnabled() and selected is not None
        self.octave_down_button.setEnabled(editable and selected.midi_note >= 12)
        self.octave_up_button.setEnabled(editable and selected.midi_note <= 115)

    def _apply_manual_choice(self) -> None:
        path = self._current_path()
        if path is None or self.sequence is None or self.selected_note_id is None:
            return
        assignment = next((item for item in path.assignments if item.note_id == self.selected_note_id), None)
        if assignment is None or self.finger_select.currentData() is None:
            return
        try:
            choose = FingeringOption.manual if self.free_grip.isChecked() else find_fingering
            option = choose(
                assignment.midi_note,
                str(self.string_select.currentData()),
                int(self.finger_select.currentData()),
                position=int(self.position_select.currentData()),
            )
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        changed = tuple(
            replace(item, option=option, is_manual=True) if item.note_id == self.selected_note_id else item
            for item in path.assignments
        )
        updated_path = replace(path, label="Manuell angepasst", assignments=changed, has_manual_overrides=True)
        selected_note_id = self.selected_note_id
        self._replace_current_path(updated_path)
        self._render_path(updated_path)
        self._select_note(selected_note_id)
        self.status.setText(f"{option.label} übernommen.")

    def _replace_current_path(self, path: ViolinFingeringPath) -> None:
        if self.result is None:
            return
        index = self.path_select.currentIndex()
        paths = list(self.result.paths)
        paths[index] = path
        self.result = replace(self.result, paths=tuple(paths))
        self.path_select.blockSignals(True)
        self.path_select.setItemText(index, f"{path.label} · Kosten {path.cost:.2f}")
        self.path_select.blockSignals(False)

    def _select_note(self, note_id: str | None) -> None:
        if note_id is None:
            return
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) == note_id:
                self.table.selectRow(row)
                break

    def _shift_octave(self, semitones: int) -> None:
        if self.sequence is None or self.selected_note_id is None:
            return
        event = self.sequence.get(self.selected_note_id)
        try:
            updated = self.sequence.update_note(event.note_id, midi_note=event.midi_note + semitones)
        except ValueError as exc:
            self.status.setText(str(exc))
            return
        self.set_sequence(updated)
        self.status.setText("Oktave geändert. Berechne den Fingersatz für die aktualisierte Melodie neu.")
        self.sequence_changed.emit(updated)

