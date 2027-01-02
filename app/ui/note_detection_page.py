"""Background note and melody-candidate detection view."""

from __future__ import annotations

from importlib.util import find_spec
from pathlib import Path

from PySide6.QtCore import QRectF, QStandardPaths, QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHeaderView,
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

from app.audio.loader import AudioSummary
from app.detection.dettato_match import DETTATO_DOWNLOAD_BYTES_APPROX, DettatoModelStore
from app.detection.models import MelodyCandidate, NoteDetectionResult
from app.ui.design import ElidedLabel, EmptyState, icon


class _NoteDetectionThread(QThread):
    progress_changed = Signal(float, str)
    completed = Signal(object)
    failed = Signal(str, str)

    def __init__(self, path: Path, store: DettatoModelStore | None, approved: bool) -> None:
        super().__init__()
        self.path = path
        self.store = store
        self.approved = approved

    def run(self) -> None:
        try:
            # Load the SciPy-backed pipeline on the worker's first analysis.
            from app.detection.pipeline import detect_notes

            weights = None
            if self.store:
                weights = self.store.ensure_installed(
                    approved=self.approved,
                    progress=lambda fraction, label: self.progress_changed.emit(0.10 * fraction, label),
                    cancelled=self.isInterruptionRequested,
                )
            offset = 0.10 if self.store else 0.0
            result = detect_notes(
                self.path,
                lead_weights=weights,
                progress=lambda fraction, label: self.progress_changed.emit(offset + (1 - offset) * fraction, label),
                cancelled=self.isInterruptionRequested,
            )
            self.completed.emit(result)
        except InterruptedError:
            self.failed.emit(str(self.path), "Notenerkennung abgebrochen.")
        except Exception as exc:
            self.failed.emit(str(self.path), str(exc))


class _MelodyOverview(QWidget):
    """Fit one candidate to the whole track and link its segments to the table."""

    picked = Signal(int)

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(72)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Tonhöhe im Zeitverlauf · Klicke, um eine Note in der Tabelle auszuwählen.")
        self._segments: list[tuple[float, float, float]] = []
        self._current = -1

    def set_candidate(self, candidate: MelodyCandidate, duration: float) -> None:
        notes = candidate.notes
        self._current = -1
        self._segments.clear()
        if notes:
            low = min(note.midi_note for note in notes)
            high = max(note.midi_note for note in notes)
            center = (high + low) / 2
            span = max(high - low, 12)
            duration = max(duration, max(note.end_seconds for note in notes), 0.001)
            self._segments = [
                (note.start_seconds / duration, note.end_seconds / duration,
                 0.5 - (note.midi_note - center) / span)
                for note in notes
            ]
        self.update()

    def select(self, row: int, *_args) -> None:
        self._current = row
        self.update()

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if self._segments and event.button() == Qt.MouseButton.LeftButton:
            t = (event.position().x() - 6) / max(1, self.width() - 12)
            self.picked.emit(min(
                range(len(self._segments)),
                key=lambda i: max(self._segments[i][0] - t, t - self._segments[i][1], 0.0),
            ))

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#14151d"))
        painter.drawRoundedRect(self.rect(), 7, 7)
        w, h = self.width() - 12, self.height() - 16
        for x in range(1, 8):
            painter.fillRect(6 + round(x * w / 8), 4, 1, h + 8, QColor("#303140"))
        painter.setBrush(QColor("#b8a1ff"))
        for index, (start, end, pitch) in enumerate(self._segments):
            rect = QRectF(6 + start * w, 6 + pitch * h, max(1.5, (end - start) * w - 1), 4)
            painter.drawRoundedRect(rect, 1.5, 1.5)
            if index == self._current:
                painter.fillRect(round(rect.center().x()), 0, 2, self.height(), QColor("#62dfc0"))
        painter.end()


class NoteDetectionPage(QWidget):
    import_requested = Signal()
    editor_requested = Signal(object, object)
    violin_requested = Signal(object, object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summary: AudioSummary | None = None
        self._pending_summary: AudioSummary | None = None
        self._thread: QThread | None = None
        self._result: NoteDetectionResult | None = None
        self._candidate: MelodyCandidate | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(4)
        title = QLabel("Notenerkennung")
        title.setObjectName("pageTitle")
        self.subtitle = ElidedLabel("Melodielinien, Tempo und Taktart aus der aktiven Spur ermitteln")
        self.subtitle.setObjectName("mutedText")
        titles.addWidget(title)
        titles.addWidget(self.subtitle)
        header.addLayout(titles, 1)
        data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        self.lead_store = DettatoModelStore(Path(data) / "models" / "dettato")
        self.method_select = QComboBox()
        self.method_select.setAccessibleName("Erkennungsmethode")
        self.method_select.addItem("Hauptmelodie · Dettato", "lead")
        self.method_select.addItem("Klassische Analyse", "dsp")
        if find_spec("dettato") is None or not self.lead_store.has_local_files():
            self.method_select.setCurrentIndex(1)
        self.method_select.setToolTip(
            "Hauptmelodie verfolgt eine Sololinie durch Akkorde und Begleitung. "
            "Die klassische Analyse liefert mehrere Tonhöhenverläufe ohne Modell."
        )
        self.method_select.hide()
        header.addWidget(self.method_select)
        self.detect_button = QPushButton("Melodie erkennen")
        self.detect_button.setObjectName("primaryButton")
        self.detect_button.setIcon(icon("detection", "#1a1230"))
        self.detect_button.setEnabled(False)
        self.detect_button.clicked.connect(self._start_analysis)
        self.detect_button.hide()
        header.addWidget(self.detect_button)
        self.cancel_button = QPushButton("Abbrechen")
        self.cancel_button.setIcon(icon("stop"))
        self.cancel_button.hide()
        self.cancel_button.clicked.connect(self._cancel_analysis)
        header.addWidget(self.cancel_button)
        root.addLayout(header)

        self.empty = EmptyState(
            "detection", "Mit einer Audiospur beginnen",
            "Importiere eine Aufnahme oder wähle eine getrennte Spur zum Analysieren.",
            "Audio importieren",
        )
        self.empty.action.clicked.connect(self.import_requested)
        root.addWidget(self.empty, 1)
        self.ready_text = (
            "Wähle die Spur mit der gesuchten Melodie. Für Gesang als Geigenstimme eignet sich die "
            "Gesangsspur, für eine Instrumentalmelodie die Instrumentalspur. "
            "Bei dichter Begleitung vergleiche die vorgeschlagenen Stimmen."
        )
        self.ready = EmptyState("music", "Melodielinien vergleichen", self.ready_text)
        self.ready.hide()
        root.addWidget(self.ready, 1)
        self.metrics_frame = QFrame()
        self.metrics_frame.setObjectName("infoCard")
        self.metrics_frame.hide()
        metrics = QGridLayout(self.metrics_frame)
        metrics.setContentsMargins(16, 12, 16, 12)
        metrics.setVerticalSpacing(4)
        self.metric_labels: dict[str, QLabel] = {}
        for index, (caption, key) in enumerate((
            ("Tempo-Vorschlag", "tempo"), ("Takt-Vorschlag", "meter"),
            ("Notenanfänge", "onsets"), ("Schläge", "beats"),
        )):
            label = QLabel(caption)
            label.setObjectName("mutedText")
            value = QLabel("—")
            value.setObjectName("metricValue")
            metrics.addWidget(label, 0, index)
            metrics.addWidget(value, 1, index)
            metrics.setColumnStretch(index, 1)
            self.metric_labels[key] = value
        root.addWidget(self.metrics_frame)

        self.results = QFrame()
        self.results.setObjectName("panel")
        self.results.hide()
        melody = QVBoxLayout(self.results)
        melody.setContentsMargins(16, 13, 16, 15)
        melody.setSpacing(10)
        selection = QHBoxLayout()
        self.candidate_select = QComboBox()
        self.candidate_select.setAccessibleName("Melodielinie")
        self.candidate_select.setToolTip(
            "Die stärkste Klangspur kann Bass oder Begleitung sein. Vergleiche die Registervorschläge "
            "mit der Aufnahme und wähle die beabsichtigte Melodie. Die bewegte Stimme gewichtet "
            "lange gehaltene Begleittöne geringer; lange Melodietöne können dabei fehlen."
        )
        self.candidate_select.setEnabled(False)
        self.candidate_select.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.candidate_select.setMinimumContentsLength(18)
        self.candidate_select.currentIndexChanged.connect(self._show_candidate)
        selection.addWidget(self.candidate_select, 1)
        self.candidate_details = ElidedLabel()
        self.candidate_details.setObjectName("mutedText")
        self.candidate_details.setMinimumWidth(75)
        selection.addWidget(self.candidate_details)
        self.open_editor_button = QPushButton("Im Noteneditor öffnen")
        self.open_editor_button.setIcon(icon("arrow-right"))
        self.open_editor_button.setEnabled(False)
        self.open_editor_button.clicked.connect(self._open_editor)
        selection.addWidget(self.open_editor_button)
        self.violin_button = QPushButton("Für Geige arrangieren")
        self.violin_button.setIcon(icon("violin"))
        self.violin_button.setEnabled(False)
        self.violin_button.clicked.connect(self._arrange_violin)
        selection.addWidget(self.violin_button)
        melody.addLayout(selection)
        self.contour = _MelodyOverview()
        melody.addWidget(self.contour)
        self.note_table = QTableWidget(0, 7)
        self.note_table.setHorizontalHeaderLabels(
            ("Start", "Ende", "Note", "Frequenz", "Länge", "Rhythmus", "Sicherheit")
        )
        self.note_table.setAlternatingRowColors(True)
        self.note_table.setShowGrid(False)
        self.note_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.note_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.note_table.setSortingEnabled(False)
        self.note_table.verticalHeader().hide()
        self.note_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        self.note_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.Stretch)
        self.note_table.horizontalHeader().setMinimumSectionSize(82)
        self.note_table.currentCellChanged.connect(self.contour.select)
        self.contour.picked.connect(self.note_table.selectRow)
        melody.addWidget(self.note_table, 1)
        root.addWidget(self.results, 1)

        footer = QHBoxLayout()
        self.status = QLabel()
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        footer.addWidget(self.status, 1)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(180)
        self.progress.setVisible(False)
        footer.addWidget(self.progress)
        root.addLayout(footer)

    @Slot(object)
    def set_audio(self, summary: AudioSummary) -> None:
        self._summary = summary
        self.subtitle.setText(summary.path.name)
        self.subtitle.setToolTip(
            f"{summary.path}  ·  {summary.sample_rate / 1000:g} kHz  ·  {summary.duration_seconds:.1f} s"
        )
        self.empty.hide()
        self.method_select.show()
        self.ready.setVisible(self._result is None or not self._result.candidates)
        self.detect_button.setVisible(self._thread is None)
        self.detect_button.setEnabled(self._thread is None)
        if self._result is not None and self._result.source_path != summary.path:
            self._clear_result()
        if self._thread is not None:
            self._pending_summary = summary

    @Slot()
    def _start_analysis(self) -> None:
        if self._summary is None:
            QMessageBox.information(self, "Audio fehlt", "Lade zuerst einen Audio-Stem.")
            return
        if self._thread is not None:
            self._pending_summary = self._summary
            return
        store = self.lead_store if self.method_select.currentData() == "lead" else None
        approved = False
        if store is not None:
            if find_spec("dettato") is None:
                QMessageBox.information(
                    self, "Dettato installieren",
                    "Aktiviere die lokale KI-Laufzeit und starte die App neu:\n"
                    "uv sync --extra dev --extra separation-cpu --extra transcription-dettato",
                )
                return
            if not store.has_local_files():
                answer = QMessageBox.question(
                    self, "Lokale Melodieerkennung",
                    f"Dettato und Evidence Repairer (ca. {DETTATO_DOWNLOAD_BYTES_APPROX / 1e6:.0f} MB, "
                    "Apache-2.0) laden und prüfen? Die Aufnahme bleibt lokal.",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return
                approved = True
        self._clear_result()
        self.method_select.setEnabled(False)
        self.ready.description.setText("Tonhöhen und Notenanfänge werden ermittelt …")
        self.status.setText("Erkennung läuft …")
        self.progress.setValue(0)
        self.progress.setVisible(True)
        self.detect_button.setEnabled(False)
        self.detect_button.hide()
        self.cancel_button.show()
        self.cancel_button.setEnabled(True)
        thread = _NoteDetectionThread(self._summary.path, store, approved)
        thread.progress_changed.connect(self._on_progress)
        thread.completed.connect(self._on_completed)
        thread.failed.connect(self._on_failed)
        thread.finished.connect(self._on_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        thread.start()

    @Slot()
    def _cancel_analysis(self) -> None:
        if self._thread is not None:
            self._thread.requestInterruption()
            self.status.setText("Abbruch vorgemerkt …")
            self.cancel_button.setEnabled(False)

    def has_running_job(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def request_cancel(self) -> None:
        self._cancel_analysis()

    def score_suggestions(self) -> tuple[float | None, float, str | None, float]:
        """Return the active candidate's tempo/meter proposals for the score page."""
        result = self._result
        if result is None or self._summary is None or result.source_path != self._summary.path:
            return None, 0.0, None, 0.0
        return result.tempo_bpm, result.tempo_confidence, result.meter_suggestion, result.meter_confidence

    def restore_project_result(self, result: NoteDetectionResult, selected_index: int = 0) -> None:
        """Restore a saved detection result without rerunning analysis."""
        if self._summary is None or self._summary.path != result.source_path:
            raise ValueError("Das gespeicherte Notenergebnis gehört nicht zur aktiven Audiospur.")
        self._result = result
        self._candidate = None
        self._show_result(result)
        if result.candidates:
            index = max(0, min(selected_index, len(result.candidates) - 1))
            self.candidate_select.setCurrentIndex(index)
            self._show_candidate(index)
        self.status.setText("Gespeichertes Analyseergebnis aus dem Projekt geladen.")

    @Slot(float, str)
    def _on_progress(self, fraction: float, label: str) -> None:
        self.progress.setValue(round(max(0.0, min(1.0, fraction)) * 1000))
        self.status.setText(label)

    @Slot(object)
    def _on_completed(self, result: NoteDetectionResult) -> None:
        if self._summary is None or result.source_path != self._summary.path:
            return
        self._result = result
        self._show_result(result)
        if self.method_select.currentData() == "lead" and result.candidates:
            self.status.setText(
                "Hauptmelodie ausgewählt · Vergleiche bei dichter Begleitung die Stimmen im Auswahlfeld. "
                "Für Geige arrangieren berechnet Saiten und Fingersätze der gewählten Linie."
            )

    @Slot(str, str)
    def _on_failed(self, path: str, message: str) -> None:
        if self._summary is not None and Path(path) == self._summary.path:
            self.ready.description.setText(self.ready_text)
            self.status.setText(message)

    @Slot()
    def _on_finished(self) -> None:
        if self.sender() is self._thread:
            self._thread = None
        self.cancel_button.hide()
        self.method_select.setEnabled(True)
        self.detect_button.show()
        self.progress.setVisible(False)
        self.detect_button.setEnabled(self._summary is not None)
        ready = bool(self._summary and self._candidate and self._candidate.notes)
        self.open_editor_button.setEnabled(ready)
        self.violin_button.setEnabled(ready)
        pending = self._pending_summary
        self._pending_summary = None
        if pending is not None and self._summary == pending:
            # Keep the new source selected; a fresh run remains an explicit user action.
            self.ready.description.setText(self.ready_text)
            self.status.setText("Quelle gewechselt. Starte die Erkennung erneut.")

    def _show_result(self, result: NoteDetectionResult) -> None:
        self.metrics_frame.show()
        self.results.setVisible(bool(result.candidates))
        self.ready.setVisible(not result.candidates)
        self.metric_labels["tempo"].setToolTip(f"Sicherheit {result.tempo_confidence:.0%}")
        self.metric_labels["meter"].setToolTip(f"Sicherheit {result.meter_confidence:.0%}")
        self.metric_labels["tempo"].setText(
            "Keine Angabe"
            if result.tempo_bpm is None
            else f"{result.tempo_bpm:.1f} BPM · {result.tempo_confidence:.0%}"
        )
        self.metric_labels["meter"].setText(
            "Kein Vorschlag"
            if result.meter_suggestion is None
            else f"{result.meter_suggestion} · {result.meter_confidence:.0%}"
        )
        self.metric_labels["onsets"].setText(str(len(result.onset_times)))
        self.metric_labels["beats"].setText(str(len(result.beat_times)))
        self.candidate_select.blockSignals(True)
        self.candidate_select.clear()
        for candidate in result.candidates:
            self.candidate_select.addItem(candidate.label, candidate.label)
        self.candidate_select.blockSignals(False)
        self.candidate_select.setEnabled(bool(result.candidates))
        if result.candidates:
            self._render_candidate(result.candidates[0])
            self.status.setText(
                f"Analyse abgeschlossen · {result.frames_analyzed} Zeitfenster · "
                f"{len(result.candidates)} {'Melodielinie' if len(result.candidates) == 1 else 'Melodielinien'}"
            )
        else:
            self.ready.description.setText("Keine stabile Melodielinie gefunden. Versuche es mit einer anderen Spur.")
            self.note_table.setRowCount(0)
            self.status.setText("Analyse abgeschlossen")

    @Slot(int)
    def _show_candidate(self, index: int) -> None:
        if self._result is None or index < 0 or index >= len(self._result.candidates):
            return
        self._render_candidate(self._result.candidates[index])

    def _render_candidate(self, candidate: MelodyCandidate) -> None:
        self._candidate = candidate
        self.contour.set_candidate(candidate, self._result.duration_seconds if self._result else 0)
        ready = bool(self._summary and candidate.notes and self._thread is None)
        self.open_editor_button.setEnabled(ready)
        self.violin_button.setEnabled(ready)
        if candidate.label.startswith(("Hauptmelodie", "Oberstimme ·", "Mittlere Stimme ·")):
            self.candidate_details.setText(f"{len(candidate.notes)} Noten · Dettato · Stimmenwahl")
        elif candidate.label.startswith("KI-Abgleich"):
            self.candidate_details.setText(f"KI-korrigiert · {len(candidate.notes)} Noten · Abgleich {candidate.score:.0%}")
        elif candidate.label.startswith("Bewegte"):
            self.candidate_details.setText(
                f"Bewegte Stimme · {len(candidate.notes)} Noten · gehaltene Töne geringer gewichtet"
            )
        elif candidate.label.startswith(("Oberstimme", "Mittlere Stimme")):
            self.candidate_details.setText(f"Registervorschlag · {len(candidate.notes)} Noten · bitte anhören")
        else:
            self.candidate_details.setText(f"{len(candidate.notes)} Noten · relative Wertung {candidate.score:.3f}")
        self.note_table.setCurrentCell(-1, -1)
        self.note_table.setRowCount(len(candidate.notes))
        for row, note in enumerate(candidate.notes):
            values = (
                self._format_time(note.start_seconds),
                self._format_time(note.end_seconds),
                note.note_name,
                f"{note.frequency_hz:.1f} Hz",
                f"{note.duration_seconds:.3f} s",
                f"{note.rhythmic_value} · {note.rhythm_confidence:.0%}",
                f"{note.confidence:.0%}",
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column in (0, 1, 3, 4, 6):
                    item.setTextAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                if column == 2:
                    item.setForeground(QColor("#c8b7ff"))
                elif column == 6:
                    item.setForeground(QColor("#62dfc0" if note.confidence >= 0.7 else "#ffc278"))
                item.setToolTip(value)
                self.note_table.setItem(row, column, item)

    def _clear_result(self) -> None:
        self.metrics_frame.hide()
        self.results.hide()
        self.ready.description.setText(self.ready_text)
        self.ready.show()
        self.status.clear()
        self._result = None
        self._candidate = None
        self.candidate_select.clear()
        self.candidate_select.setEnabled(False)
        self.open_editor_button.setEnabled(False)
        self.violin_button.setEnabled(False)
        self.note_table.setRowCount(0)
        self.candidate_details.setText("Noch keine Noten erkannt.")
        for key in self.metric_labels:
            self.metric_labels[key].setText("—")

    @staticmethod
    def _format_time(seconds: float) -> str:
        total_milliseconds = max(0, round(seconds * 1000))
        minutes, remainder = divmod(total_milliseconds, 60_000)
        whole_seconds, milliseconds = divmod(remainder, 1000)
        return f"{minutes:02}:{whole_seconds:02}.{milliseconds:03}"

    @Slot()
    def _arrange_violin(self) -> None:
        if self._summary is not None and self._candidate is not None and self._thread is None:
            self.violin_requested.emit(self._summary, self._candidate)

    @Slot()
    def _open_editor(self) -> None:
        if self._summary is None or self._candidate is None:
            return
        self.editor_requested.emit(self._summary, self._candidate)
