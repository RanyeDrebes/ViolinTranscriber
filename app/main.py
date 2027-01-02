"""Application entry point."""

from __future__ import annotations

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
import signal
import sys

from PySide6.QtCore import QSignalBlocker, Qt, QTimer, Slot
from PySide6.QtGui import QAction, QIcon, QShortcut
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.ui.design import ASSETS, icon, stylesheet
from app.ui.studio import PAGES as STUDIO_PAGES, ProjectBar, Sidebar, page_view, show_shortcuts
from app.ui.analysis_page import AudioAnalysisPage
from app.ui.audio_page import AudioPage
from app.ui.note_detection_page import NoteDetectionPage
from app.ui.note_editor_page import NoteEditorPage
from app.ui.model_manager_page import ModelManagerPage
from app.ui.playalong_page import PlayAlongPage
from app.ui.playback import configure_audio_backend
from app.ui.separation_page import SeparationPage
from app.ui.score_page import ScorePage
from app.ui.tablature_page import TablaturePage
from app.ui.violin_arrangement_page import ViolinArrangementPage
from app.ui.settings_page import SettingsPage
from app.core.project_manager import ProjectBundle, load_project, save_project
from app.core.tablature_library import TabTrack
from app.detection.models import DetectedNote, MelodyCandidate, NoteDetectionResult
from app.models.note_sequence import NoteEvent, NoteSequence


class MainWindow(QMainWindow):
    PAGES = list(STUDIO_PAGES)

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("ViolinTranscriber")
        self.setWindowIcon(QIcon(str(ASSETS / "mark.svg")))
        self.resize(1320, 850)
        self.setMinimumSize(860, 580)
        self.current_project_path: Path | None = None
        self.project_processing_history: list[dict] = []
        self._pending_project_restore: ProjectBundle | None = None

        shell = QWidget()
        shell.setObjectName("shell")
        layout = QHBoxLayout(shell)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.sidebar = Sidebar()
        self.navigation = self.sidebar.navigation
        layout.addWidget(self.sidebar)
        workspace = QVBoxLayout()
        workspace.setSpacing(0)
        self.bar = ProjectBar()
        workspace.addWidget(self.bar)
        layout.addLayout(workspace, 1)
        self.stack = QStackedWidget()
        workspace.addWidget(self.stack, 1)
        self.audio_page = AudioPage()
        self.analysis_page = AudioAnalysisPage()
        self.separation_page = SeparationPage()
        self.note_detection_page = NoteDetectionPage()
        self.note_editor_page = NoteEditorPage()
        self.violin_arrangement_page = ViolinArrangementPage()
        self.score_page = ScorePage()
        self.tablature_page = TablaturePage()
        self.playalong_page = PlayAlongPage()
        self.model_manager_page = ModelManagerPage(self.separation_page.model_manager)
        self.settings_page = SettingsPage()
        self.audio_page.summary_changed.connect(self.analysis_page.set_audio)
        self.audio_page.summary_changed.connect(self.separation_page.set_audio)
        self.audio_page.summary_changed.connect(self.note_detection_page.set_audio)
        self.audio_page.summary_changed.connect(self.note_editor_page.set_audio)
        self.audio_page.tracks_restored.connect(self._finish_project_restore)
        self.audio_page.position_changed.connect(self.note_editor_page.set_playhead)
        self.audio_page.playback_state_changed.connect(self.note_editor_page.set_playing)
        self.separation_page.stem_selected.connect(self._open_separated_stem)
        self.separation_page.result_removed.connect(self.audio_page.remove_comparisons_from_folder)
        self.note_detection_page.editor_requested.connect(self._open_note_editor)
        self.note_detection_page.violin_requested.connect(self._arrange_candidate)
        self.score_page.edit_melody_requested.connect(lambda: self._show_page(4))
        self.score_page.edit_fingering_requested.connect(lambda: self._show_page(5))
        self.tablature_page.edit_melody_requested.connect(lambda: self._show_page(4))
        self.tablature_page.edit_fingering_requested.connect(lambda: self._show_page(5))
        self.note_editor_page.seek_requested.connect(self.audio_page.seek)
        self.note_editor_page.play_requested.connect(self.audio_page.play_from)
        self.note_editor_page.play_note_requested.connect(self.audio_page.play_range)
        self.note_editor_page.pause_requested.connect(self.audio_page.pause_playback)
        self.note_editor_page.stop_requested.connect(self.audio_page.stop_playback)
        self.note_editor_page.sequence_changed.connect(self.violin_arrangement_page.set_sequence)
        self.violin_arrangement_page.sequence_changed.connect(self.note_editor_page.set_sequence)
        self.violin_arrangement_page.arrangement_changed.connect(self.score_page.set_arrangement)
        self.score_page.score_changed.connect(self.tablature_page.set_document)
        self.tablature_page.tab_document_changed.connect(self.playalong_page.set_document)
        self.playalong_page.set_document(self.tablature_page.document)
        self.score_page.playhead_changed.connect(self.tablature_page.set_score_playhead)
        self.tablature_page.play_requested.connect(self.score_page.play_document)
        self.tablature_page.seek_requested.connect(self.score_page.seek_document)
        self.tablature_page.pause_requested.connect(self.score_page.pause_score)
        self.tablature_page.stop_requested.connect(self.score_page.stop_score)
        self.tablature_page.audio_play_requested.connect(self.audio_page.play_source)
        self.tablature_page.audio_pause_requested.connect(self.audio_page.pause_playback)
        self.tablature_page.audio_stop_requested.connect(self.audio_page.stop_playback)
        self.tablature_page.audio_seek_requested.connect(self.audio_page.seek_source)
        self.tablature_page.audio_speed_requested.connect(self.audio_page.set_playback_speed)
        self.tablature_page.score_speed_requested.connect(self.score_page.set_playback_speed)
        self.audio_page.position_changed.connect(self.tablature_page.set_audio_playhead)
        self.tablature_page.set_playback_clock(
            self.audio_page.player, self.score_page, self.audio_page.has_pending_source_request,
        )
        self.audio_page.standalone_playback_requested.connect(self.tablature_page.release_playback)
        self.score_page.standalone_playback_requested.connect(self.tablature_page.release_playback)
        self.score_page.standalone_playback_requested.connect(self.audio_page.pause_playback)
        self.audio_page.playback_state_changed.connect(self._pause_score_for_audio)
        self.model_manager_page.models_changed.connect(self.separation_page._refresh_models)
        self.separation_page.models_changed.connect(self.model_manager_page.refresh)
        self.model_manager_page.model_selected.connect(self._select_model_for_separation)
        if hasattr(self.audio_page.player, "backend_changed"):
            self.audio_page.player.backend_changed.connect(self.settings_page.set_audio_backend)
        self.settings_page.playback_volume_changed.connect(self.audio_page.set_volume)
        self.settings_page.playback_volume_changed.connect(self.score_page.set_volume)
        self.settings_page.playback_volume_changed.connect(self.tablature_page.set_volume)
        self.settings_page.playalong_defaults_changed.connect(self.playalong_page.apply_defaults)
        self.settings_page.violin_soundfont_changed.connect(self.score_page.set_violin_soundfont)
        self.playalong_page.defaults_changed.connect(self.settings_page.set_playalong_defaults)
        self.audio_page.set_volume(self.settings_page.playback_volume())
        self.score_page.set_volume(self.settings_page.playback_volume())
        self.tablature_page.set_volume(self.settings_page.playback_volume())
        self.playalong_page.apply_defaults(self.settings_page.playalong_defaults())
        self.score_page.set_violin_soundfont(self.settings_page.violin_soundfont_path())
        for page in (
            self.audio_page, self.analysis_page, self.separation_page, self.note_detection_page,
            self.note_editor_page, self.violin_arrangement_page, self.score_page, self.tablature_page,
            self.playalong_page, self.model_manager_page, self.settings_page,
        ):
            self.stack.addWidget(page_view(page))

        self.setCentralWidget(shell)
        self.setStyleSheet(self._stylesheet())
        self._install_project_menu()
        status = self.statusBar()
        status.hide()
        status.messageChanged.connect(lambda message: status.setVisible(bool(message)))
        self.navigation.currentRowChanged.connect(self.stack.setCurrentIndex)
        self.stack.currentChanged.connect(self._sync_navigation)
        self.bar.save.clicked.connect(self._save_project)
        self.bar.audio_requested.connect(lambda: self._show_page(0))
        self.bar.toggle_requested.connect(self._toggle_sidebar)
        self.bar.shortcuts_requested.connect(lambda: show_shortcuts(self))
        self.audio_page.summary_changed.connect(self._set_active_source)
        self.audio_page.track_select.currentIndexChanged.connect(self._sync_source_button)
        self.audio_page.score_import_requested.connect(self._import_notes)
        self.audio_page.project_open_requested.connect(self._open_project)
        self.audio_page.analysis_requested.connect(lambda: self._show_page(1))
        self.audio_page.separation_requested.connect(lambda: self._show_page(2))
        self.audio_page.volume_changed.connect(self.settings_page.volume_spin.setValue)
        self.tablature_page.volume_changed.connect(self.settings_page.volume_spin.setValue)
        self.note_editor_page.detect_requested.connect(lambda: self._show_page(3))
        self.violin_arrangement_page.edit_requested.connect(lambda: self._show_page(4))
        for page in (self.analysis_page, self.note_detection_page, self.separation_page):
            page.import_requested.connect(lambda: self._show_page(0))
        self._compact_sidebar: bool | None = None
        for index in range(9):
            QShortcut(f"Alt+{index + 1}", self, activated=lambda i=index: self._show_page(i))
        QShortcut("Ctrl+B", self, activated=self._toggle_sidebar)
        QShortcut("F1", self, activated=lambda: show_shortcuts(self))
        self._playback_diagnostics = None
        if os.environ.get("VIOLINTRANSCRIBER_PLAYBACK_TRACE") == "1":
            from app.ui.playback_diagnostics import PlaybackDiagnostics
            self._playback_diagnostics = PlaybackDiagnostics(self.audio_page.player, self.score_page, self)

    def _import_notes(self) -> None:
        previous = self.tablature_page.active_id
        self.tablature_page._import_score()
        if self.tablature_page.active_id != previous:
            self._show_page(7)

    def _sync_navigation(self, index: int) -> None:
        self.navigation.setCurrentRow(index)
        self._sync_source_button()

    def _set_active_source(self, summary) -> None:
        self.bar.source.setToolTip(f"{summary.path.name} · Zur Spuransicht")
        title = self.bar.source.fontMetrics().elidedText(summary.path.name, Qt.TextElideMode.ElideMiddle, 170)
        self.bar.source.setText(" " + title.replace("&", "&&"))
        self._sync_source_button()

    def _sync_source_button(self) -> None:
        self.bar.source.setVisible(
            self.stack.currentIndex() != 0 and self.audio_page.track_select.currentIndex() >= 0
            and bool(self.bar.source.text()) and self.width() >= 1060
        )

    def _toggle_sidebar(self) -> None:
        self._compact_sidebar = not self.sidebar.delegate.compact
        self.sidebar.set_compact(self._compact_sidebar)

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        if hasattr(self, "_compact_sidebar"):
            if self._compact_sidebar is None:
                self.sidebar.set_compact(self.width() < 1130)
            self._sync_source_button()

    def _install_project_menu(self) -> None:
        project_menu = self.bar.menu
        open_action = QAction(icon("folder"), "Projekt öffnen…", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self._open_project)
        project_menu.addAction(open_action)
        self.save_action = QAction(icon("save"), "Projekt speichern", self)
        self.save_action.setShortcut("Ctrl+S")
        self.save_action.triggered.connect(self._save_project)
        project_menu.addAction(self.save_action)
        save_as_action = QAction("Projekt speichern unter…", self)
        save_as_action.setShortcut("Ctrl+Shift+S")
        save_as_action.triggered.connect(self._save_project_as)
        project_menu.addAction(save_as_action)
        history_action = QAction("Projekt-Verarbeitungshistorie…", self)
        history_action.triggered.connect(self._show_project_history)
        project_menu.addSeparator()
        project_menu.addAction(history_action)

        tools_menu = project_menu.addMenu("Werkzeuge")
        model_action = QAction("Modellverwaltung öffnen", self)
        model_action.setShortcut("Ctrl+Shift+M")
        model_action.setStatusTip("Lokale Separation-Modelle anzeigen, importieren und auswählen")
        model_action.triggered.connect(lambda: self._show_page(9))
        tools_menu.addAction(model_action)
        settings_action = QAction("Einstellungen öffnen", self)
        settings_action.setShortcut("Ctrl+,")
        settings_action.setStatusTip("Wiedergabe- und Play-Along-Standards einstellen")
        settings_action.triggered.connect(lambda: self._show_page(10))
        tools_menu.addAction(settings_action)
        self.addActions([open_action, self.save_action, save_as_action, model_action, settings_action])

    @Slot(bool)
    def _pause_score_for_audio(self, playing: bool) -> None:
        if playing:
            self.score_page.pause_score()

    def _project_snapshot(self) -> tuple[dict, dict[str, Path]]:
        assets: dict[str, Path] = {}
        asset_ids_by_path: dict[Path, str] = {}

        def add_asset(path_value: str | Path | None) -> str | None:
            if path_value is None:
                return None
            path = Path(path_value).expanduser().resolve()
            if not path.is_file():
                return None
            if path not in asset_ids_by_path:
                asset_id = f"asset_{len(assets) + 1:04d}"
                asset_ids_by_path[path] = asset_id
                assets[asset_id] = path
            return asset_ids_by_path[path]

        tracks = []
        project_audio_paths: set[Path] = set()
        for track in self.audio_page.project_tracks():
            path = Path(track["path"]).expanduser().resolve()
            asset_id = add_asset(track["path"])
            if asset_id is not None:
                tracks.append({"label": track["label"], "asset_id": asset_id})
                project_audio_paths.add(path)

        sequence = self.note_editor_page.sequence
        sequence_record = None
        if sequence is not None:
            sequence_asset_id = add_asset(sequence.source_path)
            if sequence_asset_id is None:
                raise FileNotFoundError(f"Die Audiodatei der Notenfolge fehlt: {sequence.source_path}")
            project_audio_paths.add(sequence.source_path.resolve())
            sequence_record = {
                "source_asset_id": sequence_asset_id,
                "sample_rate": sequence.sample_rate,
                "duration_seconds": sequence.duration_seconds,
                "revision": sequence.revision,
                "events": [asdict(event) for event in sequence.events],
            }

        arrangement_record = None
        arrangement = self.violin_arrangement_page
        if arrangement.result is not None:
            arrangement_record = {
                "source_revision": arrangement.result.source_revision,
                "selected_index": max(0, arrangement.path_select.currentIndex()),
                "unplayable_note_ids": list(arrangement.result.unplayable_note_ids),
                "paths": [
                    {
                        "label": path.label,
                        "cost": path.cost,
                        "has_manual_overrides": path.has_manual_overrides,
                        "assignments": [
                            {
                                "note_id": assignment.note_id,
                                "midi_note": assignment.midi_note,
                                "option": asdict(assignment.option) if assignment.option is not None else None,
                                "is_manual": assignment.is_manual,
                            }
                            for assignment in path.assignments
                        ],
                    }
                    for path in arrangement.result.paths
                ],
            }

        detection_record = None
        detection = self.note_detection_page._result
        if detection is not None:
            detection_asset_id = add_asset(detection.source_path)
            if detection_asset_id is None:
                detection = None
        if detection is not None:
            detection_record = {
                "source_asset_id": detection_asset_id,
                "sample_rate": detection.sample_rate,
                "duration_seconds": detection.duration_seconds,
                "frames_analyzed": detection.frames_analyzed,
                "onset_times": list(detection.onset_times),
                "beat_times": list(detection.beat_times),
                "tempo_bpm": detection.tempo_bpm,
                "tempo_confidence": detection.tempo_confidence,
                "meter_suggestion": detection.meter_suggestion,
                "meter_confidence": detection.meter_confidence,
                "selected_candidate_index": self.note_detection_page.candidate_select.currentIndex(),
                "candidates": [
                    {
                        "label": candidate.label,
                        "score": candidate.score,
                        "notes": [asdict(note) for note in candidate.notes],
                    }
                    for candidate in detection.candidates
                ],
            }

        separation_history = []
        for result in self.separation_page._saved_results:
            result_track_paths = {path.resolve() for path in result.stem_paths.values()}
            if result.source_path is not None:
                result_track_paths.add(result.source_path.resolve())
            if not project_audio_paths.intersection(result_track_paths):
                continue
            try:
                metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
            except (OSError, ValueError, json.JSONDecodeError):
                metadata = {
                    "model": {"name": result.model_name, "version": result.model_version},
                    "backend": result.backend,
                    "processing_seconds": result.processing_seconds,
                }
            separation_history.append(
                {
                    "metadata": metadata,
                    "source_asset_id": add_asset(result.source_path),
                    "stem_asset_ids": {
                        name: asset_id
                        for name, path in result.stem_paths.items()
                        if (asset_id := add_asset(path)) is not None
                    },
                }
            )

        export_records = {}
        for file_type, path in self.score_page.last_exports.items():
            export_records[file_type] = {"asset_id": add_asset(path), "filename": path.name}
        video_record = None
        if self.playalong_page.last_export_path is not None:
            video_record = {
                "asset_id": add_asset(self.playalong_page.last_export_path),
                "filename": self.playalong_page.last_export_path.name,
                "options": self.playalong_page.last_export_options,
            }

        tab_records = []
        for track in self.tablature_page.project_tracks(project_audio_paths):
            record = track.to_record()
            record["source_asset_id"] = add_asset(record.pop("source_path"))
            tab_records.append(record)
        active_tab = self.tablature_page.active_id
        if not any(record["track_id"] == active_tab for record in tab_records):
            active_tab = None
        state = {
            "audio": {
                "tracks": tracks,
                "active_label": self.audio_page.track_select.currentText(),
            },
            "current_page": self.stack.currentIndex(),
            "note_sequence": sequence_record,
            "detection": detection_record,
            "arrangement": arrangement_record,
            "score_settings": self.score_page.settings_snapshot(),
            "score_title": self.score_page.document.title if self.score_page.document else None,
            "tablature": {"tracks": tab_records, "active_id": active_tab},
            "separation_history": separation_history,
            "exports": export_records,
            "playalong_export": video_record,
        }
        return state, assets

    @staticmethod
    def _asset_path(bundle: ProjectBundle, asset_id: str | None) -> Path | None:
        if asset_id is None:
            return None
        try:
            return bundle.assets[str(asset_id)]
        except KeyError as exc:
            raise ValueError(f"Projektverweis auf unbekanntes Asset: {asset_id}") from exc

    def _save_project(self) -> None:
        if self.current_project_path is None:
            self._save_project_as()
            return
        self._write_project(self.current_project_path)

    def _save_project_as(self) -> None:
        default = str(self.current_project_path or (Path.home() / "ViolinTranscriber.vtranscriber"))
        filename, _selected_filter = QFileDialog.getSaveFileName(
            self,
            "ViolinTranscriber-Projekt speichern",
            default,
            "ViolinTranscriber-Projekt (*.vtranscriber);;JSON-Projekt (*.json)",
        )
        if filename:
            self._write_project(Path(filename))

    def _write_project(self, path: Path) -> None:
        try:
            state, assets = self._project_snapshot()
            if not state["audio"]["tracks"] and state["note_sequence"] is None and not state["tablature"]["tracks"]:
                raise ValueError("Importiere zuerst eine Audiodatei oder erstelle eine Tabulatur.")
            self.current_project_path = save_project(path, state, assets)
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.critical(self, "Projekt konnte nicht gespeichert werden", str(exc))
            return
        self.statusBar().showMessage(f"Projekt gespeichert: {self.current_project_path}", 8000)
        self.project_processing_history = list(state.get("separation_history", []))
        self.bar.show_project(self.current_project_path.stem)
        self.setWindowTitle(f"ViolinTranscriber · {self.current_project_path.stem}")

    def _open_project(self) -> None:
        if self.audio_page.has_pending_load():
            QMessageBox.information(self, "Audioimport läuft", "Warte, bis der aktuelle Audioimport abgeschlossen ist.")
            return
        filename, _selected_filter = QFileDialog.getOpenFileName(
            self,
            "ViolinTranscriber-Projekt öffnen",
            str(self.current_project_path.parent if self.current_project_path else Path.home()),
            "ViolinTranscriber-Projekt (*.vtranscriber *.json);;Alle Dateien (*)",
        )
        if not filename:
            return
        try:
            bundle = load_project(filename)
            track_records = []
            audio = bundle.state.get("audio", {})
            if not isinstance(audio, dict) or not isinstance(audio.get("tracks", []), list):
                raise ValueError("Das Projekt enthält keine gültige Audiospurliste.")
            for record in audio.get("tracks", []):
                if not isinstance(record, dict):
                    raise ValueError("Ein Audioeintrag im Projekt ist ungültig.")
                asset_path = self._asset_path(bundle, record.get("asset_id"))
                if asset_path is not None:
                    track_records.append({"label": str(record.get("label", "Vergleichsspur")), "path": str(asset_path)})
        except (AttributeError, OSError, ValueError, TypeError, json.JSONDecodeError) as exc:
            QMessageBox.critical(self, "Projekt konnte nicht geöffnet werden", str(exc))
            return
        self.current_project_path = bundle.path
        self._pending_project_restore = bundle
        self.note_editor_page.set_sequence(None)
        self.note_detection_page._clear_result()
        self.violin_arrangement_page.restore_project_arrangement(None, None)
        self.audio_page.restore_project_tracks(track_records, str(audio.get("active_label", "Original")))
        self.bar.show_project(bundle.path.stem)
        self.setWindowTitle(f"ViolinTranscriber · {bundle.path.stem}")
        self.statusBar().showMessage(f"Projekt wird geöffnet: {bundle.path}", 8000)

    @Slot(str)
    def _finish_project_restore(self, _active_label: str) -> None:
        bundle = self._pending_project_restore
        if bundle is None:
            return
        self._pending_project_restore = None
        try:
            self._apply_project_state(bundle)
        except (AttributeError, KeyError, OSError, TypeError, ValueError) as exc:
            QMessageBox.critical(self, "Projekt konnte nicht vollständig geladen werden", str(exc))
            self.statusBar().showMessage("Projektwiederherstellung fehlgeschlagen.", 10000)

    def _apply_project_state(self, bundle: ProjectBundle) -> None:
        state = bundle.state

        sequence_record = state.get("note_sequence")
        sequence: NoteSequence | None = None
        if sequence_record is not None:
            source_path = self._asset_path(bundle, sequence_record.get("source_asset_id"))
            if source_path is None:
                raise ValueError("Die gespeicherte Notenfolge hat keine Audiodatei.")
            events = tuple(NoteEvent(**event) for event in sequence_record.get("events", []))
            sequence = NoteSequence(
                source_path,
                int(sequence_record["sample_rate"]),
                float(sequence_record["duration_seconds"]),
                events,
                int(sequence_record.get("revision", 0)),
            )
        # A restore rebuilds the score several times. Import just the saved tabs.
        with QSignalBlocker(self.score_page):
            self.note_editor_page.set_sequence(sequence)
            self.violin_arrangement_page.restore_project_arrangement(sequence, state.get("arrangement"))
            score_settings = state.get("score_settings")
            if isinstance(score_settings, dict):
                self.score_page.restore_settings(score_settings)
            title = state.get("score_title")
            if self.score_page.document and isinstance(title, str) and title.strip():
                self.score_page.document = replace(self.score_page.document, title=title)
                self.score_page.preview.set_document(self.score_page.document)

        detection_record = state.get("detection")
        if detection_record is not None:
            source_path = self._asset_path(bundle, detection_record.get("source_asset_id"))
            summary = self.audio_page.summary_for_path(source_path) if source_path is not None else None
            if summary is not None:
                candidates = tuple(
                    MelodyCandidate(
                        str(candidate["label"]),
                        float(candidate["score"]),
                        tuple(DetectedNote(**note) for note in candidate.get("notes", [])),
                    )
                    for candidate in detection_record.get("candidates", [])
                )
                result = NoteDetectionResult(
                    source_path,
                    int(detection_record["sample_rate"]),
                    float(detection_record["duration_seconds"]),
                    int(detection_record["frames_analyzed"]),
                    tuple(float(value) for value in detection_record.get("onset_times", [])),
                    tuple(float(value) for value in detection_record.get("beat_times", [])),
                    detection_record.get("tempo_bpm"),
                    float(detection_record["tempo_confidence"]),
                    detection_record.get("meter_suggestion"),
                    float(detection_record["meter_confidence"]),
                    candidates,
                )
                self.note_detection_page.set_audio(summary)
                self.note_detection_page.restore_project_result(
                    result,
                    int(detection_record.get("selected_candidate_index", 0)),
                )

        tabs = state.get("tablature")
        restored_tabs = []
        if tabs is not None:
            if not isinstance(tabs, dict) or not isinstance(tabs.get("tracks"), list):
                raise ValueError("Ungültige Tabulaturspuren im Projekt.")
            for record in tabs["tracks"]:
                if not isinstance(record, dict):
                    raise ValueError("Ungültige Tabulaturspur im Projekt.")
                path = self._asset_path(bundle, record.get("source_asset_id"))
                # Missing audio still permits note editing and synthesized playback.
                source = path or bundle.path.with_suffix(".assets") / "Audio-fehlt"
                restored_tabs.append(TabTrack.from_record({**record, "source_path": str(source)}))
        elif self.score_page.document is not None:
            legacy = TabTrack.create(self.score_page.document)
            legacy.restore_edits(state.get("tablature_overrides", {}))
            restored_tabs.append(legacy)
        self.tablature_page.restore_project(
            self.score_page.document, restored_tabs, tabs.get("active_id") if tabs else None
        )
        self.score_page.last_exports = {
            file_type: path
            for file_type, record in state.get("exports", {}).items()
            if (path := self._asset_path(bundle, record.get("asset_id"))) is not None
        }
        video_record = state.get("playalong_export")
        if isinstance(video_record, dict):
            self.playalong_page.last_export_path = self._asset_path(bundle, video_record.get("asset_id"))
            self.playalong_page.last_export_options = dict(video_record.get("options", {}))
        else:
            self.playalong_page.last_export_path = None
            self.playalong_page.last_export_options = {}
        self.project_processing_history = list(state.get("separation_history", []))
        page_index = int(state.get("current_page", 0))
        if 0 <= page_index < self.stack.count():
            self.navigation.setCurrentRow(page_index)
            self.stack.setCurrentIndex(page_index)
        self.statusBar().showMessage("Projekt vollständig geladen; Noten, Griffwahl, Tabulatur und Partitureinstellungen sind wiederhergestellt.", 10000)

    def _show_project_history(self) -> None:
        if not self.project_processing_history:
            QMessageBox.information(self, "Projekt-Verarbeitungshistorie", "Dieses Projekt enthält keine Separation-Läufe.")
            return
        lines = []
        for index, record in enumerate(self.project_processing_history, start=1):
            metadata = record.get("metadata", {})
            model = metadata.get("model", {})
            stem_names = ", ".join(record.get("stem_asset_ids", {})) or "keine gespeicherten Stems"
            lines.append(
                f"{index}. {model.get('name', 'Unbekanntes Modell')} · {model.get('version', 'unbekannt')}\n"
                f"   Backend: {metadata.get('backend', 'unbekannt')} · "
                f"Dauer: {float(metadata.get('processing_seconds', 0.0)):.1f} s\n"
                f"   Stems: {stem_names}"
            )
        QMessageBox.information(self, "Projekt-Verarbeitungshistorie", "\n\n".join(lines))

    def _navigate(self, item) -> None:
        row = self.navigation.row(item)
        self._show_page(row)

    def _show_page(self, page_index: int) -> None:
        if 0 <= page_index < self.stack.count():
            self.navigation.setCurrentRow(page_index)
            self.stack.setCurrentIndex(page_index)

    def _select_model_for_separation(self, model_id: str) -> None:
        index = self.separation_page.model_select.findData(model_id)
        if index >= 0:
            self.separation_page.workflow_select.setCurrentIndex(0)
            self.separation_page.model_select.setCurrentIndex(index)
        self._show_page(2)

    def _open_separated_stem(self, path: str, label: str) -> None:
        self._show_page(0)
        self.audio_page.open_comparison_file(path, label)

    def _arrange_candidate(self, summary, candidate) -> None:
        page = self.violin_arrangement_page
        if page.has_running_job():
            self._show_page(5)
            self.statusBar().showMessage("Warte, bis die laufende Geigenberechnung abgeschlossen ist.", 5000)
            return
        self._load_melody(summary, candidate)
        self._show_page(5)
        page.calculate_fingering()

    def _open_note_editor(self, summary, candidate) -> None:
        self._load_melody(summary, candidate)
        self._show_page(4)

    def _load_melody(self, summary, candidate) -> None:
        # Don't save temporary copies of the previous score at the new tempo.
        with QSignalBlocker(self.score_page):
            self.score_page.set_analysis_suggestions(*self.note_detection_page.score_suggestions())
        self.note_editor_page.load_candidate(summary, candidate)

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.audio_page.has_pending_load():
            event.ignore()
            QMessageBox.information(
                self,
                "Audioimport läuft",
                "Warte, bis der aktuelle Audioimport abgeschlossen ist, und schließe die App dann erneut.",
            )
            return
        running_pages = [
            page
            for page in (
                self.separation_page,
                self.note_detection_page,
                self.violin_arrangement_page,
                self.playalong_page,
            )
            if page.has_running_job()
        ]
        if running_pages:
            for page in running_pages:
                page.request_cancel()
            event.ignore()
            QMessageBox.information(
                self,
                "Verarbeitung läuft",
                "Der Abbruch wurde vorgemerkt. Warte, bis die aktuelle Verarbeitung beendet ist, "
                "und schließe die App dann erneut.",
            )
            return
        self.audio_page.stop_playback()
        self.score_page.stop_score()
        super().closeEvent(event)
        if event.isAccepted() and self._playback_diagnostics is not None:
            self._playback_diagnostics.stop()

    @staticmethod
    def _stylesheet() -> str:
        return stylesheet()


def main() -> int:
    configure_audio_backend()
    app = QApplication(sys.argv)
    app.setApplicationName("ViolinTranscriber")
    signal_timer: QTimer | None = None
    interrupted = False

    try:
        # Let Ctrl+C quit the Qt event loop instead of raising KeyboardInterrupt
        # inside whichever Qt callback happens to be running. The timer also
        # handles SIGINT received before the event loop starts.
        def handle_interrupt(*_args) -> None:
            nonlocal interrupted
            interrupted = True
            app.quit()

        def poll_interrupt() -> None:
            if interrupted:
                app.quit()

        signal.signal(signal.SIGINT, handle_interrupt)
        signal_timer = QTimer()
        signal_timer.setInterval(200)
        signal_timer.timeout.connect(poll_interrupt)
        signal_timer.start()

        window = MainWindow()
        window.showMaximized()
        if interrupted:
            return 130
        return app.exec()
    except KeyboardInterrupt:
        app.quit()
        return 130
    finally:
        if signal_timer is not None:
            signal_timer.stop()


if __name__ == "__main__":
    raise SystemExit(main())
