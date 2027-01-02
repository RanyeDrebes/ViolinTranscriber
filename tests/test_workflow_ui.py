from __future__ import annotations

import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile as sf
from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt, QUrl, Signal, qVersion
from PySide6.QtGui import QDragEnterEvent, QDropEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QWidget

from app.audio.loader import load_audio_summary
from app.core.project_manager import load_project, save_project
from app.detection.models import DetectedNote, MelodyCandidate
from app.main import MainWindow
from app.separation.pipeline import SavedSeparation
from app.ui.dsp_dialog import DSPDialog
from app.ui.note_detection_page import NoteDetectionPage
from app.ui.tablature_page import TablaturePage


def _application() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_studio_accepts_multiple_audio_files_and_keeps_track_order(tmp_path, monkeypatch):
    from unittest.mock import MagicMock

    from app.ui import audio_page

    class SilentPlayer(audio_page.QMediaPlayer):
        def setAudioOutput(self, output):
            pass

        def play(self):
            pass

    app = _application()
    monkeypatch.setattr(audio_page, "QAudioOutput", MagicMock())
    monkeypatch.setattr(audio_page, "QMediaPlayer", SilentPlayer)
    page = audio_page.AudioPage()
    page.resize(1024, 720)
    page.show()
    app.processEvents()
    loaded = []
    page.summary_changed.connect(lambda summary: loaded.append(summary.path))
    target = page.welcome.drop
    files = [tmp_path / "Übung.wav", tmp_path / "Begleitung.flac"]
    for path in files:
        sf.write(path, np.zeros(8000, dtype=np.float32), 8000)
    mime = QMimeData()
    mime.setUrls([QUrl.fromLocalFile(str(path)) for path in files])
    point = QPointF if tuple(map(int, qVersion().split(".")[:2])) >= (6, 11) else QPoint
    args = (point(30, 30), Qt.DropAction.CopyAction, mime,
            Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier)
    for event_type in (QDragEnterEvent, QDropEvent):
        event = event_type(*args)
        app.sendEvent(target, event)
        assert event.isAccepted()
    deadline = time.monotonic() + 5.0
    while page.has_pending_load() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)  # Let the Python loader thread acquire the GIL.
    assert not page.has_pending_load()
    assert loaded == files[:1]
    assert page.studio.isVisible() and not page.welcome.isVisible()
    assert page.track_select.itemText(0) == "Original"
    assert page.current_audio_path == files[0]
    assert page.player.source().toLocalFile() == str(files[0])
    assert sf.info(page.player.source().toLocalFile()).samplerate == 8000
    assert page.project_tracks()[1]["path"] == str(files[1])
    page.track_select.setCurrentIndex(1)
    assert page.current_audio_path == files[1]
    assert loaded == files
    page.play_source(str(files[1]), speed=0.5)
    assert page.player.playbackRate() == 0.5
    page.play()
    assert page.player.playbackRate() == 1.0
    page.set_playback_speed(0.75)
    page.play_range(10, 300)
    assert page.player.playbackRate() == 1.0
    page.stop()
    assert len(page._track_rows) == 2
    page._sync_selection(0.13, 0.32)
    assert "00:00.130 – 00:00.320" in page.selection_label.text()
    page.track_select.setCurrentIndex(0)
    assert page.current_audio_path == files[0]
    assert page.player.property("originalSource") == str(files[0])
    page.close()


def test_dsp_dialog_exposes_independent_highpass_and_lowpass_controls(tmp_path):
    app = _application()
    audio_path = tmp_path / "source.wav"
    sf.write(audio_path, np.zeros(8000, dtype=np.float32), 8000)
    saved = SavedSeparation(
        folder=tmp_path,
        stem_paths={},
        metadata_path=tmp_path / "separation.json",
        processing_seconds=0.1,
        model_name="test",
        model_version="test",
        backend="CPU test",
        source_path=audio_path,
    )
    dialog = DSPDialog(audio_path, "Instrumental", saved, tmp_path)

    assert not dialog.highpass_check.isChecked()
    assert not dialog.lowpass_check.isChecked()
    assert not dialog.low_cut.isEnabled()
    assert not dialog.high_cut.isEnabled()

    dialog.highpass_check.setChecked(True)
    dialog.low_cut.setValue(350)
    settings = dialog._settings()
    assert settings.frequency_filter_enabled
    assert settings.low_cut_hz == 350
    assert settings.high_cut_hz == 0

    dialog.lowpass_check.setChecked(True)
    dialog.high_cut.setValue(3000)
    settings = dialog._settings()
    assert settings.low_cut_hz == 350
    assert settings.high_cut_hz == 3000
    dialog.close()
    app.processEvents()


def test_note_detection_page_tracks_selected_audio_and_enables_analysis(tmp_path):
    app = _application()
    audio_path = tmp_path / "active-instrumental.wav"
    sf.write(audio_path, np.zeros(8000, dtype=np.float32), 8000)
    page = NoteDetectionPage()

    page.set_audio(load_audio_summary(audio_path))

    assert page.detect_button.isEnabled()
    assert audio_path.name in page.subtitle.text()
    page.close()
    app.processEvents()


def test_main_navigation_connects_selected_audio_to_phase_four(tmp_path, monkeypatch):
    app = _application()

    class _AudioPageStub(QWidget):
        standalone_playback_requested = Signal()
        summary_changed = Signal(object)
        position_changed = Signal(int)
        playback_state_changed = Signal(bool)
        tracks_restored = Signal(str)
        score_import_requested = Signal()
        project_open_requested = Signal()
        analysis_requested = Signal()
        separation_requested = Signal()
        volume_changed = Signal(int)

        def __init__(self) -> None:
            super().__init__()
            self.track_select = QComboBox()
            self.track_select.addItem("Original")
            self.tracks: list[dict[str, str]] = []
            self.player = object()

        def summary_for_path(self, path):
            return load_audio_summary(path)

        def project_tracks(self) -> list[dict[str, str]]:
            return self.tracks

        def has_pending_load(self) -> bool:
            return False

        def set_volume(self, _percentage: int) -> None:
            pass

        def open_comparison_file(self, _path: str, _label: str) -> None:
            pass

        def remove_comparisons_from_folder(self, _folder: str) -> None:
            pass

        def seek(self, _milliseconds: int) -> None:
            pass

        def play_from(self, _milliseconds: int) -> None:
            pass

        def play_range(self, _start_ms: int, _end_ms: int) -> None:
            pass

        def pause_playback(self) -> None:
            pass

        def stop_playback(self) -> None:
            pass

        def play_source(self, _path: str, _position: float, _speed: float) -> None:
            pass

        def seek_source(self, _path: str, _position: float) -> None:
            pass

        def has_pending_source_request(self, _path) -> bool:
            return False

        def set_playback_speed(self, _speed: float) -> None:
            pass

    class _SeparationPageStub(QWidget):
        stem_selected = Signal(str, str)
        result_removed = Signal(str)
        models_changed = Signal()
        import_requested = Signal()

        def __init__(self) -> None:
            super().__init__()
            self._saved_results = []
            from app.separation.model_manager import LocalModelManager

            self.model_manager = LocalModelManager(tmp_path / "test-models")
            self.model_select = QComboBox()
            self.workflow_select = QComboBox()
            self.workflow_select.addItem("Ein Modell", "single")

        def _refresh_models(self) -> None:
            pass

        def set_audio(self, _summary) -> None:
            pass

        def has_running_job(self) -> bool:
            return False

        def request_cancel(self) -> None:
            pass

    monkeypatch.setattr("app.main.AudioPage", _AudioPageStub)
    monkeypatch.setattr("app.main.SeparationPage", _SeparationPageStub)
    monkeypatch.setattr("app.main.TablaturePage", lambda: TablaturePage(library_path=tmp_path / "tabs.json"))
    window = MainWindow()
    window.show()
    app.processEvents()
    assert not window.sidebar.delegate.compact
    QTest.keyClick(window, Qt.Key.Key_B, Qt.KeyboardModifier.ControlModifier)
    assert window.sidebar.delegate.compact
    QTest.keyClick(window, Qt.Key.Key_8, Qt.KeyboardModifier.AltModifier)
    assert window.stack.currentIndex() == window.navigation.currentRow() == 7
    window.audio_page.separation_requested.emit()
    assert window.stack.currentIndex() == 2
    window.separation_page.import_requested.emit()
    assert window.stack.currentIndex() == 0
    source_path = tmp_path / "selected-stem.wav"
    sf.write(source_path, np.zeros(8000, dtype=np.float32), 8000)
    summary = load_audio_summary(source_path)
    candidate = MelodyCandidate(
        "Dominante Linie",
        0.9,
        (DetectedNote(69, 0.1, 0.4, 0.95),),
    )

    window.audio_page.summary_changed.emit(summary)
    window.audio_page.tracks = [{"label": "Original", "path": str(source_path)}]
    assert window.stack.count() == 11
    assert window.navigation.item(3).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.navigation.item(4).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.navigation.item(5).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.navigation.item(6).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.navigation.item(7).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.navigation.item(8).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.navigation.item(9).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.navigation.item(10).flags() & Qt.ItemFlag.ItemIsEnabled
    assert window.model_manager_page.model_table.rowCount() == 2
    assert window.settings_page.playback_volume() in range(101)
    window._navigate(window.navigation.item(9))
    assert window.stack.currentIndex() == 9
    window._navigate(window.navigation.item(10))
    assert window.stack.currentIndex() == 10
    window.note_detection_page.editor_requested.emit(summary, candidate)
    assert window.stack.currentIndex() == 4
    assert window.note_editor_page.sequence is not None
    assert window.violin_arrangement_page.sequence is window.note_editor_page.sequence
    # Exercise the lead detector's direct handoff with an isolated model response.
    from app.detection.dettato_match import DettatoEvent

    detector = window.note_detection_page
    monkeypatch.setattr("app.ui.note_detection_page.find_spec", lambda package: True)
    monkeypatch.setattr(detector.lead_store, "has_local_files", lambda: True)
    monkeypatch.setattr(detector.lead_store, "ensure_installed", lambda **kwargs: tmp_path)
    monkeypatch.setattr(
        "app.detection.dettato_match.transcribe_dettato",
        lambda *args, **kwargs: (
            (DettatoEvent(0.1, 0.4, 69, 0.95, False), DettatoEvent(0.1, 0.4, 39, 0.88, False)),
            "cpu", np.zeros(16000),
        ),
    )
    window._show_page(3)
    detector.method_select.setCurrentIndex(detector.method_select.findData("lead"))
    detector.detect_button.click()
    deadline = time.monotonic() + 5.0
    while detector._thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert detector._thread is None and detector.violin_button.isEnabled(), detector.status.text()
    assert detector.candidate_select.currentText().startswith("Hauptmelodie")
    detector.violin_button.click()
    assert window.stack.currentIndex() == 5
    assert window.violin_arrangement_page.sequence.source_path == source_path
    assert window.violin_arrangement_page.sequence is window.note_editor_page.sequence
    deadline = time.monotonic() + 5.0
    while window.violin_arrangement_page._fingering_thread is not None and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.005)
    app.processEvents()
    assert window.violin_arrangement_page._fingering_thread is None
    assert window.violin_arrangement_page.table.rowCount() == 1
    assert window.score_page.document is not None
    assert window.score_page.document.notes[0].midi_note == 69
    assert window.score_page.document.notes[0].finger is not None
    assert window.score_page.document.notes[0].string is not None
    assert window.tablature_page.document is window.score_page.document
    assert window.playalong_page.document is window.score_page.document
    window.score_page.playhead_changed.emit(0.23)
    assert window.tablature_page.canvas.playhead_seconds == 0.23
    window.score_page.recreate_button.click()
    assert "Partitur neu erstellt" in window.score_page.status.text()
    assert source_path.name in window.note_detection_page.subtitle.text()
    run_folder = tmp_path / "separation-run"
    run_folder.mkdir()
    stem_path = run_folder / "vocals.wav"
    sf.write(stem_path, np.zeros(8000, dtype=np.float32), 8000)
    metadata_path = run_folder / "separation.json"
    metadata_path.write_text(
        '{"model":{"name":"Vocal test","version":"1"},"backend":"CPU","processing_seconds":1.5}',
        encoding="utf-8",
    )
    window.separation_page._saved_results = [
        SavedSeparation(
            folder=run_folder,
            stem_paths={"Vocals": stem_path},
            metadata_path=metadata_path,
            processing_seconds=1.5,
            model_name="Vocal test",
            model_version="1",
            backend="CPU",
            source_path=source_path,
        )
    ]

    tabs = window.tablature_page
    tabs.duplicate_button.click()
    tabs.tab_fingers.button(3).click()
    assert window.playalong_page.document.notes[0].finger == 3
    tabs.track_select.setCurrentIndex(0)
    state, assets = window._project_snapshot()
    assert len(state["tablature"]["tracks"]) == 2
    assert all("source_path" not in record for record in state["tablature"]["tracks"])
    assert len(state["separation_history"]) == 1
    project_path = save_project(tmp_path / "workflow.vtranscriber", state, assets)
    saved_bundle = load_project(project_path)
    window._apply_project_state(saved_bundle)
    assert window.note_detection_page.candidate_select.currentText().startswith("Hauptmelodie")
    assert window.note_editor_page.sequence is not None
    assert window.note_editor_page.sequence.events[0].midi_note == 69
    assert window.violin_arrangement_page.result is not None
    assert window.score_page.document is not None
    assert window.tablature_page.document is window.score_page.document
    assert len(tabs.tracks) == 2
    tabs.track_select.setCurrentIndex(1)
    assert tabs.document.notes[0].finger == 3
    assert window.playalong_page.document is tabs.document
    assert tabs.document.source_path == window.note_editor_page.sequence.source_path
    assert window.project_processing_history[0]["metadata"]["model"]["name"] == "Vocal test"
    window.close()
    app.processEvents()
