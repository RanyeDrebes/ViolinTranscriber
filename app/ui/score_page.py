"""Score settings, preview and local MusicXML/MIDI/PDF export."""

from __future__ import annotations

from dataclasses import asdict
import os
from pathlib import Path
import tempfile
from threading import Event

from PySide6.QtCore import QThread, Qt, QUrl, Signal, Slot
from PySide6.QtGui import QPainter
from PySide6.QtMultimedia import QAudioOutput, QMediaPlayer
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.arrangement.violin_fingering import ViolinFingeringPath
from app.models.note_sequence import NoteSequence
from app.notation.midi_export import export_midi
from app.notation.musicxml_export import export_musicxml
from app.notation.pdf_export import export_pdf
from app.notation.score_audio import ScoreRenderCancelled, render_score_audio
from app.notation.score_model import ScoreDocument, ScoreSettings, build_score_document, key_description
from app.notation.score_renderer import PAGE_HEIGHT, PAGE_WIDTH, draw_score_page, score_page_count
from app.ui.design import EmptyState
from app.ui.editor_widgets import EditorHeader, Inspector, icon_button
from app.ui.playback import make_audio_output, make_media_player, set_player_rate


class ScorePreview(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document: ScoreDocument | None = None
        self.page_index = 0
        self.setFixedSize(round(PAGE_WIDTH), round(PAGE_HEIGHT))

    def set_document(self, document: ScoreDocument | None) -> None:
        self.document = document
        self.page_index = min(self.page_index, max(0, score_page_count(document) - 1)) if document else 0
        self.update()

    def set_page(self, page_index: int) -> None:
        self.page_index = max(0, page_index)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        del event
        painter = QPainter(self)
        draw_score_page(painter, self.document, self.page_index, self.width(), self.height())
        painter.end()


class ScoreScrollArea(QScrollArea):
    """Scale the preview to the viewport while keeping print dimensions independent."""

    def __init__(self) -> None:
        super().__init__()
        self.zoom = 0.0
        self.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.preview = ScorePreview()
        self.setWidget(self.preview)

    def set_zoom(self, zoom: float) -> None:
        self.zoom = zoom
        self._fit_preview()

    def show_page(self, number: int) -> None:
        self.preview.set_page(number - 1)
        self.verticalScrollBar().setValue(0)

    def resizeEvent(self, event) -> None:  # noqa: N802 - Qt API
        super().resizeEvent(event)
        self._fit_preview()

    def _fit_preview(self) -> None:
        scale = self.zoom
        if scale <= 0:
            scale = self.viewport().width() / PAGE_WIDTH
            if self.zoom < 0:
                scale = min(scale, self.viewport().height() / PAGE_HEIGHT)
        self.preview.setFixedSize(max(1, round(PAGE_WIDTH * scale)), max(1, round(PAGE_HEIGHT * scale)))


class _ScoreRenderThread(QThread):
    """Render a preview without blocking Qt's event loop or audio clock."""

    def __init__(self, document: ScoreDocument, soundfont_path: str | None, sample_rate: int) -> None:
        super().__init__()
        self.document = document
        self.soundfont_path = soundfont_path
        self.sample_rate = sample_rate
        self.output_path: Path | None = None
        self.error: str | None = None
        self._cancel = Event()

    def cancel(self) -> None:
        self._cancel.set()

    def is_cancelled(self) -> bool:
        return self._cancel.is_set()

    def run(self) -> None:
        path: Path | None = None
        try:
            if self.is_cancelled():
                return
            file_descriptor, path_text = tempfile.mkstemp(prefix="violintranscriber-score-", suffix=".wav")
            os.close(file_descriptor)
            path = Path(path_text)
            render_score_audio(
                self.document,
                path,
                sample_rate=self.sample_rate,
                soundfont_path=self.soundfont_path,
                cancelled=self.is_cancelled,
            )
            if not self.is_cancelled():
                self.output_path = path
        except ScoreRenderCancelled:
            pass
        except Exception as exc:
            self.error = str(exc)
        finally:
            if path is not None and (self.output_path is None or self.is_cancelled()):
                path.unlink(missing_ok=True)


class ScorePage(QWidget):
    """Export settings are explicit because detected tempo and meter are proposals."""

    # With an external audio sink the Qt clock can stay in BufferingMedia
    # for the whole recording, including after a seek.
    _SEEKABLE_STATUSES = (
        QMediaPlayer.MediaStatus.LoadedMedia,
        QMediaPlayer.MediaStatus.BufferingMedia,
        QMediaPlayer.MediaStatus.BufferedMedia,
        QMediaPlayer.MediaStatus.EndOfMedia,
    )

    score_changed = Signal(object)
    standalone_playback_requested = Signal()
    playhead_changed = Signal(float)
    edit_melody_requested = Signal()
    edit_fingering_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sequence: NoteSequence | None = None
        self.fingering_path: ViolinFingeringPath | None = None
        self.document: ScoreDocument | None = None
        self.last_exports: dict[str, Path] = {}
        self._suggestion_text = ""
        self._playback_path: Path | None = None
        self._playback_document: ScoreDocument | None = None
        self._violin_soundfont_path: str | None = None
        self._playback_soundfont_path: str | None = None
        self._pending_seek_ms: int | None = None
        self._stream_preparing = False
        self._ignore_position_updates_until_play = False
        # Don't open the system audio backend until playback is requested. Some
        # headless and WSL installs have no PulseAudio/PipeWire device at startup.
        self._audio_output: QAudioOutput | None = None
        self._player: QMediaPlayer | None = None
        self._volume = 85
        self._playback_speed = 1.0
        self._render_worker: _ScoreRenderThread | None = None
        self._render_target: tuple[ScoreDocument, str | None] | None = None
        self._play_when_ready = False
        self._preview_starting_document: ScoreDocument | None = None
        self._closed = False

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        header = EditorHeader("Partitur", "Notation einrichten und als MusicXML, MIDI oder PDF exportieren.")
        self.source_label = header.source
        self.musicxml_button = icon_button("download", "MusicXML exportieren", primary=True)
        self.musicxml_button.setText("MusicXML")
        self.musicxml_button.clicked.connect(self._save_musicxml)
        self.midi_button = icon_button("download", "MIDI exportieren")
        self.midi_button.setText("MIDI")
        self.midi_button.clicked.connect(self._save_midi)
        self.pdf_button = icon_button("download", "PDF exportieren")
        self.pdf_button.setText("PDF")
        self.pdf_button.clicked.connect(self._save_pdf)
        header.addWidget(self.musicxml_button)
        header.addWidget(self.midi_button)
        header.addWidget(self.pdf_button)
        root.addLayout(header)

        content = QHBoxLayout()
        content.setSpacing(12)
        root.addLayout(content, 1)
        self.workspace = QStackedWidget()
        content.addWidget(self.workspace, 1)
        empty = EmptyState(
            "score", "Arrangement erstellen",
            "Berechne zuerst einen Fingersatz, um hier die Partitur zu sehen und anzuhören.",
            "Zum Geigenarrangement",
        )
        empty.action.clicked.connect(self.edit_fingering_requested)
        self.workspace.addWidget(empty)
        self.preview_scroll = ScoreScrollArea()
        self.preview = self.preview_scroll.preview
        self.workspace.addWidget(self.preview_scroll)

        inspector = Inspector("Notation")
        content.addWidget(inspector)
        self.tempo_spin = QDoubleSpinBox()
        self.tempo_spin.setRange(30, 300)
        self.tempo_spin.setDecimals(1)
        self.tempo_spin.setSingleStep(1)
        self.tempo_spin.setSuffix(" BPM")
        self.tempo_spin.setValue(120)
        self.tempo_spin.setToolTip("Die Analyse liefert einen Vorschlag; ändere das Tempo vor dem Export, falls nötig.")
        self.tempo_spin.valueChanged.connect(self._settings_changed)
        inspector.field("Tempo", self.tempo_spin)

        self.meter_select = QComboBox()
        self._meters = ((2, 4), (3, 4), (4, 4), (5, 4), (6, 8), (9, 8), (12, 8))
        for numerator, denominator in self._meters:
            value = f"{numerator}/{denominator}"
            self.meter_select.addItem(value, value)
        self.meter_select.setCurrentIndex(self.meter_select.findText("4/4"))
        self.meter_select.currentIndexChanged.connect(self._settings_changed)
        inspector.field("Taktart", self.meter_select)

        self.key_select = QComboBox()
        self._key_options: list[tuple[int, str]] = []
        major_names = {
            -7: "Ces", -6: "Ges", -5: "Des", -4: "As", -3: "Es", -2: "B", -1: "F",
            0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "H", 6: "Fis", 7: "Cis",
        }
        minor_names = {
            -7: "As", -6: "Es", -5: "B", -4: "F", -3: "C", -2: "G", -1: "D",
            0: "A", 1: "E", 2: "H", 3: "Fis", 4: "Cis", 5: "Gis", 6: "Dis", 7: "Ais",
        }
        for fifths in range(-7, 8):
            for mode, names, german_mode in (("major", major_names, "Dur"), ("minor", minor_names, "Moll")):
                self._key_options.append((fifths, mode))
                self.key_select.addItem(f"{names[fifths]} {german_mode}", f"{fifths}:{mode}")
        self.key_select.setCurrentIndex(self.key_select.findData("0:major"))
        self.key_select.currentIndexChanged.connect(self._settings_changed)
        inspector.field("Tonart", self.key_select)

        self.grid_select = QComboBox()
        for label, beats in (("1/4", 1.0), ("1/8", 0.5), ("1/16", 0.25), ("1/32", 0.125)):
            self.grid_select.addItem(label, beats)
        self.grid_select.setCurrentIndex(self.grid_select.findData(0.25))
        self.grid_select.setToolTip("Rundet erkannte Start- und Endzeiten für die Partiturdarstellung. Das Notenmodell bleibt unverändert.")
        self.grid_select.currentIndexChanged.connect(self._settings_changed)
        inspector.field("Raster", self.grid_select)
        self.slur_check = QCheckBox("Bindebögen ergänzen")
        self.slur_check.setToolTip(
            "Setzt Bögen zwischen Noten ohne erkennbare Lücke. Kontrolliere die Phrasierung vor dem Export."
        )
        self.slur_check.stateChanged.connect(self._settings_changed)
        inspector.body.addWidget(self.slur_check)
        self.suggestion_label = QLabel("Passe Tempo, Taktart und Tonart vor dem Export an.")
        self.suggestion_label.setObjectName("mutedText")
        self.suggestion_label.setWordWrap(True)
        inspector.body.addWidget(self.suggestion_label)
        inspector.body.addStretch()
        self.edit_melody_button = icon_button("edit", "Melodie im Noteneditor bearbeiten")
        self.edit_melody_button.setText("Noten bearbeiten")
        self.edit_melody_button.clicked.connect(self.edit_melody_requested)
        inspector.body.addWidget(self.edit_melody_button)
        self.edit_fingering_button = icon_button("violin", "Saiten und Fingersätze im Arrangement bearbeiten")
        self.edit_fingering_button.setText("Griffe bearbeiten")
        self.edit_fingering_button.clicked.connect(self.edit_fingering_requested)
        inspector.body.addWidget(self.edit_fingering_button)
        self.recreate_button = icon_button("refresh", "Partitur aus den aktuellen Einstellungen neu erstellen")
        self.recreate_button.setText("Neu erstellen")
        self.recreate_button.clicked.connect(self._recreate_score)
        inspector.body.addWidget(self.recreate_button)

        self.player = QFrame()
        self.player.setObjectName("panel")
        transport = QHBoxLayout(self.player)
        transport.setContentsMargins(10, 9, 14, 9)
        self.play_button = icon_button("play", "Partitur anhören", primary=True)
        self.play_button.clicked.connect(self.play_score)
        transport.addWidget(self.play_button)
        self.pause_button = icon_button("pause", "Pause")
        self.pause_button.clicked.connect(self.pause_score)
        transport.addWidget(self.pause_button)
        self.stop_button = icon_button("stop", "Stopp")
        self.stop_button.clicked.connect(self.stop_score)
        self.stop_button.setEnabled(False)
        transport.addWidget(self.stop_button)
        self.pause_button.setEnabled(False)
        self.playback_label = QLabel("Lokaler Violinklang")
        self.playback_label.setObjectName("mutedText")
        self.playback_label.setWordWrap(True)
        transport.addWidget(self.playback_label, 1)
        transport.addWidget(QLabel("Zoom"))
        self.zoom_select = QComboBox()
        self.zoom_select.addItem("Seitenbreite", 0.0)
        self.zoom_select.addItem("Ganze Seite", -1.0)
        for percent in (75, 100, 125, 150, 200):
            self.zoom_select.addItem(f"{percent} %", percent / 100)
        self.zoom_select.currentIndexChanged.connect(
            lambda: self.preview_scroll.set_zoom(self.zoom_select.currentData())
        )
        transport.addWidget(self.zoom_select)
        transport.addSpacing(8)
        transport.addWidget(QLabel("Seite"))
        self.page_spin = QSpinBox()
        self.page_spin.setRange(1, 1)
        self.page_spin.valueChanged.connect(self.preview_scroll.show_page)
        transport.addWidget(self.page_spin)
        root.addWidget(self.player)

        self.status = QLabel()
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self._set_export_enabled(False)

    def set_analysis_suggestions(
        self,
        tempo_bpm: float | None,
        tempo_confidence: float,
        meter_suggestion: str | None,
        meter_confidence: float,
    ) -> None:
        parts: list[str] = []
        if tempo_bpm is not None:
            self.tempo_spin.setValue(max(30.0, min(300.0, tempo_bpm)))
            parts.append(f"{tempo_bpm:.1f} BPM ({tempo_confidence:.0%})")
        else:
            self.tempo_spin.setValue(120.0)
            parts.append("Tempo unsicher, Startwert 120 BPM")
        meter_index = -1
        if meter_suggestion:
            try:
                numerator, denominator = (int(value) for value in meter_suggestion.split("/", maxsplit=1))
                meter_index = self.meter_select.findText(f"{numerator}/{denominator}")
            except (TypeError, ValueError):
                meter_index = -1
        if meter_index >= 0:
            self.meter_select.setCurrentIndex(meter_index)
            parts.append(f"Takt {meter_suggestion} ({meter_confidence:.0%})")
        else:
            self.meter_select.setCurrentIndex(self.meter_select.findText("4/4"))
            parts.append("Takt unsicher, Startwert 4/4")
        parts.append("Tonart prüfen.")
        self._suggestion_text = " · ".join(parts)
        self.suggestion_label.setText(self._suggestion_text)
        self._rebuild_document()

    @Slot(object, object)
    def set_arrangement(self, sequence: NoteSequence | None, path: ViolinFingeringPath | None) -> None:
        self.sequence = sequence
        self.fingering_path = path
        self._rebuild_document()

    def _settings(self) -> ScoreSettings:
        numerator_text, denominator_text = self.meter_select.currentText().split("/", maxsplit=1)
        fifths_text, mode = str(self.key_select.currentData()).split(":", maxsplit=1)
        return ScoreSettings(
            tempo_bpm=self.tempo_spin.value(),
            time_numerator=int(numerator_text),
            time_denominator=int(denominator_text),
            key_fifths=int(fifths_text),
            key_mode=str(mode),
            grid_beats=float(self.grid_select.currentData()),
            include_legato_slurs=self.slur_check.isChecked(),
        )

    def settings_snapshot(self) -> dict[str, object]:
        return asdict(self._settings())

    def restore_settings(self, values: dict[str, object]) -> None:
        settings = ScoreSettings(**values)
        controls = (self.tempo_spin, self.meter_select, self.key_select, self.grid_select, self.slur_check)
        for control in controls:
            control.blockSignals(True)
        self.tempo_spin.setValue(settings.tempo_bpm)
        self.meter_select.setCurrentIndex(
            self.meter_select.findText(f"{settings.time_numerator}/{settings.time_denominator}")
        )
        self.key_select.setCurrentIndex(self.key_select.findData(f"{settings.key_fifths}:{settings.key_mode}"))
        self.grid_select.setCurrentIndex(self.grid_select.findData(settings.grid_beats))
        self.slur_check.setChecked(settings.include_legato_slurs)
        for control in controls:
            control.blockSignals(False)
        self._rebuild_document()

    @Slot()
    def _settings_changed(self, *_args) -> None:
        self._rebuild_document()

    def _rebuild_document(self) -> None:
        if self.sequence is None or self.fingering_path is None:
            self._clear_preview_audio()
            self.document = None
            self.score_changed.emit(None)
            self.preview.set_document(None)
            self.page_spin.setRange(1, 1)
            self._set_export_enabled(False)
            self.source_label.setText("Notation einrichten und als MusicXML, MIDI oder PDF exportieren.")
            return
        fingerings = {
            assignment.note_id: (
                assignment.option.string,
                assignment.option.finger,
                assignment.option.position,
            )
            for assignment in self.fingering_path.assignments
            if assignment.option is not None
        }
        try:
            updated_document = build_score_document(self.sequence, self._settings(), fingerings)
        except ValueError as exc:
            self._clear_preview_audio()
            self.document = None
            self.score_changed.emit(None)
            self.preview.set_document(None)
            self._set_export_enabled(False)
            self.status.setText(str(exc))
            return

        if self.document != updated_document:
            self._clear_preview_audio()
        self.document = updated_document
        self.score_changed.emit(self.document)

        page_count = score_page_count(self.document)
        self.page_spin.blockSignals(True)
        self.page_spin.setRange(1, page_count)
        self.page_spin.setValue(1)
        self.page_spin.blockSignals(False)
        self.preview.set_document(self.document)
        self.preview_scroll.show_page(1)
        self._set_export_enabled(True)
        path_label = self.fingering_path.label
        self.source_label.setText(
            f"{self.sequence.source_path.name} · {len(self.sequence.events)} Noten · {path_label} · "
            f"{key_description(self.document.settings.key_fifths, self.document.settings.key_mode)} · "
            f"{len(self.document.measures)} Takte · {page_count} {'Seite' if page_count == 1 else 'Seiten'}"
        )
        missing = self.document.unassigned_fingering_count
        self.status.setText(
            f"{missing} {'Note' if missing == 1 else 'Noten'} ohne Saiten- oder Fingerangabe."
            if missing else "Alle Noten haben eine Saite und einen Fingersatz."
        )

    def _set_export_enabled(self, enabled: bool) -> None:
        self.workspace.setCurrentIndex(1 if enabled else 0)
        self.player.setVisible(enabled)
        self.status.setVisible(enabled or self.sequence is not None and self.fingering_path is not None)
        self.play_button.setEnabled(enabled)
        self.edit_melody_button.setEnabled(enabled)
        self.edit_fingering_button.setEnabled(enabled)
        self.recreate_button.setEnabled(enabled)
        self.musicxml_button.setEnabled(enabled)
        self.midi_button.setEnabled(enabled)
        self.pdf_button.setEnabled(enabled)

    @Slot()
    def play_score(self) -> None:
        self.standalone_playback_requested.emit()
        self.set_playback_speed(1.0)
        self._play_document(self.document)

    @Slot(float)
    def set_playback_speed(self, speed: float) -> None:
        self._playback_speed = speed
        if self._player is not None:
            set_player_rate(self._player, speed)

    @Slot(int)
    def set_volume(self, percentage: int) -> None:
        self._volume = max(0, min(100, percentage))
        if self._audio_output is not None:
            self._audio_output.setVolume(self._volume / 100.0)

    @Slot(object)
    def play_document(self, document: ScoreDocument | None) -> None:
        """Play an explicit score-like document, including a tab-only edit copy."""
        self._play_document(document)

    def _play_document(self, document: ScoreDocument | None) -> None:
        if document is None:
            return
        self._play_when_ready = True
        self._preview_starting_document = document
        player = self._prepare_playback(document)
        if player is None:
            return
        self._start_player(player)

    def _start_player(self, player: QMediaPlayer) -> None:
        status = player.mediaStatus()
        if status not in self._SEEKABLE_STATUSES:
            # A local render is still decoded asynchronously by Qt. Starting
            # during LoadingMedia used to play the first seconds at 0 before
            # applying the requested seek to an already playing audio stream.
            return
        # Clear this before setPosition: Qt can synchronously emit LoadedMedia
        # from a seek, which would otherwise start playback twice.
        self._play_when_ready = False
        self._ignore_position_updates_until_play = False
        if self._pending_seek_ms is not None:
            position_ms = self._pending_seek_ms
            self._pending_seek_ms = None
            player.setPosition(position_ms)
        elif status == QMediaPlayer.MediaStatus.EndOfMedia:
            player.setPosition(0)
        player.play()

    def is_rendering_document(self, document: ScoreDocument | None) -> bool:
        """Keep the tab clock attached while rendering or replacing the audio segment."""
        return document is not None and (
            self._preview_starting_document == document
            or (self._stream_preparing and self._playback_document == document)
        )

    @Slot(object, float)
    def seek_document(self, document: ScoreDocument | None, seconds: float) -> None:
        """Seek the tab's local violin preview to a clicked timeline position."""
        if document is None:
            return
        position_ms = max(0, round(seconds * 1000))
        score_end_seconds = max(
            (note.end_beat for note in document.notes),
            default=0.0,
        ) * 60.0 / document.settings.tempo_bpm + 0.25
        if position_ms > round(score_end_seconds * 1000):
            self._pending_seek_ms = None
            if self._preview_starting_document == document:
                self._preview_starting_document = None
                self._play_when_ready = False
            if self._player is not None and self._playback_document == document:
                self._ignore_position_updates_until_play = True
                self._player.pause()
            return
        self._ignore_position_updates_until_play = False
        player = self._player
        if player is None or self._playback_document != document:
            self._pending_seek_ms = position_ms
            is_playing = player is not None and player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
            if not is_playing and not self.is_rendering_document(document):
                return
            if is_playing:
                self._play_when_ready = True
                self._preview_starting_document = document
            player = self._prepare_playback(document)
            if player is None:
                return
            if is_playing:
                self._start_player(player)
                return
        if player.mediaStatus() in self._SEEKABLE_STATUSES:
            self._pending_seek_ms = None
            player.setPosition(position_ms)
        else:
            self._pending_seek_ms = position_ms

    def _prepare_playback(self, document: ScoreDocument) -> QMediaPlayer | None:
        if (
            self._playback_document == document
            and self._playback_soundfont_path == self._violin_soundfont_path
            and self._playback_path is not None
            and self._playback_path.exists()
        ):
            return self._ensure_player()
        target = (document, self._violin_soundfont_path)
        if self._render_target != target:
            pending_seek_ms = self._pending_seek_ms
            play_when_ready = self._play_when_ready
            self._clear_preview_audio()
            self._pending_seek_ms = pending_seek_ms
            self._play_when_ready = play_when_ready
            self._preview_starting_document = document if play_when_ready else None
            self._render_target = target
        if self._render_worker is None:
            self._start_render()
        elif (self._render_worker.document, self._render_worker.soundfont_path) != target:
            self._render_worker.cancel()
        return None

    def _start_render(self) -> None:
        if self._closed or self._render_worker is not None or self._render_target is None:
            return
        document, soundfont_path = self._render_target
        # Keep the preview at its historical 44.1 kHz. Device-specific rates
        # made regeneration dependent on audio backend initialization.
        worker = _ScoreRenderThread(document, soundfont_path, 44_100)
        self._render_worker = worker
        worker.finished.connect(self._render_finished)
        self.playback_label.setText("Violinnoten werden vorbereitet …")
        self.stop_button.setEnabled(True)
        worker.start()

    @Slot()
    def _render_finished(self) -> None:
        worker = self._render_worker
        if worker is None:
            return
        self._render_worker = None
        worker.deleteLater()
        target = self._render_target
        is_current = target == (worker.document, worker.soundfont_path) and not worker.is_cancelled()
        if self._closed or not is_current:
            if worker.output_path is not None:
                worker.output_path.unlink(missing_ok=True)
        elif worker.error is not None or worker.output_path is None:
            self._render_target = None
            self._play_when_ready = False
            self._preview_starting_document = None
            self.status.setText(f"Lokale Violinwiedergabe fehlgeschlagen: {worker.error or 'kein Audiosignal'}")
            self.playback_label.setText("Lokaler Violinklang")
            self.stop_button.setEnabled(False)
        else:
            self._playback_path = worker.output_path
            self._playback_document = worker.document
            self._playback_soundfont_path = worker.soundfont_path
            self._render_target = None
            player = self._ensure_player()
            player.setSource(QUrl.fromLocalFile(str(worker.output_path)))
            if self._play_when_ready:
                self._start_player(player)
            else:
                self._preview_starting_document = None
                self.playback_label.setText("Lokaler Violinklang")
                self.stop_button.setEnabled(False)
        if self._render_target is not None:
            self._start_render()

    @Slot()
    def pause_score(self) -> None:
        self._play_when_ready = False
        self._preview_starting_document = None
        if self._player is not None and (
            hasattr(self._player, "stream_preparing")
            or self._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        ):
            self._player.pause()

    @Slot()
    def stop_score(self) -> None:
        self._pending_seek_ms = None
        self._ignore_position_updates_until_play = False
        self._play_when_ready = False
        self._preview_starting_document = None
        self._render_target = None
        if self._render_worker is not None:
            self._render_worker.cancel()
        if self._player is not None:
            self._player.stop()
            self._player.setPosition(0)

    def _clear_preview_audio(self) -> None:
        self._render_target = None
        self._play_when_ready = False
        self._preview_starting_document = None
        if self._render_worker is not None:
            self._render_worker.cancel()
        if self._player is not None:
            self._player.stop()
            self._player.setSource(QUrl())
        self._playback_document = None
        self._playback_soundfont_path = None
        if self._playback_path is not None:
            self._playback_path.unlink(missing_ok=True)
            self._playback_path = None

    @Slot(str)
    def set_violin_soundfont(self, path: str) -> None:
        normalized = path.strip() or None
        if normalized == self._violin_soundfont_path:
            return
        self._violin_soundfont_path = normalized
        self._clear_preview_audio()
        self.playback_label.setText("Violin-SoundFont geändert; Vorschau wird neu gerendert.")

    @Slot(int)
    def _position_changed(self, milliseconds: int) -> None:
        if self._ignore_position_updates_until_play:
            return
        self.playhead_changed.emit(max(0, milliseconds) / 1000.0)

    def _ensure_player(self) -> QMediaPlayer:
        if self._player is None:
            self._audio_output = make_audio_output(self, QAudioOutput)
            self._audio_output.setVolume(self._volume / 100.0)
            self._player = make_media_player(self, QMediaPlayer)
            if hasattr(self._player, "stream_error"):
                self._player.stream_error.connect(
                    lambda message: self.status.setText(f"Lokale Violinwiedergabe fehlgeschlagen: {message}")
                )
                self._player.stream_preparing.connect(self._audio_stream_preparing)
            self._player.setAudioOutput(self._audio_output)
            set_player_rate(self._player, self._playback_speed)
            self._player.positionChanged.connect(self._position_changed)
            self._player.mediaStatusChanged.connect(self._media_status_changed)
            self._player.playbackStateChanged.connect(self._playback_state_changed)
        return self._player

    def _audio_stream_preparing(self, preparing: bool) -> None:
        self._stream_preparing = preparing
        if preparing:
            self.status.setText("Audioabschnitt wird für die Wiedergabe vorbereitet …")
        elif self.status.text() == "Audioabschnitt wird für die Wiedergabe vorbereitet …":
            self.status.clear()

    def _media_status_changed(self, status: QMediaPlayer.MediaStatus) -> None:
        if status == QMediaPlayer.MediaStatus.InvalidMedia and self._preview_starting_document is not None:
            self._preview_starting_document = None
            self._play_when_ready = False
            self.status.setText("Die gerenderte Violinvorschau konnte nicht geladen werden.")
        if status not in self._SEEKABLE_STATUSES or status == QMediaPlayer.MediaStatus.EndOfMedia:
            return
        if self._player is None:
            return
        if self._play_when_ready and self._preview_starting_document == self._playback_document:
            self._start_player(self._player)
        elif self._pending_seek_ms is not None:
            position_ms = self._pending_seek_ms
            self._pending_seek_ms = None
            self._player.setPosition(position_ms)

    @Slot(QMediaPlayer.PlaybackState)
    def _playback_state_changed(self, state: QMediaPlayer.PlaybackState) -> None:
        is_playing = state == QMediaPlayer.PlaybackState.PlayingState
        if is_playing:
            self._preview_starting_document = None
            self._play_when_ready = False
        self.pause_button.setEnabled(is_playing)
        self.stop_button.setEnabled(state != QMediaPlayer.PlaybackState.StoppedState)
        self.playback_label.setText("Violinnoten werden abgespielt …" if is_playing else "Lokaler Violinklang")

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._closed = True
        self._clear_preview_audio()
        if self._render_worker is not None:
            worker = self._render_worker
            worker.wait()
            if worker.output_path is not None:
                worker.output_path.unlink(missing_ok=True)
            worker.deleteLater()
            self._render_worker = None
        super().closeEvent(event)

    @Slot()
    def _recreate_score(self) -> None:
        self._rebuild_document()
        if self.document is not None:
            self.status.setText(
                f"Partitur neu erstellt · {len(self.document.notes)} Noten · {len(self.document.measures)} Takte."
            )

    def _export(self, extension: str, file_filter: str, exporter, description: str) -> None:
        if self.document is None:
            return
        path, _selected_filter = QFileDialog.getSaveFileName(
            self,
            f"{description} speichern",
            str(Path.home() / f"{self.document.title}.{extension}"),
            file_filter,
        )
        if not path:
            return
        destination = Path(path)
        valid_suffixes = {".musicxml", ".xml"} if extension == "musicxml" else {f".{extension}"}
        if destination.suffix.lower() not in valid_suffixes:
            destination = destination.with_suffix(f".{extension}")
        try:
            exporter(self.document, destination)
        except (OSError, RuntimeError, ValueError) as exc:
            QMessageBox.critical(self, "Export fehlgeschlagen", str(exc))
            self.status.setText(f"Export fehlgeschlagen: {exc}")
            return
        self.last_exports[extension] = destination.resolve()
        self.status.setText(f"{description} gespeichert: {destination}")

    @Slot()
    def _save_musicxml(self) -> None:
        self._export("musicxml", "MusicXML (*.musicxml *.xml)", export_musicxml, "MusicXML")

    @Slot()
    def _save_midi(self) -> None:
        self._export("mid", "MIDI (*.mid)", export_midi, "MIDI")

    @Slot()
    def _save_pdf(self) -> None:
        self._export("pdf", "PDF (*.pdf)", export_pdf, "PDF-Partitur")
