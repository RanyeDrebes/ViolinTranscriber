"""Piano-roll editor backed by an independent immutable note-sequence model."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import QItemSelection, QItemSelectionModel, QPointF, QRectF, QSize, Qt, Signal, Slot
from PySide6.QtGui import QColor, QFont, QKeySequence, QPainter, QPen, QPolygonF, QShortcut
from PySide6.QtWidgets import (
    QComboBox,
    QCheckBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.audio.loader import AudioSummary
from app.detection.models import MelodyCandidate
from app.models.note_sequence import MIN_NOTE_LENGTH_SECONDS, NoteEvent, NoteSequence
from app.ui.design import EmptyState
from app.ui.editor_widgets import EditorHeader, Inspector, icon_button


class PianoRollWidget(QWidget):
    """Scrollable timeline with pitch rows, editable note blocks and a playhead."""

    note_selected = Signal(str)
    selection_changed = Signal(object)
    note_edit_requested = Signal(str, float, float, int)
    note_add_requested = Signal(float, int, float)
    seek_requested = Signal(int)

    LEFT = 58
    TOP = 34
    RIGHT = 24
    ROW_HEIGHT = 22
    PIXELS_PER_SECOND = 90.0
    SNAP_SECONDS = 0.1

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._sequence: NoteSequence | None = None
        self._selected_ids: set[str] = set()
        self._playhead_ms = 0
        self._minimum_midi = 60
        self._maximum_midi = 72
        self._pixels_per_second = self.PIXELS_PER_SECOND
        self._snap_seconds = self.SNAP_SECONDS
        self._default_note_length = 0.5
        self._drag_id: str | None = None
        self._drag_mode = "move"
        self._drag_origin = QPointF()
        self._drag_event: NoteEvent | None = None
        self._preview: tuple[float, float, int] | None = None
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt API
        duration = self._sequence.duration_seconds if self._sequence else 8.0
        width = round(self.LEFT + duration * self._pixels_per_second + self.RIGHT)
        rows = self._maximum_midi - self._minimum_midi + 1
        return super().sizeHint().expandedTo(QSize(width, self.TOP + rows * self.ROW_HEIGHT + 16))

    def set_zoom_factor(self, factor: float) -> None:
        self._pixels_per_second = max(20.0, min(500.0, self.PIXELS_PER_SECOND * factor))
        self.updateGeometry()
        self.setMinimumSize(self.sizeHint())
        self.update()

    def set_snap_seconds(self, seconds: float) -> None:
        self._snap_seconds = max(0.0, seconds)

    @property
    def pixels_per_second(self) -> float:
        return self._pixels_per_second

    def set_default_note_length(self, seconds: float) -> None:
        self._default_note_length = max(MIN_NOTE_LENGTH_SECONDS, seconds)

    def set_sequence(self, sequence: NoteSequence | None) -> None:
        self._sequence = sequence
        if sequence and sequence.events:
            low = min(event.midi_note for event in sequence.events)
            high = max(event.midi_note for event in sequence.events)
            self._minimum_midi = max(0, low - 5)
            self._maximum_midi = min(127, high + 5)
        else:
            self._minimum_midi, self._maximum_midi = 60, 72
        self._preview = None
        self.updateGeometry()
        self.setMinimumSize(self.sizeHint())
        self.update()

    def set_selected_ids(self, note_ids: set[str]) -> None:
        self._selected_ids = set(note_ids)
        self.update()

    def set_playhead(self, milliseconds: int) -> None:
        self._playhead_ms = max(0, milliseconds)
        self.update()

    def _time_from_x(self, x: float) -> float:
        if not self._sequence:
            return 0.0
        raw = (x - self.LEFT) / self._pixels_per_second
        snapped = round(raw / self._snap_seconds) * self._snap_seconds if self._snap_seconds else raw
        return max(0.0, min(self._sequence.duration_seconds, snapped))

    def _midi_from_y(self, y: float) -> int:
        row = self._maximum_midi - int((y - self.TOP) // self.ROW_HEIGHT)
        return max(self._minimum_midi, min(self._maximum_midi, row))

    def _note_rect(self, event: NoteEvent) -> QRectF:
        x = self.LEFT + event.start_seconds * self._pixels_per_second
        y = self.TOP + (self._maximum_midi - event.midi_note) * self.ROW_HEIGHT
        width = max(5.0, (event.end_seconds - event.start_seconds) * self._pixels_per_second)
        return QRectF(x, y + 2.0, width, self.ROW_HEIGHT - 4.0)

    def _hit_test(self, point: QPointF) -> NoteEvent | None:
        if not self._sequence or point.x() < self.LEFT - self.x() or point.y() < self.TOP - self.y():
            return None
        for event in reversed(self._sequence.events):
            if self._note_rect(event).contains(point):
                return event
        return None

    @staticmethod
    def _format_time(seconds: float) -> str:
        total = max(0, round(seconds))
        return f"{total // 60:02}:{total % 60:02}"

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        clip = event.rect()
        # The scroll area moves this widget. Keep the keys and ruler pinned
        # to its viewport while note coordinates stay on the original timeline.
        left, top = -self.x(), -self.y()
        painter = QPainter(self)
        painter.fillRect(clip, QColor("#14151d"))
        pitch_classes = {1, 3, 6, 8, 10}
        painter.setFont(QFont("Segoe UI", 9))
        for midi in range(self._minimum_midi, self._maximum_midi + 1):
            y = self.TOP + (self._maximum_midi - midi) * self.ROW_HEIGHT
            if y + self.ROW_HEIGHT < clip.top() or y > clip.bottom():
                continue
            row = QRectF(clip.left(), y, clip.width(), self.ROW_HEIGHT)
            is_black_key = midi % 12 in pitch_classes
            painter.fillRect(row, QColor("#181923" if is_black_key else "#20212c"))
            painter.setPen(QColor("#49465d" if midi % 12 == 0 else "#2b2c39"))
            painter.drawLine(clip.left(), y + self.ROW_HEIGHT - 1, clip.right(), y + self.ROW_HEIGHT - 1)
            key = QRectF(left, y, self.LEFT - (12 if is_black_key else 1), self.ROW_HEIGHT - 1)
            painter.fillRect(key, QColor("#111218" if is_black_key else "#343646"))
            painter.setPen(QColor("#cdbfff" if midi % 12 == 0 else "#d7d8e6"))
            painter.drawText(key.adjusted(7, 0, 0, 0), Qt.AlignmentFlag.AlignVCenter, _note_name(midi))

        painter.fillRect(QRectF(clip.left(), top, clip.width(), self.TOP), QColor("#171821"))
        painter.setClipRect(left + self.LEFT, top, self.width(), self.height())
        left_seconds = max(0, int((clip.left() - self.LEFT) / self._pixels_per_second))
        right_seconds = max(left_seconds + 1, int((clip.right() - self.LEFT) / self._pixels_per_second) + 2)
        duration = self._sequence.duration_seconds if self._sequence else float(right_seconds)
        for second in range(left_seconds, min(right_seconds, int(duration) + 2)):
            x = self.LEFT + second * self._pixels_per_second
            is_major = second % 5 == 0
            painter.setPen(QColor("#4a4b63" if is_major else "#343547"))
            painter.drawLine(int(x), top + self.TOP - (7 if is_major else 4), int(x), self.height())
            if is_major or self._pixels_per_second >= 60:
                painter.setPen(QColor("#e2ddff" if is_major else "#a5a6bb"))
                painter.drawText(QRectF(x + 3, top + 2, 60, self.TOP - 4), Qt.AlignmentFlag.AlignVCenter, self._format_time(second))

        painter.save()
        painter.setClipRect(left + self.LEFT, top + self.TOP, self.width(), self.height())
        grid_seconds = self._snap_seconds
        if grid_seconds > 0:
            grid_pixels = grid_seconds * self._pixels_per_second
            visible_grid_seconds = grid_seconds * max(1, int(12 / max(1.0, grid_pixels)))
            first_grid = max(0, int((clip.left() - self.LEFT) / self._pixels_per_second / visible_grid_seconds))
            last_grid = int((clip.right() - self.LEFT) / self._pixels_per_second / visible_grid_seconds) + 1
            painter.setPen(QColor("#292a37"))
            for grid_index in range(first_grid, last_grid):
                grid_time = grid_index * visible_grid_seconds
                if abs(grid_time - round(grid_time)) < 1e-6:
                    continue
                x = self.LEFT + grid_time * self._pixels_per_second
                painter.drawLine(int(x), self.TOP, int(x), self.height())

        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self._sequence:
            window = QRectF(clip)
            for note in self._sequence.events:
                start, end, midi = note.start_seconds, note.end_seconds, note.midi_note
                if note.note_id == self._drag_id and self._preview:
                    start, end, midi = self._preview
                if end < left_seconds or start > right_seconds:
                    continue
                rect = self._note_rect(note) if self._preview is None or note.note_id != self._drag_id else QRectF(
                    self.LEFT + start * self._pixels_per_second,
                    self.TOP + (self._maximum_midi - midi) * self.ROW_HEIGHT + 2,
                    max(5, (end - start) * self._pixels_per_second),
                    self.ROW_HEIGHT - 4,
                )
                if not rect.intersects(window):
                    continue
                selected = note.note_id in self._selected_ids
                fill = "#ffc278" if selected else "#62dfc0" if note.is_manual else "#b8a1ff"
                painter.setPen(QPen(QColor("#fff0da"), 1.5) if selected else Qt.PenStyle.NoPen)
                painter.setBrush(QColor(fill))
                painter.drawRoundedRect(rect, 4, 4)
                if rect.width() > 38:
                    painter.setPen(QColor("#1a1230"))
                    painter.drawText(
                        rect.adjusted(5, 0, -3, 0),
                        Qt.AlignmentFlag.AlignVCenter,
                        _note_name(midi),
                    )

        painter.restore()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        playhead_x = self.LEFT + self._playhead_ms / 1000.0 * self._pixels_per_second
        painter.setPen(QPen(QColor("#ffc278"), 1.5))
        painter.drawLine(int(playhead_x), 0, int(playhead_x), self.height())
        painter.setBrush(QColor("#ffc278"))
        painter.drawPolygon(QPolygonF([
            QPointF(playhead_x - 5, top + 1), QPointF(playhead_x + 5, top + 1), QPointF(playhead_x, top + 8),
        ]))
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return
        point = event.position()
        if point.x() < self.LEFT - self.x():
            return
        note = self._hit_test(point)
        if note is None:
            position = self._time_from_x(point.x())
            self._playhead_ms = round(position * 1000)
            self.seek_requested.emit(self._playhead_ms)
            self.update()
            self._drag_id = None
            return
        modifiers = event.modifiers() if hasattr(event, "modifiers") else Qt.KeyboardModifier.NoModifier
        if modifiers & Qt.KeyboardModifier.ControlModifier:
            if note.note_id in self._selected_ids:
                self._selected_ids.remove(note.note_id)
            else:
                self._selected_ids.add(note.note_id)
                self._selection_anchor_id = note.note_id
            self._emit_selection()
            self._drag_id = None
            self.update()
            return
        if modifiers & Qt.KeyboardModifier.ShiftModifier and self._sequence:
            ordered_ids = [item.note_id for item in self._sequence.events]
            anchor_id = getattr(self, "_selection_anchor_id", None)
            if anchor_id in ordered_ids:
                first = ordered_ids.index(anchor_id)
                last = ordered_ids.index(note.note_id)
                self._selected_ids = set(ordered_ids[min(first, last) : max(first, last) + 1])
            else:
                self._selected_ids = {note.note_id}
            self._emit_selection()
            self._drag_id = None
            self.update()
            return
        self._selected_ids = {note.note_id}
        self._selection_anchor_id = note.note_id
        self._emit_selection()
        self._drag_id = note.note_id
        self._drag_event = note
        self._drag_origin = point
        rect = self._note_rect(note)
        edge = min(8.0, rect.width() * 0.25)
        if point.x() - rect.left() <= edge:
            self._drag_mode = "resize_start"
        elif rect.right() - point.x() <= edge:
            self._drag_mode = "resize_end"
        else:
            self._drag_mode = "move"
        self._preview = (note.start_seconds, note.end_seconds, note.midi_note)
        self.update()

    def _emit_selection(self) -> None:
        self.selection_changed.emit(set(self._selected_ids))
        if len(self._selected_ids) == 1:
            self.note_selected.emit(next(iter(self._selected_ids)))

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self._drag_id or not self._drag_event or not self._sequence:
            return
        delta = event.position().x() - self._drag_origin.x()
        delta_seconds = delta / self._pixels_per_second
        if self._snap_seconds:
            delta_seconds = round(delta_seconds / self._snap_seconds) * self._snap_seconds
        original = self._drag_event
        if self._drag_mode == "move":
            start = original.start_seconds + delta_seconds
            if self._snap_seconds:
                start = round(start / self._snap_seconds) * self._snap_seconds
            start = min(max(0.0, start), self._sequence.duration_seconds - original.duration_seconds)
            end = start + original.duration_seconds
            semitones = round((self._drag_origin.y() - event.position().y()) / self.ROW_HEIGHT)
            midi = max(0, min(127, original.midi_note + semitones))
        elif self._drag_mode == "resize_start":
            start = original.start_seconds + delta_seconds
            if self._snap_seconds:
                start = round(start / self._snap_seconds) * self._snap_seconds
            start = min(max(0.0, start), original.end_seconds - MIN_NOTE_LENGTH_SECONDS)
            end, midi = original.end_seconds, original.midi_note
        else:
            start = original.start_seconds
            end = original.end_seconds + delta_seconds
            if self._snap_seconds:
                end = round(end / self._snap_seconds) * self._snap_seconds
            end = min(
                self._sequence.duration_seconds,
                max(original.start_seconds + MIN_NOTE_LENGTH_SECONDS, end),
            )
            midi = original.midi_note
        self._preview = (start, end, midi)
        self.update()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        del event
        if self._drag_id and self._drag_event and self._preview:
            start, end, midi = self._preview
            original = self._drag_event
            if (
                abs(start - original.start_seconds) > 1e-6
                or abs(end - original.end_seconds) > 1e-6
                or midi != original.midi_note
            ):
                self.note_edit_requested.emit(self._drag_id, start, end, midi)
        self._drag_id = None
        self._drag_event = None
        self._preview = None
        self.update()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if (
            event.button() == Qt.MouseButton.LeftButton
            and event.position().y() >= self.TOP - self.y()
            and event.position().x() >= self.LEFT - self.x()
            and self._hit_test(event.position()) is None
        ):
            start = self._time_from_x(event.position().x())
            midi = self._midi_from_y(event.position().y())
            self.note_add_requested.emit(start, midi, self._default_note_length)
        else:
            super().mouseDoubleClickEvent(event)


def _note_name(midi_note: int) -> str:
    names = ("C", "Cis", "D", "Dis", "E", "F", "Fis", "G", "Gis", "A", "B", "H")
    return f"{names[midi_note % 12]}{midi_note // 12 - 1}"


class NoteEditorPage(QWidget):
    detect_requested = Signal()
    play_requested = Signal(int)
    play_note_requested = Signal(int, int)
    pause_requested = Signal()
    stop_requested = Signal()
    seek_requested = Signal(int)
    sequence_changed = Signal(object)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sequence: NoteSequence | None = None
        self._active_audio_path: Path | None = None
        self._active_audio_duration = 0.0
        self._selected_ids: set[str] = set()
        self._playhead_ms = 0
        self._is_playing = False
        self._undo_stack: list[NoteSequence] = []
        self._redo_stack: list[NoteSequence] = []
        self._note_clipboard: tuple[NoteEvent, ...] = ()
        self._paste_cursor_seconds: float | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        header = EditorHeader("Noteneditor", "Melodie anhören und einzelne Noten bearbeiten.")
        self.source_label = header.source
        help_button = QPushButton("Bedienung")
        help_button.clicked.connect(self._show_help)
        header.addWidget(help_button)
        root.addLayout(header)

        self.workspace = QStackedWidget()
        empty = EmptyState(
            "music", "Melodielinie auswählen",
            "Wähle in der Notenerkennung eine Melodielinie und öffne sie im Editor.",
            "Zur Notenerkennung",
        )
        empty.action.clicked.connect(self.detect_requested)
        self.workspace.addWidget(empty)
        editing = QWidget()
        self.workspace.addWidget(editing)
        root.addWidget(self.workspace, 1)
        layout = QVBoxLayout(editing)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(12)

        actions = QHBoxLayout()
        actions.setSpacing(6)
        self.undo_button = icon_button("undo", "Rückgängig · Strg+Z")
        self.undo_button.clicked.connect(self._undo)
        self.redo_button = icon_button("redo", "Wiederholen · Strg+Y")
        self.redo_button.clicked.connect(self._redo)
        actions.addWidget(self.undo_button)
        actions.addWidget(self.redo_button)
        actions.addSpacing(6)
        self.copy_button = icon_button("copy", "Auswahl kopieren · Strg+C")
        self.copy_button.clicked.connect(self._copy_selected_notes)
        self.paste_button = icon_button("paste", "Noten am Einfügecursor einsetzen · Strg+V")
        self.paste_button.clicked.connect(self._paste_copied_notes)
        self.delete_button = icon_button("trash", "Auswahl löschen · Entf")
        self.delete_button.clicked.connect(self._delete_selected)
        actions.addWidget(self.copy_button)
        actions.addWidget(self.paste_button)
        actions.addWidget(self.delete_button)
        actions.addSpacing(6)
        self.split_button = icon_button("scissors", "Note am Abspielkopf teilen")
        self.split_button.setText("Teilen")
        self.split_button.clicked.connect(self._split_selected)
        actions.addWidget(self.split_button)
        self.merge_button = QPushButton("Verbinden")
        self.merge_button.setToolTip("Ausgewählte Noten zu einer Note verbinden.")
        self.merge_button.clicked.connect(self._merge_selected)
        actions.addWidget(self.merge_button)
        actions.addStretch(1)
        actions.addWidget(QLabel("Länge"))
        self.note_length_control = self._time_control()
        self.note_length_control.setRange(MIN_NOTE_LENGTH_SECONDS, 10.0)
        self.note_length_control.setValue(0.5)
        self.note_length_control.setToolTip("Dauer neuer Noten ohne Auswahl.")
        actions.addWidget(self.note_length_control)
        self.add_button = icon_button("plus", "Note am Abspielkopf einfügen", primary=True)
        self.add_button.setText("Note")
        self.add_button.clicked.connect(self._add_at_playhead)
        actions.addWidget(self.add_button)
        layout.addLayout(actions)

        content = QHBoxLayout()
        content.setSpacing(12)
        layout.addLayout(content, 1)
        self.views = QTabWidget()
        content.addWidget(self.views, 1)
        settings = QWidget()
        view_tools = QHBoxLayout(settings)
        view_tools.setContentsMargins(0, 0, 0, 4)
        view_tools.addWidget(QLabel("Raster"))
        self.grid_select = QComboBox()
        self.grid_select.setToolTip("Raster für Ziehen und Quantisierung; Frei schaltet das Einrasten aus.")
        for label, seconds in (
            ("Frei", 0.0),
            ("0,05 s", 0.05),
            ("0,1 s", 0.1),
            ("0,25 s", 0.25),
            ("0,5 s", 0.5),
            ("1 s", 1.0),
        ):
            self.grid_select.addItem(label, seconds)
        self.grid_select.setCurrentIndex(self.grid_select.findData(0.1))
        self.grid_select.currentIndexChanged.connect(self._set_grid)
        view_tools.addWidget(self.grid_select)
        view_tools.addWidget(QLabel("Zoom"))
        self.zoom_select = QComboBox()
        self.zoom_select.setToolTip("Horizontale Vergrößerung der Timeline.")
        for label, factor in (("50%", 0.5), ("75%", 0.75), ("100%", 1.0), ("150%", 1.5), ("200%", 2.0), ("300%", 3.0)):
            self.zoom_select.addItem(label, factor)
        self.zoom_select.setCurrentIndex(self.zoom_select.findData(1.0))
        self.zoom_select.currentIndexChanged.connect(self._set_zoom)
        view_tools.addWidget(self.zoom_select)
        self.views.setCornerWidget(settings)
        self.roll_scroll = QScrollArea()
        self.roll_scroll.setWidgetResizable(True)
        self.roll_scroll.setMinimumHeight(145)
        self.roll = PianoRollWidget()
        self.note_length_control.valueChanged.connect(self.roll.set_default_note_length)
        self.roll.set_default_note_length(self.note_length_control.value())
        self.roll.set_snap_seconds(float(self.grid_select.currentData()))
        self.roll_scroll.setWidget(self.roll)
        self.roll_scroll.horizontalScrollBar().valueChanged.connect(lambda: self.roll.update())
        self.roll_scroll.verticalScrollBar().valueChanged.connect(lambda: self.roll.update())
        self.views.addTab(self.roll_scroll, "Pianorolle")

        self.note_table = QTableWidget(0, 6)
        self.note_table.setHorizontalHeaderLabels(("Start", "Ende", "Länge", "Note", "MIDI", "Herkunft / Sicherheit"))
        self.note_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.note_table.setSelectionMode(QTableWidget.SelectionMode.ExtendedSelection)
        self.note_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.note_table.setAlternatingRowColors(True)
        self.note_table.setShowGrid(False)
        self.note_table.verticalHeader().hide()
        self.note_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.note_table.horizontalHeader().setMinimumSectionSize(65)
        self.note_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self.note_table.itemSelectionChanged.connect(self._table_selection_changed)
        self.views.addTab(self.note_table, "Liste")

        inspector = Inspector("Auswahl")
        self.selection_heading = inspector.heading
        content.addWidget(inspector)
        self.pitch_spin = QSpinBox()
        self.pitch_spin.setRange(0, 127)
        self.pitch_spin.setSuffix(" MIDI")
        self.start_spin = self._time_control()
        self.end_spin = self._time_control()
        inspector.field("Tonhöhe", self.pitch_spin)
        inspector.field("Start", self.start_spin)
        inspector.field("Ende", self.end_spin)
        edit_row = QHBoxLayout()
        self.play_note_button = icon_button("volume", "Ausgewählte Note im Audio anhören")
        self.play_note_button.clicked.connect(self._play_selected)
        edit_row.addWidget(self.play_note_button)
        self.apply_button = QPushButton("Übernehmen")
        self.apply_button.clicked.connect(self._apply_fields)
        edit_row.addWidget(self.apply_button, 1)
        inspector.body.addLayout(edit_row)
        inspector.body.addSpacing(6)
        transpose_title = QLabel("Transponieren")
        transpose_title.setObjectName("sectionTitle")
        inspector.body.addWidget(transpose_title)
        self.transpose_down_button = icon_button("minus", "Einen Halbton tiefer")
        self.transpose_up_button = icon_button("plus", "Einen Halbton höher")
        self.transpose_octave_down_button = icon_button("minus", "Eine Oktave tiefer")
        self.transpose_octave_up_button = icon_button("plus", "Eine Oktave höher")
        for label, half_steps, down, up in (
            ("Halbton", 1, self.transpose_down_button, self.transpose_up_button),
            ("Oktave", 12, self.transpose_octave_down_button, self.transpose_octave_up_button),
        ):
            row = QHBoxLayout()
            row.addWidget(QLabel(label), 1)
            down.clicked.connect(lambda _checked=False, n=half_steps: self._transpose_selected(-n))
            up.clicked.connect(lambda _checked=False, n=half_steps: self._transpose_selected(n))
            row.addWidget(down)
            row.addWidget(up)
            inspector.body.addLayout(row)
        inspector.body.addStretch()
        self.quantize_button = QPushButton("Quantisieren")
        self.quantize_button.setToolTip("Start und Ende der Auswahl auf das aktive Zeitraster runden.")
        self.quantize_button.clicked.connect(self._quantize_selected)
        self.legato_button = QPushButton("Legato")
        self.legato_button.setToolTip("Ausgewählte Note bis zum Beginn der nächsten Note verlängern.")
        self.legato_button.clicked.connect(self._legato_selected)
        articulation = QHBoxLayout()
        articulation.addWidget(self.quantize_button)
        articulation.addWidget(self.legato_button)
        inspector.body.addLayout(articulation)

        player = QFrame()
        player.setObjectName("panel")
        player_row = QHBoxLayout(player)
        player_row.setContentsMargins(10, 9, 14, 9)
        self.transport_play_button = icon_button("play", "Ab Abspielkopf wiedergeben", primary=True)
        self.transport_play_button.clicked.connect(self._play_from_playhead)
        player_row.addWidget(self.transport_play_button)
        self.transport_pause_button = icon_button("pause", "Pause")
        self.transport_pause_button.clicked.connect(self.pause_requested)
        player_row.addWidget(self.transport_pause_button)
        self.transport_stop_button = icon_button("stop", "Stopp")
        self.transport_stop_button.clicked.connect(self.stop_requested)
        player_row.addWidget(self.transport_stop_button)
        self.player_position_label = QLabel("00:00.000")
        self.player_position_label.setObjectName("time")
        self.player_position_label.setMinimumWidth(75)
        player_row.addWidget(self.player_position_label)
        self.player_slider = QSlider(Qt.Orientation.Horizontal)
        self.player_slider.setRange(0, 1000)
        self.player_slider.sliderMoved.connect(self._preview_slider_position)
        self.player_slider.sliderReleased.connect(self._seek_from_slider)
        player_row.addWidget(self.player_slider, 1)
        self.player_duration_label = QLabel("00:00.000")
        self.player_duration_label.setObjectName("time")
        self.player_duration_label.setMinimumWidth(75)
        player_row.addWidget(self.player_duration_label)
        self.preview_on_select = QCheckBox("Auswahl vorhören")
        self.preview_on_select.setChecked(True)
        self.preview_on_select.setToolTip("Beim Anklicken den Audioabschnitt der einzelnen Note abspielen.")
        player_row.addWidget(self.preview_on_select)
        layout.addWidget(player)
        self.status = QLabel()
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        self.roll.selection_changed.connect(self._select_ids_from_roll)
        self.roll.note_edit_requested.connect(self._edit_from_roll)
        self.roll.note_add_requested.connect(self._add_note)
        self.roll.seek_requested.connect(self._seek_from_roll)
        self._install_shortcuts()
        self._set_action_states()

    def _show_help(self) -> None:
        QMessageBox.information(
            self,
            "Noteneditor bedienen",
            "Ziehe eine Note, um sie zu verschieben. Ziehe am Rand, um die Länge zu ändern. "
            "Ein Klick auf eine freie Stelle setzt den Abspielkopf. Ein Doppelklick fügt eine Note ein.\n\n"
            "Strg+Klick wählt einzelne Noten, Umschalt+Klick einen Bereich. "
            "Strg+A wählt alle Noten, Strg+C kopiert, Strg+V fügt ein und Entf löscht. "
            "Strg+Z macht eine Änderung rückgängig, Strg+Y wiederholt sie.\n\n"
            "Raster steuert das Einrasten und die Quantisierung. Zoom ändert die Zeitachse. "
            "Du kannst Start und Ende auf eine Millisekunde genau eingeben.\n\n"
            "Violett zeigt erkannte Noten, Mint manuelle Änderungen und Gold die Auswahl.",
        )

    @staticmethod
    def _time_control() -> QDoubleSpinBox:
        control = QDoubleSpinBox()
        control.setRange(0.0, 86_400.0)
        control.setDecimals(3)
        control.setSingleStep(0.05)
        control.setSuffix(" s")
        return control

    def load_candidate(self, summary: AudioSummary, candidate: MelodyCandidate) -> None:
        self.sequence = NoteSequence.from_candidate(
            summary.path,
            summary.sample_rate,
            summary.duration_seconds,
            candidate,
        )
        self._active_audio_path = summary.path
        self._active_audio_duration = summary.duration_seconds
        self._undo_stack.clear()
        self._redo_stack.clear()
        self._note_clipboard = ()
        self._paste_cursor_seconds = None
        self._selected_ids.clear()
        self._playhead_ms = 0
        self.player_slider.setValue(0)
        self.player_position_label.setText("00:00.000")
        self.player_duration_label.setText(self._format_milliseconds(round(summary.duration_seconds * 1000)))
        self.source_label.setText(f"{summary.path.name} · Kandidat: {candidate.label} · {len(candidate.notes)} erkannte Noten")
        self._refresh()
        self.status.setText("Doppelklick fügt eine Note ein. Ziehe an den Rändern, um ihre Länge zu ändern.")
        self.sequence_changed.emit(self.sequence)

    @Slot(object)
    def set_sequence(self, sequence: NoteSequence | None) -> None:
        """Apply a sequence edit originating in another page of the workflow."""
        if sequence is None:
            self.sequence = None
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._selected_ids.clear()
            self._refresh()
            self.status.setText("Öffne eine Melodielinie aus der Notenerkennung.")
            self.sequence_changed.emit(None)
            return
        if self.sequence is not None and self.sequence != sequence:
            self._push_history(self.sequence)
        self.sequence = sequence
        self._selected_ids.intersection_update(event.note_id for event in sequence.events)
        self._refresh()
        self.status.setText(f"Notenfolge aktualisiert · Revision {sequence.revision}")

    def _push_history(self, sequence: NoteSequence) -> None:
        self._undo_stack.append(sequence)
        if len(self._undo_stack) > 100:
            del self._undo_stack[0]
        self._redo_stack.clear()

    def _restore_history(self, sequence: NoteSequence, message: str) -> None:
        if self.sequence is None:
            return
        restored = replace(sequence, revision=self.sequence.revision + 1)
        self.sequence = restored
        self._selected_ids.intersection_update(event.note_id for event in restored.events)
        self._refresh()
        self.sequence_changed.emit(restored)
        self.status.setText(f"{message} · Revision {restored.revision}")

    def _undo(self) -> None:
        if self.sequence is None or not self._undo_stack:
            return
        self._redo_stack.append(self.sequence)
        self._restore_history(self._undo_stack.pop(), "Rückgängig")

    def _redo(self) -> None:
        if self.sequence is None or not self._redo_stack:
            return
        self._undo_stack.append(self.sequence)
        self._restore_history(self._redo_stack.pop(), "Wiederholt")

    def _select_all(self) -> None:
        if not self.sequence:
            return
        self._selected_ids = {event.note_id for event in self.sequence.events}
        self._select_rows_by_ids(self._selected_ids)
        self.roll.set_selected_ids(self._selected_ids)
        self._set_action_states()

    def _install_shortcuts(self) -> None:
        shortcuts = (
            (QKeySequence.StandardKey.Undo, self._undo),
            (QKeySequence("Ctrl+Y"), self._redo),
            (QKeySequence("Ctrl+Shift+Z"), self._redo),
            (QKeySequence("Ctrl+A"), self._select_all),
            (QKeySequence.StandardKey.Copy, self._copy_selected_notes),
            (QKeySequence.StandardKey.Paste, self._paste_copied_notes),
            (QKeySequence("Delete"), self._delete_selected),
        )
        self._shortcuts: list[QShortcut] = []
        for key_sequence, callback in shortcuts:
            shortcut = QShortcut(key_sequence, self)
            shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
            shortcut.activated.connect(callback)
            self._shortcuts.append(shortcut)

    def _set_grid(self, _index: int) -> None:
        if hasattr(self, "roll"):
            self.roll.set_snap_seconds(float(self.grid_select.currentData() or 0.0))

    def _set_zoom(self, _index: int) -> None:
        if not hasattr(self, "roll"):
            return
        horizontal = self.roll_scroll.horizontalScrollBar()
        viewport_width = self.roll_scroll.viewport().width()
        old_scale = self.roll.pixels_per_second
        center_seconds = max(0.0, (horizontal.value() + viewport_width / 2 - self.roll.LEFT) / old_scale)
        self.roll.set_zoom_factor(float(self.zoom_select.currentData() or 1.0))
        horizontal.setValue(
            max(0, round(self.roll.LEFT + center_seconds * self.roll.pixels_per_second - viewport_width / 2))
        )

    @Slot(object)
    def set_audio(self, summary: AudioSummary) -> None:
        self._active_audio_path = summary.path
        self._active_audio_duration = summary.duration_seconds
        self.player_duration_label.setText(self._format_milliseconds(round(summary.duration_seconds * 1000)))
        self._set_audio_match_state()

    @Slot(int)
    def set_playhead(self, milliseconds: int) -> None:
        duration_ms = round(self._active_audio_duration * 1000)
        self._playhead_ms = max(0, min(milliseconds, duration_ms)) if duration_ms else max(0, milliseconds)
        self.player_position_label.setText(self._format_milliseconds(self._playhead_ms))
        if not self.player_slider.isSliderDown() and duration_ms > 0:
            self.player_slider.setValue(round(self._playhead_ms / duration_ms * 1000))
        self.roll.set_playhead(self._playhead_ms)

    def _seek_from_roll(self, milliseconds: int) -> None:
        self._playhead_ms = max(0, milliseconds)
        self._paste_cursor_seconds = self._playhead_ms / 1000.0
        self.seek_requested.emit(self._playhead_ms)

    def _copy_selected_notes(self, *_args) -> None:
        if self.sequence is None or not self._selected_ids:
            self.status.setText("Wähle mindestens eine Note zum Kopieren aus.")
            return
        self._note_clipboard = tuple(
            event for event in self.sequence.events if event.note_id in self._selected_ids
        )
        self._paste_cursor_seconds = max(event.end_seconds for event in self._note_clipboard)
        self._set_action_states()
        self.status.setText(
            f"{len(self._note_clipboard)} Note(n) kopiert · Einfügen startet am Ende der Auswahl."
        )

    def _paste_copied_notes(self, *_args) -> None:
        if self.sequence is None or not self._note_clipboard:
            self.status.setText("Kopiere zuerst mindestens eine Note.")
            return
        start = self._paste_cursor_seconds
        if start is None:
            start = self._playhead_ms / 1000.0
        previous = self.sequence
        try:
            updated = previous.paste_events(self._note_clipboard, start)
        except ValueError as exc:
            self.status.setText(f"Notengruppe konnte dort nicht eingefügt werden: {exc}")
            return
        previous_ids = {event.note_id for event in previous.events}
        pasted = tuple(event for event in updated.events if event.note_id not in previous_ids)
        shifted = self._count_shifted_notes(previous, updated)
        self._paste_cursor_seconds = max(event.end_seconds for event in pasted)
        self._commit(updated, {event.note_id for event in pasted})
        self.status.setText(
            f"{len(pasted)} Note(n) bei {start:.3f} s eingefügt. "
            + (f"{shifted} spätere Note(n) verschoben." if shifted else "")
        )

    def set_playing(self, playing: bool) -> None:
        self._is_playing = playing
        self._set_action_states()

    def _set_audio_match_state(self) -> None:
        if not self.sequence:
            self._set_action_states()
            return
        matches = self.sequence.source_path == self._active_audio_path
        self._set_action_states()
        if matches:
            self.source_label.setText(
                f"{self.sequence.source_path.name} · {len(self.sequence.events)} Noten · Revision {self.sequence.revision}"
            )
        else:
            self.status.setText("Der Player hat einen anderen Stem aktiv. Wähle die passende Vergleichsspur zum Abspielen.")

    def _refresh(self) -> None:
        self.roll.set_sequence(self.sequence)
        self.roll.set_selected_ids(self._selected_ids)
        self.roll.set_playhead(self._playhead_ms)
        self.note_table.blockSignals(True)
        self.note_table.setRowCount(len(self.sequence.events) if self.sequence else 0)
        if self.sequence:
            for row, note in enumerate(self.sequence.events):
                certainty = "Manuell" if note.is_manual else f"Erkannt · {note.confidence:.0%}"
                values = (
                    f"{note.start_seconds:.3f}",
                    f"{note.end_seconds:.3f}",
                    f"{note.duration_seconds:.3f}",
                    note.note_name,
                    str(note.midi_note),
                    certainty,
                )
                item = QTableWidgetItem(values[0])
                item.setData(Qt.ItemDataRole.UserRole, note.note_id)
                self.note_table.setItem(row, 0, item)
                for column, value in enumerate(values[1:], start=1):
                    self.note_table.setItem(row, column, QTableWidgetItem(value))
        self.note_table.blockSignals(False)
        self._select_rows_by_ids(self._selected_ids)
        self._load_selected_fields()
        self.workspace.setCurrentIndex(1 if self.sequence else 0)
        self.source_label.setText(
            f"{self.sequence.source_path.name} · {len(self.sequence.events)} Noten · Revision {self.sequence.revision}"
            if self.sequence else "Melodie anhören und einzelne Noten bearbeiten."
        )

    def _select_rows_by_ids(self, note_ids: set[str]) -> None:
        self.note_table.blockSignals(True)
        selection = QItemSelection()
        if self.sequence:
            for row, note in enumerate(self.sequence.events):
                if note.note_id in note_ids:
                    index = self.note_table.model().index(row, 0)
                    selection.select(index, index)
        flags = QItemSelectionModel.SelectionFlag
        self.note_table.selectionModel().select(selection, flags.ClearAndSelect | flags.Rows)
        self.note_table.blockSignals(False)

    def _set_action_states(self) -> None:
        has_sequence = self.sequence is not None
        audio_matches = bool(
            self.sequence and self.sequence.source_path == self._active_audio_path
        )
        self.add_button.setEnabled(has_sequence)
        self.transport_play_button.setEnabled(audio_matches)
        self.transport_pause_button.setEnabled(audio_matches and self._is_playing)
        self.transport_stop_button.setEnabled(audio_matches)
        self.player_slider.setEnabled(audio_matches)
        has_selection = bool(self._selected_ids)
        if self.sequence and len(self._selected_ids) == 1:
            note = self.sequence.get(next(iter(self._selected_ids)))
            self.selection_heading.setText(f"{note.note_name}  ·  {note.duration_seconds:.3f} s")
        else:
            self.selection_heading.setText(f"{len(self._selected_ids)} Noten" if has_selection else "Auswahl")
        self.delete_button.setEnabled(has_selection)
        self.copy_button.setEnabled(has_selection)
        self.paste_button.setEnabled(has_sequence and bool(self._note_clipboard))
        self.split_button.setEnabled(len(self._selected_ids) == 1)
        self.merge_button.setEnabled(len(self._selected_ids) > 1)
        self.apply_button.setEnabled(len(self._selected_ids) == 1)
        self.pitch_spin.setEnabled(len(self._selected_ids) == 1)
        self.start_spin.setEnabled(len(self._selected_ids) == 1)
        self.end_spin.setEnabled(len(self._selected_ids) == 1)
        self.play_note_button.setEnabled(audio_matches and len(self._selected_ids) == 1)
        self.undo_button.setEnabled(bool(self._undo_stack))
        self.redo_button.setEnabled(bool(self._redo_stack))
        self.transpose_down_button.setEnabled(has_selection)
        self.transpose_up_button.setEnabled(has_selection)
        self.transpose_octave_down_button.setEnabled(has_selection)
        self.transpose_octave_up_button.setEnabled(has_selection)
        self.quantize_button.setEnabled(has_selection)
        self.legato_button.setEnabled(len(self._selected_ids) == 1)

    def _load_selected_fields(self) -> None:
        if not self.sequence or len(self._selected_ids) != 1:
            self._set_action_states()
            return
        note = self.sequence.get(next(iter(self._selected_ids)))
        self.pitch_spin.setValue(note.midi_note)
        self.start_spin.setMaximum(self.sequence.duration_seconds)
        self.end_spin.setMaximum(self.sequence.duration_seconds)
        self.start_spin.setValue(note.start_seconds)
        self.end_spin.setValue(note.end_seconds)
        self._set_action_states()

    @Slot(str)
    def _select_from_roll(self, note_id: str) -> None:
        self._select_ids_from_roll({note_id})

    @Slot(object)
    def _select_ids_from_roll(self, note_ids: set[str]) -> None:
        self._selected_ids = set(note_ids)
        self._select_rows_by_ids(self._selected_ids)
        self.roll.set_selected_ids(self._selected_ids)
        self._load_selected_fields()
        if self.preview_on_select.isChecked() and len(self._selected_ids) == 1:
            self._play_selected()

    @Slot()
    def _table_selection_changed(self) -> None:
        self._selected_ids = {
            self.note_table.item(index.row(), 0).data(Qt.ItemDataRole.UserRole)
            for index in self.note_table.selectionModel().selectedRows()
            if self.note_table.item(index.row(), 0) is not None
        }
        self.roll.set_selected_ids(self._selected_ids)
        self._load_selected_fields()
        if self.preview_on_select.isChecked() and len(self._selected_ids) == 1:
            self._play_selected()

    def _commit(self, updated: NoteSequence, selected_ids: set[str] | None = None) -> None:
        if self.sequence is not None and updated == self.sequence:
            return
        if self.sequence is not None:
            self._push_history(self.sequence)
        self.sequence = updated
        self._selected_ids = set(selected_ids or ())
        self._refresh()
        self.sequence_changed.emit(updated)
        self.status.setText(f"Änderung übernommen · Revision {updated.revision}")

    @staticmethod
    def _count_shifted_notes(before: NoteSequence, after: NoteSequence) -> int:
        after_by_id = {event.note_id: event for event in after.events}
        return sum(
            event.note_id in after_by_id
            and abs(event.start_seconds - after_by_id[event.note_id].start_seconds) > 1e-9
            for event in before.events
        )

    def _transpose_selected(self, semitones: int) -> None:
        if not self.sequence or not self._selected_ids:
            return
        try:
            updated = self.sequence.transpose_notes(self._selected_ids, semitones)
            self._commit(updated, self._selected_ids)
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def _quantize_selected(self) -> None:
        if not self.sequence or not self._selected_ids:
            return
        grid_seconds = float(self.grid_select.currentData() or 0.0)
        if grid_seconds <= 0:
            self.status.setText("Wähle zuerst ein Zeitraster aus.")
            return
        try:
            updated = self.sequence.quantize_notes(self._selected_ids, grid_seconds)
            self._commit(updated, self._selected_ids)
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def _legato_selected(self) -> None:
        if not self.sequence or len(self._selected_ids) != 1:
            return
        note_id = next(iter(self._selected_ids))
        try:
            self._commit(self.sequence.legato_note(note_id), {note_id})
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    @Slot(str, float, float, int)
    def _edit_from_roll(self, note_id: str, start: float, end: float, midi_note: int) -> None:
        if not self.sequence:
            return
        previous = self.sequence
        try:
            self._commit(
                previous.update_note(
                    note_id,
                    midi_note=midi_note,
                    start_seconds=start,
                    end_seconds=end,
                ),
                {note_id},
            )
            updated = self.sequence
            shifted = self._count_shifted_notes(previous, updated)
            if shifted:
                self.status.setText(f"Note verlängert · {shifted} spätere Note(n) verschoben.")
        except (ValueError, KeyError) as exc:
            self.roll.update()
            self.status.setText(str(exc))

    @Slot(float, int, float)
    def _add_note(self, start: float, midi_note: int, length: float) -> None:
        if not self.sequence:
            return
        previous = self.sequence
        try:
            updated = previous.add_note(midi_note, start, length)
            previous_ids = {item.note_id for item in previous.events}
            new_id = next(event.note_id for event in updated.events if event.note_id not in previous_ids)
            self._commit(updated, {new_id})
            shifted = self._count_shifted_notes(previous, updated)
            if shifted:
                self.status.setText(f"Note eingefügt · {shifted} spätere Note(n) verschoben.")
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def _add_at_playhead(self) -> None:
        if not self.sequence:
            return
        selected = self.sequence.get(next(iter(self._selected_ids))) if len(self._selected_ids) == 1 else None
        midi_note = selected.midi_note if selected else 69
        length = selected.duration_seconds if selected else self.note_length_control.value()
        self._add_note(self._playhead_ms / 1000.0, midi_note, length)

    def _delete_selected(self) -> None:
        if self.sequence and self._selected_ids:
            self._commit(self.sequence.delete_notes(self._selected_ids))

    def _split_selected(self) -> None:
        if not self.sequence or len(self._selected_ids) != 1:
            return
        note_id = next(iter(self._selected_ids))
        try:
            updated = self.sequence.split_note(note_id, self._playhead_ms / 1000.0)
            ids = {event.note_id for event in updated.events if event.note_id not in {item.note_id for item in self.sequence.events}}
            ids.add(note_id)
            self._commit(updated, ids)
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def _merge_selected(self) -> None:
        if not self.sequence:
            return
        try:
            first = min((self.sequence.get(note_id) for note_id in self._selected_ids), key=lambda note: note.start_seconds)
            updated = self.sequence.merge_notes(self._selected_ids)
            self._commit(updated, {first.note_id})
        except (ValueError, KeyError) as exc:
            self.status.setText(str(exc))

    def _apply_fields(self) -> None:
        if not self.sequence or len(self._selected_ids) != 1:
            return
        note_id = next(iter(self._selected_ids))
        try:
            self._commit(
                self.sequence.update_note(
                    note_id,
                    midi_note=self.pitch_spin.value(),
                    start_seconds=self.start_spin.value(),
                    end_seconds=self.end_spin.value(),
                ),
                {note_id},
            )
        except (ValueError, KeyError) as exc:
            QMessageBox.warning(self, "Notenwerte prüfen", str(exc))

    def _play_selected(self) -> None:
        if not self.sequence or len(self._selected_ids) != 1:
            return
        if self.sequence.source_path != self._active_audio_path:
            self.status.setText("Wähle zuerst im Audioimport den Stem dieser Notenfolge aus.")
            return
        note = self.sequence.get(next(iter(self._selected_ids)))
        self.play_note_requested.emit(
            round(note.start_seconds * 1000),
            round(note.end_seconds * 1000),
        )

    def _play_from_playhead(self) -> None:
        if self.sequence and self.sequence.source_path == self._active_audio_path:
            self.play_requested.emit(self._playhead_ms)

    def _preview_slider_position(self, slider_value: int) -> None:
        duration_ms = round(self._active_audio_duration * 1000)
        if duration_ms <= 0:
            return
        self._playhead_ms = round(duration_ms * slider_value / 1000)
        self._paste_cursor_seconds = self._playhead_ms / 1000.0
        self.player_position_label.setText(self._format_milliseconds(self._playhead_ms))
        self.roll.set_playhead(self._playhead_ms)

    def _seek_from_slider(self) -> None:
        if self.sequence and self.sequence.source_path == self._active_audio_path:
            self._paste_cursor_seconds = self._playhead_ms / 1000.0
            self.seek_requested.emit(self._playhead_ms)

    @staticmethod
    def _format_milliseconds(milliseconds: int) -> str:
        total = max(0, milliseconds)
        minutes, remainder = divmod(total, 60_000)
        seconds, fraction = divmod(remainder, 1000)
        return f"{minutes:02}:{seconds:02}.{fraction:03}"

