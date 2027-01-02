"""Independently editable violin tabs on a shared playback timeline."""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Callable
from dataclasses import replace
from itertools import accumulate
from pathlib import Path
from uuid import uuid4

from PySide6.QtCore import QSignalBlocker, QRectF, QStandardPaths, QThread, Qt, QTimer, Signal, Slot
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QGridLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QStyle,
    QStyleOptionSlider,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.arrangement.violin_fingering import (
    MAX_POSITION, ROMAN_POSITIONS, VIOLIN_STRINGS, enumerate_fingerings,
)
from app.core.tablature_library import TabLibrary, TabTrack
from app.notation.score_model import ScoreDocument, ScoreNote
from app.tablature.events import (
    ViolinTuning, events_from_document, finger_symbol_for_grip, infer_finger_placement, midi_pitch_name,
)
from app.tablature.export import export_tablature_json, export_tablature_svg
from app.tablature.fingering import (
    FingeringProfile,
    fingering_candidates,
    manual_grip_pitch,
    optimize_tablature,
    placements_for_finger,
    simultaneous_warnings,
)
from app.tablature.importers import import_score_file
from app.tablature.palette import TAB_COLORS
from app.ui.animated_tab import AnimatedTabView
from app.ui.design import EmptyState, icon
from app.ui.editor_widgets import EditorHeader, icon_button


def _grip_colors(symbol: str) -> tuple[str, str]:
    placement, background = {
        "L": ("low", "#493929"), "H": ("high", "#482c3a"), "0": ("open", "#1d3c3a"),
    }.get(symbol[0], ("standard", "#443862"))
    return TAB_COLORS["Studio"][placement], background


class _TabFingeringThread(QThread):
    progress_changed = Signal(float)
    completed = Signal(object)
    failed = Signal(str)

    def __init__(self, notes, tempo_bpm: float, profile: FingeringProfile, tuning: ViolinTuning) -> None:
        super().__init__()
        self.notes = tuple(notes)
        self.tempo_bpm = tempo_bpm
        self.profile = profile
        self.tuning = tuning

    def run(self) -> None:
        try:
            result = optimize_tablature(
                ((note.midi_note, note.start_beat * 60 / self.tempo_bpm, note.end_beat * 60 / self.tempo_bpm)
                 for note in self.notes),
                profile=self.profile,
                tuning=self.tuning,
                progress=self.progress_changed.emit,
            )
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.completed.emit(result)


class _SeekSlider(QSlider):
    """Preview a drag locally and request one audio segment on release."""

    def __init__(self) -> None:
        super().__init__(Qt.Orientation.Horizontal)
        self.setAccessibleName("Wiedergabeposition")
        self.setToolTip("Zum Springen klicken oder ziehen · Pfeiltasten für 1 s")
        self.setTracking(False)
        self.setSingleStep(1000)
        self.setPageStep(5000)

    def _drag_to(self, event) -> None:
        option = QStyleOptionSlider()
        self.initStyleOption(option)
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, option, QStyle.SubControl.SC_SliderHandle, self,
        )
        self.setSliderPosition(QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), round(event.position().x() - handle.width() / 2),
            max(1, self.width() - handle.width()), option.upsideDown,
        ))

    def mousePressEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        self.setSliderDown(True)
        self._drag_to(event)
        event.accept()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        if not self.isSliderDown():
            return super().mouseMoveEvent(event)
        self._drag_to(event)
        event.accept()

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self.isSliderDown():
            return super().mouseReleaseEvent(event)
        self._drag_to(event)
        self.setSliderDown(False)
        event.accept()


class _TabScrollArea(QScrollArea):
    """Scroll through time with a trackpad, Shift+wheel or a single-row wheel."""

    def wheelEvent(self, event) -> None:  # noqa: N802
        horizontal = self.horizontalScrollBar()
        modifiers = event.modifiers()
        if horizontal.maximum() == 0 or modifiers not in (
            Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.ShiftModifier,
        ):
            return super().wheelEvent(event)
        # Some touchpads only supply pixel deltas, which Qt's wheel handler
        # can ignore. Keep vertical gestures available for stacked tracks.
        pixels = event.pixelDelta()
        motion = pixels if not pixels.isNull() else event.angleDelta()
        if (abs(motion.y()) > abs(motion.x()) and self.verticalScrollBar().maximum() > 0
                and modifiers == Qt.KeyboardModifier.NoModifier):
            return super().wheelEvent(event)
        delta = motion.x() if abs(motion.x()) > abs(motion.y()) else motion.y()
        if pixels.isNull():
            delta = round(delta * ViolinTabCanvas.PIXELS_PER_SECOND / 120)
        if not delta:
            super().wheelEvent(event)
            return
        horizontal.setSliderPosition(horizontal.value() - delta)
        event.accept()


class ViolinTabCanvas(QWidget):
    activated = Signal()
    scrubbed = Signal(float)
    finger_entered = Signal(int)
    note_selected = Signal(str)
    note_dragged = Signal(str, float, float, object, str)
    note_added = Signal(float, str)
    note_delete_requested = Signal(str)
    copy_requested = Signal(str)
    paste_requested = Signal()
    seek_requested = Signal(float)

    LEFT = 48
    TOP = 72
    ROW_GAP = 62
    PIXELS_PER_SECOND = 96.0

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document: ScoreDocument | None = None
        self.playhead_seconds = 0.0
        self.selected_note_id: str | None = None
        self._pressed_note_id: str | None = None
        self._seek_pending = False
        self._press_x = 0.0
        self._press_y = 0.0
        self._dragging = False
        self._drag_kind = "move"
        self._badges: list[tuple[QRectF, ScoreNote]] = []
        self._ordered: tuple[ScoreNote, ...] = ()
        self._starts: tuple[float, ...] = ()
        self._latest_ends: tuple[float, ...] = ()
        self._has_unassigned = False
        self.active = False
        self.compact = False
        self.viewport_left = 0
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def set_document(self, document: ScoreDocument | None) -> None:
        self.document = document
        self._badges.clear()
        tempo = document.settings.tempo_bpm if document else 120.0
        # Index once per edit. Prefix maxima keep long, overlapping notes in view.
        self._ordered = tuple(sorted(document.notes, key=lambda n: n.start_beat)) if document else ()
        self._starts = tuple(note.start_beat * 60.0 / tempo for note in self._ordered)
        self._latest_ends = tuple(accumulate((n.end_beat * 60.0 / tempo for n in self._ordered), max))
        self._has_unassigned = any(n.string not in ("G", "D", "A", "E") for n in self._ordered)
        duration = self._latest_ends[-1] if self._latest_ends else 8.0
        add_space_seconds = 4.0 * 60.0 / tempo
        self.setMinimumWidth(round(self.LEFT + (duration + add_space_seconds) * self.PIXELS_PER_SECOND + 70))
        height = self.TOP + 3 * self.ROW_GAP + (22 if self.compact else 42)
        if self._has_unassigned:
            height += 32
        self.setFixedHeight(height)
        self.update()

    @property
    def duration_seconds(self) -> float:
        return self._latest_ends[-1] if self._latest_ends else 0.0

    def _notes_between(self, start: float, end: float) -> tuple[ScoreNote, ...]:
        first = bisect_left(self._latest_ends, start)
        last = bisect_right(self._starts, end)
        return self._ordered[first:last]

    def set_compact(self, compact: bool) -> None:
        self.compact = compact
        self.TOP, self.ROW_GAP = (56, 32) if compact else (72, 56)

    @property
    def warning_y(self) -> int:
        return self.TOP + 3 * self.ROW_GAP + (38 if self.compact else 54)

    def set_playhead(self, seconds: float) -> None:
        self.playhead_seconds = max(0.0, seconds)
        self.update()

    def set_selected_note(self, note_id: str | None) -> None:
        self.selected_note_id = note_id
        self.update()

    @staticmethod
    def _note_name(midi_note: int) -> str:
        names = ("C", "Cis", "D", "Dis", "E", "F", "Fis", "G", "Gis", "A", "B", "H")
        return f"{names[midi_note % 12]}{midi_note // 12 - 1}"

    def paintEvent(self, event) -> None:  # noqa: N802 - Qt API
        del event
        self._badges.clear()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#171821"))
        strings = ("E", "A", "D", "G")
        if self.document is None:
            painter.setPen(QColor("#aab8c7"))
            painter.drawText(28, 38, "Wähle zuerst im Geigenarrangement einen Fingersatz.")
            painter.end()
            return

        view = self.visibleRegion().boundingRect()
        left = self.viewport_left
        painter.fillRect(left, 0, view.width(), 23, QColor("#302943" if self.active else "#22232f"))
        painter.setPen(QColor("#d6c6ff" if self.active else "#c4c4d6"))
        painter.setFont(QFont("Segoe UI", 10, QFont.Weight.DemiBold))
        prefix = "●  Aktiv" if self.active else "○  Vergleich"
        caption = (f"{prefix}   ·   {self.document.settings.tempo_bpm:g} BPM   ·   "
                   f"{len(self.document.notes)} Noten   ·   {self.document.title}")
        painter.drawText(left + 12, 16, painter.fontMetrics().elidedText(
            caption, Qt.TextElideMode.ElideMiddle, max(0, view.width() - 24)
        ))
        left_seconds = int(left / self.PIXELS_PER_SECOND)
        right_seconds = int(view.right() / self.PIXELS_PER_SECOND) + 1
        for second in range(left_seconds, right_seconds + 1):
            x = self.LEFT + second * self.PIXELS_PER_SECOND
            painter.setPen(QPen(QColor("#303140"), 1))
            painter.drawLine(round(x), self.TOP - 12, round(x), self.TOP + self.ROW_GAP * 3 + 24)
            painter.setPen(QColor("#a5a6bb"))
            painter.setFont(QFont("Segoe UI", 9))
            painter.drawText(round(x + 3), 36 if self.compact else 43, f"{second}s")

        string_rows = {string: index for index, string in enumerate(strings)}
        for index, string in enumerate(strings):
            y = self.TOP + index * self.ROW_GAP
            painter.setPen(QPen(QColor("#56576a"), 1.0 + index * 0.25))
            painter.drawLine(self.LEFT, y, self.width() - 24, y)
        short_labels: list[tuple[float, float, float, float, str, ScoreNote]] = []
        label_lane_right = {string: [float("-inf")] * 3 for string in strings}
        playhead_x = self.LEFT + self.playhead_seconds * self.PIXELS_PER_SECOND
        painter.setPen(QPen(QColor("#ffc278"), 2))
        painter.drawLine(round(playhead_x), self.TOP - 16, round(playhead_x), self.TOP + self.ROW_GAP * 3 + 18)
        visible = self._notes_between(
            (left - self.LEFT - 80) / self.PIXELS_PER_SECOND,
            (view.right() - self.LEFT + 40) / self.PIXELS_PER_SECOND,
        )
        for note in visible:
            if note.string not in string_rows:
                continue
            start = note.start_beat * 60.0 / self.document.settings.tempo_bpm
            end = note.end_beat * 60.0 / self.document.settings.tempo_bpm
            x = self.LEFT + start * self.PIXELS_PER_SECOND
            # Keep each block proportional to its real duration. A fixed
            # minimum used to make short notes cover their neighbors.
            width = max(2.0, (end - start) * self.PIXELS_PER_SECOND - 1.0)
            y = self.TOP + string_rows[note.string] * self.ROW_GAP
            if x + width < left - 80:
                continue
            active = start <= self.playhead_seconds < end
            selected = self.active and note.note_id == self.selected_note_id
            grip_label = finger_symbol_for_grip(note.midi_note, note.string, note.finger, note.position)
            stroke, fill = _grip_colors(grip_label)
            border = "#ffc278" if selected else stroke
            painter.setPen(QPen(QColor(border), 2.0 if selected else 1.1))
            painter.setBrush(QColor(stroke if active else fill))
            half_height = 12 if self.compact else 18
            rectangle = QRectF(x, y - half_height, width, half_height * 2)
            painter.drawRoundedRect(rectangle, 7, 7)
            if selected:
                painter.setPen(QPen(QColor("#ffe7a0"), 2.0))
                painter.drawLine(round(x + 2), round(y - 12), round(x + 2), round(y + 12))
                painter.drawLine(round(x + width - 2), round(y - 12), round(x + width - 2), round(y + 12))
            painter.setPen(QColor("#14151d" if active else "#f4f3fc"))
            has_finger = note.finger in (0, 1, 2, 3, 4)
            label_width = max(22.0, 10.0 + len(grip_label) * 7.0)
            if width >= label_width + 3.0 and has_finger:
                painter.setFont(QFont("Segoe UI", 8 if self.compact else 9, QFont.Weight.Bold))
                painter.drawText(rectangle, Qt.AlignmentFlag.AlignCenter, grip_label)
            else:
                # Preserve the real short note block, but place its finger in a
                # readable badge. Three lanes keep neighboring short notes
                # legible without stretching their time blocks over each other.
                label_center = x + width / 2.0
                lane_edges = label_lane_right[note.string]
                lane = next(
                    (
                        index
                        for index, edge in enumerate(lane_edges)
                        if label_center - label_width / 2.0 > edge + 2.0
                    ),
                    min(range(len(lane_edges)), key=lane_edges.__getitem__),
                )
                if label_center - label_width / 2.0 <= lane_edges[lane] + 2.0:
                    label_center = lane_edges[lane] + label_width / 2.0 + 2.0
                lane_edges[lane] = label_center + label_width / 2.0
                offset = 10 if self.compact else 17
                label_y = y + (0, -offset, offset)[lane]
                short_labels.append((label_center, label_y, x + width / 2.0, y, grip_label, note))
            if width >= 48.0 and not self.compact:
                painter.setPen(QColor("#b9b8cb"))
                painter.setFont(QFont("Segoe UI", 8))
                note_label = self._note_name(note.midi_note)
                painter.drawText(QRectF(x, y + 20, width, 17), Qt.AlignmentFlag.AlignHCenter, note_label)

        for label_x, label_y, note_x, note_y, grip_label, note in short_labels:
            is_missing = note.finger not in range(5)
            badge_width = max(18.0, 8.0 + len(grip_label) * 7.0)
            badge = QRectF(label_x - badge_width / 2.0, label_y - 9.0, badge_width, 18.0)
            self._badges.append((badge, note))
            if abs(label_x - note_x) > 1.0 or abs(label_y - note_y) > 1.0:
                painter.setPen(QPen(QColor("#e77c78" if is_missing else "#718b98"), 1.0))
                painter.drawLine(round(note_x), round(note_y), round(label_x), round(label_y))
            selected = self.active and note.note_id == self.selected_note_id
            stroke, fill = _grip_colors(grip_label)
            beat = self.playhead_seconds * self.document.settings.tempo_bpm / 60.0
            active = not is_missing and note.start_beat <= beat < note.end_beat
            border = "#ffc278" if selected else "#e77c78" if is_missing else stroke
            painter.setPen(QPen(QColor(border), 2.0 if selected else 1.2))
            painter.setBrush(QColor("#542b32" if is_missing else stroke if active else fill))
            painter.drawRoundedRect(badge, 5, 5)
            painter.setPen(QColor("#14151d" if active else "#f4f3fc"))
            painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
            painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, grip_label)

        if self._has_unassigned:
            warning_y = self.warning_y
            painter.setFont(QFont("Segoe UI", 9, QFont.Weight.Bold))
            painter.setPen(QColor("#e77c78"))
            for note in visible:
                if note.string in string_rows:
                    continue
                start = note.start_beat * 60.0 / self.document.settings.tempo_bpm
                x = self.LEFT + start * self.PIXELS_PER_SECOND
                if x < left - 12 or x > view.right() + 12:
                    continue
                badge = QRectF(max(self.LEFT, x - 9.0), warning_y - 9.0, 18.0, 18.0)
                self._badges.append((badge, note))
                selected = self.active and note.note_id == self.selected_note_id
                painter.setPen(QPen(QColor("#ffc278" if selected else "#e77c78"), 2.0 if selected else 1.2))
                painter.setBrush(QColor("#542b32"))
                painter.drawEllipse(badge)
                painter.setPen(QColor("#fff1f0"))
                painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, "!")

        # Pin the string names while all rows scroll together.
        painter.fillRect(left, 23, self.LEFT - 3, self.height() - 23, QColor("#21222e"))
        painter.setFont(QFont("Segoe UI", 11, QFont.Weight.Bold))
        painter.setPen(QColor("#d6c6ff"))
        for string, row in string_rows.items():
            y = self.TOP + row * self.ROW_GAP
            painter.drawText(QRectF(left, y - 16, self.LEFT - 3, 32), Qt.AlignmentFlag.AlignCenter, string)
        if self._has_unassigned:
            painter.setPen(QColor("#e77c78"))
            painter.drawText(left + 18, self.warning_y + 5, "!")
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.document is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.activated.emit()
        self.setFocus(Qt.FocusReason.MouseFocusReason)
        if event.position().y() < 23 or event.position().x() < self.viewport_left + self.LEFT:
            return
        self._seek_pending = True
        self._pressed_note_id = None
        self._press_x = event.position().x()
        self._press_y = event.position().y()
        self._dragging = False
        note = self._note_at_position(self._press_x, self._press_y)
        if note is None:
            return
        self._pressed_note_id = note.note_id
        self._drag_kind = self._drag_kind_at(note, event.position().x(), event.modifiers())
        self.note_selected.emit(note.note_id)
        self.setCursor(
            Qt.CursorShape.SizeHorCursor
            if self._drag_kind != "move"
            else Qt.CursorShape.OpenHandCursor
        )

    def mouseReleaseEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton or not self._seek_pending:
            return
        note_id = self._pressed_note_id
        was_dragging = self._dragging
        self._pressed_note_id = None
        self._seek_pending = False
        self._dragging = False
        self.unsetCursor()
        if note_id is not None and was_dragging and self.document is not None:
            note = next((item for item in self.document.notes if item.note_id == note_id), None)
            if note is not None:
                tempo = self.document.settings.tempo_bpm
                delta_beats = (event.position().x() - self._press_x) / self.PIXELS_PER_SECOND * tempo / 60.0
                new_start = note.start_beat + delta_beats if self._drag_kind != "resize-end" else note.start_beat
                new_end = note.end_beat + delta_beats if self._drag_kind != "resize-start" else note.end_beat
                target_string = self._string_at_y(event.position().y()) or note.string
                self.note_dragged.emit(note_id, new_start, new_end, target_string, self._drag_kind)
        elif note_id is None and self.document is not None:
            seconds = max(0.0, (event.position().x() - self.LEFT) / self.PIXELS_PER_SECOND)
            self.seek_requested.emit(seconds)
        event.accept()

    def mouseDoubleClickEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self.document is None or event.button() != Qt.MouseButton.LeftButton:
            return
        self.activated.emit()
        if event.position().x() < self.viewport_left + self.LEFT:
            return
        if self._note_at_position(event.position().x(), event.position().y()) is not None:
            return
        string = self._string_at_y(event.position().y())
        if string is None:
            return
        tempo = self.document.settings.tempo_bpm
        start_beat = max(0.0, (event.position().x() - self.LEFT) / self.PIXELS_PER_SECOND * tempo / 60.0)
        self.note_added.emit(start_beat, string)
        event.accept()

    def keyPressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if not self.active:
            super().keyPressEvent(event)
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            if event.key() == Qt.Key.Key_C and self.selected_note_id is not None:
                self.copy_requested.emit(self.selected_note_id)
                event.accept()
                return
            if event.key() == Qt.Key.Key_V:
                self.paste_requested.emit()
                event.accept()
                return
        if (self.selected_note_id and Qt.Key.Key_0 <= event.key() <= Qt.Key.Key_4
                and event.modifiers() in (Qt.KeyboardModifier.NoModifier, Qt.KeyboardModifier.KeypadModifier)):
            self.finger_entered.emit(event.key() - Qt.Key.Key_0)
            event.accept()
            return
        if (
            self.selected_note_id is not None
            and event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace)
        ):
            self.note_delete_requested.emit(self.selected_note_id)
            event.accept()
            return
        super().keyPressEvent(event)

    def _drag_kind_at(
        self,
        note: ScoreNote,
        x: float,
        modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
    ) -> str:
        if self.document is None:
            return "move"
        tempo = self.document.settings.tempo_bpm
        left = self.LEFT + note.start_beat * 60.0 / tempo * self.PIXELS_PER_SECOND
        right = self.LEFT + note.end_beat * 60.0 / tempo * self.PIXELS_PER_SECOND
        width = max(2.0, right - left - 1.0)
        right = left + width
        if width < 24.0:
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                return "resize-start" if x <= (left + right) / 2.0 else "resize-end"
            return "move"
        handle = 8.0
        if x - left <= handle:
            return "resize-start"
        if right - x <= handle:
            return "resize-end"
        return "move"

    def _note_at_position(self, x: float, y: float) -> ScoreNote | None:
        if self.document is None:
            return None
        # A short note's label may sit outside its true duration or string lane.
        for badge, note in reversed(self._badges):
            if badge.contains(x, y):
                return note
        clicked_seconds = (x - self.LEFT) / self.PIXELS_PER_SECOND
        string = self._string_at_y(y)
        if string is None:
            return None
        tempo = self.document.settings.tempo_bpm
        matching = []
        tolerance = 2.0 / self.PIXELS_PER_SECOND
        for note in self._notes_between(clicked_seconds - tolerance, clicked_seconds + tolerance):
            if note.string != string:
                continue
            start = note.start_beat * 60.0 / tempo
            end = note.end_beat * 60.0 / tempo
            distance = 0.0 if start <= clicked_seconds <= end else min(abs(clicked_seconds - start), abs(clicked_seconds - end))
            if distance <= tolerance:
                matching.append((distance, abs(clicked_seconds - start), note))
        return min(matching, key=lambda match: (match[0], match[1]))[2] if matching else None

    def _string_at_y(self, y: float) -> str | None:
        strings = ("E", "A", "D", "G")
        row = round((y - self.TOP) / self.ROW_GAP)
        if not 0 <= row < len(strings):
            return None
        string_y = self.TOP + row * self.ROW_GAP
        return strings[row] if abs(y - string_y) <= self.ROW_GAP * 0.40 else None

    def mouseMoveEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._seek_pending and event.buttons() & Qt.MouseButton.LeftButton:
            if abs(event.position().x() - self._press_x) + abs(event.position().y() - self._press_y) >= 6.0:
                self._dragging = True
                if self._pressed_note_id is None:
                    self.scrubbed.emit(max(0.0, (event.position().x() - self.LEFT) / self.PIXELS_PER_SECOND))
                else:
                    self.setCursor(Qt.CursorShape.ClosedHandCursor)
            return
        if self.document is None or event.position().x() < self.viewport_left + self.LEFT or event.position().y() < 23:
            self.setToolTip("Spur zum Bearbeiten und Abspielen auswählen" if self.document else "")
            self.unsetCursor()
            return
        note = self._note_at_position(event.position().x(), event.position().y())
        if note is None:
            self.setToolTip("")
            self.unsetCursor()
            return
        drag_kind = self._drag_kind_at(note, event.position().x(), event.modifiers())
        self.setCursor(
            Qt.CursorShape.SizeHorCursor
            if drag_kind != "move"
            else Qt.CursorShape.OpenHandCursor
        )
        position = note.position or 1
        string = f"{note.string}-Saite" if note.string else "Saite fehlt"
        symbol = finger_symbol_for_grip(
            note.midi_note, note.string, note.finger, note.position,
        )
        self.setToolTip(
            f"{self._note_name(note.midi_note)} · {string} · Griff {symbol} · "
            f"Handlage {position} · {note.end_beat - note.start_beat:g} Schläge"
        )


class TablaturePage(QWidget):
    tab_document_changed = Signal(object)
    seek_requested = Signal(object, float)
    play_requested = Signal(object)
    pause_requested = Signal()
    stop_requested = Signal()
    audio_play_requested = Signal(str, float, float)
    audio_pause_requested = Signal()
    audio_stop_requested = Signal()
    audio_seek_requested = Signal(str, float)
    audio_speed_requested = Signal(float)
    score_speed_requested = Signal(float)
    volume_changed = Signal(int)
    edit_melody_requested = Signal()
    edit_fingering_requested = Signal()

    def __init__(self, parent: QWidget | None = None, *, library_path: Path | None = None) -> None:
        super().__init__(parent)
        if library_path is None:
            data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
            library_path = Path(data) / "tablatures.json"
        self.library = TabLibrary(library_path)
        self._load_failed = False
        self._score_document: ScoreDocument | None = None
        self.document: ScoreDocument | None = None
        self._active: TabTrack | None = None
        self._project_ids: set[str] = set()
        self._canvases: dict[str, ViolinTabCanvas] = {}
        self._playhead = 0.0
        self._switching = False
        self._clock_mode = "score"
        self._clock_source_path: Path | None = None
        self._audio_player = None
        self._source_pending: Callable[[Path], bool] | None = None
        self._audio_preparing = False
        self._score_page = None
        self._playback_speed = 1.0
        self._sync_offset_seconds = 0.0
        self._loop_enabled = False
        self._loop_start_seconds = 0.0
        self._loop_end_seconds = 1.0
        self._loop_pending = False
        self._profile = FingeringProfile.beginner()
        self._tab_fingering_thread: _TabFingeringThread | None = None
        self._tab_fingering_track_id: str | None = None
        self._tab_fingering_notes: tuple[ScoreNote, ...] = ()
        self._note_clipboard: ScoreNote | None = None
        self._paste_cursor_beat: float | None = None
        self._clock_timer = QTimer(self)
        self._clock_timer.setInterval(16)
        self._clock_timer.timeout.connect(self._poll_playback_clock)

        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        heading = EditorHeader("Geigen-Tabulatur", "")
        self.save_status = heading.source
        self.edit_melody_button = icon_button("music", "Melodie im Noteneditor öffnen")
        self.edit_melody_button.clicked.connect(self.edit_melody_requested)
        heading.addWidget(self.edit_melody_button)
        self.edit_fingering_button = icon_button("violin", "Geigenarrangement öffnen")
        self.edit_fingering_button.clicked.connect(self.edit_fingering_requested)
        heading.addWidget(self.edit_fingering_button)
        self.import_score_button = QPushButton(icon("upload"), "Importieren")
        self.import_score_button.setToolTip("MIDI, MusicXML oder Tabulatur-JSON importieren")
        self.import_score_button.clicked.connect(self._import_score)
        heading.addWidget(self.import_score_button)
        self.export_json_button = QPushButton(icon("download"), "JSON")
        self.export_json_button.setToolTip("Tabulatur als JSON exportieren")
        self.export_json_button.clicked.connect(self._export_json)
        heading.addWidget(self.export_json_button)
        self.export_svg_button = QPushButton(icon("download"), "SVG")
        self.export_svg_button.setToolTip("Tabulatur als SVG exportieren")
        self.export_svg_button.clicked.connect(self._export_svg)
        heading.addWidget(self.export_svg_button)
        root.addLayout(heading)

        self.empty_state = EmptyState(
            "violin", "Deine erste Tabulatur",
            "Importiere MIDI, MusicXML oder eine Tabulatur als JSON. "
            "Eine neue Partitur erscheint hier automatisch als eigene Spur.",
            "Noten importieren",
        )
        self.empty_state.action.clicked.connect(lambda: self._add_from_score() if self._score_document else self._import_score())
        root.addWidget(self.empty_state, 1)
        self.workspace = QWidget()
        root.addWidget(self.workspace, 1)
        body = QVBoxLayout(self.workspace)
        body.setContentsMargins(0, 0, 0, 0)
        body.setSpacing(12)
        tools = QHBoxLayout()
        tools.setSpacing(6)
        tools.addWidget(QLabel("Aktive Spur"))
        self.track_select = QComboBox()
        self.track_select.setMinimumContentsLength(8)
        self.track_select.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.track_select.currentIndexChanged.connect(self._select_track)
        tools.addWidget(self.track_select, 1)
        self.add_score_button = QPushButton(icon("plus"), "Aus Partitur")
        self.add_score_button.setToolTip("Aktuelle Partitur als eigene Spur hinzufügen")
        self.add_score_button.clicked.connect(self._add_from_score)
        tools.addWidget(self.add_score_button)
        self.duplicate_button = icon_button("copy", "Aktive Spur duplizieren")
        self.duplicate_button.clicked.connect(self._duplicate_track)
        tools.addWidget(self.duplicate_button)
        self.rename_button = icon_button("edit", "Spur umbenennen")
        self.rename_button.clicked.connect(self._rename_track)
        tools.addWidget(self.rename_button)
        self.reset_all_tab_button = icon_button("refresh", "Ganze Spur auf die Partitur zurücksetzen")
        self.reset_all_tab_button.clicked.connect(self._reset_entire_tab)
        tools.addWidget(self.reset_all_tab_button)
        self.delete_track_button = icon_button("trash", "Spur löschen")
        self.delete_track_button.setObjectName("dangerButton")
        self.delete_track_button.clicked.connect(self._delete_track)
        tools.addWidget(self.delete_track_button)
        tools.addSpacing(6)
        self.check_fingers_button = QPushButton(icon("check"), "Griffe prüfen")
        self.check_fingers_button.setToolTip("Aktive Spur auf fehlende Fingerzahlen und Saiten prüfen")
        self.check_fingers_button.clicked.connect(self.check_finger_assignments)
        tools.addWidget(self.check_fingers_button)
        body.addLayout(tools)

        transport_bar = QFrame()
        transport_bar.setObjectName("panel")
        controls = QVBoxLayout(transport_bar)
        controls.setContentsMargins(8, 6, 8, 8)
        controls.setSpacing(4)
        timeline = QHBoxLayout()
        controls.addLayout(timeline)
        transport = QHBoxLayout()
        controls.addLayout(transport)
        transport.setSpacing(4)
        self.play_button = icon_button("play", "Tabulatur abspielen", primary=True)
        self.play_button.clicked.connect(self._play_tab_document)
        transport.addWidget(self.play_button)
        self.pause_button = icon_button("pause", "Pause")
        self.pause_button.clicked.connect(self._pause_tab_playback)
        transport.addWidget(self.pause_button)
        self.stop_button = icon_button("stop", "Stopp")
        self.stop_button.clicked.connect(self._stop_playback)
        transport.addWidget(self.stop_button)
        self.clock_label = QLabel("00:00.0")
        self.clock_label.setObjectName("time")
        self.clock_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clock_label.setMinimumWidth(62)
        timeline.addWidget(self.clock_label)
        self.skip_back_button = QPushButton("−5 s")
        self.skip_forward_button = QPushButton("+5 s")
        self.skip_back_button.clicked.connect(lambda: self._skip(-5))
        self.skip_forward_button.clicked.connect(lambda: self._skip(5))
        self.skip_back_button.setAccessibleName("Fünf Sekunden zurück")
        self.skip_forward_button.setAccessibleName("Fünf Sekunden vor")
        timeline.addWidget(self.skip_back_button)
        self.seek_slider = _SeekSlider()
        self.seek_slider.sliderMoved.connect(lambda ms: self._draw_playhead(ms / 1000))
        self.seek_slider.valueChanged.connect(lambda ms: self._seek_from_canvas(ms / 1000))
        timeline.addWidget(self.seek_slider, 1)
        timeline.addWidget(self.skip_forward_button)
        self.duration_label = QLabel("00:00.0")
        self.duration_label.setObjectName("time")
        timeline.addWidget(self.duration_label)
        timeline.addSpacing(8)
        timeline.addWidget(QLabel("Tempo"))
        self.speed_spin = QSpinBox()
        self.speed_spin.setRange(25, 150)
        self.speed_spin.setSingleStep(5)
        self.speed_spin.setValue(100)
        self.speed_spin.setSuffix(" %")
        self.speed_spin.setKeyboardTracking(False)
        self.speed_spin.setAccessibleName("Wiedergabetempo in Prozent")
        self.speed_spin.setToolTip("25–150 % · Tonhöhenkorrektur je nach Audioausgabe")
        self.speed_spin.valueChanged.connect(lambda percent: self._set_playback_speed(percent / 100))
        timeline.addWidget(self.speed_spin)
        self.normal_speed_button = QPushButton("1×")
        self.normal_speed_button.setToolTip("Originaltempo wiederherstellen")
        self.normal_speed_button.clicked.connect(lambda: self.speed_spin.setValue(100))
        timeline.addWidget(self.normal_speed_button)
        self.play_mode_select = QComboBox()
        self.play_mode_select.addItem("Audioquelle", "audio")
        self.play_mode_select.addItem("Violinvorschau", "violin")
        self.play_mode_select.setToolTip("Lokale Aufnahme oder Violin-MIDI-Vorschau abspielen")
        self.play_mode_select.setFixedWidth(160)
        self.play_mode_select.currentIndexChanged.connect(self._play_mode_changed)
        transport.addWidget(self.play_mode_select)
        transport.addWidget(QLabel("Lautstärke"))
        self.volume_slider = QSlider(Qt.Orientation.Horizontal)
        self.volume_slider.setAccessibleName("Tabulatur Lautstärke")
        self.volume_slider.setRange(0, 100)
        self.volume_slider.setValue(85)
        self.volume_slider.setFixedWidth(92)
        self.volume_slider.setToolTip("Wiedergabelautstärke · 85 %")
        self.volume_slider.valueChanged.connect(self._volume_slider_changed)
        transport.addWidget(self.volume_slider)
        transport.addStretch()
        self.loop_check = QPushButton("Loop aus")
        self.loop_check.setCheckable(True)
        self.loop_check.toggled.connect(self._toggle_loop)
        transport.addWidget(self.loop_check)
        self.loop_a_button = QPushButton("A")
        self.loop_a_button.setToolTip("Aktuelle Position als Loop-Anfang setzen")
        self.loop_a_button.clicked.connect(self._set_loop_start)
        self.loop_start_spin = QDoubleSpinBox()
        self.loop_b_button = QPushButton("B")
        self.loop_b_button.setToolTip("Aktuelle Position als Loop-Ende setzen")
        self.loop_b_button.clicked.connect(self._set_loop_end)
        self.loop_end_spin = QDoubleSpinBox()
        for button, spin, minimum, initial in (
            (self.loop_a_button, self.loop_start_spin, 0.0, 0.0),
            (self.loop_b_button, self.loop_end_spin, 0.1, 1.0),
        ):
            spin.setRange(minimum, 100000.0)
            spin.setFixedWidth(114)
            spin.setDecimals(2)
            spin.setValue(initial)
            spin.setSuffix(" s")
            spin.valueChanged.connect(self._set_loop_values)
            spin.setAccessibleName("Loop " + button.text())
            transport.addWidget(button)
            transport.addWidget(spin)
        body.addWidget(transport_bar)

        self.scroll = _TabScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._rows = QWidget()
        self._rows_layout = QVBoxLayout(self._rows)
        self._rows_layout.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._rows_layout.setContentsMargins(0, 0, 0, 0)
        self._rows_layout.setSpacing(8)
        self._empty = ViolinTabCanvas()
        self._empty.set_document(None)
        self._rows_layout.addWidget(self._empty)
        self.canvas = self._empty
        self.scroll.setWidget(self._rows)
        self.scroll.horizontalScrollBar().valueChanged.connect(self._scroll_headers)

        editor = QWidget()
        editor_body = QHBoxLayout(editor)
        editor_body.setContentsMargins(6, 8, 6, 6)
        editor_body.setSpacing(10)
        lanes = QVBoxLayout()
        lanes.setSpacing(8)
        lanes.addWidget(self.scroll, 1)
        info = QLabel("Doppelklick fügt ein   ·   0–4 setzt den Griff   ·   Entf löscht")
        info.setObjectName("mutedText")
        info.setWordWrap(True)
        info.setToolTip("Ziehen zum Verschieben, am Rand ziehen für die Dauer. Bei kurzen Noten "
                        "Umschalt halten. Strg+C und Strg+V kopieren und wiederholen die Note.")
        navigation = QHBoxLayout()
        navigation.addWidget(info, 1)
        self.follow_check = QCheckBox("Abspielkopf folgen")
        self.follow_check.setChecked(True)
        self.follow_check.setToolTip(
            "Seitliches Scrollen schaltet das Mitlaufen aus. Zum Abspielkopf zurückkehren: wieder einschalten."
        )
        self.follow_check.toggled.connect(self._follow_playhead)
        navigation.addWidget(self.follow_check)
        lanes.addLayout(navigation)
        horizontal = self.scroll.horizontalScrollBar()
        horizontal.sliderPressed.connect(lambda: self.follow_check.setChecked(False))
        horizontal.actionTriggered.connect(lambda _action: self.follow_check.setChecked(False))
        editor_body.addLayout(lanes, 1)
        self.inspector = self._build_note_inspector()
        editor_body.addWidget(self.inspector)

        self.display_tabs = QTabWidget()
        self.display_tabs.addTab(editor, "Spuren")
        self.animated_view = AnimatedTabView()
        self.display_tabs.addTab(self.animated_view, "Spielansicht")
        self.inspector_toggle = QPushButton(icon("edit"), "Note bearbeiten")
        self.inspector_toggle.setToolTip("Notenwerkzeuge ein- oder ausblenden")
        self.inspector_toggle.setCheckable(True)
        self.inspector_toggle.setChecked(True)
        self.inspector_toggle.toggled.connect(self.inspector.setVisible)
        self.display_tabs.setCornerWidget(self.inspector_toggle)
        self.display_tabs.currentChanged.connect(lambda index: self.inspector_toggle.setVisible(index == 0))
        self.animated_view.optimize_requested.connect(self._optimize_active_track)
        self.animated_view.profile_changed.connect(self._set_profile)
        self.animated_view.offset_changed.connect(self._set_sync_offset)
        self.animated_view.canvas.seek_requested.connect(self._seek_from_canvas)
        self.animated_view.loop_start_requested.connect(self._set_loop_start)
        self.animated_view.loop_end_requested.connect(self._set_loop_end)
        body.addWidget(self.display_tabs, 1)
        self.status = QLabel()
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        body.addWidget(self.status)
        self.fingering_progress = QProgressBar()
        self.fingering_progress.setRange(0, 1000)
        self.fingering_progress.setVisible(False)
        body.addWidget(self.fingering_progress)

        try:
            self.tracks, active_id = self.library.load()
        except (OSError, ValueError) as exc:
            self.tracks, active_id = [], None
            self._load_failed = True
            self._show_storage_error("Laden fehlgeschlagen · Speichern aus", exc)
        self._show_saved()
        self._rebuild_rows(active_id)

    def _build_note_inspector(self) -> QScrollArea:
        area = QScrollArea()
        area.setWidgetResizable(True)
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setFixedWidth(294)
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        panel = QFrame()
        panel.setObjectName("panel")
        area.setWidget(panel)
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(7)
        self.selected_note_label = QLabel()
        self.selected_note_label.setObjectName("sectionTitle")
        self.selected_note_label.setWordWrap(True)
        layout.addWidget(self.selected_note_label)

        self.tab_fingers = QButtonGroup(self)
        finger_row = QHBoxLayout()
        finger_row.setSpacing(5)
        for finger in range(5):
            button = QPushButton(str(finger))
            button.setObjectName("tabFinger")
            button.setCheckable(True)
            button.setToolTip(("Leere Saite" if finger == 0 else f"Finger {finger}") +
                              " · Gilt sofort und aktualisiert den klingenden MIDI-Ton.")
            self.tab_fingers.addButton(button, finger)
            finger_row.addWidget(button)
        self.tab_fingers.idClicked.connect(self._finger_selection_changed)
        layout.addLayout(finger_row)
        strings = QGridLayout()
        strings.setSpacing(6)
        self.tab_string_select = QComboBox()
        self.tab_string_select.setPlaceholderText("–")
        for string, _ in reversed(VIOLIN_STRINGS):
            self.tab_string_select.addItem(string, string)
        self.tab_position_select = QComboBox()
        for position, name in enumerate(ROMAN_POSITIONS, 1):
            self.tab_position_select.addItem(name, position)
        self.tab_placement_select = QComboBox()
        self.tab_placement_select.setToolTip("Tiefe, normale oder hohe Fingerlage ändert die Tonhöhe sofort.")
        for column, (label, control, width) in enumerate((
            ("Saite", self.tab_string_select, 62), ("Lage", self.tab_position_select, 76),
            ("Griff", self.tab_placement_select, 106),
        )):
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            control.setMinimumWidth(width)
            control.currentIndexChanged.connect(self._finger_selection_changed)
            caption = QLabel(label)
            caption.setObjectName("mutedText")
            caption.setBuddy(control)
            strings.setColumnStretch(column, width)
            strings.addWidget(caption, 0, column)
            strings.addWidget(control, 1, column)
        layout.addLayout(strings)
        self.tab_grip_suggestions = QComboBox()
        self.tab_grip_suggestions.setMinimumContentsLength(10)
        self.tab_grip_suggestions.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.tab_grip_suggestions.setToolTip("Anderen spielbaren Griff für denselben MIDI-Ton wählen")
        self.tab_grip_suggestions.activated.connect(self._choose_suggested_grip)
        layout.addWidget(self.tab_grip_suggestions)

        self.tab_pitch_spin = QSpinBox()
        self.tab_pitch_spin.setRange(0, 127)
        self.tab_pitch_spin.setToolTip("Ändert die Tonhöhe für Tabulatur und Play-Along-Video")
        self.tab_pitch_spin.valueChanged.connect(self._refresh_tab_grip_options)
        self.tab_start_spin = QDoubleSpinBox()
        self.tab_duration_spin = QDoubleSpinBox()
        for spin, minimum in ((self.tab_start_spin, 0.0), (self.tab_duration_spin, 0.125)):
            spin.setRange(minimum, 100000)
            spin.setDecimals(3)
            spin.setSingleStep(0.125)
            spin.setToolTip("Zeit in Schlägen")
        fields = QGridLayout()
        fields.setSpacing(6)
        for row, (label, field) in enumerate((
            ("MIDI-Ton", self.tab_pitch_spin), ("Start", self.tab_start_spin),
            ("Dauer", self.tab_duration_spin),
        )):
            caption = QLabel(label)
            caption.setBuddy(field)
            fields.addWidget(caption, row, 0)
            fields.addWidget(field, row, 1)
        fields.setColumnStretch(1, 1)
        layout.addLayout(fields)
        self.apply_tab_edit_button = QPushButton(icon("check"), "Übernehmen")
        self.apply_tab_edit_button.setToolTip("Tonhöhe, Start und Dauer übernehmen")
        self.apply_tab_edit_button.clicked.connect(self._apply_tab_edit)
        layout.addWidget(self.apply_tab_edit_button)

        actions = QHBoxLayout()
        self.copy_tab_note_button = icon_button("copy", "Note kopieren · Strg+C")
        self.copy_tab_note_button.clicked.connect(self._copy_selected_tab_note)
        actions.addWidget(self.copy_tab_note_button)
        self.paste_tab_note_button = icon_button("paste", "Note am Einfügecursor einsetzen · Strg+V")
        self.paste_tab_note_button.clicked.connect(self._paste_copied_tab_note)
        actions.addWidget(self.paste_tab_note_button)
        self.remove_tab_note_button = icon_button("trash", "Note aus der Tabulatur entfernen · Entf")
        self.remove_tab_note_button.setObjectName("dangerButton")
        self.remove_tab_note_button.clicked.connect(self._remove_selected_tab_note)
        actions.addWidget(self.remove_tab_note_button)
        self.reset_tab_edit_button = icon_button("undo", "Note zurücksetzen")
        self.reset_tab_edit_button.clicked.connect(self._reset_selected_tab_note)
        actions.insertWidget(0, self.reset_tab_edit_button)
        layout.addLayout(actions)
        layout.addStretch()
        return area

    @property
    def source_document(self) -> ScoreDocument | None:
        return self._active.source if self._active else None

    @property
    def active_id(self) -> str | None:
        return self._active.track_id if self._active else None

    def _show_storage_error(self, message: str, exc: Exception) -> None:
        self.save_status.setText(message)
        self.save_status.setStyleSheet("color: #ffaba2")
        self.save_status.setToolTip(f"{self.library.path}\n{exc}")

    def _save_library(self) -> None:
        if self._load_failed:
            return
        try:
            self.library.save(self.tracks, self.active_id)
        except (OSError, ValueError) as exc:
            self._show_storage_error("Lokal nicht gespeichert", exc)
        else:
            self._show_saved()

    def _show_saved(self) -> None:
        if not self._load_failed:
            self.save_status.setStyleSheet("")
            unit = "Spur" if len(self.tracks) == 1 else "Spuren"
            self.save_status.setText(f"{len(self.tracks)} {unit} lokal gespeichert" if self.tracks else "MIDI, MusicXML und Tabulatur-JSON")
            self.save_status.setToolTip(str(self.library.path))

    def _sync_animated_document(self) -> None:
        tuning = ViolinTuning(self.animated_view.a4_reference.value())
        events = events_from_document(self.document, tuning=tuning) if self.document else ()
        self.animated_view.set_events(events)
        self.animated_view.set_time(self._playhead)

    def _set_profile(self, profile: FingeringProfile) -> None:
        self._profile = profile

    def _optimize_active_track(self) -> None:
        if (
            self._active is None or self.document is None or not self.document.notes
            or self._tab_fingering_thread is not None
        ):
            return
        tempo = self.document.settings.tempo_bpm
        ordered = tuple(sorted(self.document.notes, key=lambda note: (
            note.start_beat, note.end_beat, note.note_id,
        )))
        self._tab_fingering_track_id = self._active.track_id
        self._tab_fingering_notes = ordered
        self.fingering_progress.setValue(0)
        self.fingering_progress.setVisible(True)
        self.animated_view.optimize_button.setEnabled(False)
        self.status.setText("Fingersatz wird optimiert · 0 %")
        thread = _TabFingeringThread(
            ordered,
            tempo,
            self.animated_view.profile(),
            ViolinTuning(self.animated_view.a4_reference.value()),
        )
        thread.progress_changed.connect(self._on_tab_fingering_progress)
        thread.completed.connect(self._on_tab_fingering_completed)
        thread.failed.connect(self._on_tab_fingering_failed)
        thread.finished.connect(self._on_tab_fingering_finished)
        thread.finished.connect(thread.deleteLater)
        self._tab_fingering_thread = thread
        thread.start()

    @Slot(float)
    def _on_tab_fingering_progress(self, fraction: float) -> None:
        value = round(max(0.0, min(1.0, fraction)) * 1000)
        self.fingering_progress.setValue(value)
        self.status.setText(f"Fingersatz wird optimiert · {round(value / 10)} %")

    @Slot(object)
    def _on_tab_fingering_completed(self, result) -> None:
        if (
            self._active is None
            or self._active.track_id != self._tab_fingering_track_id
            or self.document is None
            or tuple(sorted(self.document.notes, key=lambda note: (
                note.start_beat, note.end_beat, note.note_id,
            ))) != self._tab_fingering_notes
        ):
            self.status.setText("Die Tabulatur wurde während der Berechnung geändert. Ergebnis verworfen.")
            return
        ordered = self._tab_fingering_notes
        for note, fingering in zip(ordered, result.assignments):
            if fingering is None:
                updated = replace(
                    note, string=None, finger=None, position=None, fingering_source="unassigned",
                )
            else:
                updated = replace(
                    note, string=fingering.string, finger=fingering.physical_finger,
                    position=fingering.hand_position, fingering_source="inferred",
                )
            if note.note_id in self._active.added:
                self._active.added[note.note_id] = updated
            else:
                source_note = next(
                    (item for item in self._active.source.notes if item.note_id == note.note_id),
                    None,
                )
                if updated == source_note:
                    self._active.overrides.pop(note.note_id, None)
                else:
                    self._active.overrides[note.note_id] = updated
        self._publish_tab_document()
        warnings = simultaneous_warnings(self.animated_view.canvas.timeline.events)
        self.status.setText(
            f"Fingersatz optimiert · {len(result.unplayable_indices)} außerhalb des Profils"
            + (f" · {len(warnings)} Mehrstimmigkeit(en) prüfen" if warnings else "")
        )

    @Slot(str)
    def _on_tab_fingering_failed(self, message: str) -> None:
        self.status.setText(f"Fingersatzberechnung fehlgeschlagen: {message}")

    @Slot()
    def _on_tab_fingering_finished(self) -> None:
        if self.sender() is self._tab_fingering_thread:
            self._tab_fingering_thread = None
        self._tab_fingering_track_id = None
        self._tab_fingering_notes = ()
        self.fingering_progress.setVisible(False)
        self.animated_view.optimize_button.setEnabled(bool(self.document and self.document.notes))

    def _import_score(self) -> None:
        filename, _ = QFileDialog.getOpenFileName(
            self, "MIDI, MusicXML oder Tabulatur-JSON importieren", "",
            "Musiknoten (*.mid *.midi *.xml *.musicxml *.mxl *.json);;Alle Dateien (*)",
        )
        if not filename:
            return
        self.import_score_file(filename)

    def import_score_file(self, filename: str) -> None:
        try:
            imported = import_score_file(filename)
            selected_profile = self.animated_view.profile()
            documents = [
                voice_score.to_document(selected_profile)
                for voice_score in imported.split_voices()
            ]
        except (OSError, ValueError, TypeError) as exc:
            QMessageBox.warning(self, "Notenimport fehlgeschlagen", str(exc))
            return
        if not documents:
            QMessageBox.warning(self, "Notenimport fehlgeschlagen", "Die Datei enthält keine Stimmen mit Noten.")
            return
        self._score_document = documents[0]
        imported_tracks = []
        for document in documents:
            track = TabTrack.create(document)
            imported_tracks.append(track)
            self._insert_track(track, index=len(self.tracks))
        self._activate(imported_tracks[0])
        combined_notes = tuple(note for document in documents for note in document.notes)
        combined_document = replace(documents[0], notes=combined_notes)
        warnings = simultaneous_warnings(events_from_document(combined_document))
        unassigned = sum(
            note.string is None or note.finger is None
            for document in documents for note in document.notes
        )
        note_count = sum(len(document.notes) for document in documents)
        self.status.setText(
            f"{note_count} Noten · {len(documents)} Stimme(n) als eigene Tabulaturspur · "
            f"{unassigned} ohne Griff im Profil"
            + (f" · {len(warnings)} Mehrstimmigkeit(en) prüfen" if warnings else "")
        )

    def _export_json(self) -> None:
        if self.document is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Tabulatur-Events exportieren", f"{self.document.title}-tab.json",
            "Tabulatur-JSON (*.json)",
        )
        if not filename:
            return
        try:
            export_tablature_json(
                events_from_document(self.document, tuning=ViolinTuning(self.animated_view.a4_reference.value())),
                filename, tempo_bpm=self.document.settings.tempo_bpm, title=self.document.title,
                tuning=ViolinTuning(self.animated_view.a4_reference.value()),
            )
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Tab-JSON fehlgeschlagen", str(exc))

    def _export_svg(self) -> None:
        if self.document is None:
            return
        filename, _ = QFileDialog.getSaveFileName(
            self, "Statische Tabulatur exportieren", f"{self.document.title}-tab.svg",
            "Scalable Vector Graphics (*.svg)",
        )
        if not filename:
            return
        try:
            export_tablature_svg(events_from_document(self.document), filename, title=self.document.title)
        except (OSError, ValueError) as exc:
            QMessageBox.warning(self, "Tab-SVG fehlgeschlagen", str(exc))

    def _scroll_headers(self, left: int) -> None:
        for canvas in self._canvases.values():
            canvas.viewport_left = left
            canvas.update()

    def _rebuild_rows(self, active_id: str | None) -> None:
        horizontal = self.scroll.horizontalScrollBar()
        offset = horizontal.value()
        self.track_select.blockSignals(True)
        self.track_select.clear()
        for canvas in self._canvases.values():
            self._rows_layout.removeWidget(canvas)
            canvas.hide()
            canvas.deleteLater()
        self._canvases.clear()
        self._empty.setVisible(not self.tracks)
        self.empty_state.setVisible(not self.tracks)
        self.workspace.setVisible(bool(self.tracks))
        active = None
        for index, track in enumerate(self.tracks):
            self.track_select.addItem(f"{index + 1} · {track.name}", track.track_id)
            canvas = ViolinTabCanvas()
            canvas.set_compact(len(self.tracks) > 1)
            canvas.set_document(track.document())
            canvas.set_playhead(self._playhead)
            canvas.viewport_left = offset
            canvas.activated.connect(lambda row=track: self._activate(row))
            canvas.note_selected.connect(self._select_tab_note)
            canvas.note_dragged.connect(self._apply_canvas_drag)
            canvas.note_added.connect(self._add_tab_note)
            canvas.note_delete_requested.connect(self._remove_selected_tab_note)
            canvas.copy_requested.connect(self._copy_selected_tab_note)
            canvas.paste_requested.connect(self._paste_copied_tab_note)
            canvas.finger_entered.connect(self._enter_finger)
            canvas.seek_requested.connect(self._seek_from_canvas)
            canvas.scrubbed.connect(self._draw_playhead)
            self._canvases[track.track_id] = canvas
            self._rows_layout.addWidget(canvas)
            canvas.show()
            if track.track_id == active_id:
                active = track
        self._resize_rows()
        horizontal.setValue(offset)
        self._scroll_headers(horizontal.value())
        self.track_select.blockSignals(False)
        self._activate(active or next(iter(self.tracks), None), rebuild=True)
        QTimer.singleShot(0, self._reveal_active_row)

    def _resize_rows(self) -> None:
        # Reserve the full timeline while Qt lays out new rows. A transient
        # zero width would reset the horizontal position on every duplicate.
        self._rows_layout.activate()
        self._rows.setMinimumSize(self._rows_layout.minimumSize())

    def _reveal_active_row(self) -> None:
        if self._active is None:
            return
        # Reveal the selected row without moving the shared timeline sideways.
        vertical = self.scroll.verticalScrollBar()
        top = self.canvas.y()
        bottom = top + self.canvas.height()
        visible = self.scroll.viewport().height()
        if top < vertical.value() or self.canvas.height() > visible:
            vertical.setValue(top)
        elif bottom > vertical.value() + visible:
            vertical.setValue(bottom - visible)

    def _select_track(self, index: int) -> None:
        if 0 <= index < len(self.tracks):
            self._activate(self.tracks[index])
            self._reveal_active_row()

    def _activate(self, track: TabTrack | None, *, rebuild: bool = False) -> None:
        if self._active is track and not rebuild:
            return
        if self._active is not None and self._active is not track:
            self._switching = True
            if self._clock_timer.isActive():
                self.audio_stop_requested.emit()
                self.stop_requested.emit()
            self.release_playback()
            self.loop_check.setChecked(False)
            self._switching = False
        self.canvas.active = False
        self.canvas.update()
        self._active = track
        self.canvas = self._canvases[track.track_id] if track else self._empty
        self.canvas.active = track is not None
        self.canvas.set_selected_note(track.selected_id if track else None)
        self.document = self.canvas.document
        self._sync_animated_document()
        audio_suffixes = {".wav", ".mp3", ".flac", ".ogg"}
        can_play_audio = bool(track and track.source.source_path.suffix.lower() in audio_suffixes
                              and track.source.source_path.is_file())
        self.play_mode_select.setCurrentIndex(0 if can_play_audio else 1)
        self.track_select.blockSignals(True)
        self.track_select.setCurrentIndex(self.track_select.findData(self.active_id) if track else -1)
        self.track_select.blockSignals(False)
        self.track_select.setToolTip(f"{track.name}\n{track.source.source_path}" if track else "")
        self._refresh_controls()
        self.tab_document_changed.emit(self.document)
        if not rebuild:
            if track is not None:
                self._project_ids.add(track.track_id)
            self._save_library()

    def _refresh_controls(self) -> None:
        self._update_timeline()
        self._update_ready_controls()
        self._update_reset_all_enabled()
        self._update_copy_paste_controls()
        self._load_selected_tab_note()
        self._update_finger_status()

    def _update_copy_paste_controls(self) -> None:
        self.copy_tab_note_button.setEnabled(self._find_tab_note() is not None)
        self.paste_tab_note_button.setEnabled(self._active is not None and self._note_clipboard is not None)

    def _unique_name(self, base: str) -> str:
        used = {track.name for track in self.tracks}
        name = base
        number = 2
        while name in used:
            name = f"{base} ({number})"
            number += 1
        return name

    def _insert_track(self, track: TabTrack, index: int = 0) -> None:
        track.name = self._unique_name(track.name)
        self.tracks.insert(index, track)
        self._project_ids.add(track.track_id)
        self._rebuild_rows(track.track_id)
        self._save_library()

    def _add_from_score(self) -> None:
        if self._score_document is not None:
            self._insert_track(TabTrack.create(self._score_document))

    def _duplicate_track(self) -> None:
        if self._active is None:
            return
        original = self._active
        self._project_ids.add(original.track_id)
        copy = TabTrack.create(original.source, f"{original.name} · Kopie")
        copy.selected_id = original.selected_id
        copy.restore_edits(original.edits_snapshot())
        self._insert_track(copy, self.tracks.index(original) + 1)

    def _rename_track(self) -> None:
        if self._active is None:
            return
        name, ok = QInputDialog.getText(self, "Spur umbenennen", "Spurname", text=self._active.name)
        if ok and name.strip() and name.strip() != self._active.name:
            self._active.name = self._unique_name(name.strip())
            self.track_select.setItemText(self.track_select.currentIndex(),
                                          f"{self.track_select.currentIndex() + 1} · {self._active.name}")
            self.track_select.setToolTip(f"{self._active.name}\n{self._active.source.source_path}")
            self._publish_tab_document()

    def _delete_track(self) -> None:
        track = self._active
        if track is None:
            return
        reply = QMessageBox.question(
            self, "Tabulaturspur löschen",
            f"„{track.name}“ mit allen Tab-Änderungen aus der lokalen Liste löschen? "
            "Die Partitur, Audiodateien und bereits gespeicherte Projektdateien bleiben erhalten.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return
        index = self.tracks.index(track)
        self.tracks.pop(index)
        self._project_ids.discard(track.track_id)
        next_id = self.tracks[min(index, len(self.tracks) - 1)].track_id if self.tracks else None
        self._rebuild_rows(next_id)
        self._save_library()

    def set_document(self, document: ScoreDocument | None) -> None:
        """Keep old results when an upstream edit clears or replaces the score."""
        previous = self._score_document
        self._score_document = document
        self._update_ready_controls()
        if document is None or document == previous:
            return
        for track in self.tracks:
            if track.matches_score(document):
                self._project_ids.add(track.track_id)
                self._activate(track)
                self._reveal_active_row()
                return
        self._add_from_score()

    def _publish_tab_document(self) -> None:
        if self._active is None:
            return
        self._project_ids.add(self._active.track_id)
        self.document = self._active.document()
        self.canvas.set_document(self.document)
        self._sync_animated_document()
        self._resize_rows()
        self.canvas.set_selected_note(self._active.selected_id)
        self._refresh_controls()
        self.tab_document_changed.emit(self.document)
        self._save_library()

    def _update_finger_status(self) -> None:
        document = self.document
        if document is None:
            self.status.setText("Wähle eine Fingersatzalternative im Geigenarrangement.")
            return
        if not document.notes:
            self.status.setText("Leere Spur · Doppelklick auf eine Saite fügt eine Note ein.")
            return
        missing = self._notes_missing_fingerings(document)
        unsupported = self._notes_with_unsupported_fingerings(document)
        low_confidence = sum(
            note.confidence is not None and note.confidence < 0.5 for note in document.notes
        )
        warnings = simultaneous_warnings(events_from_document(document))
        details = [f"{len(document.notes)} Noten"]
        details.append(
            f"{len(missing)} ohne Finger/Saite" if missing else "alle Fingerzahlen vorhanden"
        )
        if unsupported:
            details.append(f"{len(unsupported)} Griff(e) passen nicht zur Tonhöhe")
        if low_confidence:
            details.append(f"{low_confidence} mit niedriger Erkennungssicherheit (<50 %)")
        if warnings:
            details.append(f"{len(warnings)} Mehrstimmigkeit(en) prüfen")
        self.status.setText(" · ".join(details))

    def _find_tab_note(self, note_id: str | None = None) -> ScoreNote | None:
        if self.document is None:
            return None
        selected_id = self._active.selected_id if note_id is None else note_id
        return next((note for note in self.document.notes if note.note_id == selected_id), None)

    def _select_tab_note(self, note_id: str) -> None:
        self._active.selected_id = note_id
        self.canvas.set_selected_note(note_id)
        self._load_selected_tab_note()

    def _copy_selected_tab_note(self, note_id: str | None = None, *_args) -> None:
        if not isinstance(note_id, str):  # QPushButton.clicked supplies a checked bool.
            note_id = None
        note = self._find_tab_note(note_id)
        if note is None:
            self.status.setText("Wähle zuerst eine Note zum Kopieren aus.")
            return
        self._note_clipboard = note
        self._paste_cursor_beat = note.end_beat
        self._update_copy_paste_controls()
        self.status.setText(
            f"{self.canvas._note_name(note.midi_note)} kopiert · Einfügen startet am Ende der Note."
        )
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _paste_copied_tab_note(self, *_args) -> None:
        source = self._note_clipboard
        if source is None or self._active is None or self.document is None:
            self.status.setText("Kopiere zuerst eine Note aus der Tabulatur.")
            return
        start = source.end_beat if self._paste_cursor_beat is None else self._paste_cursor_beat
        duration = source.end_beat - source.start_beat
        pasted = replace(
            source,
            note_id=f"tab-{uuid4().hex}",
            start_beat=start,
            end_beat=start + duration,
            timing_source="manual",
            fingering_source="manual" if source.finger is not None else "unassigned",
        )
        updates = self._ripple_updates(pasted, start, duration)
        if self._overlaps_after_updates(pasted, updates):
            self.status.setText(
                "Einfügen abgelehnt: Eine Note auf derselben Saite überdeckt die Einfügestelle. Setze den Cursor an eine freie Stelle."
            )
            return
        self._active.selected_id = pasted.note_id
        self._paste_cursor_beat = pasted.end_beat
        self._store_tab_notes(updates)
        self._load_selected_tab_note()
        self.status.setText(
            f"{self.canvas._note_name(pasted.midi_note)} bei Schlag {pasted.start_beat:g} eingefügt. "
            + (f"{len(updates) - 1} spätere Note(n) verschoben." if len(updates) > 1 else "")
        )
        self.canvas.setFocus(Qt.FocusReason.OtherFocusReason)

    def _seek_from_canvas(self, seconds: float) -> None:
        if self.document is None:
            return
        end = self.seek_slider.maximum() / 1000
        seconds = max(0.0, seconds)
        if self._clock_timer.isActive() and seconds >= end:
            seconds = end
            self._pause_tab_playback()
        if self._loop_enabled and not self._loop_start_seconds <= seconds < self._loop_end_seconds:
            self.loop_check.setChecked(False)
        self._loop_pending = False
        self.set_playhead(seconds)
        if self._note_clipboard is not None:
            self._paste_cursor_beat = seconds * self.document.settings.tempo_bpm / 60.0
        # While editing, keep the insertion cursor in the empty space after
        # the last note. There is no preview audio to reposition there.
        if seconds > end:
            return
        audio_suffixes = {".wav", ".mp3", ".flac", ".ogg"}
        if (
            self.play_mode_select.currentData() == "audio"
            and self.document.source_path.suffix.lower() in audio_suffixes
            and self.document.source_path.is_file()
        ):
            self._clock_mode = "audio"
            self._clock_source_path = self.document.source_path.expanduser().resolve()
            self.audio_seek_requested.emit(
                str(self._clock_source_path), max(0.0, seconds - self._sync_offset_seconds),
            )
        else:
            self._clock_mode = "score"
            self._clock_source_path = None
            self.seek_requested.emit(self.document, max(0.0, seconds))

    def _set_grip_fields(self, note: ScoreNote) -> None:
        self._mark_finger(note.finger)
        for control, value in (
            (self.tab_string_select, note.string),
            (self.tab_position_select, note.position or 1),
        ):
            previous = control.blockSignals(True)
            control.setCurrentIndex(control.findData(value) if value is not None else -1)
            control.blockSignals(previous)
        selected_placement = infer_finger_placement(
            note.midi_note, note.string, note.finger, note.position,
        )
        self._set_placement_choices(note.finger, selected_placement)

    def _set_placement_choices(self, finger: int | None, selected: str | None = None) -> None:
        labels = {
            "open": "Offen",
            "low": "Tief",
            "normal": "Normal",
            "high": "Hoch",
        }
        options = placements_for_finger(finger, include_extensions=True)
        previous = self.tab_placement_select.blockSignals(True)
        self.tab_placement_select.clear()
        for placement in options:
            self.tab_placement_select.addItem(labels[placement], placement)
        if options:
            index = self.tab_placement_select.findData(selected)
            if index < 0:
                index = self.tab_placement_select.findData("normal")
            if index < 0:
                index = 0
            self.tab_placement_select.setCurrentIndex(index)
        self.tab_placement_select.setEnabled(bool(options))
        self.tab_placement_select.blockSignals(previous)

    def _mark_finger(self, finger: int | None) -> None:
        self.tab_fingers.setExclusive(False)
        for button in self.tab_fingers.buttons():
            button.setChecked(self.tab_fingers.id(button) == finger)
        self.tab_fingers.setExclusive(True)

    def _enter_finger(self, finger: int) -> None:
        self.tab_fingers.button(finger).click()

    def _finger(self) -> int | None:
        finger = self.tab_fingers.checkedId()
        return finger if finger >= 0 else None

    def _choose_suggested_grip(self, index: int) -> None:
        note = self._find_tab_note()
        if note is None or index < 1:
            return
        option = self._grip_suggestions[index - 1]
        self.tab_grip_suggestions.setCurrentIndex(0)
        self._set_grip_fields(replace(
            note, string=option.string, position=option.hand_position,
            finger=option.physical_finger,
        ))
        self._set_placement_choices(option.physical_finger, option.placement)
        self._finger_selection_changed()

    def _finger_selection_changed(self, *_args) -> None:
        note = self._find_tab_note()
        if note is None:
            return
        finger = self._finger()
        string = self.tab_string_select.currentData()
        position = self.tab_position_select.currentData() or 1
        placement = self.tab_placement_select.currentData()
        if finger is not None:
            available = placements_for_finger(finger, include_extensions=True)
            if placement not in available:
                placement = "normal" if "normal" in available else available[0]
                self._set_placement_choices(finger, placement)
        if finger == 0:
            position = 1
            index = self.tab_position_select.findData(1)
            if index >= 0 and self.tab_position_select.currentIndex() != index:
                previous = self.tab_position_select.blockSignals(True)
                self.tab_position_select.setCurrentIndex(index)
                self.tab_position_select.blockSignals(previous)
        pitch = note.midi_note
        if finger is not None and string is not None:
            try:
                pitch = manual_grip_pitch(
                    string, finger, position, placement,
                    tuning=ViolinTuning(self.animated_view.a4_reference.value()),
                )
            except ValueError as exc:
                self.status.setText(f"Griff nicht möglich: {exc}")
                self._set_grip_fields(note)
                return
        updated = replace(
            note,
            midi_note=pitch,
            string=string,
            position=position,
            finger=finger,
            fingering_source="manual",
        )
        if updated == note:
            return
        if updated.string != note.string and self._overlaps_on_string(updated):
            self._set_grip_fields(note)
            self.status.setText("Auf dieser Saite liegt bereits eine Note. Ändere zuerst Start oder Dauer.")
            return
        # A grip change saves independently of unapplied timing fields, while
        # replacing the pitch field with the pitch implied by the chosen grip.
        draft = (self.tab_start_spin.value(), self.tab_duration_spin.value())
        self._store_tab_note(updated)
        for field, value in zip((self.tab_start_spin, self.tab_duration_spin), draft):
            field.setValue(value)
        self.tab_pitch_spin.blockSignals(True)
        self.tab_pitch_spin.setValue(updated.midi_note)
        self.tab_pitch_spin.blockSignals(False)
        self._refresh_tab_grip_options()
        if updated.midi_note != note.midi_note:
            self.status.setText(
                f"Griff übernommen · {self.canvas._note_name(updated.midi_note)} · "
                "Wiedergabe auf Violinvorschau umgestellt."
            )

    def _set_tab_edit_enabled(self, enabled: bool) -> None:
        for control in (
            self.tab_pitch_spin,
            self.tab_start_spin,
            self.tab_duration_spin,
            self.tab_string_select,
            self.tab_position_select,
            self.tab_placement_select,
            *self.tab_fingers.buttons(),
            self.tab_grip_suggestions,
            self.apply_tab_edit_button,
            self.reset_tab_edit_button,
            self.remove_tab_note_button,
        ):
            control.setEnabled(enabled)

    def _update_reset_all_enabled(self) -> None:
        track = self._active
        self.reset_all_tab_button.setEnabled(
            bool(track and (track.overrides or track.removed or track.added))
        )

    def _update_ready_controls(self) -> None:
        for control in (self.track_select, self.duplicate_button, self.rename_button, self.delete_track_button):
            control.setEnabled(self._active is not None)
        self.add_score_button.setEnabled(self._score_document is not None)
        self.empty_state.action.setText("Aus Partitur hinzufügen" if self._score_document else "Noten importieren")
        self.edit_melody_button.setEnabled(self._score_document is not None)
        self.edit_fingering_button.setEnabled(self._score_document is not None)
        self.import_score_button.setEnabled(True)
        self.export_json_button.setEnabled(self._active is not None)
        self.export_svg_button.setEnabled(self._active is not None)
        ready = bool(self.document and self.document.notes)
        for control in (
            self.check_fingers_button,
            self.play_button,
            self.pause_button,
            self.stop_button,
            self.seek_slider,
            self.skip_back_button,
            self.skip_forward_button,
        ):
            control.setEnabled(ready)

    def _load_selected_tab_note(self) -> None:
        note = self._find_tab_note()
        self._set_tab_edit_enabled(note is not None)
        if note is None or self.document is None:
            self.selected_note_label.setText("Note auswählen")
            self.selected_note_label.setToolTip("")
            self.reset_tab_edit_button.setToolTip("Note zurücksetzen")
            self.tab_grip_suggestions.clear()
            self._mark_finger(None)
            self._update_copy_paste_controls()
            for control in (self.tab_string_select, self.tab_position_select, self.tab_placement_select):
                previous = control.blockSignals(True)
                control.setCurrentIndex(-1)
                control.blockSignals(previous)
            self.tab_placement_select.setEnabled(False)
            return
        max_end = max((item.end_beat for item in self.document.notes), default=note.end_beat)
        self.tab_start_spin.setRange(0.0, max(0.0, max_end + 4.0))
        self.tab_duration_spin.setRange(0.125, max(0.125, max_end + 4.0))
        self.tab_start_spin.setValue(note.start_beat)
        self.tab_duration_spin.setValue(self._note_duration(note))
        self.tab_pitch_spin.blockSignals(True)
        self.tab_pitch_spin.setValue(note.midi_note)
        self.tab_pitch_spin.blockSignals(False)
        self.reset_tab_edit_button.setToolTip(
            "Neue Note verwerfen" if note.note_id in self._active.added else "Note zurücksetzen"
        )
        self._set_grip_fields(note)
        self._refresh_tab_grip_options()
        self._update_copy_paste_controls()

    @staticmethod
    def _note_duration(note: ScoreNote) -> float:
        return max(0.0, note.end_beat - note.start_beat)

    def _refresh_tab_grip_options(self, *_args) -> None:
        if self._find_tab_note() is None:
            return
        pitch = self.tab_pitch_spin.value()
        self._grip_suggestions = sorted(
            fingering_candidates(
                pitch,
                profile=FingeringProfile.advanced(),
                tuning=ViolinTuning(self.animated_view.a4_reference.value()),
            ),
            key=lambda option: (
                option.hand_position, option.string, option.physical_finger, option.placement,
            ),
        )
        suggestions = self.tab_grip_suggestions
        suggestions.clear()
        suggestions.addItem("Griffvorschläge …" if self._grip_suggestions else "Kein Vorschlag")
        suggestions.setEnabled(bool(self._grip_suggestions))
        for option in self._grip_suggestions:
            position = ROMAN_POSITIONS[option.hand_position - 1]
            placement = {"open": "offen", "low": "tief", "standard": "normal", "high": "hoch"}[
                option.placement
            ]
            suggestions.addItem(
                f"{option.string} · {option.physical_finger} · {position}. Lage · {placement}"
            )

        grip = (
            self.tab_string_select.currentData(),
            self.tab_position_select.currentData(),
            self._finger(),
        )
        if None in grip:
            hint = "Griff ergänzen"
        elif any((option.string, option.hand_position, option.physical_finger) == grip for option in self._grip_suggestions):
            hint = "Griff entspricht einem Vorschlag"
        else:
            hint = "Freier Griff außerhalb der Vorschläge"
        note = self._find_tab_note()
        finger_label = finger_symbol_for_grip(
            note.midi_note, note.string, note.finger, note.position,
        ) if note is not None else "?"
        self.selected_note_label.setText(f"{self.canvas._note_name(pitch)}   ·   Griff {finger_label}")
        self.selected_note_label.setToolTip(f"{hint} · Violinvorschau folgt dem MIDI-Ton.")

    def _overlaps_on_string(self, updated: ScoreNote) -> bool:
        return self.document is not None and updated.string is not None and any(
            note.note_id != updated.note_id
            and note.string == updated.string
            and updated.start_beat < note.end_beat - 1e-8
            and updated.end_beat > note.start_beat + 1e-8
            for note in self.document.notes
        )

    def _ripple_updates(self, primary: ScoreNote, from_beat: float, delta: float) -> tuple[ScoreNote, ...]:
        updates = [primary]
        if self.document is None or delta <= 1e-9:
            return tuple(updates)
        updates.extend(
            replace(
                note,
                start_beat=note.start_beat + delta,
                end_beat=note.end_beat + delta,
            )
            for note in self.document.notes
            if note.note_id != primary.note_id and note.start_beat >= from_beat - 1e-8
        )
        return tuple(updates)

    def _overlaps_after_updates(self, primary: ScoreNote, updates: tuple[ScoreNote, ...]) -> bool:
        if self.document is None or primary.string is None:
            return False
        updated_by_id = {note.note_id: note for note in updates}
        candidates = [updated_by_id.get(note.note_id, note) for note in self.document.notes]
        if primary.note_id not in updated_by_id:
            candidates.append(primary)
        for note in candidates:
            if (
                note.note_id != primary.note_id
                and note.string == primary.string
                and primary.start_beat < note.end_beat - 1e-8
                and primary.end_beat > note.start_beat + 1e-8
            ):
                return True
        return False

    def _apply_tab_edit(self) -> None:
        current = self._find_tab_note()
        if current is None or self.document is None or self.source_document is None:
            return
        start = self.tab_start_spin.value()
        end = start + self.tab_duration_spin.value()
        latest_end = max((note.end_beat for note in self.document.notes), default=end)
        if end > latest_end + 4.0 + 1e-8:
            QMessageBox.warning(self, "Zeit außerhalb der Tabulatur", "Die Note darf höchstens vier Schläge hinter das bisherige Tabulaturende verschoben werden.")
            return
        updated = replace(current, midi_note=self.tab_pitch_spin.value(), start_beat=start, end_beat=end)
        extends_in_place = abs(start - current.start_beat) < 1e-8 and end > current.end_beat + 1e-8
        delta = end - current.end_beat if extends_in_place else 0.0
        updates = self._ripple_updates(updated, current.end_beat, delta)
        if self._overlaps_after_updates(updated, updates):
            QMessageBox.warning(self, "Noten überschneiden sich", "Verschiebe die Note in eine freie Stelle der Saite.")
            return
        self._store_tab_notes(updates)
        if extends_in_place and len(updates) > 1:
            self.status.setText(f"Note verlängert · {len(updates) - 1} spätere Note(n) nach hinten verschoben.")

    def _store_tab_note(self, updated: ScoreNote) -> None:
        self._store_tab_notes((updated,))

    def _store_tab_notes(self, updates: tuple[ScoreNote, ...]) -> None:
        if self.source_document is None:
            return
        source_notes = {note.note_id: note for note in self.source_document.notes}
        for updated in updates:
            previous = self._find_tab_note(updated.note_id)
            if previous is not None:
                if updated.midi_note != previous.midi_note:
                    updated = replace(updated, pitch_source="manual")
                if (updated.start_beat, updated.end_beat) != (previous.start_beat, previous.end_beat):
                    updated = replace(updated, timing_source="manual")
                if (updated.string, updated.finger, updated.position) != (
                    previous.string, previous.finger, previous.position,
                ):
                    updated = replace(updated, fingering_source="manual")
            if previous is None or (updated.midi_note, updated.start_beat, updated.end_beat) != (
                previous.midi_note, previous.start_beat, previous.end_beat,
            ):
                # The original recording cannot reflect inserted or retimed notes.
                violin_index = self.play_mode_select.findData("violin")
                if violin_index >= 0:
                    self.play_mode_select.setCurrentIndex(violin_index)
            source_note = source_notes.get(updated.note_id)
            if updated.note_id in self._active.added or source_note is None:
                self._active.added[updated.note_id] = updated
            elif source_note == updated:
                self._active.overrides.pop(updated.note_id, None)
            else:
                self._active.overrides[updated.note_id] = updated
        self._publish_tab_document()

    def _add_tab_note(self, requested_start: float, string: str) -> None:
        if self.document is None or self._active is None or string not in {name for name, _ in VIOLIN_STRINGS}:
            return
        start = round(max(0.0, requested_start) * 8.0) / 8.0
        duration = 0.5
        open_pitch = dict(VIOLIN_STRINGS)[string]
        note = ScoreNote(
            note_id=f"tab-{uuid4().hex}",
            midi_note=open_pitch,
            start_beat=start,
            end_beat=start + duration,
            string=string,
            finger=0,
            position=1,
            pitch_source="manual",
            timing_source="manual",
            fingering_source="manual",
        )
        updates = self._ripple_updates(note, start, duration)
        if self._overlaps_after_updates(note, updates):
            self.status.setText(
                "Auf der gewählten Saite liegt eine Note, die den Einfügepunkt überdeckt. Wähle eine freie Stelle."
            )
            return
        self._active.selected_id = note.note_id
        self._store_tab_notes(updates)
        shifted = len(updates) - 1
        self.status.setText(
            f"Leere {string}-Saite bei Schlag {start:g} eingefügt. "
            + (f"{shifted} spätere Note(n) wurden nach hinten verschoben." if shifted else "")
        )

    def _apply_canvas_drag(
        self,
        note_id: str,
        requested_start: float,
        requested_end: float,
        target_string: object,
        drag_kind: str,
    ) -> None:
        current = self._find_tab_note(note_id)
        if current is None or self.document is None:
            return
        minimum_duration = 0.125
        latest_end = max((note.end_beat for note in self.document.notes), default=current.end_beat)
        if drag_kind == "resize-start":
            end = current.end_beat
            start = round(max(0.0, requested_start) * 8.0) / 8.0
            start = min(start, end - minimum_duration)
        elif drag_kind == "resize-end":
            start = current.start_beat
            end = round(max(0.0, requested_end) * 8.0) / 8.0
            end = max(start + minimum_duration, min(end, latest_end + 4.0))
        else:
            duration = self._note_duration(current)
            maximum_start = max(0.0, latest_end + 4.0 - duration)
            start = round(min(maximum_start, max(0.0, requested_start)) * 8.0) / 8.0
            start = min(start, maximum_start)
            end = start + duration

        string = current.string
        if drag_kind == "move" and target_string in {name for name, _ in VIOLIN_STRINGS}:
            string = str(target_string)
        updated = replace(current, start_beat=start, end_beat=end, string=string)
        extends_note = drag_kind == "resize-end" and end > current.end_beat + 1e-8
        delta = end - current.end_beat if extends_note else 0.0
        updates = self._ripple_updates(updated, current.end_beat, delta)
        if self._overlaps_after_updates(updated, updates):
            self.status.setText("Änderung abgelehnt: Auf derselben Saite würde eine Note überdeckt. Andere Saiten dürfen gleichzeitig klingen.")
            return

        self._store_tab_notes(updates)
        action = "verlängert/gekürzt" if drag_kind.startswith("resize") else "verschoben"
        moved = len(updates) - 1
        self.status.setText(
            f"Tabulaturnote {action}. "
            + (f"{moved} spätere Note(n) nach hinten verschoben." if extends_note and moved else "")
        )

    def _remove_selected_tab_note(self, *_args) -> None:
        current = self._find_tab_note()
        if current is None or self.document is None:
            return
        visible_before = [note.note_id for note in self.document.notes]
        index = visible_before.index(current.note_id)
        visible_after = [note_id for note_id in visible_before if note_id != current.note_id]
        if current.note_id in self._active.added:
            self._active.added.pop(current.note_id, None)
        else:
            self._active.removed.add(current.note_id)
        self._active.overrides.pop(current.note_id, None)
        self._active.selected_id = visible_after[min(index, len(visible_after) - 1)] if visible_after else None
        self._publish_tab_document()
        self.status.setText(f"{self.canvas._note_name(current.midi_note)} aus Tabulatur und Play-Along entfernt.")

    def _reset_entire_tab(self) -> None:
        if self.source_document is None:
            return
        self._active.overrides.clear()
        self._active.removed.clear()
        self._active.added.clear()
        self._active.selected_id = self.source_document.notes[0].note_id if self.source_document.notes else None
        self._publish_tab_document()

    def _reset_selected_tab_note(self) -> None:
        current = self._find_tab_note()
        if current is None or self.source_document is None:
            return
        if current.note_id in self._active.added:
            self._remove_selected_tab_note()
            return
        self._active.overrides.pop(current.note_id, None)
        self._publish_tab_document()

    def overrides_snapshot(self) -> dict[str, object]:
        return self._active.edits_snapshot() if self._active else {}

    def restore_overrides(self, payload: object) -> None:
        if self._active is not None:
            self._active.restore_edits(payload)
            self._publish_tab_document()

    def project_tracks(self, audio_paths: set[Path]) -> list[TabTrack]:
        """Bundle this project's tabs without copying unrelated local recordings."""
        paths = set(audio_paths)
        if not paths and self._active is not None:
            paths.add(self._active.source.source_path.resolve())
        return [
            track for track in self.tracks
            if track.track_id in self._project_ids or track.source.source_path.resolve() in paths
        ]

    def restore_project(
        self, score: ScoreDocument | None, incoming: list[TabTrack], active_id: str | None,
    ) -> None:
        ids = {track.track_id for track in incoming}
        if len(ids) != len(incoming):
            raise ValueError("Doppelte Tabulaturspur im Projekt.")
        self._score_document = score
        self._project_ids.clear()
        remaining = list(self.tracks)
        for track in incoming:
            if score is not None and track.matches_score(score):
                track.source = score
            # Legacy projects have no track ID. Reuse an identical local copy.
            if active_id is None and len(incoming) == 1:
                match = next((
                    item for item in remaining
                    if item.source.source_path == track.source.source_path and item.same_content(track)
                ), None)
                if match is not None:
                    track.track_id = match.track_id
            self._project_ids.add(track.track_id)
            existing = next((item for item in remaining if item.track_id == track.track_id), None)
            if existing is None:
                continue
            if existing.same_content(track):
                remaining.remove(existing)
            else:
                # Preserve edits made after this project snapshot was written.
                existing.track_id = uuid4().hex
                existing.name = self._unique_name(f"{existing.name} · Lokal")
        self.tracks = incoming + remaining
        self._draw_playhead(0.0)
        self._rebuild_rows(active_id if incoming else self.active_id)
        self._save_library()

    @staticmethod
    def _notes_missing_fingerings(document: ScoreDocument) -> tuple[ScoreNote, ...]:
        valid_strings = {"E", "A", "D", "G"}
        return tuple(
            note
            for note in document.notes
            if note.string not in valid_strings or note.finger not in (0, 1, 2, 3, 4)
        )

    @staticmethod
    def _notes_with_unsupported_fingerings(document: ScoreDocument) -> tuple[ScoreNote, ...]:
        profile = FingeringProfile.advanced()
        return tuple(
            note for note in document.notes
            if note.string in {"E", "A", "D", "G"}
            and note.finger in (0, 1, 2, 3, 4)
            and infer_finger_placement(note.midi_note, note.string, note.finger, note.position) is None
            and not any(
                candidate.string == note.string
                and candidate.physical_finger == note.finger
                and (note.position is None or candidate.hand_position == note.position)
                for candidate in fingering_candidates(note.midi_note, profile=profile)
            )
        )

    def check_finger_assignments(self) -> None:
        if self.document is None:
            return
        missing = self._notes_missing_fingerings(self.document)
        unsupported = self._notes_with_unsupported_fingerings(self.document)
        if not missing and not unsupported:
            QMessageBox.information(
                self,
                "Fingerzahlen geprüft",
                f"Alle {len(self.document.notes)} Tabulaturnoten haben eine Saite und eine Fingerzahl.",
            )
            return
        missing_lines = [
            f"{self.canvas._note_name(note.midi_note)} · Schlag {note.start_beat:g} · "
            f"{'Saite fehlt' if note.string not in {'E', 'A', 'D', 'G'} else 'Finger ungültig' if note.finger not in (0, 1, 2, 3, 4) else 'Finger fehlt'}"
            for note in missing[:20]
        ]
        missing_ids = {note.note_id for note in missing}
        missing_lines.extend(
            f"{self.canvas._note_name(note.midi_note)} · Schlag {note.start_beat:g} · "
            "gewählte Saite/Finger/Lage passt nicht zu dieser MIDI-Tonhöhe"
            for note in unsupported[:20] if note.note_id not in missing_ids
        )
        total_issues = len(missing) + sum(note.note_id not in missing_ids for note in unsupported)
        missing_lines = missing_lines[:20]
        if total_issues > len(missing_lines):
            missing_lines.append(f"… und {total_issues - len(missing_lines)} weitere")
        QMessageBox.warning(
            self,
            "Fingerzahlen prüfen",
            f"Bei {total_issues} von {len(self.document.notes)} Noten fehlen Angaben oder die freie Griffwahl "
            "passt nicht zur MIDI-Tonhöhe. Du kannst sie im Tab-Editor weiter frei ändern.\n\n"
            + "\n".join(missing_lines),
        )

    @staticmethod
    def _time_text(seconds: float) -> str:
        tenths = int(seconds * 10)
        return f"{tenths // 600:02}:{tenths % 600 / 10:04.1f}"

    def _play_mode_changed(self) -> None:
        if self._clock_timer.isActive():
            self._pause_tab_playback()
        self._update_timeline()

    def _update_timeline(self) -> None:
        duration = self.canvas.duration_seconds
        if (self.document and self.play_mode_select.currentData() == "audio"
                and isinstance(self._audio_player, QMediaPlayer)):
            path = self.document.source_path.expanduser().resolve()
            if self._audio_player.property("originalSource") == str(path):
                length = self._audio_player.duration()
                if length > 0:
                    duration = max(0.0, length / 1000 + self._sync_offset_seconds)
        with QSignalBlocker(self.seek_slider):
            self.seek_slider.setRange(0, round(duration * 1000))
            self.seek_slider.setValue(round(self._playhead * 1000))
        self.duration_label.setText(self._time_text(duration))

    def _skip(self, seconds: float) -> None:
        self._seek_from_canvas(min(self._playhead + seconds, self.seek_slider.maximum() / 1000))

    def _draw_playhead(self, seconds: float) -> None:
        self._playhead = max(0.0, seconds)
        self.clock_label.setText(self._time_text(self._playhead))
        if not self.seek_slider.isSliderDown():
            with QSignalBlocker(self.seek_slider):
                self.seek_slider.setValue(round(self._playhead * 1000))
        for canvas in self._canvases.values():
            canvas.set_playhead(self._playhead)
        self.animated_view.set_time(self._playhead)

    def set_playhead(self, seconds: float) -> None:
        """Display a timestamp. Notifications from other pages must never start audio."""
        if self._switching or self.canvas._seek_pending or self.seek_slider.isSliderDown():
            return
        self._draw_playhead(seconds)
        self._follow_playhead()

    def _follow_playhead(self) -> None:
        if self.document is None or not self.follow_check.isChecked():
            return
        playhead_x = self.canvas.LEFT + self._playhead * self.canvas.PIXELS_PER_SECOND
        viewport_width = self.scroll.viewport().width()
        horizontal = self.scroll.horizontalScrollBar()
        current_left = horizontal.value()
        safe_left = current_left + viewport_width * 0.18
        safe_right = current_left + viewport_width * 0.76
        if playhead_x < safe_left or playhead_x > safe_right:
            target = round(playhead_x - viewport_width * 0.38)
            horizontal.setValue(max(0, min(horizontal.maximum(), target)))

    def _play_tab_document(self) -> None:
        if self.document is None or not self.document.notes or self._clock_timer.isActive():
            return
        self._update_timeline()
        end = self.seek_slider.maximum() / 1000
        seconds = self._playhead if self._playhead < end else 0.0
        self._loop_pending = False
        if self.play_mode_select.currentData() == "audio":
            source = self.document.source_path.expanduser().resolve()
            if source.suffix.lower() not in {".wav", ".mp3", ".flac", ".ogg"} or not source.is_file():
                self.status.setText("Für diese Spur ist keine abspielbare Audiodatei verfügbar. Wähle die Violinvorschau.")
                return
            self.stop_requested.emit()
            self._clock_mode = "audio"
            self._clock_source_path = source
            media_time = max(0.0, seconds - self._sync_offset_seconds)
            self.audio_play_requested.emit(str(source), media_time, self._playback_speed)
        else:
            self.audio_stop_requested.emit()
            self._clock_mode = "score"
            self._clock_source_path = None
            self.score_speed_requested.emit(self._playback_speed)
            self.seek_requested.emit(self.document, seconds)
            self.play_requested.emit(self.document)
        self._clock_timer.start()

    def set_playback_clock(
        self, audio_player, score_page, source_pending: Callable[[Path], bool] | None = None,
    ) -> None:
        self._audio_player = audio_player
        self._score_page = score_page
        self._source_pending = source_pending
        if hasattr(audio_player, "stream_preparing"):
            audio_player.stream_preparing.connect(self._set_audio_preparing)
        if isinstance(audio_player, QMediaPlayer):
            audio_player.durationChanged.connect(self._update_timeline)
        self._update_timeline()

    def _set_audio_preparing(self, preparing: bool) -> None:
        self._audio_preparing = bool(preparing)

    def set_volume(self, percentage: int) -> None:
        value = max(0, min(100, int(percentage)))
        with QSignalBlocker(self.volume_slider):
            self.volume_slider.setValue(value)
        self.volume_slider.setToolTip(f"Wiedergabelautstärke · {value} %")

    def _volume_slider_changed(self, percentage: int) -> None:
        self.volume_slider.setToolTip(f"Wiedergabelautstärke · {percentage} %")
        self.volume_changed.emit(percentage)

    def release_playback(self) -> None:
        """Hand control to the main player without changing its track or position."""
        if (
            self._clock_timer.isActive()
            and self._clock_mode == "audio"
            and self._audio_player is not None
            and self._clock_source_path is not None
            and self._audio_player.property("originalSource") == str(self._clock_source_path)
        ):
            self._draw_playhead(
                max(0, self._audio_player.position()) / 1000.0 + self._sync_offset_seconds
            )
        elif (
            self._clock_timer.isActive()
            and self._clock_mode == "score"
            and self._score_page is not None
            and getattr(self._score_page, "_playback_document", None) == self.document
            and getattr(self._score_page, "_player", None) is not None
            and self._score_page._player.playbackState() == QMediaPlayer.PlaybackState.PlayingState
        ):
            self._draw_playhead(max(0, self._score_page._player.position()) / 1000.0)
        self._clock_timer.stop()
        self._clock_source_path = None
        self._loop_pending = False

    def _matches_audio_source(self) -> bool:
        return (
            self._clock_timer.isActive()
            and self._clock_mode == "audio"
            and self._audio_player is not None
            and self._clock_source_path is not None
            and self._audio_player.property("originalSource") == str(self._clock_source_path)
        )

    def _poll_playback_clock(self) -> None:
        if (not self._clock_timer.isActive() or self._switching
                or self.canvas._seek_pending or self.seek_slider.isSliderDown()):
            return
        if self._clock_mode == "audio":
            # A requested stem can still be loading while a different file plays.
            if not self._matches_audio_source():
                if (self._source_pending and self._clock_source_path
                        and not self._source_pending(self._clock_source_path)):
                    self.release_playback()
                return
            # paplay playback starts after a temporary WAV has been rendered.
            # Keep ownership of the tab clock during this short preparation.
            if self._audio_preparing:
                return
            player = self._audio_player
            offset = self._sync_offset_seconds
        else:
            # Rendering the violin preview is asynchronous. Keep ownership of
            # this clock until its media source has actually started playing.
            rendering = getattr(self._score_page, "is_rendering_document", None)
            if callable(rendering) and rendering(self.document) is True:
                return
            player = getattr(self._score_page, "_player", None)
            if player is None or self._score_page._playback_document != self.document:
                self.release_playback()
                return
            offset = 0.0
        if player.playbackState() != QMediaPlayer.PlaybackState.PlayingState:
            if (self._clock_mode == "audio" and self._source_pending and self._clock_source_path
                    and self._source_pending(self._clock_source_path)):
                return
            self.release_playback()
            return
        seconds = player.position() / 1000.0 + offset
        if self._loop_enabled and self._loop_end_seconds > self._loop_start_seconds:
            if seconds < self._loop_end_seconds:
                self._loop_pending = False
            elif not self._loop_pending:
                self._loop_pending = True
                # Seek only the verified, playing media. A loop must never select
                # a file, rebuild a score or restart a paused transport.
                player.setPosition(max(0, round((self._loop_start_seconds - offset) * 1000)))
                self._draw_playhead(self._loop_start_seconds)
                return
        self.set_playhead(seconds)

    def set_score_playhead(self, seconds: float) -> None:
        if not self._clock_timer.isActive() or self._clock_mode == "score":
            self.set_playhead(seconds)

    def set_audio_playhead(self, milliseconds: int) -> None:
        if self._matches_audio_source() and not self._audio_preparing:
            self.set_playhead(milliseconds / 1000.0 + self._sync_offset_seconds)

    def _pause_tab_playback(self) -> None:
        self.release_playback()
        if self._clock_mode == "audio":
            self.audio_pause_requested.emit()
        else:
            self.pause_requested.emit()

    def _stop_playback(self) -> None:
        self.release_playback()
        self.audio_stop_requested.emit()
        self.stop_requested.emit()
        self._draw_playhead(0.0)

    def _set_playback_speed(self, speed: float) -> None:
        self._playback_speed = speed
        if not self._clock_timer.isActive():
            return
        if self._clock_mode == "audio":
            self.audio_speed_requested.emit(speed)
        else:
            self.score_speed_requested.emit(speed)

    def _set_sync_offset(self, seconds: float) -> None:
        self._sync_offset_seconds = seconds
        self._update_timeline()
        if self._matches_audio_source():
            self.set_playhead(self._audio_player.position() / 1000.0 + seconds)

    def _toggle_loop(self, enabled: bool) -> None:
        self._loop_enabled = enabled
        self._loop_pending = False
        self.loop_check.setText("Loop an" if enabled else "Loop aus")
        if enabled and self._loop_end_seconds <= self._loop_start_seconds:
            self._loop_enabled = False
            self.loop_check.setChecked(False)
            self.status.setText("Setze den Loop-Endpunkt B nach dem Startpunkt A.")

    def _set_loop_start(self) -> None:
        self._loop_start_seconds = self._playhead
        blocker = self.loop_start_spin.blockSignals(True)
        self.loop_start_spin.setValue(self._loop_start_seconds)
        self.loop_start_spin.blockSignals(blocker)
        if self._loop_end_seconds <= self._loop_start_seconds:
            self._loop_end_seconds = self._loop_start_seconds + 1.0
            blocker = self.loop_end_spin.blockSignals(True)
            self.loop_end_spin.setValue(self._loop_end_seconds)
            self.loop_end_spin.blockSignals(blocker)

    def _set_loop_end(self) -> None:
        self._loop_end_seconds = max(self._loop_start_seconds + 0.1, self._playhead)
        blocker = self.loop_end_spin.blockSignals(True)
        self.loop_end_spin.setValue(self._loop_end_seconds)
        self.loop_end_spin.blockSignals(blocker)

    def _set_loop_values(self, *_args) -> None:
        self._loop_start_seconds = self.loop_start_spin.value()
        self._loop_end_seconds = self.loop_end_spin.value()
        if self._loop_end_seconds <= self._loop_start_seconds:
            self.loop_check.setChecked(False)

