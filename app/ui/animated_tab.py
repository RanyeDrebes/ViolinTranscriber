"""Time-addressed vertical violin tablature and optional fingerboard view."""

from __future__ import annotations

from math import isfinite

from PySide6.QtCore import QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from app.tablature.events import TablatureEvent, ViolinTuning
from app.tablature.fingering import FingeringProfile
from app.tablature.timing import EventTimeline
from app.ui.design import icon
from app.video.playalong import TAB_COLORS, draw_tab_lanes, grip_color


_STRINGS = ("G", "D", "A", "E")


class AnimatedTabCanvas(QWidget):
    """Four time-addressed string lanes with proportional-duration note blocks."""

    seek_requested = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.timeline = EventTimeline(())
        self.current_time = 0.0
        self.pixels_per_second = 82.0
        self.look_ahead = 5.2
        self.string_order = _STRINGS
        self.color_scheme = "Studio"
        self.show_pitch = True
        self.show_midi = False
        self.tuning = ViolinTuning()
        self.active_event_ids: tuple[str, ...] = ()
        self.setMinimumHeight(146)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def set_events(self, events: tuple[TablatureEvent, ...]) -> None:
        self.timeline = EventTimeline(events)
        self.update()

    def set_time(self, seconds: float) -> None:
        self.current_time = max(0.0, seconds)
        self.active_event_ids = tuple(event.event_id for event in self.timeline.active(self.current_time))
        self.update()

    def set_preferences(
        self,
        *,
        pixels_per_second: float | None = None,
        look_ahead: float | None = None,
        string_order: tuple[str, ...] | None = None,
        color_scheme: str | None = None,
        show_pitch: bool | None = None,
        show_midi: bool | None = None,
        tuning: ViolinTuning | None = None,
    ) -> None:
        if pixels_per_second is not None:
            if not isfinite(pixels_per_second) or pixels_per_second <= 0:
                raise ValueError("Pixels per second must be positive.")
            self.pixels_per_second = pixels_per_second
        if look_ahead is not None:
            if not isfinite(look_ahead) or look_ahead < 0:
                raise ValueError("Look-ahead must not be negative.")
            self.look_ahead = look_ahead
        if string_order is not None:
            if set(string_order) != set(_STRINGS):
                raise ValueError("String lane order must contain each violin string once.")
            self.string_order = string_order
        if color_scheme is not None:
            if color_scheme not in TAB_COLORS:
                raise ValueError("Unknown tab color scheme.")
            self.color_scheme = color_scheme
        if show_pitch is not None:
            self.show_pitch = show_pitch
        if show_midi is not None:
            self.show_midi = show_midi
        if tuning is not None:
            self.tuning = tuning
        self.update()

    @property
    def playback_line_y(self) -> float:
        return self.height() * 0.79

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#14151d"))
        draw_tab_lanes(
            painter, QRectF(self.rect()), self.timeline, self.current_time,
            line_y=self.playback_line_y, scroll_speed=self.pixels_per_second,
            look_ahead=self.look_ahead, string_order=self.string_order,
            color_scheme=self.color_scheme, show_note_names=self.show_pitch, show_midi=self.show_midi,
        )
        painter.end()

    def mousePressEvent(self, event) -> None:  # noqa: N802 - Qt API
        if event.button() != Qt.MouseButton.LeftButton:
            return super().mousePressEvent(event)
        # Map directly through the audio clock: above the line is ahead and
        # below it seeks backwards. No timer or accumulated frame delta is used.
        seconds = max(
            0.0,
            self.current_time + (self.playback_line_y - event.position().y()) / self.pixels_per_second,
        )
        self.seek_requested.emit(seconds)
        event.accept()

class FingerboardWidget(QWidget):
    """Schematic or equal-tempered proportional fingerboard preview."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.timeline = EventTimeline(())
        self.highest = 12
        self.color_scheme = "Studio"
        self.current_time = 0.0
        self.proportional = True
        self.setMinimumHeight(98)
        self.setMaximumHeight(136)

    def set_events(self, events: tuple[TablatureEvent, ...]) -> None:
        self.timeline = EventTimeline(events)
        self.highest = max(12, max((item.semitone_offset or 0 for item in events), default=0))
        self.update()

    def set_time(self, seconds: float) -> None:
        self.current_time = max(0.0, seconds)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.fillRect(self.rect(), QColor("#1a1b24"))
        left, right = 54.0, self.width() - 22.0
        span = max(1.0, right - left)
        row_gap = self.height() / 4.0
        active = self.timeline.active(self.current_time)
        highest = self.highest

        def offset_x(offset: int) -> float:
            if self.proportional:
                ratio = (1.0 - 2.0 ** (-offset / 12.0)) / (1.0 - 2.0 ** (-highest / 12.0))
            else:
                ratio = offset / highest
            return left + span * ratio

        for offset in range(0, highest + 1):
            x = offset_x(offset)
            painter.setPen(QPen(QColor("#77778b" if offset == 0 else "#343544"), 3 if offset == 0 else 1))
            painter.drawLine(round(x), 6, round(x), self.height() - 6)
        for row, string in enumerate(_STRINGS):
            y = (row + 0.5) * row_gap
            playing = any(item.string == string for item in active)
            painter.setPen(QColor("#62dfc0" if playing else "#c4c4d6"))
            painter.setFont(QFont("Segoe UI", 10, QFont.Weight.Bold))
            painter.drawText(18, round(y + 4), string)
            painter.setPen(QPen(QColor("#62dfc0" if playing else "#636476"), 2.4 - row * 0.35))
            painter.drawLine(round(left), round(y), round(right), round(y))
            for item in active:
                if item.string != string or item.semitone_offset is None or item.semitone_offset < 0:
                    continue
                x = offset_x(item.semitone_offset)
                painter.setPen(QPen(QColor("#14151d"), 1))
                painter.setBrush(grip_color(item, self.color_scheme))
                marker = QRectF(x - 13, y - 10, 26, 20)
                painter.drawRoundedRect(marker, 10, 10)
                painter.setPen(QColor("#14151d"))
                painter.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
                painter.drawText(marker, Qt.AlignmentFlag.AlignCenter, item.finger_symbol)
        painter.end()


class AnimatedTabView(QWidget):
    """Preferences and canvas for the audio-clock-driven scrolling tab."""

    optimize_requested = Signal()
    profile_changed = Signal(object)
    speed_changed = Signal(float)
    offset_changed = Signal(float)
    loop_start_requested = Signal()
    loop_end_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 8, 6, 6)
        root.setSpacing(8)
        self.profile_select = QComboBox()
        for name, profile in (
            ("Anfänger", FingeringProfile.beginner()),
            ("Mittel", FingeringProfile.intermediate()),
            ("Fortgeschritten", FingeringProfile.advanced()),
        ):
            self.profile_select.addItem(name, profile)
        self.profile_select.currentIndexChanged.connect(self._profile_selected)
        self.max_position = QSpinBox()
        self.max_position.setRange(1, 11)
        self.max_position.setValue(1)
        self.max_position.valueChanged.connect(self._profile_position_changed)
        self.optimize_button = QPushButton("Fingersatz optimieren")
        self.optimize_button.clicked.connect(self.optimize_requested)
        self.speed_select = QComboBox()
        for speed in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
            self.speed_select.addItem(f"{speed:g}×", speed)
        self.speed_select.setCurrentIndex(3)
        self.speed_select.currentIndexChanged.connect(
            lambda index: self.speed_changed.emit(float(self.speed_select.itemData(index)))
        )
        self.scroll_speed = QDoubleSpinBox()
        self.scroll_speed.setRange(20.0, 400.0)
        self.scroll_speed.setValue(82.0)
        self.scroll_speed.setSuffix(" px/s")
        self.scroll_speed.valueChanged.connect(self._apply_preferences)

        self.look_ahead = QDoubleSpinBox()
        self.look_ahead.setRange(1.0, 20.0)
        self.look_ahead.setValue(5.2)
        self.look_ahead.setSuffix(" s")
        self.look_ahead.valueChanged.connect(self._apply_preferences)
        self.order_select = QComboBox()
        self.order_select.addItem("G · D · A · E", ("G", "D", "A", "E"))
        self.order_select.addItem("E · A · D · G", ("E", "A", "D", "G"))
        self.order_select.currentIndexChanged.connect(self._apply_preferences)
        self.color_select = QComboBox()
        for scheme, caption in zip(TAB_COLORS, ("Studio", "Blau", "Pastell", "Kontrast")):
            self.color_select.addItem(caption, scheme)
        self.color_select.currentIndexChanged.connect(self._apply_preferences)
        self.show_pitch = QCheckBox("Notenname")
        self.show_pitch.setChecked(True)
        self.show_pitch.toggled.connect(self._apply_preferences)
        self.show_midi = QCheckBox("MIDI")
        self.show_midi.toggled.connect(self._apply_preferences)
        self.show_fingerboard = QCheckBox("Griffbrett")
        self.show_fingerboard.setChecked(True)
        self.show_fingerboard.toggled.connect(self._toggle_fingerboard)
        self.proportional = QCheckBox("proportional")
        self.proportional.setChecked(True)
        self.proportional.toggled.connect(self._toggle_proportional)

        self.sync_offset = QDoubleSpinBox()
        self.sync_offset.setRange(-5.0, 5.0)
        self.sync_offset.setDecimals(3)
        self.sync_offset.setSingleStep(0.01)
        self.sync_offset.setSuffix(" s")
        self.sync_offset.valueChanged.connect(lambda value: self.offset_changed.emit(float(value)))
        self.a4_reference = QDoubleSpinBox()
        self.a4_reference.setRange(415.0, 466.0)
        self.a4_reference.setDecimals(2)
        self.a4_reference.setValue(440.0)
        self.a4_reference.setSuffix(" Hz")
        self.a4_reference.valueChanged.connect(self._set_tuning)
        self.open_preference = QDoubleSpinBox()
        self.open_preference.setRange(-2.0, 3.0)
        self.open_preference.setSingleStep(0.1)
        self.open_preference.setValue(-0.15)
        self.open_preference.setToolTip("Negativer Wert bevorzugt leere Saiten. Positiver Wert vermeidet sie.")
        self.open_preference.valueChanged.connect(self._profile_position_changed)

        toolbar = QHBoxLayout()
        toolbar.setSpacing(6)
        toolbar.addWidget(QLabel("Niveau"))
        toolbar.addWidget(self.profile_select)
        toolbar.addWidget(self.optimize_button)
        toolbar.addStretch()
        toolbar.addWidget(QLabel("Tempo"))
        toolbar.addWidget(self.speed_select)
        self.settings_toggle = QPushButton(icon("settings"), "Optionen")
        self.settings_toggle.setCheckable(True)
        toolbar.addWidget(self.settings_toggle)
        root.addLayout(toolbar)

        workspace = QHBoxLayout()
        workspace.setSpacing(8)
        views = QVBoxLayout()
        views.setSpacing(6)
        self.canvas = AnimatedTabCanvas()
        views.addWidget(self.canvas, 1)
        self.fingerboard = FingerboardWidget()
        views.addWidget(self.fingerboard)
        workspace.addLayout(views, 1)
        self.settings = QScrollArea()
        self.settings.setFrameShape(QFrame.Shape.NoFrame)
        self.settings.setWidgetResizable(True)
        self.settings.setFixedWidth(282)
        self.settings.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        pane = QFrame()
        pane.setObjectName("panel")
        self.settings.setWidget(pane)
        grid = QGridLayout(pane)
        grid.setContentsMargins(12, 12, 12, 12)
        grid.setSpacing(8)
        grid.setColumnStretch(1, 1)
        for row, (caption, control) in enumerate((
            ("Max. Lage", self.max_position), ("Leersaite", self.open_preference),
            ("Stimmton A4", self.a4_reference), ("Versatz", self.sync_offset),
            ("Scrolltempo", self.scroll_speed), ("Vorlauf", self.look_ahead),
            ("Saiten", self.order_select), ("Farben", self.color_select),
        )):
            label = QLabel(caption)
            control.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            label.setBuddy(control)
            grid.addWidget(label, row, 0)
            grid.addWidget(control, row, 1)
        grid.addWidget(self.show_pitch, 8, 0)
        grid.addWidget(self.show_midi, 8, 1)
        grid.addWidget(self.show_fingerboard, 9, 0)
        grid.addWidget(self.proportional, 9, 1)
        legend = QLabel("0 = leere Saite   ·   L/H = tief/hoch")
        legend.setObjectName("mutedText")
        legend.setWordWrap(True)
        grid.addWidget(legend, 10, 0, 1, 2)
        grid.setRowStretch(11, 1)
        self.settings.hide()
        self.settings_toggle.toggled.connect(self.settings.setVisible)
        workspace.addWidget(self.settings)
        root.addLayout(workspace, 1)

    def profile(self) -> FingeringProfile:
        base = self.profile_select.currentData()
        from dataclasses import replace

        weights = replace(base.weights, open_string_preference=self.open_preference.value())
        return replace(base, maximum_hand_position=self.max_position.value(), weights=weights)

    def set_events(self, events: tuple[TablatureEvent, ...]) -> None:
        self.optimize_button.setEnabled(bool(events))
        self.canvas.set_events(events)
        self.fingerboard.set_events(events)

    def set_time(self, seconds: float) -> None:
        self.canvas.set_time(seconds)
        self.fingerboard.set_time(seconds)

    def _profile_position_changed(self, _value: int) -> None:
        self.profile_changed.emit(self.profile())

    def _profile_selected(self, index: int) -> None:
        profile = self.profile_select.itemData(index)
        if profile is not None:
            self.max_position.blockSignals(True)
            self.max_position.setValue(profile.maximum_hand_position)
            self.max_position.blockSignals(False)
            self.profile_changed.emit(self.profile())

    def _set_tuning(self, value: float) -> None:
        tuning = ViolinTuning(reference_a4_hz=value)
        self.canvas.set_preferences(tuning=tuning)
        self.fingerboard.update()

    def _apply_preferences(self, *_args) -> None:
        self.fingerboard.color_scheme = self.color_select.currentData()
        self.fingerboard.update()
        self.canvas.set_preferences(
            pixels_per_second=self.scroll_speed.value(),
            look_ahead=self.look_ahead.value(),
            string_order=self.order_select.currentData(),
            color_scheme=self.color_select.currentData(),
            show_pitch=self.show_pitch.isChecked(),
            show_midi=self.show_midi.isChecked(),
        )

    def _toggle_fingerboard(self, visible: bool) -> None:
        self.fingerboard.setVisible(visible)
        self.proportional.setVisible(visible)

    def _toggle_proportional(self, proportional: bool) -> None:
        self.fingerboard.proportional = proportional
        self.fingerboard.update()
