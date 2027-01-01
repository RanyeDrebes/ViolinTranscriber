"""Audio drop target and shortcuts to the other two local import workflows."""

from __future__ import annotations

from math import cos, pi, sin
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QColor, QLinearGradient, QPainter, QPainterPath, QPen, QPixmap, QRadialGradient,
)
from PySide6.QtWidgets import (
    QHBoxLayout, QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget,
)

from app.audio.loader import SUPPORTED_SUFFIXES
from app.ui.design import icon


class _Shortcut(QPushButton):
    def __init__(self, symbol: str, accent: str, title: str, caption: str) -> None:
        super().__init__()
        self.setObjectName("importOption")
        self.setAccessibleName(title)
        self.setAccessibleDescription(caption)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setMinimumHeight(78)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 12, 18, 12)
        row.setSpacing(14)
        mark = QLabel()
        mark.setFixedSize(40, 40)
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setStyleSheet(f"background: #16{accent[1:]}; border-radius: 11px")
        mark.setPixmap(icon(symbol, accent, 22).pixmap(22, 22))
        row.addWidget(mark)
        text = QVBoxLayout()
        text.setSpacing(4)
        text.setAlignment(Qt.AlignmentFlag.AlignVCenter)
        title_label = QLabel(title)
        title_label.setObjectName("sectionTitle")
        text.addWidget(title_label)
        hint = QLabel(caption)
        hint.setObjectName("mutedText")
        text.addWidget(hint)
        row.addLayout(text, 1)
        arrow = QLabel()
        arrow.setPixmap(icon("chevron-right", "#999bb0").pixmap(18, 18))
        row.addWidget(arrow)
        for label in self.findChildren(QLabel):
            label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)


def _draw_ribbon(painter: QPainter, width: int, height: int, right: bool) -> None:
    """Draw fine overlapping amplitude curves. This decoration only appears before import."""
    painter.save()
    if right:
        painter.translate(width, height)
        painter.scale(-1, -1)
    span = min(width * .39, width / 2 - 150)
    mid = height * .53
    amplitude = min(height * .33, width * .175)
    painter.translate(0, mid)
    painter.scale(span, amplitude)
    for line in range(34):
        phase = line / 33
        path = QPainterPath()
        # The envelope tapers towards the file chooser, keeping its contrast constant.
        for step in range(221):
            t = step / 220
            angle = 2 * pi * t
            swing = (1 - t) ** 1.17
            curve = .55 * sin(1.38 * angle + phase * 2.4 - 1.5)
            curve += (.82 if right else .67) * cos(2.2 * angle - phase * 3.4 + 1.3)
            curve += .21 * sin(4.2 * angle + phase * 6)
            y = swing * curve
            if step:
                path.lineTo(t, y)
            else:
                path.moveTo(t, y)
        gradient = QLinearGradient(0, 0, 1, 0)
        color = QColor.fromHsvF((.54 if right else .74) - phase * .078, .52, 1.0)
        for stop, a in ((0, .34), (.31, .75), (.62, .46), (.85, .09), (1, 0)):
            color.setAlphaF(a * (.55 + .45 * sin(phase * pi)))
            gradient.setColorAt(stop, color)
        pen = QPen(gradient, .95)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPath(path)
    painter.restore()


class AudioDropTarget(QWidget):
    files_dropped = Signal(list)

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("audioDrop")
        self.setAcceptDrops(True)
        self.setMinimumHeight(250)
        self._hover = False
        self._art: QPixmap | None = None
        column = QVBoxLayout(self)
        column.setContentsMargins(14, 14, 14, 14)
        column.setSpacing(0)
        column.addStretch()
        mark = QLabel()
        mark.setObjectName("dropIcon")
        mark.setFixedSize(66, 66)
        mark.setAlignment(Qt.AlignmentFlag.AlignCenter)
        mark.setPixmap(icon("audio", "#c5acff", 34).pixmap(34, 34))
        column.addWidget(mark, 0, Qt.AlignmentFlag.AlignHCenter)
        column.addSpacing(18)
        self.prompt = QLabel("Audiodatei hier ablegen")
        self.prompt.setObjectName("dropTitle")
        column.addWidget(self.prompt, 0, Qt.AlignmentFlag.AlignHCenter)
        column.addSpacing(8)
        formats = QLabel("WAV    ·    MP3    ·    FLAC    ·    OGG")
        formats.setObjectName("dropFormats")
        column.addWidget(formats, 0, Qt.AlignmentFlag.AlignHCenter)
        column.addSpacing(24)
        self.choose = QPushButton(icon("folder", "#1a1230"), "  Datei auswählen")
        self.choose.setObjectName("primaryButton")
        self.choose.setFixedSize(188, 42)
        self.choose.setCursor(Qt.CursorShape.PointingHandCursor)
        column.addWidget(self.choose, 0, Qt.AlignmentFlag.AlignHCenter)
        column.addStretch()

    def set_loading(self, loading: bool) -> None:
        self.choose.setEnabled(not loading)
        self.setAcceptDrops(not loading)
        self.prompt.setText("Audio wird geladen …" if loading else "Audiodatei hier ablegen")

    @staticmethod
    def _audio_paths(event) -> list[Path]:
        urls = event.mimeData().urls()
        paths = [Path(url.toLocalFile()) for url in urls if url.isLocalFile()]
        if len(paths) == len(urls) and all(path.suffix.lower() in SUPPORTED_SUFFIXES for path in paths):
            return paths
        return []

    def dragEnterEvent(self, event) -> None:  # noqa: N802
        paths = self._audio_paths(event)
        if paths:
            event.acceptProposedAction()
            self._hover = True
            self.prompt.setText("Erste Datei als Original laden" if len(paths) > 1 else "Zum Laden loslassen")
            self.update()

    def dragLeaveEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.set_loading(False)
        self.update()
        event.accept()

    def dropEvent(self, event) -> None:  # noqa: N802
        self._hover = False
        self.set_loading(False)
        self.update()
        paths = self._audio_paths(event)
        if paths:
            event.acceptProposedAction()
            self.files_dropped.emit(paths)

    def _background(self) -> QPixmap:
        ratio = self.devicePixelRatioF()
        art = QPixmap(self.size() * ratio)
        art.setDevicePixelRatio(ratio)
        art.fill(Qt.GlobalColor.transparent)
        w, h = self.width(), self.height()
        painter = QPainter(art)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        outline = QPainterPath()
        outline.addRoundedRect(QRectF(1, 1, w - 2, h - 2), 16, 16)
        painter.setClipPath(outline)
        painter.fillPath(outline, QColor("#191922"))
        for x, color in ((0, "#432d6d"), (w, "#1c4752")):
            glow = QRadialGradient(QPointF(x, h / 2), min(w * .47, h * 1.2))
            glow.setColorAt(0, QColor(color))
            glow.setColorAt(1, QColor("#00191922"))
            painter.fillPath(outline, glow)
        painter.setPen(QPen(QColor(192, 186, 239, 35), 1.3))
        for x in range(16, w, 20):
            for y in range(16, h, 20):
                if abs(x - w / 2) > 160 or abs(y - h / 2) > 125:
                    painter.drawPoint(x, y)
        _draw_ribbon(painter, w, h, False)
        _draw_ribbon(painter, w, h, True)
        painter.end()
        return art

    def paintEvent(self, event) -> None:  # noqa: N802
        if self._art is None or self._art.deviceIndependentSize().toSize() != self.size() or (
            self._art.devicePixelRatio() != self.devicePixelRatioF()
        ):
            self._art = self._background()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.drawPixmap(0, 0, self._art)
        pen = QPen(QColor("#c8b7ff" if self._hover else "#625878"), 2 if self._hover else 1)
        if not self._hover:
            pen.setDashPattern([6, 5])
        painter.setPen(pen)
        if self._hover:
            painter.setBrush(QColor(176, 142, 255, 24))
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 16, 16)
        painter.end()


class ImportSurface(QWidget):
    def __init__(self) -> None:
        super().__init__()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 8)
        layout.setSpacing(14)
        self.drop = AudioDropTarget()
        layout.addWidget(self.drop, 1)
        layout.addSpacing(3)
        label = QLabel("Weitere Optionen")
        label.setObjectName("sectionTitle")
        layout.addWidget(label)
        actions = QHBoxLayout()
        actions.setSpacing(16)
        self.notes = _Shortcut("music", "#70dfc9", "Noten importieren", "MIDI, MusicXML oder Tabulatur-JSON")
        self.project = _Shortcut("folder", "#ffc278", "Projekt öffnen", "Gespeicherten Arbeitsstand laden")
        actions.addWidget(self.notes, 1)
        actions.addWidget(self.project, 1)
        layout.addLayout(actions)
