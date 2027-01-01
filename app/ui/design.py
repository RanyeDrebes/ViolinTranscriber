"""Shared visual elements for the local studio."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from PySide6.QtCore import QDir, Qt
from PySide6.QtGui import QIcon, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QLabel, QPushButton, QSizePolicy, QVBoxLayout, QWidget


ASSETS = Path(__file__).parent / "assets"


def stylesheet() -> str:
    QDir.setSearchPaths("studio", [str(ASSETS)])
    return ASSETS.with_name("studio.qss").read_text(encoding="utf-8")


# Line icons share a 24-unit grid, independent of system fonts.
_PATHS = {
    "audio": "M2 10v4m4-8v12M10 3v18m4-13v8m4-11v14m4-9v4",
    "analysis": "M3 19V5m0 14h18M7 15l4-6 4 3 5-7m-4 0h4v4",
    "separation": "M3 7h3c6 0 6 10 12 10h3m-4-4 4 4-4 4M3 17h3c1.8 0 3-1 4-2.5m4-5C15.5 7.5 16 7 18 7h3m-4-4 4 4-4 4",
    "detection": "M3 8V4h4m10 0h4v4m0 8v4h-4M7 20H3v-4m11-3.5V7l3 1m-3 5a2.6 2.2 0 1 1-5.2 0 2.6 2.2 0 1 1 5.2 0Z",
    "music": "M10 17V6l10-2v11M10 10l10-2M10 17a3.5 2.8 0 1 1-7 0 3.5 2.8 0 1 1 7 0M20 15a3.5 2.8 0 1 1-7 0 3.5 2.8 0 1 1 7 0",
    "editor": "M3 4v16m0-12h6v4H3m8 4h6v4h-6zM14 4h7v4h-7z",
    "violin": "M21 3 10 14m9-12 3 3m-5-1 3 3M8 11c1.6 1.1 3.1-.4 2-2 0-3 3.1-4.1 5.6-2l1.5 1.5c2.1 2.5 1 5.6-2 5.6-1.6-1.1-3.1.4-2 2 0 5-5 6.4-8.5 3S3.1 11 8 11Zm-3.5 8.5 3-3",
    "score": "M5 3h10l4 4v14H5zM14 3v5h5m-6 7v-5l3 1m-3 4.5a2.3 2 0 1 1-4.6 0 2.3 2 0 1 1 4.6 0",
    "tab": "M3 5h18M3 10h6m4 0h8M3 15h12m4 0h2M3 20h18M9 8v4h4V8ZM15 13v4h4v-4Z",
    "video": "M4 5h16q1 0 1 1v12q0 1-1 1H4q-1 0-1-1V6q0-1 1-1ZM10 9l5 3-5 3Z",
    "models": "M12 2 2 7l10 5 10-5ZM2 12l10 5 10-5M2 17l10 5 10-5",
    "settings": "M10 2h4l.7 2.5 2 .9 2.3-1.1 2.1 3.4-1.8 2.1.1 2.4 2 1.7-1.9 3.7-2.5-.6-2 1.4-.5 3.1h-4.4l-.6-2.7-2.4-1.2-2.3.8-2.1-3.6 1.8-2.1v-2.5L2.6 8.4 4.7 4.8 7 5.7l2.4-1.1ZM15.5 12a3.5 3.5 0 1 1-7 0 3.5 3.5 0 1 1 7 0",
    "folder": "M3 9V5q0-1 1-1h5l2 2h8q2 0 2 2v2M3 19l-1-9h20l-2 9Z",
    "save": "M3 4q0-1 1-1h12l5 5v12q0 1-1 1H4q-1 0-1-1ZM7 3v6h9V3m-9 18v-8h10v8",
    "upload": "M12 16V3m-5 5 5-5 5 5M3 15v4q0 2 2 2h14q2 0 2-2v-4",
    "download": "M12 3v13m-5-5 5 5 5-5M3 15v4q0 2 2 2h14q2 0 2-2v-4",
    "check": "M4 12l5 5L20 6",
    "plus": "M4 12h16M12 4v16",
    "minus": "M4 12h16",
    "close": "M6 6l12 12M6 18 18 6",
    "edit": "M4 16 16 4q1.5-1.5 3 0l1 1q1.5 1.5 0 3L8 20l-5 1Zm10-10 4 4",
    "trash": "M3 6h18m-16 0 1 15h12l1-15M9 6V3h6v3m-5 4v7m4-7v7",
    "copy": "M9 9h12v12H9zM5 15H3V3h12v2",
    "paste": "M9 5H5v16h14V5h-4m-6-2h6v4H9zM9 12h6m-6 4h4",
    "undo": "M3 9h12a6 6 0 0 1 0 12h-2M8 4 3 9l5 5",
    "redo": "M21 9H9a6 6 0 0 0 0 12h2M16 4l5 5-5 5",
    "refresh": "M21 10A9 9 0 0 0 5 6l-2 3m0-6v6h6m-6 5a9 9 0 0 0 16 4l2-3m0 6v-6h-6",
    "chevron-down": "M6 9l6 6 6-6",
    "chevron-right": "M9 6l6 6-6 6",
    "arrow-right": "M3 12h17m-7-7 7 7-7 7",
    "volume": "M3 9h4l5-4v14l-5-4H3Zm13 0q3 3 0 6m3-9q5 6 0 12",
    "mute": "M3 9h4l5-4v14l-5-4H3Zm13 0 6 6m0-6-6 6",
    "zoom-in": "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6M7 10h6m-3-3v6",
    "zoom-out": "M17 10a7 7 0 1 1-14 0 7 7 0 1 1 14 0m-2 5 6 6M7 10h6",
    "scissors": "M9 6a3 3 0 1 1-6 0 3 3 0 1 1 6 0m0 12a3 3 0 1 1-6 0 3 3 0 1 1 6 0M8 8l13 13M8 16 21 3",
    "play": "M6 4v16l14-8Z",
    "pause": "M6 4h3v16H6zM15 4h3v16h-3z",
    "stop": "M5 5h14v14H5z",
    "rail": "M4 4h16q1 0 1 1v14q0 1-1 1H4q-1 0-1-1V5q0-1 1-1ZM9 4v16",
    "history": "M3 10a9 9 0 1 1 1.5 7M3 4v6h6m3-3v5l3 2",
    "keyboard": "M2 5h20v14H2zm4 4h.3m3.7 0h.3m3.7 0h.3m3.7 0h.3M6 12h.3m3.7 0h.3m3.7 0h.3m3.7 0h.3M8 15h8",
    "shield": "M12 2 4 5v6q0 7 8 11 8-4 8-11V5ZM8 12l3 3 5-6",
    "headphones": "M3 15v-3a9 9 0 0 1 18 0v3M3 13h4v8H5q-2 0-2-2ZM21 13h-4v8h2q2 0 2-2Z",
}


@lru_cache(maxsize=256)
def icon(name: str, color: str = "#c4c4d6", size: int = 18) -> QIcon:
    fill = color if name in {"play", "pause", "stop"} else "none"
    data = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24">'
        f'<path d="{_PATHS[name]}" stroke="{color}" stroke-width="1.8" fill="{fill}" '
        'stroke-linecap="round" stroke-linejoin="round"/></svg>'
    )
    renderer = QSvgRenderer(data.encode())
    result = QIcon()
    for scale in (1, 2):
        pixels = QPixmap(size * scale, size * scale)
        pixels.fill(Qt.GlobalColor.transparent)
        painter = QPainter(pixels)
        renderer.render(painter)
        painter.end()
        pixels.setDevicePixelRatio(scale)
        result.addPixmap(pixels)
    return result


class ElidedLabel(QLabel):
    """Keep the original filename available even in narrow inspectors."""

    def __init__(self, text: str = "") -> None:
        super().__init__(text)
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        self.setToolTip(text)

    def setText(self, text: str) -> None:  # noqa: N802
        super().setText(text)
        self.setToolTip(text)

    def paintEvent(self, event) -> None:  # noqa: N802
        bounds = self.contentsRect()
        label = self.fontMetrics().elidedText(self.text(), Qt.TextElideMode.ElideMiddle, bounds.width())
        painter = QPainter(self)
        painter.setPen(self.palette().windowText().color())
        painter.drawText(bounds, self.alignment(), label)
        painter.end()


class EmptyState(QWidget):
    """An empty work area with an optional shortcut to its source."""

    def __init__(self, icon_name: str, heading: str, description: str, action_text: str = "") -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setObjectName("panel")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(8)
        layout.addStretch()
        mark = QLabel()
        mark.setPixmap(icon(icon_name, "#b8a1ff", 29).pixmap(29, 29))
        layout.addWidget(mark, 0, Qt.AlignmentFlag.AlignCenter)
        title = QLabel(heading)
        title.setObjectName("sectionTitle")
        layout.addWidget(title, 0, Qt.AlignmentFlag.AlignCenter)
        self.description = QLabel(description)
        self.description.setObjectName("mutedText")
        self.description.setWordWrap(True)
        self.description.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.description)
        self.action = QPushButton(action_text)
        self.action.setVisible(bool(action_text))
        layout.addWidget(self.action, 0, Qt.AlignmentFlag.AlignCenter)
        layout.addStretch()
