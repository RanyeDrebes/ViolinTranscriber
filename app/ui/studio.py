"""Navigation, project toolbar and keyboard reference for the studio."""

from __future__ import annotations

from PySide6.QtCore import QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPainter, QPen
from PySide6.QtWidgets import (
    QDialog, QFrame, QGridLayout, QHBoxLayout, QLabel, QListWidget,
    QMenu, QPushButton, QScrollArea, QSizePolicy, QStyle, QStyledItemDelegate,
    QVBoxLayout, QWidget,
)

from app.ui.design import ASSETS, icon


PAGES = (
    "Audio importieren", "Audioanalyse", "Spurtrennung", "Notenerkennung",
    "Noteneditor", "Geigenarrangement", "Partitur", "Geigen-Tabulatur",
    "Play-Along-Export", "Modellverwaltung", "Einstellungen",
)
_GLYPHS = (
    "audio", "analysis", "separation", "detection", "editor", "violin", "score",
    "tab", "video", "models", "settings",
)
_GROUPS = {0: "AUDIO", 3: "TRANSKRIPTION", 6: "AUSGABE", 9: "SYSTEM"}


class _NavigationStyle(QStyledItemDelegate):
    """Draw section headings without adding non-navigable rows to the page index."""

    def __init__(self, view: QListWidget) -> None:
        super().__init__(view)
        self.compact = False
        self.row_height = 42

    def sizeHint(self, option, index) -> QSize:  # noqa: N802
        gap = (10 if self.compact else 30) if index.row() in _GROUPS else 0
        return QSize(52, self.row_height + gap)

    def paint(self, painter, option, index) -> None:
        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        row = index.row()
        bounds = option.rect
        tile = QRect(10, bounds.bottom() - self.row_height + 3, bounds.width() - 20, self.row_height - 4)
        if row in _GROUPS and not self.compact:
            font = QFont(option.font)
            font.setPixelSize(10)
            font.setWeight(QFont.Weight.Bold)
            font.setLetterSpacing(QFont.SpacingType.AbsoluteSpacing, 1.4)
            painter.setFont(font)
            painter.setPen(QColor("#9393aa"))
            painter.drawText(24, tile.top() - 10, _GROUPS[row])
        selected = bool(option.state & QStyle.StateFlag.State_Selected)
        hover = bool(option.state & QStyle.StateFlag.State_MouseOver)
        if selected or hover:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#352d4e" if selected else "#23242f"))
            painter.drawRoundedRect(tile, 8, 8)
        if option.state & QStyle.StateFlag.State_HasFocus:
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(QColor("#9282c1"), 1))
            painter.drawRoundedRect(tile, 8, 8)
        glyph = icon(_GLYPHS[row], "#c5aaff" if selected else "#a5a6bb", 19)
        x = tile.center().x() - 9 if self.compact else 23
        glyph.paint(painter, x, tile.center().y() - 9, 19, 19)
        if not self.compact:
            font = QFont(option.font)
            font.setPixelSize(13)
            font.setWeight(QFont.Weight.DemiBold if selected else QFont.Weight.Normal)
            painter.setFont(font)
            painter.setPen(QColor("#d6c3ff" if selected else "#cfcedc"))
            painter.drawText(
                tile.adjusted(44, 0, -4, 0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, index.data(),
            )
        painter.restore()


class Sidebar(QFrame):
    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("sidebar")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        brand = QFrame()
        brand.setFixedHeight(64)
        row = QHBoxLayout(brand)
        row.setContentsMargins(15, 0, 10, 0)
        row.setSpacing(9)
        logo = QLabel()
        logo.setPixmap(QIcon(str(ASSETS / "mark.svg")).pixmap(33, 33))
        row.addWidget(logo)
        self.name = QLabel("ViolinTranscriber")
        self.name.setObjectName("brand")
        row.addWidget(self.name)
        row.addStretch()
        layout.addWidget(brand)

        self.navigation = QListWidget()
        self.navigation.setObjectName("navigation")
        self.navigation.setAccessibleName("Arbeitsbereiche")
        self.navigation.setMouseTracking(True)
        self.navigation.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.navigation.setVerticalScrollMode(QListWidget.ScrollMode.ScrollPerPixel)
        self.navigation.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.delegate = _NavigationStyle(self.navigation)
        self.navigation.setItemDelegate(self.delegate)
        self.navigation.addItems(PAGES)
        for i, name in enumerate(PAGES):
            shortcut = f"Alt+{i + 1}" if i < 9 else ("Strg+Umschalt+M" if i == 9 else "Strg+,")
            self.navigation.item(i).setToolTip(f"{name}   {shortcut}")
        self.navigation.setCurrentRow(0)
        layout.addWidget(self.navigation, 1)
        footer = QFrame()
        footer.setObjectName("sideFooter")
        footer.setFixedHeight(54)
        row = QHBoxLayout(footer)
        row.setContentsMargins(23, 0, 10, 0)
        row.setSpacing(11)
        mark = QLabel()
        mark.setPixmap(icon("shield", "#62dfc0", 18).pixmap(18, 18))
        row.addWidget(mark)
        self.local_mode = QLabel("Lokale Verarbeitung")
        self.local_mode.setObjectName("localMode")
        row.addWidget(self.local_mode)
        row.addStretch()
        footer.setToolTip("Audio, Modelle und Projekte werden auf diesem Gerät verarbeitet.")
        layout.addWidget(footer)
        self.set_compact(False)

    def set_compact(self, compact: bool) -> None:
        self.delegate.compact = compact
        self.setFixedWidth(64 if compact else 229)
        self.name.setVisible(not compact)
        self.local_mode.setVisible(not compact)
        self.navigation.doItemsLayout()
        self.navigation.scrollToItem(self.navigation.currentItem())

    def resizeEvent(self, event) -> None:  # noqa: N802
        super().resizeEvent(event)
        height = max(36, min(46, (self.height() - 246) // len(PAGES)))
        if height != self.delegate.row_height:
            self.delegate.row_height = height
            self.navigation.doItemsLayout()


class ProjectBar(QFrame):
    toggle_requested = Signal()
    audio_requested = Signal()
    shortcuts_requested = Signal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("topBar")
        self.setFixedHeight(61)
        row = QHBoxLayout(self)
        row.setContentsMargins(18, 0, 24, 0)
        row.setSpacing(10)
        self.toggle = QPushButton(icon("rail"), "")
        self.toggle.setObjectName("toolbarIcon")
        self.toggle.setFlat(True)
        self.toggle.setToolTip("Seitenleiste umschalten  ·  Strg+B")
        self.toggle.setAccessibleName("Seitenleiste umschalten")
        self.toggle.clicked.connect(self.toggle_requested)
        row.addWidget(self.toggle)
        divider = QFrame()
        divider.setObjectName("divider")
        divider.setFixedSize(1, 21)
        row.addWidget(divider)
        self.project = QPushButton("Unbenanntes Projekt")
        self.project.setObjectName("projectMenu")
        self.project.setFlat(True)
        self.menu = QMenu("Projekt", self)
        self.project.setMenu(self.menu)
        row.addWidget(self.project)
        row.addStretch()
        self.source = QPushButton()
        self.source.setFlat(True)
        self.source.setIcon(icon("audio", "#62dfc0"))
        self.source.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.source.clicked.connect(self.audio_requested)
        self.source.hide()
        row.addWidget(self.source)
        self.keys = QPushButton(icon("keyboard", size=20), "")
        self.keys.setIconSize(QSize(20, 20))
        self.keys.setObjectName("toolbarIcon")
        self.keys.setToolTip("Tastenkürzel  ·  F1")
        self.keys.setAccessibleName("Tastenkürzel")
        self.keys.setFlat(True)
        self.keys.clicked.connect(self.shortcuts_requested)
        row.addWidget(self.keys)
        self.save = QPushButton(icon("save", size=16), " Speichern")
        self.save.setToolTip("Projekt speichern  ·  Strg+S")
        row.addWidget(self.save)

    def show_project(self, name: str) -> None:
        self.project.setText(self.project.fontMetrics().elidedText(name, Qt.TextElideMode.ElideMiddle, 225).replace("&", "&&"))
        self.project.setToolTip(name)


def page_view(page: QWidget) -> QScrollArea:
    """Let every page use the full viewport, with scrolling for small windows."""
    view = QScrollArea()
    view.setObjectName("workspace")
    view.setWidgetResizable(True)
    view.setWidget(page)
    view.setMinimumSize(0, 0)
    return view


def show_shortcuts(parent: QWidget) -> None:
    dialog = QDialog(parent)
    dialog.setWindowTitle("Tastenkürzel")
    grid = QGridLayout(dialog)
    grid.setContentsMargins(24, 16, 24, 24)
    grid.setHorizontalSpacing(36)
    grid.setVerticalSpacing(9)
    entries = (
        ("Projekt und Navigation", ""),
        ("Projekt öffnen", "Strg + O"),
        ("Speichern  /  Speichern unter", "Strg + S  /  Strg + Umschalt + S"),
        ("Seitenleiste umschalten", "Strg + B"),
        ("Von Audioimport bis Play-Along", "Alt + 1 … 9"),
        ("Modelle  /  Einstellungen", "Strg + Umschalt + M  /  Strg + ,"),
        ("Noteneditor und Tabulatur", ""),
        ("Kopieren  /  Einfügen", "Strg + C  /  Strg + V"),
        ("Auswahl löschen", "Entf"),
        ("Rückgängig  /  Wiederholen im Editor", "Strg + Z  /  Strg + Y"),
        ("Griff in der Tabulatur setzen", "0 … 4"),
    )
    for i, (caption, keys) in enumerate(entries):
        label = QLabel(caption)
        if keys:
            grid.addWidget(label, i, 0)
            value = QLabel(keys)
            value.setObjectName("mutedText")
            grid.addWidget(value, i, 1, Qt.AlignmentFlag.AlignRight)
        else:
            label.setObjectName("sectionTitle")
            label.setContentsMargins(0, 9, 0, 5)
            grid.addWidget(label, i, 0, 1, 2)
    close = QPushButton("Schließen")
    close.clicked.connect(dialog.accept)
    grid.addWidget(close, len(entries), 1, Qt.AlignmentFlag.AlignRight)
    dialog.exec()
