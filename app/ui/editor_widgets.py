"""Shared layout elements for editing notes, fingerings and scores."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from app.ui.design import ElidedLabel, icon


class EditorHeader(QHBoxLayout):
    """Keep the current source visible alongside the page's main actions."""

    def __init__(self, title: str, source: str) -> None:
        super().__init__()
        text = QVBoxLayout()
        text.setSpacing(4)
        heading = QLabel(title)
        heading.setObjectName("pageTitle")
        text.addWidget(heading)
        self.source = ElidedLabel(source)
        self.source.setObjectName("mutedText")
        text.addWidget(self.source)
        self.addLayout(text, 1)


class Inspector(QFrame):
    """A narrow set of controls for the selected item or document."""

    def __init__(self, title: str) -> None:
        super().__init__()
        self.setObjectName("panel")
        self.setMinimumWidth(222)
        self.setMaximumWidth(260)
        self.body = QVBoxLayout(self)
        self.body.setContentsMargins(15, 15, 15, 15)
        self.body.setSpacing(9)
        self.heading = QLabel(title)
        self.heading.setObjectName("sectionTitle")
        self.body.addWidget(self.heading)

    def field(self, label: str, control: QWidget) -> None:
        row = QHBoxLayout()
        caption = QLabel(label)
        caption.setObjectName("mutedText")
        caption.setMinimumWidth(57)
        caption.setBuddy(control)
        row.addWidget(caption)
        row.addWidget(control, 1)
        self.body.addLayout(row)


def icon_button(symbol: str, description: str, *, primary: bool = False) -> QPushButton:
    button = QPushButton()
    button.setIcon(icon(symbol, "#1a1230" if primary else "#c4c4d6", 16))
    button.setToolTip(description)
    button.setAccessibleName(description)
    if primary:
        button.setObjectName("primaryButton")
    return button
