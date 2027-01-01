"""Navigable model inventory and entry point for consent-based model actions."""

from __future__ import annotations

from PySide6.QtCore import Qt, Signal, Slot
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QFrame,
    QHeaderView,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from app.separation.base_separator import ModelInfo
from app.separation.model_manager import LocalModelManager
from app.ui.design import icon
from app.ui.model_manager_dialog import ModelManagerDialog


class ModelManagerPage(QWidget):
    models_changed = Signal()
    model_selected = Signal(str)

    def __init__(self, manager: LocalModelManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.manager = manager
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(4)
        title = QLabel("Modellverwaltung")
        title.setObjectName("pageTitle")
        titles.addWidget(title)
        self.status = QLabel()
        self.status.setObjectName("mutedText")
        self.status.setWordWrap(True)
        titles.addWidget(self.status)
        header.addLayout(titles, 1)
        self.refresh_button = QPushButton("Aktualisieren")
        self.refresh_button.setIcon(icon("refresh"))
        self.refresh_button.clicked.connect(self.refresh)
        header.addWidget(self.refresh_button)
        self.manage_button = QPushButton("Modelle verwalten")
        self.manage_button.setObjectName("primaryButton")
        self.manage_button.setIcon(icon("models", "#1a1230"))
        self.manage_button.setToolTip("Herunterladen, importieren, aktivieren oder entfernen")
        self.manage_button.clicked.connect(self._open_manager)
        header.addWidget(self.manage_button)
        root.addLayout(header)

        self.model_table = QTableWidget(0, 5)
        self.model_table.setHorizontalHeaderLabels(("Modell", "Primärspur", "Größe", "Status", "Lizenz"))
        self.model_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.model_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self.model_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self.model_table.setShowGrid(False)
        self.model_table.setAlternatingRowColors(True)
        self.model_table.verticalHeader().hide()
        self.model_table.verticalHeader().setDefaultSectionSize(54)
        columns = self.model_table.horizontalHeader()
        columns.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        columns.setMinimumSectionSize(90)
        columns.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        columns.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.model_table.currentCellChanged.connect(self._selection_changed)
        self.model_table.cellDoubleClicked.connect(lambda *_: self._open_manager())
        root.addWidget(self.model_table, 1)

        self.details = QFrame()
        self.details.setObjectName("panel")
        panel = QVBoxLayout(self.details)
        panel.setContentsMargins(18, 15, 18, 16)
        panel.setSpacing(8)
        row = QHBoxLayout()
        self.model_name = QLabel()
        self.model_name.setObjectName("sectionTitle")
        self.model_name.setTextFormat(Qt.TextFormat.PlainText)
        self.model_name.setWordWrap(True)
        row.addWidget(self.model_name, 1)
        self.select_button = QPushButton("Für Spurtrennung auswählen")
        self.select_button.setIcon(icon("separation"))
        self.select_button.clicked.connect(self._select_model)
        row.addWidget(self.select_button)
        panel.addLayout(row)
        self.filename = QLabel()
        self.license_note = QLabel()
        for label in (self.filename, self.license_note):
            label.setWordWrap(True)
            label.setTextFormat(Qt.TextFormat.PlainText)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
            panel.addWidget(label)
        self.license_note.setObjectName("mutedText")
        root.addWidget(self.details)
        self.refresh()

    def _entries(self) -> tuple[ModelInfo, ...]:
        entries = {model.model_id: model for model in self.manager.catalog()}
        entries.update({model.model_id: model for model in self.manager.installed_models(True)})
        return tuple(entries.values())

    def refresh(self) -> None:
        selected_id = self._selected_id()
        models = self._entries()
        self.model_table.setRowCount(len(models))
        selected_row = 0
        for row, model in enumerate(models):
            size = f"{model.size_bytes / 1_000_000:.1f} MB" if model.size_bytes else "unbekannt"
            status = "Installiert" if model.installed_path and model.enabled else (
                "Deaktiviert" if model.installed_path else "Nicht installiert"
            )
            values = (
                model.name,
                model.primary_stem or "—",
                size,
                status,
                model.license_status,
            )
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.ItemDataRole.UserRole, model.model_id)
                item.setToolTip(model.license_note if column == 4 else value)
                if column == 0:
                    item.setIcon(icon("models", "#b8a1ff"))
                elif column == 3:
                    tint = "#62dfc0" if status == "Installiert" else (
                        "#ffc278" if status == "Deaktiviert" else "#a5a6bb"
                    )
                    item.setForeground(QColor(tint))
                self.model_table.setItem(row, column, item)
            if model.model_id == selected_id:
                selected_row = row
        if models:
            self.model_table.setCurrentCell(selected_row, 0)
        self._selection_changed()
        installed = sum(model.installed_path is not None for model in models)
        self.status.setText(f"{len(models)} Modelle im Katalog · {installed} lokal installiert.")

    def _selected_id(self) -> str | None:
        item = self.model_table.item(self.model_table.currentRow(), 0)
        return str(item.data(Qt.ItemDataRole.UserRole)) if item is not None else None

    def _selected_model(self) -> ModelInfo | None:
        selected_id = self._selected_id()
        return next((model for model in self._entries() if model.model_id == selected_id), None)

    @Slot()
    def _selection_changed(self, *_args) -> None:
        model = self._selected_model()
        available = bool(model and model.enabled and model.installed_path and model.installed_path.is_file())
        self.select_button.setEnabled(available)
        self.details.setVisible(model is not None)
        if model is not None:
            self.model_name.setText(model.name)
            self.filename.setText(f"{model.family}  ·  {model.filename}")
            self.filename.setToolTip(str(model.installed_path or model.filename))
            self.license_note.setText(model.license_note)
            self.select_button.setToolTip(
                "Spurtrennung mit diesem Modell öffnen."
                if available
                else "Installiere und aktiviere das Modell zuerst."
            )

    @Slot()
    def _open_manager(self) -> None:
        dialog = ModelManagerDialog(self.manager, self)
        dialog.select_model(self._selected_id())
        dialog.model_changed.connect(self._after_model_change)
        dialog.exec()
        self.refresh()

    @Slot()
    def _after_model_change(self) -> None:
        self.refresh()
        self.models_changed.emit()

    @Slot()
    def _select_model(self) -> None:
        model = self._selected_model()
        if model is None or model.installed_path is None or not model.enabled:
            return
        self.model_selected.emit(model.model_id)
        self.status.setText(f"{model.name} für die Spurtrennung ausgewählt.")
