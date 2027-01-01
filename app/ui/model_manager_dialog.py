"""Consent-driven local separator model manager dialog."""

from __future__ import annotations

from html import escape
from pathlib import Path

from PySide6.QtCore import QSize, QThread, Qt, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
)

from app.separation.base_separator import ModelInfo
from app.separation.model_manager import LocalModelManager, ModelManagerError
from app.ui.design import icon


class _DownloadThread(QThread):
    progress_changed = Signal(int, int)
    model_ready = Signal(object)
    failed = Signal(str)

    def __init__(self, manager: LocalModelManager, model_id: str) -> None:
        super().__init__()
        self.manager = manager
        self.model_id = model_id

    def run(self) -> None:
        try:
            model = self.manager.download_model(
                self.model_id,
                approved=True,
                progress=lambda received, total: self.progress_changed.emit(
                    received, total or 0
                ),
            )
            self.model_ready.emit(model)
        except ModelManagerError as exc:
            self.failed.emit(str(exc))


class ModelManagerDialog(QDialog):
    model_changed = Signal()

    def __init__(self, manager: LocalModelManager, parent=None) -> None:
        super().__init__(parent)
        self.manager = manager
        self._download_thread: _DownloadThread | None = None
        self.setWindowTitle("Modelle verwalten")
        self.resize(875, 565)
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)
        top = QHBoxLayout()
        heading = QLabel("Modelle verwalten")
        heading.setObjectName("pageTitle")
        top.addWidget(heading, 1)
        self.import_button = QPushButton("Datei importieren")
        self.import_button.setIcon(icon("upload"))
        self.import_button.clicked.connect(self._import_model)
        top.addWidget(self.import_button)
        root.addLayout(top)
        hint = QLabel("Modelle bleiben lokal. Jeder Download erfordert deine Bestätigung.")
        hint.setObjectName("mutedText")
        root.addWidget(hint)
        columns = QHBoxLayout()
        columns.setSpacing(12)
        self.model_list = QListWidget()
        self.model_list.setMinimumWidth(240)
        self.model_list.setWordWrap(True)
        self.model_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.model_list.currentItemChanged.connect(self._selection_changed)
        columns.addWidget(self.model_list, 2)
        self.details = QTextBrowser()
        self.details.setOpenExternalLinks(True)
        self.details.document().setDocumentMargin(10)
        columns.addWidget(self.details, 3)
        root.addLayout(columns, 1)

        self.progress = QProgressBar()
        self.progress.setVisible(False)
        root.addWidget(self.progress)
        actions = QHBoxLayout()
        self.download_button = QPushButton("Herunterladen")
        self.download_button.setIcon(icon("download", "#1a1230"))
        self.download_button.setObjectName("primaryButton")
        self.download_button.clicked.connect(self._download_model)
        actions.addWidget(self.download_button)
        self.toggle_button = QPushButton("Deaktivieren")
        self.toggle_button.clicked.connect(self._toggle_model)
        actions.addWidget(self.toggle_button)
        self.remove_button = QPushButton("Entfernen")
        self.remove_button.setIcon(icon("trash", "#ff9b9b"))
        self.remove_button.setObjectName("dangerButton")
        self.remove_button.clicked.connect(self._remove_model)
        actions.addWidget(self.remove_button)
        actions.addStretch(1)
        self.close_button = QPushButton("Schließen")
        self.close_button.clicked.connect(self.accept)
        actions.addWidget(self.close_button)
        root.addLayout(actions)
        self._refresh()

    def select_model(self, model_id: str | None) -> None:
        for index in range(self.model_list.count()):
            item = self.model_list.item(index)
            if item.data(Qt.ItemDataRole.UserRole) == model_id:
                self.model_list.setCurrentItem(item)
                return

    def _entries(self) -> dict[str, ModelInfo]:
        entries = {item.model_id: item for item in self.manager.catalog()}
        entries.update({item.model_id: item for item in self.manager.installed_models(True)})
        return entries

    def _refresh(self, select_id: str | None = None) -> None:
        entries = self._entries()
        self.model_list.clear()
        for model in entries.values():
            if model.installed_path:
                state = "installiert" if model.enabled else "deaktiviert"
            else:
                state = "nicht installiert"
            label = model.name.split(" (")[0]
            item = QListWidgetItem(f"{label}\n{state}")
            item.setSizeHint(QSize(0, 64))
            item.setToolTip(model.name)
            item.setIcon(icon("models", "#62dfc0" if model.installed_path and model.enabled else "#b8a1ff"))
            item.setData(Qt.ItemDataRole.UserRole, model.model_id)
            self.model_list.addItem(item)
            if model.model_id == select_id:
                self.model_list.setCurrentItem(item)
        if self.model_list.currentItem() is None and self.model_list.count():
            self.model_list.setCurrentRow(0)
        self._selection_changed(self.model_list.currentItem(), None)

    def _selected(self) -> ModelInfo | None:
        item = self.model_list.currentItem()
        return self._entries().get(item.data(Qt.ItemDataRole.UserRole)) if item else None

    def _selection_changed(self, current, previous) -> None:
        del previous
        model = self._selected() if current is not None else None
        if model is None:
            self.details.clear()
            self.download_button.setEnabled(False)
            self.toggle_button.setEnabled(False)
            self.remove_button.setEnabled(False)
            return
        size = f"{model.size_bytes / 1_000_000:.1f} MB" if model.size_bytes else "unbekannt"
        checksum = model.sha256 or "wird beim Import berechnet"
        installed = str(model.installed_path) if model.installed_path else "nicht installiert"
        primary_stem = model.primary_stem or "nicht dokumentiert"
        source = ""
        if model.source_url.startswith(("https://", "http://", "file://")):
            source = f'<p><a style="color:#c7b5ff" href="{escape(model.source_url)}">Modellquelle öffnen</a></p>'
        self.details.setHtml(
            f'<h3 style="color:#c7b5ff">{escape(model.name)}</h3>'
            f'<p>{escape(model.family)}  ·  {size}  ·  Primärspur {escape(primary_stem)}</p>'
            f'<p><b>Datei</b><br>{escape(model.filename)}<br>{escape(installed)}</p>'
            f'<p><b>SHA-256</b><br><code>{escape(checksum)}</code></p>'
            f'<p><b>Lizenz  ·  {escape(model.license_status)}</b><br>{escape(model.license_note)}</p>'
            f'<p><b>Urheber</b><br>{escape(model.attribution)}</p>{source}'
        )
        self.download_button.setEnabled(model.downloadable and model.installed_path is None)
        self.toggle_button.setEnabled(model.installed_path is not None)
        self.toggle_button.setText("Deaktivieren" if model.enabled else "Aktivieren")
        self.remove_button.setEnabled(model.installed_path is not None)

    def _import_model(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "Lokale Modelldatei auswählen",
            "",
            "Modelle (*.onnx *.pth *.ckpt);;Alle Dateien (*)",
        )
        if not path:
            return
        answer = QMessageBox.question(
            self,
            "Nutzungsrechte bestätigen",
            "Die Datei wird lokal kopiert und mit SHA-256 erfasst. Hast du die Rechte, "
            "dieses Modell lokal zu verwenden?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            model = self.manager.import_local_model(path, approved=True)
        except ModelManagerError as exc:
            QMessageBox.critical(self, "Modellimport fehlgeschlagen", str(exc))
            return
        self._refresh(model.model_id)
        self.model_changed.emit()

    def _download_model(self) -> None:
        model = self._selected()
        if model is None or not model.downloadable:
            return
        size = f"{model.size_bytes / 1_000_000:.1f} MB" if model.size_bytes else "unbekannt"
        answer = QMessageBox.warning(
            self,
            "Modellgewichte herunterladen",
            f"{model.name}\n\nGröße: {size}\n"
            f"Quelle: {model.source_url}\n\n{model.license_note}\n\n"
            "Der Download startet nur nach dieser Bestätigung. Hast du die nötigen Rechte "
            "und möchtest du jetzt herunterladen?",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        self.download_button.setEnabled(False)
        self.import_button.setEnabled(False)
        self.model_list.setEnabled(False)
        self.close_button.setEnabled(False)
        self.progress.setRange(0, 0)
        self.progress.setVisible(True)
        thread = _DownloadThread(self.manager, model.model_id)
        thread.progress_changed.connect(self._download_progress)
        thread.model_ready.connect(self._download_finished)
        thread.failed.connect(self._download_failed)
        thread.finished.connect(self._thread_finished)
        thread.finished.connect(thread.deleteLater)
        self._download_thread = thread
        thread.start()

    def _download_progress(self, received: int, total: int) -> None:
        if total > 0:
            self.progress.setRange(0, total)
            self.progress.setValue(min(received, total))
            self.progress.setFormat(f"{received / 1e6:.1f} / {total / 1e6:.1f} MB")

    def _download_finished(self, model: ModelInfo) -> None:
        self._refresh(model.model_id)
        self.model_changed.emit()

    def _download_failed(self, message: str) -> None:
        QMessageBox.critical(self, "Modelldownload fehlgeschlagen", message)

    def _thread_finished(self) -> None:
        self._download_thread = None
        self.progress.setVisible(False)
        self.import_button.setEnabled(True)
        self.model_list.setEnabled(True)
        self.close_button.setEnabled(True)
        self._selection_changed(self.model_list.currentItem(), None)

    def reject(self) -> None:
        if self._download_thread is None:
            super().reject()

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        if self._download_thread is not None and self._download_thread.isRunning():
            event.ignore()
            QMessageBox.information(
                self,
                "Download läuft",
                "Der Download wird beendet, bevor der Model Manager geschlossen werden kann.",
            )
            return
        super().closeEvent(event)

    def _toggle_model(self) -> None:
        model = self._selected()
        if model is None or model.installed_path is None:
            return
        self.manager.set_enabled(model.model_id, not model.enabled)
        self._refresh(model.model_id)
        self.model_changed.emit()

    def _remove_model(self) -> None:
        model = self._selected()
        if model is None or model.installed_path is None:
            return
        answer = QMessageBox.question(
            self,
            "Modelldatei entfernen",
            f"{model.filename} und der Eintrag im lokalen Inventar werden entfernt.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            self.manager.remove(model.model_id)
        except ModelManagerError as exc:
            QMessageBox.critical(self, "Entfernen fehlgeschlagen", str(exc))
            return
        self._refresh()
        self.model_changed.emit()
