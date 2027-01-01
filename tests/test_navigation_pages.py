from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings, Qt
from PySide6.QtWidgets import QApplication

from app.separation.model_manager import LocalModelManager
from app.ui.model_manager_page import ModelManagerPage
from app.ui.settings_page import SettingsPage


def _application() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_model_manager_page_lists_catalog_and_selects_an_installed_local_model(tmp_path):
    _app = _application()
    manager = LocalModelManager(tmp_path / "models")
    page = ModelManagerPage(manager)
    assert page.model_table.rowCount() == 2
    assert not page.select_button.isEnabled()

    model_file = tmp_path / "local-instrument.onnx"
    model_file.write_bytes(b"test model")
    model = manager.import_local_model(model_file, approved=True)
    page.refresh()
    row = next(
        index
        for index in range(page.model_table.rowCount())
        if page.model_table.item(index, 0).data(Qt.ItemDataRole.UserRole) == model.model_id
    )
    page.model_table.setCurrentCell(row, 0)
    selected: list[str] = []
    page.model_selected.connect(selected.append)
    page.select_button.click()

    assert page.model_table.rowCount() == 3
    assert page.select_button.isEnabled()
    assert selected == [model.model_id]
    page.close()


def test_settings_page_persists_volume_and_playalong_defaults_locally(tmp_path):
    _app = _application()
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.Format.IniFormat)
    page = SettingsPage(settings)

    page.volume_spin.setValue(63)
    page.resolution_select.setCurrentIndex(1)
    page.fps_select.setCurrentIndex(page.fps_select.findData(60))
    page.speed_select.setCurrentIndex(page.speed_select.findData(0.75))

    assert settings.value("audio/volume", type=int) == 63
    assert settings.value("playalong/width", type=int) == 1920
    assert settings.value("playalong/height", type=int) == 1080
    assert settings.value("playalong/fps", type=int) == 60
    assert settings.value("playalong/speed", type=float) == 0.75
    assert page.playalong_defaults() == {"width": 1920, "height": 1080, "fps": 60, "speed": 0.75}
    page.close()
