"""Exercise the real entry point in a fresh interpreter, independent of pytest's imports."""

from pathlib import Path
import os
import subprocess
import sys
import textwrap


def test_import_screen_opens_maximized_before_signal_processing_is_loaded(tmp_path):
    environment = dict(
        os.environ, QT_QPA_PLATFORM="offscreen", XDG_DATA_HOME=str(tmp_path / "data"),
        XDG_CONFIG_HOME=str(tmp_path / "config"), VIOLINTRANSCRIBER_AUDIO_BACKEND="qt",
    )
    child = textwrap.dedent("""
        import sys
        from unittest.mock import MagicMock
        from PySide6.QtCore import QTimer
        from PySide6.QtWidgets import QApplication
        from app import main
        from app.ui import audio_page

        audio_page.make_media_player = MagicMock()
        audio_page.make_audio_output = MagicMock()
        state = []

        class InspectFirstWindow(main.MainWindow):
            def __init__(self):
                super().__init__()
                QTimer.singleShot(0, self.check_window)

            def check_window(self):
                state.append((self.isVisible(), self.isMaximized(), self.stack.currentIndex()))
                QApplication.quit()

        main.MainWindow = InspectFirstWindow
        assert main.main() == 0
        assert state == [(True, True, 0)], state
        assert "scipy" not in sys.modules
        assert "torch" not in sys.modules
    """)
    result = subprocess.run(
        [sys.executable, "-c", child], cwd=Path(__file__).resolve().parents[1], env=environment,
        capture_output=True, text=True, timeout=60,
    )
    assert result.returncode == 0, result.stderr
