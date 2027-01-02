"""Offline video-import checks: execute FFmpeg with locally generated diagnostic data."""

from __future__ import annotations

import os
import shutil
import sys
import time
from unittest.mock import MagicMock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import soundfile as sf
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QDialog, QFileDialog

from app.audio import video_import
from app.audio.loader import load_audio_summary
from app.ui import video_import_dialog as ui


VIDEO_ID = "test_ID-001"
LINK = "https://www.youtube.com/watch?v=" + VIDEO_ID


@pytest.mark.parametrize("link", [
    LINK + "&si=removed&list=ignored&t=5", f"youtu.be/{VIDEO_ID}?t=11",
    f"https://music.youtube.com/watch?v={VIDEO_ID}", f"https://youtube.com/shorts/{VIDEO_ID}",
    f"http://m.youtube.com/watch?v={VIDEO_ID}", f"www.youtube.com/embed/{VIDEO_ID}",
])
def test_canonical_link_has_only_a_single_id(link):
    assert video_import.youtube_url(link) == LINK


@pytest.mark.parametrize("link", [
    "", "https://youtube.com/playlist?list=xyz", "https://youtu.be/bad",
    f"https://youtube.com.example.org/watch?v={VIDEO_ID}", f"https://youtube.com@127.0.0.1/watch?v={VIDEO_ID}",
    f"{LINK}&v={VIDEO_ID}", f"file://youtube.com/watch?v={VIDEO_ID}",
    f"https://youtu.be/{VIDEO_ID}/extra", LINK + "\n--exec anything", "--exec",
])
def test_invalid_link_is_rejected_without_invoking_a_downloader(link):
    with pytest.raises(ValueError):
        video_import.youtube_url(link)


def test_download_is_single_audio_only_and_ignores_external_config(monkeypatch, tmp_path):
    monkeypatch.setattr(video_import, "downloader", lambda target: ["yt-dlp"])
    monkeypatch.setattr(video_import, "_js_runtime", lambda: "node")
    command = video_import.download_command(LINK + "&list=ignored", tmp_path)
    assert command[-2:] == ["--", LINK]
    assert command[command.index("--format") + 1] == "bestaudio"
    assert {"--ignore-config", "--no-playlist", "--no-plugin-dirs", "--no-remote-components"} <= set(command)
    assert "cookies" not in str(command)


@pytest.fixture
def dialog(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    widget = ui.VideoImportDialog()
    widget.tools_dir = tmp_path / "tools"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(tmp_path / "audio result.wav"), ""))
    widget.show()
    app.processEvents()
    yield widget
    widget.reject()
    app.processEvents()


def _wait_for_finish(dialog):
    deadline = time.monotonic() + 8
    while dialog._stage and time.monotonic() < deadline:
        QApplication.processEvents()
        time.sleep(0.01)
    assert not dialog._stage, dialog.status.text()


def _media(path):
    if not shutil.which("ffmpeg"):
        pytest.skip("FFmpeg is required for conversion tests")
    # Two distinct calibration impulses, no external recordings.
    data = np.zeros((4800, 2), dtype=np.float32)
    data[60, 0], data[3300, 1] = 0.125, -0.25
    sf.write(path, data, 48000, format="FLAC", subtype="PCM_24")
    return data


def test_first_use_installer_keeps_app_dependencies_separate(dialog, monkeypatch):
    monkeypatch.setattr(video_import, "which", lambda program: "/usr/bin/uv" if program == "uv" else None)
    cmd = video_import.setup_command(dialog.tools_dir)
    assert cmd[cmd.index("--target") + 1] == str(dialog.tools_dir)
    assert "--only-binary" in cmd and "--system" not in cmd
    # Exercise setup transitions without package downloads.
    monkeypatch.setattr(ui, "setup_command", lambda target: [
        sys.executable, "-c",
        "from pathlib import Path; import sys; root=Path(sys.argv[1]); "
        "(root/'yt_dlp').mkdir(parents=True); (root/'yt_dlp/__main__.py').touch(); "
        "(root/'yt_dlp_ejs').mkdir()", str(target),
    ])
    dialog._idle()
    dialog.url.setText(LINK)
    dialog.permission.setChecked(True)
    dialog.setup.click()
    _wait_for_finish(dialog)
    assert dialog.setup.isHidden()
    assert video_import.downloader(dialog.tools_dir) == [sys.executable, "-P", "-m", "yt_dlp"]
    assert dialog.convert_button.isEnabled() and dialog.output is None
    dialog.url.setText("https://youtu.be/second_id01")
    assert not dialog.permission.isChecked() and not dialog.convert_button.isEnabled()


def test_local_conversion_preserves_decoded_samples_and_removes_staging(tmp_path, dialog):
    source = tmp_path / "original media.flac"
    expected = _media(source)
    dialog._choose_output(source)
    _wait_for_finish(dialog)
    assert dialog.result() == QDialog.DialogCode.Accepted, dialog.status.text()
    assert dialog.output == tmp_path / "audio result.wav"
    samples, sr = sf.read(dialog.output, dtype="float32")
    assert sr == 48000
    np.testing.assert_array_equal(samples, expected)
    summary = load_audio_summary(dialog.output)
    assert summary.channels == 2 and summary.bit_depth == 32
    assert summary.duration_seconds == pytest.approx(0.1)
    assert source.is_file() and not list(tmp_path.glob(".vt-import-*"))


def test_link_import_uses_authorization_and_hands_wav_to_original_loader(monkeypatch, tmp_path):
    from app.ui.audio_page import AudioPage

    app = QApplication.instance() or QApplication([])
    # QProcess gets a stand-in for the network step. Everything after it is real.
    source = tmp_path / "track.flac"
    _media(source)
    stub = tmp_path / "provider.py"
    stub.write_text(
        "import shutil,sys\n"
        "print('VT: 53.0%',flush=True)\n"
        "shutil.copyfile(sys.argv[1], 'source.webm')\n"
    )
    monkeypatch.setattr(ui, "download_command", lambda url, _tools: [sys.executable, str(stub), str(source)])
    output = tmp_path / "imported.wav"
    monkeypatch.setattr(QFileDialog, "getSaveFileName", lambda *args: (str(output), ""))
    original = ui.VideoImportDialog.exec

    def import_one(dialog):
        dialog.url.setText(LINK)
        assert not dialog.convert_button.isEnabled() and dialog.process.processId() == 0
        dialog.permission.setChecked(True)
        assert dialog.convert_button.isEnabled()
        QTimer.singleShot(0, dialog.convert_button.click)
        QTimer.singleShot(8000, dialog.reject)
        return original(dialog)

    monkeypatch.setattr(ui.VideoImportDialog, "exec", import_one)
    monkeypatch.setattr("app.ui.audio_page.make_media_player", MagicMock())
    monkeypatch.setattr("app.ui.audio_page.make_audio_output", MagicMock())
    page = AudioPage()
    page.player.position.return_value = 0
    page.audio_output.isMuted.return_value = False
    summaries = []
    page.summary_changed.connect(summaries.append)
    page.youtube_button.click()
    deadline = time.monotonic() + 8
    while page.has_pending_load() and time.monotonic() < deadline:
        app.processEvents()
        time.sleep(0.01)
    assert not page.has_pending_load()
    assert len(summaries) == 1 and summaries[0].path == output.resolve()
    assert page.current_audio_path == output.resolve()
    assert page.track_select.currentText() == "Original"
    assert sf.info(output).subtype == "FLOAT"
    assert not list(tmp_path.glob(".vt-import-*"))
    page.close()
    app.processEvents()


def test_cancel_removes_incomplete_download_and_reenables_import(dialog, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "which", lambda name: name)
    monkeypatch.setattr(ui, "download_command", lambda *_args: [
        sys.executable, "-c", "from pathlib import Path; import time; Path('source.part').touch(); time.sleep(10)",
    ])
    dialog.url.setText(LINK)
    dialog.permission.setChecked(True)
    dialog.convert_button.click()
    assert dialog._stage == "download"
    dialog.cancel_button.click()
    _wait_for_finish(dialog)
    assert "abgebrochen" in dialog.status.text()
    assert dialog.convert_button.isEnabled() and dialog.output is None
    assert not list(tmp_path.glob(".vt-import-*")) and not list(tmp_path.glob("*.wav"))


def test_existing_destination_rejected_even_if_it_appears_during_conversion(dialog, tmp_path):
    source = tmp_path / "input.flac"
    _media(source)
    dialog._choose_output(source)
    destination = tmp_path / "audio result.wav"
    destination.write_bytes(b"keep")
    _wait_for_finish(dialog)
    assert destination.read_bytes() == b"keep"
    assert dialog.output is None and "existiert" in dialog.status.text()
    assert not list(tmp_path.glob(".vt-import-*"))


def test_download_error_shows_diagnostic_without_creating_a_wav(dialog, tmp_path, monkeypatch):
    monkeypatch.setattr(ui, "which", lambda name: name)
    monkeypatch.setattr(ui, "download_command", lambda *_args: [
        sys.executable, "-c", "import sys; sys.exit('offline diagnostic')",
    ])
    dialog.url.setText(LINK)
    dialog.permission.setChecked(True)
    dialog.convert_button.click()
    _wait_for_finish(dialog)
    assert "offline diagnostic" in dialog.status.text()
    assert dialog.output is None and dialog.convert_button.isEnabled()
    assert not list(tmp_path.glob(".vt-import-*"))
