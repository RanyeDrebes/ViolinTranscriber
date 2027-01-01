from __future__ import annotations

import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile as sf
from PySide6.QtCore import QEventLoop, QTimer
from PySide6.QtWidgets import QApplication

from app.audio.loader import load_audio_summary
from app.audio.spectrum import analyze_spectrum
from app.ui.analysis_page import AudioAnalysisPage


def _write_tone(path, frequency_hz: float = 440.0, duration: float = 2.0) -> None:
    sample_rate = 8000
    time = np.arange(round(sample_rate * duration), dtype=np.float32) / sample_rate
    signal = 0.5 * np.sin(2 * np.pi * frequency_hz * time)
    sf.write(path, signal, sample_rate, subtype="PCM_16")


def test_spectrum_finds_tone_peak_and_is_repeatable(tmp_path):
    path = tmp_path / "tone.wav"
    _write_tone(path)

    first = analyze_spectrum(path, fft_size=2048)
    second = analyze_spectrum(path, fft_size=2048)

    assert first == second
    assert first.windows_analyzed > 0
    assert first.dominant_peaks_hz
    assert abs(first.dominant_peaks_hz[0] - 440.0) < 10.0
    assert 400.0 < first.centroid_hz < 480.0


def test_analysis_page_loads_imported_audio_asynchronously(tmp_path):
    app = QApplication.instance() or QApplication([])
    path = tmp_path / "page-tone.wav"
    _write_tone(path, frequency_hz=523.25)
    summary = load_audio_summary(path)
    page = AudioAnalysisPage()

    page.set_audio(summary)
    loop = QEventLoop()
    poll = QTimer()
    poll.setInterval(10)

    def finish_when_ready():
        if page.status.text().startswith("FFT abgeschlossen") and page._thread is None:
            loop.quit()

    poll.timeout.connect(finish_when_ready)
    poll.start()
    QTimer.singleShot(5000, loop.quit)
    loop.exec()
    poll.stop()

    assert page.status.text().startswith("FFT abgeschlossen")
    assert "523" in page.spectral_metrics.text()
    assert page.metric_labels["duration"].text() == "00:02"
    page.close()
    app.processEvents()
