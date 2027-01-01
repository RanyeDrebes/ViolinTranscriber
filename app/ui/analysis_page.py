"""Audio analysis view with basic properties and a classical FFT spectrum."""

from __future__ import annotations

from math import log
from pathlib import Path

from PySide6.QtCore import QPointF, QRectF, QThread, Qt, Signal, Slot
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from app.audio.loader import AudioLoadError, AudioSummary
from app.audio.spectrum import SpectrumAnalysis, analyze_spectrum
from app.ui.design import ElidedLabel, EmptyState, icon


class _SpectrumThread(QThread):
    analysis_ready = Signal(str, object)
    analysis_failed = Signal(str, str)

    def __init__(self, path: Path) -> None:
        super().__init__()
        self.path = path

    def run(self) -> None:
        try:
            self.analysis_ready.emit(str(self.path), analyze_spectrum(self.path))
        except (AudioLoadError, OSError, ValueError) as exc:
            self.analysis_failed.emit(str(self.path), str(exc))


class SpectrumWidget(QWidget):
    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumHeight(185)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)
        self._hover_x: float | None = None
        self._analysis: SpectrumAnalysis | None = None
        self._message = ""
        self._log_scale = True

    def set_analysis(self, analysis: SpectrumAnalysis) -> None:
        self._analysis = analysis
        self.update()

    def clear(self, message: str) -> None:
        self._analysis = None
        self._message = message
        self._hover_x = None
        self.update()

    def set_scale(self, index: int) -> None:
        self._log_scale = index == 0
        self.update()

    def mouseMoveEvent(self, event) -> None:  # noqa: N802
        self._hover_x = event.position().x()
        self.update()

    def leaveEvent(self, event) -> None:  # noqa: N802
        self._hover_x = None
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # noqa: N802
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        data = self._analysis
        if data is None or not data.frequencies_hz:
            painter.setPen(QColor("#a5a6bb"))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._message)
            painter.end()
            return

        left, right = 54, max(55, self.width() - 34)
        top, bottom = 17, max(18, self.height() - 31)
        width, height = right - left, bottom - top
        high = min(10000.0, data.sample_rate / 2.0)
        logarithmic = self._log_scale and high > 20.0
        low = 20.0 if logarithmic else 0.0
        span = log(high / low) if logarithmic else high

        def x_at(hz: float) -> float:
            return left + width * (log(hz / low) if logarithmic else hz) / span

        def y_at(db: float) -> float:
            return top + height * min(90.0, max(0.0, -db)) / 90.0

        grid = QColor("#303140")
        muted = QColor("#a5a6bb")
        for db in range(0, -91, -15):
            y = round(y_at(db))
            painter.setPen(grid)
            painter.drawLine(left, y, right, y)
            painter.setPen(muted)
            painter.drawText(0, y + 4, f"{db} dB")
        ticks = ((20, 50, 100, 200, 500, 1000, 2000, 5000, 10000) if logarithmic
                 else (0, 1000, 2000, 4000, 6000, 8000, 10000))
        previous_x = -100
        for hz in ticks:
            if hz > high:
                break
            x = round(x_at(hz))
            if x - previous_x < 63:
                continue
            previous_x = x
            painter.setPen(grid)
            painter.drawLine(x, top, x, bottom)
            painter.setPen(muted)
            caption = f"{hz // 1000} kHz" if hz >= 1000 else f"{hz} Hz"
            painter.drawText(QRectF(x - 33, bottom + 7, 66, 20), Qt.AlignmentFlag.AlignCenter, caption)

        path = QPainterPath()
        nearest = None
        distance = float("inf")
        for hz, db in zip(data.frequencies_hz, data.levels_db):
            if hz < low:
                continue
            if hz > high:
                break
            x, y = x_at(hz), y_at(db)
            if path.elementCount() == 0:
                path.moveTo(x, y)
            else:
                path.lineTo(x, y)
            if self._hover_x is not None and left <= self._hover_x <= right:
                delta = abs(x - self._hover_x)
                if delta < distance:
                    nearest = (x, y, hz, db)
                    distance = delta

        if not path.isEmpty():
            area = QPainterPath(path)
            area.lineTo(path.currentPosition().x(), bottom)
            area.lineTo(path.elementAt(0).x, bottom)
            gradient = QLinearGradient(0, top, 0, bottom)
            gradient.setColorAt(0, QColor(184, 161, 255, 165))
            gradient.setColorAt(1, QColor(184, 161, 255, 10))
            painter.fillPath(area, gradient)
            painter.setPen(QPen(QColor("#b8a1ff"), 1.7))
            painter.drawPath(path)
        if nearest is not None:
            x, y, hz, db = nearest
            painter.setPen(QPen(QColor("#62dfc0"), 1, Qt.PenStyle.DashLine))
            painter.drawLine(round(x), top, round(x), bottom)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor("#62dfc0"))
            painter.drawEllipse(QPointF(x, y), 4, 4)
            readout = f"{hz:.1f} Hz  ·  {db:.1f} dB"
            size = painter.fontMetrics().horizontalAdvance(readout) + 22
            box = QRectF(x + 10 if x + size + 10 <= right else x - size - 10, top, size, 26)
            painter.drawRoundedRect(box, 6, 6)
            painter.setPen(QColor("#111218"))
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, readout)
        painter.end()


class AudioAnalysisPage(QWidget):
    import_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._summary: AudioSummary | None = None
        self._pending_summary: AudioSummary | None = None
        self._thread: _SpectrumThread | None = None
        root = QVBoxLayout(self)
        root.setContentsMargins(24, 20, 24, 18)
        root.setSpacing(12)
        header = QHBoxLayout()
        titles = QVBoxLayout()
        titles.setSpacing(4)
        title = QLabel("Audioanalyse")
        title.setObjectName("pageTitle")
        self.subtitle = ElidedLabel("Pegel, Stereo und Frequenzverteilung der aktiven Spur")
        self.subtitle.setObjectName("mutedText")
        titles.addWidget(title)
        titles.addWidget(self.subtitle)
        header.addLayout(titles, 1)
        self.analyze_button = QPushButton("Neu analysieren")
        self.analyze_button.setIcon(icon("refresh"))
        self.analyze_button.clicked.connect(self._restart_analysis)
        self.analyze_button.hide()
        header.addWidget(self.analyze_button)
        root.addLayout(header)

        self.panel = QFrame()
        self.panel.setObjectName("panel")
        chart = QVBoxLayout(self.panel)
        chart.setContentsMargins(18, 14, 18, 15)
        chart.setSpacing(10)
        spectrum_heading = QHBoxLayout()
        spectrum_title = QLabel("Frequenzspektrum")
        spectrum_title.setObjectName("sectionTitle")
        spectrum_title.setToolTip("Mittlere Leistung pro Frequenz, relativ zum stärksten Signal")
        spectrum_heading.addWidget(spectrum_title)
        spectrum_heading.addStretch(1)
        self.status = QLabel()
        self.status.setObjectName("mutedText")
        spectrum_heading.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.setRange(0, 0)
        self.progress.setFixedWidth(96)
        self.progress.setVisible(False)
        spectrum_heading.addWidget(self.progress)
        scale = QComboBox()
        scale.addItems(("Logarithmisch", "Linear"))
        scale.setAccessibleName("Frequenzachse")
        spectrum_heading.addWidget(scale)
        chart.addLayout(spectrum_heading)
        self.spectrum = SpectrumWidget()
        self.spectrum.setObjectName("spectrum")
        scale.currentIndexChanged.connect(self.spectrum.set_scale)
        chart.addWidget(self.spectrum, 1)
        self.spectral_metrics = QLabel()
        self.spectral_metrics.setObjectName("mutedText")
        self.spectral_metrics.setWordWrap(True)
        chart.addWidget(self.spectral_metrics)
        self.panel.hide()
        root.addWidget(self.panel, 1)

        self.empty = EmptyState(
            "analysis", "Noch keine Audiospur",
            "Nach dem Import startet die Frequenzanalyse automatisch.", "Audio importieren",
        )
        self.empty.action.clicked.connect(self.import_requested)
        root.addWidget(self.empty, 1)

        self.metrics = QFrame()
        self.metrics.setObjectName("infoCard")
        metrics = QGridLayout(self.metrics)
        metrics.setContentsMargins(18, 14, 18, 14)
        metrics.setHorizontalSpacing(12)
        metrics.setVerticalSpacing(5)
        self.metric_labels: dict[str, QLabel] = {}
        details = [
            ("Dauer", "duration"), ("Abtastrate", "sample_rate"),
            ("Kanäle / Tiefe", "format"), ("RMS", "rms"),
            ("Peak", "peak"), ("Korrelation", "correlation"),
        ]
        for index, (caption, key) in enumerate(details):
            label = QLabel(caption)
            label.setObjectName("mutedText")
            value = QLabel("—")
            value.setObjectName("metricValue")
            metrics.addWidget(label, 0, index)
            metrics.addWidget(value, 1, index)
            metrics.setColumnStretch(index, 1)
            self.metric_labels[key] = value
        self.metrics.hide()
        root.addWidget(self.metrics)

    @Slot(object)
    def set_audio(self, summary: AudioSummary) -> None:
        self._summary = summary
        self.empty.hide()
        self.panel.show()
        self.metrics.show()
        self.analyze_button.show()
        self.subtitle.setText(summary.path.name)
        self.metric_labels["duration"].setText(self._format_time(round(summary.duration_seconds * 1000)))
        self.metric_labels["sample_rate"].setText(f"{summary.sample_rate / 1000:g} kHz")
        bit_depth = f"{summary.bit_depth} Bit" if summary.bit_depth else "unbekannt"
        self.metric_labels["format"].setText(f"{summary.channels} · {bit_depth}")
        self.metric_labels["rms"].setText(self._format_db(summary.rms_dbfs))
        self.metric_labels["peak"].setText(self._format_db(summary.peak_dbfs))
        correlation = "Mono" if summary.channels == 1 else (
            "—" if summary.stereo_correlation is None else f"{summary.stereo_correlation:+.3f}"
        )
        self.metric_labels["correlation"].setText(correlation)
        self._start_or_queue_analysis(summary)

    def _restart_analysis(self) -> None:
        if self._summary is not None:
            self._start_or_queue_analysis(self._summary)

    def _start_or_queue_analysis(self, summary: AudioSummary) -> None:
        self.spectrum.clear("Frequenzspektrum wird berechnet …")
        self.analyze_button.setEnabled(False)
        if self._thread is not None:
            self._pending_summary = summary
            return
        self._pending_summary = None
        self.status.setText("FFT läuft …")
        self.progress.setVisible(True)
        self.spectral_metrics.clear()
        thread = _SpectrumThread(summary.path)
        thread.analysis_ready.connect(self._analysis_ready)
        thread.analysis_failed.connect(self._analysis_failed)
        thread.finished.connect(self._analysis_finished)
        thread.finished.connect(thread.deleteLater)
        self._thread = thread
        thread.start()

    @Slot(str, object)
    def _analysis_ready(self, path: str, analysis: SpectrumAnalysis) -> None:
        if self._summary is None or Path(path) != self._summary.path:
            return
        self.spectrum.set_analysis(analysis)
        peaks = ", ".join(f"{peak:.0f}" for peak in analysis.dominant_peaks_hz) or "keine"
        self.spectral_metrics.setText(
            f"Schwerpunkt: {analysis.centroid_hz:.0f} Hz · "
            f"85 %-Rolloff: {analysis.rolloff_85_hz:.0f} Hz · Peaks: {peaks} Hz"
        )
        self.status.setText(f"FFT abgeschlossen · {analysis.windows_analyzed} Fenster")

    @Slot(str, str)
    def _analysis_failed(self, path: str, message: str) -> None:
        if self._summary is not None and Path(path) == self._summary.path:
            self.status.setText("Analyse fehlgeschlagen")
            self.spectrum.clear("Kein Spektrum verfügbar")
            self.spectral_metrics.setText(message)

    @Slot()
    def _analysis_finished(self) -> None:
        thread = self.sender()
        if thread is self._thread:
            self._thread = None
        self.progress.setVisible(False)
        self.analyze_button.setEnabled(True)
        pending = self._pending_summary
        self._pending_summary = None
        if pending is not None:
            self._start_or_queue_analysis(pending)

    @staticmethod
    def _format_db(value: float) -> str:
        return "−∞ dBFS" if value == float("-inf") else f"{value:.1f} dBFS"

    @staticmethod
    def _format_time(milliseconds: int) -> str:
        seconds = max(0, milliseconds // 1000)
        minutes, seconds = divmod(seconds, 60)
        hours, minutes = divmod(minutes, 60)
        return f"{hours}:{minutes:02}:{seconds:02}" if hours else f"{minutes:02}:{seconds:02}"
