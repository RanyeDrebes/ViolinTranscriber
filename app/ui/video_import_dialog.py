"""Opt-in import of one authorized video. No network activity on opening or pasting."""

from __future__ import annotations

from pathlib import Path
import re
from shutil import which
from tempfile import TemporaryDirectory

from PySide6.QtCore import QProcess, QProcessEnvironment, QStandardPaths, Qt
from PySide6.QtWidgets import (
    QCheckBox, QDialog, QFileDialog, QHBoxLayout, QLabel, QLineEdit, QProgressBar,
    QPushButton, QVBoxLayout, QWidget,
)

from app.audio.video_import import (
    download_command, downloader, publish_wav, setup_command, wav_command, youtube_url,
)


class VideoImportDialog(QDialog):
    """Run setup, audio retrieval and decoding as cancellable child processes."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("YouTube → WAV")
        self.setMinimumWidth(530)
        data = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.AppLocalDataLocation)
        self.tools_dir = Path(data) / "tools" / "youtube"
        self.output: Path | None = None
        self._folder: TemporaryDirectory | None = None
        self._stage = ""
        self._cancelled = False
        self._messages = ""
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.ProcessChannelMode.MergedChannels)
        self.process.readyReadStandardOutput.connect(self._read_output)
        self.process.finished.connect(self._finished)
        self.process.errorOccurred.connect(self._process_error)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(12)
        title = QLabel("YouTube → WAV")
        title.setObjectName("pageTitle")
        layout.addWidget(title)
        hint = QLabel(
            "Beste verfügbare Tonspur · WAV mit 32-Bit-Float, Original-Abtastrate und Kanalzahl. "
            "Die Umwandlung erfolgt lokal. Bereits verlorene Klangdetails bleiben verloren."
        )
        hint.setWordWrap(True)
        layout.addWidget(hint)
        self.url = QLineEdit()
        self.url.setPlaceholderText("https://www.youtube.com/watch?v=…")
        self.url.setAccessibleName("YouTube-Videolink")
        self.url.setClearButtonEnabled(True)
        layout.addWidget(self.url)
        self.permission = QCheckBox("Ich darf dieses Video gemäß den YouTube-Bedingungen herunterladen.")
        self.url.textChanged.connect(self._link_changed)
        self.permission.toggled.connect(self._validate)
        layout.addWidget(self.permission)
        self.setup = QPushButton("YouTube-Werkzeug installieren")
        self.setup.setToolTip("Lädt yt-dlp und seine Abhängigkeiten über uv von PyPI in den lokalen App-Ordner.")
        self.setup.setAutoDefault(False)
        self.setup.clicked.connect(self._install)
        layout.addWidget(self.setup)
        self.status = QLabel()
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        self.status.setWordWrap(True)
        self.status.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self.status)
        self.progress = QProgressBar()
        self.progress.hide()
        layout.addWidget(self.progress)
        controls = QHBoxLayout()
        self.local_button = QPushButton("Lokales Video …")
        self.local_button.setAutoDefault(False)
        self.local_button.clicked.connect(self._local)
        controls.addWidget(self.local_button)
        controls.addStretch()
        self.cancel_button = QPushButton("Schließen")
        self.cancel_button.setAutoDefault(False)
        self.cancel_button.clicked.connect(self.reject)
        controls.addWidget(self.cancel_button)
        self.convert_button = QPushButton("WAV speichern und öffnen")
        self.convert_button.setObjectName("primaryButton")
        self.convert_button.setDefault(True)
        self.convert_button.clicked.connect(self._start)
        controls.addWidget(self.convert_button)
        layout.addLayout(controls)
        self._idle()
        self.url.setFocus()

    def _link_changed(self) -> None:
        # Authorization applies to the single link the user reviewed.
        self.permission.setChecked(False)
        self._validate()

    def _validate(self) -> None:
        try:
            youtube_url(self.url.text())
        except ValueError as exc:
            self.convert_button.setEnabled(False)
            self.status.setText(str(exc) if self.url.text() else "Einzelvideo einfügen oder eine lokale Datei wählen.")
            return
        self.convert_button.setEnabled(self.permission.isChecked() and not self._stage)
        self.status.setText("Einzelvideo · Nach dem Speichern wird die WAV als Original geladen.")

    def _idle(self, error: str = "") -> None:
        self._stage = ""
        self._cancelled = False
        self.url.setEnabled(True)
        self.permission.setEnabled(True)
        self.local_button.setEnabled(True)
        self.cancel_button.setEnabled(True)
        self.cancel_button.setText("Schließen")
        self.progress.hide()
        self.setup.setVisible(not downloader(self.tools_dir) or bool(error))
        self.setup.setText("YouTube-Werkzeug installieren / aktualisieren")
        self._validate()
        if error:
            self.status.setText(error)

    def _install(self) -> None:
        try:
            self._run("setup", setup_command(self.tools_dir))
        except ValueError as exc:
            self._idle(str(exc))

    def _local(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Lokale Mediendatei auswählen", "",
            "Video und Audio (*.mp4 *.mkv *.webm *.mov *.m4a *.aac *.opus);;Alle Dateien (*)",
        )
        if path:
            self._choose_output(Path(path).resolve())

    def _start(self) -> None:
        if self.permission.isChecked() and not self._stage:
            self._choose_output(None)

    def _choose_output(self, local: Path | None) -> None:
        try:
            if not which("ffmpeg"):
                raise ValueError("FFmpeg fehlt. Installiere unter Debian mit: sudo apt install ffmpeg")
            if local is None:
                link = youtube_url(self.url.text())
                command = download_command(link, self.tools_dir)
                name = "YouTube-" + link.split("v=")[1] + ".wav"
                directory = QStandardPaths.writableLocation(QStandardPaths.StandardLocation.MusicLocation)
                suggestion = (Path(directory) if directory and Path(directory).is_dir() else Path.cwd()) / name
            else:
                suggestion = local.with_suffix(".wav")
            chosen, _ = QFileDialog.getSaveFileName(self, "Neue WAV-Datei speichern", str(suggestion), "WAV (*.wav)")
            if not chosen:
                return
            target = Path(chosen).expanduser().absolute()
            if target.suffix.lower() != ".wav":
                target = Path(str(target) + ".wav")
            if target.exists() or target.is_symlink():
                raise ValueError("Wähle einen neuen Dateinamen. Vorhandene Dateien bleiben erhalten.")
            self.output = target
            self._folder = TemporaryDirectory(prefix=".vt-import-", dir=target.parent)
            self.process.setWorkingDirectory(self._folder.name)
            if local is None:
                self._run("download", command)
            else:
                self._convert(local)
        except (ValueError, OSError) as exc:
            self._fail(str(exc))

    def _convert(self, source: Path) -> None:
        self._run("convert", wav_command(source, Path(self._folder.name) / "converted.wav"))

    def _run(self, stage: str, command: list[str]) -> None:
        self._stage = stage
        self._messages = ""
        self._cancelled = False
        for widget in (self.convert_button, self.setup, self.local_button, self.permission, self.url):
            widget.setEnabled(False)
        self.cancel_button.setText("Abbrechen")
        self.progress.setRange(0, 0)
        self.progress.show()
        self.status.setText({
            "setup": "yt-dlp und Abhängigkeiten werden von PyPI installiert …",
            "download": "YouTube-Tonspur wird geladen …",
            "convert": "FFmpeg wandelt die Tonspur in WAV um …",
        }[stage])
        env = QProcessEnvironment.systemEnvironment()
        if stage == "download":
            env.insert("PYTHONPATH", str(self.tools_dir))
        self.process.setProcessEnvironment(env)
        self.process.start(command[0], command[1:])

    def _read_output(self) -> None:
        output = bytes(self.process.readAllStandardOutput()).decode("utf-8", errors="replace")
        self._messages = (self._messages + output)[-2048:]
        if self._stage == "download":
            updates = re.findall(r"VT:\s*(\d+(?:\.\d+)?)%", self._messages)
            if updates:
                self.progress.setRange(0, 100)
                self.progress.setValue(min(100, round(float(updates[-1]))))

    def _process_error(self, problem: QProcess.ProcessError) -> None:
        if problem == QProcess.ProcessError.FailedToStart:
            self._fail(f"Werkzeug konnte nicht gestartet werden: {self.process.errorString()}")

    def _finished(self, code: int, state: QProcess.ExitStatus) -> None:
        self._read_output()
        if self._cancelled:
            self._fail("Import abgebrochen.")
            return
        if code or state != QProcess.ExitStatus.NormalExit:
            details = [line for line in self._messages.splitlines() if not line.startswith("VT:")]
            reason = "\n".join(details[-3:])[-440:] or f"Fehlercode {code}"
            if self._stage == "setup" and any(term in reason.lower() for term in ("dns", "name resolution")):
                reason = "PyPI ist nicht erreichbar. Prüfe Internet und DNS in WSL und wiederhole die Installation."
            self._fail(f"{self.process.program()} meldet: {reason}")
            return
        try:
            if self._stage == "setup":
                if not downloader(self.tools_dir):
                    raise ValueError("Die Installation ist unvollständig. Prüfe die Internetverbindung und wiederhole sie.")
                self._idle()
                self.status.setText("Installation abgeschlossen. Du kannst jetzt einen Link importieren.")
            elif self._stage == "download":
                files = list(Path(self._folder.name).glob("source.*"))
                if len(files) != 1 or files[0].suffix.lower() not in {".webm", ".m4a", ".mp4", ".ogg", ".opus"}:
                    raise ValueError("Keine vollständige Audiospur gefunden. Prüfe Verfügbarkeit und Größe des Videos.")
                self._convert(files[0])
            else:
                publish_wav(Path(self._folder.name) / "converted.wav", self.output)
                self._cleanup()
                self._stage = ""
                self.accept()
        except (OSError, RuntimeError, ValueError) as exc:
            self._fail(str(exc))

    def _cleanup(self) -> None:
        self.process.setWorkingDirectory("")
        if self._folder is not None:
            self._folder.cleanup()
            self._folder = None

    def _fail(self, error: str) -> None:
        self.output = None
        self._cleanup()
        self._idle(error)

    def reject(self) -> None:
        if self._stage:
            self._cancelled = True
            self.cancel_button.setEnabled(False)
            self.status.setText("Vorgang wird abgebrochen …")
            self.process.kill()
            return
        super().reject()
