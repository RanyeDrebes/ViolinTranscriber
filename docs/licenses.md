# Drittanbieter-Lizenzen

Diese Liste erfasst die direkten Pakete sowie wichtige transitive Komponenten. Die vollständigen Lizenztexte der ausgelieferten Paketversionen und aller nativen Bibliotheken sind beim Erstellen eines Installers in den Third-Party Notices zu übernehmen.

| Paket / Bestandteil | Einsatz | Lizenz laut Projektquelle | Hinweis |
|---|---|---|---|
| Python | Laufzeit | PSF License | Die konkrete Python-Distribution kann weitere Komponenten enthalten. |
| PySide6 / Qt 6 | Desktop-UI und Medienwiedergabe | LGPLv3 oder GPLv2/GPLv3 oder kommerziell | Bei Verteilung muss ein passender Qt-Lizenzweg gewählt und eingehalten werden. Das MIT-Projektkennzeichen ändert die Qt-Bedingungen nicht. |
| NumPy | Audio-Kennzahlen und Waveform | BSD-3-Clause (plus Notices gebündelter Komponenten der konkreten Wheel-Datei) | Den Inhalt der installierten Wheel-Notices beim Packaging beilegen. |
| SciPy | Frequenzfilter, STFT, spektrale Bearbeitung und HPSS | BSD-3-Clause (plus Notices eventuell gebündelter nativer Bibliotheken) | Die konkrete Wheel-Version und ihre Drittanbieter-Notices beim Packaging dokumentieren. |
| SoundFile / PySoundFile | Dateiinformationen und blockweises Lesen | BSD-3-Clause |  |
| libsndfile | Audioformat-Backend | LGPL | Native Bibliothek; die konkrete Version und deren Lizenztext mit dem Paket feststellen. |
| FluidSynth (optionales Systemprogramm und Bibliothek) | lokales Sampling und Rendering von MIDI-Noten | LGPL | Separat über das Betriebssystem installieren; native Build- und Lizenzhinweise des Systems beachten. |
| GM-SoundFont (optional, z. B. Debian `fluid-soundfont-gm`) | gesampeltes Violin-Preset | SoundFont-eigene Lizenz | Wird nicht mit der App gebündelt oder geladen. Prüfe die Lizenz des konkret installierten SoundFonts. |
| pytest (Entwicklung) | Phase-Tests | MIT | Nicht zur Laufzeit erforderlich. |
| audio-separator 0.49.2 (optional) | lokale Separation-Adapter für MDX, VR, MDXC/RoFormer und Demucs | MIT | Wird nur über `separation-cpu` oder `separation-gpu` installiert. Nutzt keine Remote API. DirectML wurde wegen unauflösbarer upstream Torch-Abhängigkeiten aus den Projekt-Extras entfernt. Der konkrete GPU/ONNX/PyTorch-Abhängigkeitsbaum hängt vom Extra ab. |
| ONNX Runtime (optional) | lokale Basic-Pitch-Inferenz | MIT | Wird mit `transcription-ai` installiert; Laufzeit und native Wheel-Notices bei Weitergabe dokumentieren. |
| Spotify Basic Pitch Modell `nmp.onnx` | polyphone Pitch-/Onset-Evidenz für den Geigen-Melodienabgleich | Apache-2.0 | 230,444 Byte; SHA-256 `2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec`. Wird nur nach Bestätigung geladen, nicht im App-Paket gebündelt. |
| Dettato 2.0.1 (optional) | lokale Transkription und musikalisch kontextbezogene Notenreparatur im Geigenarrangement | Apache-2.0 | Über `transcription-dettato`; beim Arrangement-Check werden nur Transcriber und Evidence Repairer genutzt. Die beiden Gewichte (ca. 81 MB zusammen) werden nur nach Bestätigung geladen; SHA-256 wird geprüft. Grouper und Drumgewichte werden nicht geladen. |
| Dettato-Transcriber und Evidence-Repairer Gewichte | Pitch-, Onset-/Offset- und Kontextreparatur | Apache-2.0 | Transcriber SHA-256 `696d22c5341c6e3df1bdb5670cb7945b65aa36f06811dfa5dfe73dc06cd53be5`; Evidence Repairer SHA-256 `25f06767a6ad72a9d409701b11ae500bd54622b3d7ddde8dd51152a148a3833a`. Quelle: Hugging Face Model Cards `kobimusic/dettato` und `kobimusic/dettato-evidence`. |
| diffq / diffq-fixed 0.2.4 (transitiv) | Quantisierungsfunktionen, die audio-separator mitinstalliert | CC BY-NC 4.0 | `diffq` wird unter Linux/macOS genutzt, `diffq-fixed` unter Windows. Beide Projektquellen führen CC BY-NC 4.0 an. Linux-Builds kompilieren eine C-Erweiterung; Debian/WSL benötigt passende Python-Header. |
| FFmpeg (optional, Systempaket) | Audioformat- und Medienunterstützung für audio-separator | LGPL; konkrete Build-Konfiguration kann zusätzliche Komponenten enthalten | Separat über das Betriebssystem installieren; nicht durch `uv sync` installiert. |

## Optionale Videowerkzeuge

FFmpeg dekodiert die Tonspur und schreibt eine WAV. Es gilt dieselbe Prüfung der Build-Optionen wie für die Audiowiedergabe. Die App liefert keine Downloader-Binärdateien mit. Auf ausdrücklichen Wunsch installiert uv Python-Wheels im App-Datenordner. Die Python-Distribution [yt-dlp](https://github.com/yt-dlp/yt-dlp#license) verwendet die Unlicense. Das enthaltene [yt-dlp-ejs](https://github.com/yt-dlp/ejs) kombiniert die Unlicense mit MIT- und ISC-Komponenten. Weitere Python-Abhängigkeiten und die lokal installierte JavaScript-Laufzeit unterliegen ihren eigenen Lizenzen. Bei einer vorausinstallierten CLI sind die Lizenzhinweise der jeweiligen Distribution relevant. Die Rechte am Video und die Nutzungsbedingungen des Anbieters sind separat zu beachten.

## Separation-Abhängigkeiten

`audio-separator` ist MIT-lizenziert. Die Extras ziehen je nach Plattform ONNX Runtime, PyTorch und weitere native Abhängigkeiten hinzu. Der transitive `diffq`-Code steht unter CC BY-NC 4.0; das muss vor einer kommerziellen Weitergabe geklärt oder durch eine andere Laufzeit ersetzt werden. GPU-Pakete und CUDA-Treiber haben eigene Bedingungen. Vor einem Installer müssen konkrete installierte Versionen und Notices ergänzt werden.

## Modellgewichte

Eine Bibliothekslizenz gilt nicht automatisch für Gewichte. Die Separation-Gewichte Voc_FT und Inst_HQ_4 bleiben hinsichtlich konkreter Nutzungsrechte ungeklärt und werden separat bestätigt. Basic Pitch wird auf den unveränderten Spotify-ONNX-Stand festgelegt; Quelle, Größe und SHA-256 sind im Code dokumentiert. Sein Download startet erst nach ausdrücklicher Bestätigung im KI-Abgleich. Kein Modell wird im App-Paket gebündelt.

## Quellen

- [PySide6 / Qt for Python Lizenzhinweise](https://pypi.org/project/PySide6/)
- [NumPy Lizenzdatei und Wheel-Komponenten](https://github.com/numpy/numpy/blob/main/doc/source/license.rst)
- [SciPy Lizenzdatei und Wheel-Komponenten](https://github.com/scipy/scipy/blob/main/LICENSE.txt)
- [SoundFile Projekt und Lizenz](https://pypi.org/project/PySoundFile/)
- [FluidSynth API und SoundFont-basierte Synthese](https://www.fluidsynth.org/wiki/api/synth/)
- [Debian fluid-soundfont-gm Paketdetails](https://packages.debian.org/bookworm/fluid-soundfont-gm)
- [audio-separator Lizenz und API](https://github.com/nomadkaraoke/python-audio-separator)
- [audio-separator Abhängigkeiten](https://github.com/nomadkaraoke/python-audio-separator/blob/main/pyproject.toml)
- [audio-separator Modellprüfsummen](https://github.com/nomadkaraoke/python-audio-separator/blob/main/audio_separator/model-checksums.json)
- [Offene Lizenzfrage zu Inst_HQ_4](https://github.com/Anjok07/ultimatevocalremovergui/issues/2444)
- [diffq Lizenz auf PyPI](https://pypi.org/project/diffq/)
- [diffq-fixed Lizenz auf PyPI](https://pypi.org/project/diffq-fixed/)
- [Debian Python 3.13 Development Headers](https://packages.debian.org/trixie/amd64/python3.13-dev)
- [ONNX Runtime Lizenz](https://github.com/microsoft/onnxruntime/blob/main/LICENSE)
- [Spotify Basic Pitch Quellcode, Modellruntime und Apache-2.0-Lizenz](https://github.com/spotify/basic-pitch)
- [Dettato Quellcode und Lizenz](https://github.com/kobimusic/dettato)
- [Dettato Transcriber Modellkarte und Prüfsumme](https://huggingface.co/kobimusic/dettato)
- [Dettato Evidence Repairer Modellkarte und Prüfsumme](https://huggingface.co/kobimusic/dettato-evidence)
- [PyTorch Lizenz](https://github.com/pytorch/pytorch/blob/main/LICENSE)
