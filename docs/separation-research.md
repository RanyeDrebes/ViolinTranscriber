# Audio-Separation: Modellvergleich und Auswahl

Stand: 28.12.2026. Es wurden bei der Entwicklung keine Modellgewichte heruntergeladen oder ausgeführt. SDR-Werte stammen aus Projektübersichten, sind kein eigener Hörtest und sind nur innerhalb des jeweiligen Benchmarks vergleichbar.

| Familie / Kandidat | Qualität und Stems | Anime / Pop / Orchester | Laufzeit und Speicher | Hardware / Offline | Pflege und Lizenz |
|---|---|---|---|---|---|
| **BS-RoFormer, ViperX 1297** | `audio-separator` listet rund 12,9 dB Vocal-SDR und 17,0 dB Instrumental-SDR, zwei Stems. Gute veröffentlichte Vergleichszahl. | Gute Qualitätsvergleichskandidatin bei dichtem Pop; kein belastbarer separater Anime-/Orchesterbenchmark. Ähnliche vokale und instrumentale Timbres bleiben schwierig. | Checkpoint etwa 640 MB; hohe Rechenlast. CPU ist möglich, voraussichtlich langsam; CUDA und Apple MPS hängen vom installierten Runtime-Stack ab. Kein belastbarer einheitlicher RAM/VRAM-Wert veröffentlicht. | Lokal nach Gewichtsinstallation; das Paket hat Fenster-/Segmentparameter. | `audio-separator` ist MIT-lizenziert. Für genau diese ViperX-Gewichtsdatei ist kein eindeutiger eigener Lizenznachweis dokumentiert. |
| **Mel-Band RoFormer** | Mehrere Modelle werden mit Vocal-SDR um 12,4–12,6 dB gelistet; Stems und Messwerte unterscheiden sich je Modell. | Vielversprechend für Vocals, aber kein belastbarer spezifischer Anime-/Orchesterbenchmark. | Ähnlicher Ressourcenbedarf wie BS-RoFormer, abhängig von Konfiguration und Überlappung. | Lokal nach Installation von Modell und Konfiguration. | Runtime-Code MIT; Gewichte stammen von verschiedenen Autoren und müssen pro Datei geprüft werden. |
| **Demucs HTDemucs / HTDemucs_FT** | Vocal, Drums, Bass und Other; im `audio-separator`-Index ungefähr 10,0 dB Vocal-SDR für `htdemucs` und 10,8 dB für `htdemucs_ft`. | Breite Baseline; keine genrespezifischen Anime-/Orchesterwerte. | Größerer Ressourcenbedarf als kompakte ONNX-Modelle; exakte Anforderungen hängen von Gerät und Segment ab. CPU und CUDA über Runtime-Installation. | Lokal nach Gewichtsinstallation; Segmentverarbeitung möglich. | Demucs-Code MIT, das Upstream-Repository wurde archiviert. Gewichtsbedingungen und Status je Modell dokumentieren. |
| **UVR MDX-Net / MDX-Net Voc_FT** | ONNX-Modelle für Vocal/Instrumental; Voc_FT-Datei etwa 66,8 MB. Der Adapter übernimmt echte Stem-Namen aus der Laufzeit. | Kleinere erste Integrationsprobe für Popmischungen; keine Garantie für Orchester oder Anime-Soundtracks. Einzelne Melodietöne können in beiden Stems verbleiben. | ONNX Runtime auf CPU; CUDA, CoreML oder DirectML nur bei passendem Runtime-Stack. | Lokal nach Installation; lange Dateien verarbeitet die Anwendung mit überlappenden Abschnitten und Crossfade. | UVR erklärt, dass die MIT-Lizenz den Code, aber nicht pauschal jedes Modell abdeckt. Für diese konkrete Gewichtsdatei ist kein eindeutiger Lizenztext dokumentiert. |
| **UVR MDX-Net Inst_HQ_4** | Eigenständiges ONNX-Modell mit `Instrumental` als Primärstem, rund 59,1 MB. Verarbeitet dieselbe Originaldatei wie Voc_FT in einem unabhängigen Lauf. | Kein eigener ViolinTranscriber-Hörtest; Instrumente können ebenfalls als Vocal-Reste klassifiziert werden. | Kompaktes MDX-Net-Modell; CPU/GPU-Tempo hängt vom lokalen ONNX-Backend ab. | Lokal nach nutzergesteuertem Gewichtsdownload oder Import. | SHA-256 ist registriert. Die Lizenz der konkreten Gewichte ist weiterhin ungeklärt; der Downloaddialog verlangt eine Rechtebestätigung. |

## Technische Auswahl

Als austauschbare Adapter-Laufzeit kommt `audio-separator` 0.49.2 zum Einsatz. PyPI listet den MIT-lizenzierten Release vom 23.12.2026. Die API unterstützt MDX, VR, MDXC/RoFormer und Demucs sowie `separate_numpy()` für Inferenz im Arbeitsspeicher. ViolinTranscriber verwendet ausschließlich die lokale Python-API; der Remote-API-Modus wird nicht aufgerufen.

`UVR-MDX-NET-Voc_FT.onnx` ist der erste Integrationskandidat, kein lizenzrechtlich freigegebenes Modell. Die Gewichtsdatei ist 66,762,490 Byte groß; die registrierte SHA-256 lautet `534b2070fcc7df514b13ef660dc8cbb328679c2374d04354a5c42bb14ecce111`. Download und Import prüfen den Hash. Die App startet einen Download nur nach ausdrücklicher Bestätigung und zeigt vorher den ungeklärten Lizenzstatus an. Eine lokal importierte Modelldatei wird ebenfalls nicht ohne Bestätigung übernommen.

`UVR-MDX-NET-Inst_HQ_4.onnx` ist als Instrumental-Primärmodell ergänzt. Die registrierte SHA-256 lautet `3c4b5b9b05090fdf238f38ba5046813982d50e2a652e9cb3324ea79720c3c9c8`. Seine Gewichtslizenz ist nicht eindeutig dokumentiert; es wird nicht automatisch heruntergeladen. Im Zwei-Modell-Workflow erhält Inst_HQ_4 dieselbe Originaldatei wie Voc_FT. Die Anwendung speichert die beiden ausgewählten Primärstems unabhängig voneinander.

BS-RoFormer ViperX 1297 bleibt ein Qualitätsvergleich, weil die veröffentlichte Vocal-SDR-Zahl höher ist. Das Gewicht braucht ebenfalls einen eindeutigen Lizenznachweis. Qualität wird erst nach Hörvergleichen mit Nutzerdateien aus Pop, Anime und Orchester sowie Messungen auf Zielhardware bewertet.

## Adapter- und Model-Manager-Regeln

- Ein Adapter liefert tatsächlich vorhandene Stem-Namen, Runtime-Version, Backend und Parameter.
- Die Laufzeit prüft vor dem Laden, dass die Modelldatei lokal vorhanden ist. Die Separation selbst löst keinen Modelldownload aus.
- Downloads starten nur über eine eigene Bestätigung im Model Manager und werden vor Aktivierung per SHA-256 geprüft.
- Modellgewichte werden nicht mit der App gebündelt. Lizenzstatus, Quelle, Dateigröße, Prüfsumme und Attribution werden je Modell gespeichert.
- Lange Dateien laufen in überlappenden Abschnitten; Übergänge werden überblendet.
- Die App erklärt ein Ergebnis nicht automatisch für klanglich sauber. Die Stems bleiben zum Anhören und A/B-Vergleich verfügbar.

## Quellen

- [audio-separator README: API, Modellfamilien und Hardwareoptionen](https://github.com/nomadkaraoke/python-audio-separator)
- [audio-separator Releases](https://github.com/nomadkaraoke/python-audio-separator/releases)
- [audio-separator 0.49.2 auf PyPI](https://pypi.org/project/audio-separator/0.49.2/)
- [UVR README: Code- und Modelllizenzen](https://github.com/Anjok07/ultimatevocalremovergui)
- [UVR-MDX-NET-Voc_FT ONNX-Datei](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Voc_FT.onnx)
- [UVR-MDX-NET-Inst_HQ_4 ONNX-Datei](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/UVR-MDX-NET-Inst_HQ_4.onnx)
- [audio-separator Modellprüfsummen](https://github.com/nomadkaraoke/python-audio-separator/blob/main/audio_separator/model-checksums.json)
- [Offene Lizenzfrage zu Inst_HQ_4](https://github.com/Anjok07/ultimatevocalremovergui/issues/2444)
- [Offene Lizenzfrage zur konkreten Voc_FT-Gewichtsdatei](https://github.com/Anjok07/ultimatevocalremovergui/issues/2452)
- [Demucs Repository und Status](https://github.com/facebookresearch/demucs)
- [BS-RoFormer Python-Implementierung](https://github.com/lucidrains/BS-RoFormer)
- [ViperX-Checkpoint und Lizenzhinweis](https://huggingface.co/thepatch/bs-roformer-viperx-317-GGUF)
