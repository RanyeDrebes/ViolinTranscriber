# Architektur und Projektstatus

## Desktop-Oberfläche

`MainWindow` verbindet die elf Arbeitsbereiche über Qt-Signale. `ui/studio.py` enthält die gruppierte Seitenleiste, die Projektleiste und die Tastaturhilfe. Eine Scrollfläche pro Seite hält auch bei kleiner Fenstergröße alle Werkzeuge erreichbar. `ui/design.py` zeichnet lokale Symbole und stellt gemeinsame Bedienelemente bereit. Das Paket enthält `ui/studio.qss` und `ui/assets/*.svg`. Die Importfläche erzeugt ihre Illustration lokal und speichert sie passend zu Fenstergröße und Pixeldichte zwischen.

`AudioPage` reiht abgelegte Audiodateien in die vorhandene Importwarteschlange ein. Nur die ausdrücklich gewählte Spur wird beim Laden aktiviert; weitere Vergleichsspuren können fertig laden, ohne die laufende Wiedergabe zu ersetzen. Normale Audiodateien werden vom Originalpfad abgespielt. Die Spurwahl aktualisiert Analyse, Notenerkennung und Editor. Die Tabulatur berechnet beim Wechsel der Notenfolge einen Index aus Startzeiten und den bisher längsten Endzeiten. Damit findet sie beim Zeichnen und bei der Mausauswahl auch lange Noten, die vor dem sichtbaren Ausschnitt beginnen.

`tablature/palette.py` definiert die Farben für Griffe. `draw_tab_lanes` zeichnet die zeitbasierten Saiten für die Spielansicht, die Videovorschau und den Export. Die Vorschau verwendet die gleichen Bildnummern und Einstellungen wie FFmpeg. Bei Vierteltempo verlangsamen zwei aufeinanderfolgende `atempo=0.5`-Filter das Audio. Endet die Aufnahme vor der bearbeiteten Tabulatur, ergänzt `apad` Stille bis zum letzten Videobild.

## Implementierter Stand

Der Audioimport bietet lokale Kennzahlen, Waveform, Wiedergabe, Abschnittswiedergabe und A/B-Auswahl. Audioanalyse berechnet Dateikennzahlen und FFT im Hintergrund. Die Quellaufnahme bleibt schreibgeschützt.

Audioimport und Violinvorschau verwenden die gemeinsame Auswahl in `app/ui/playback.py`. Unter WSLg mit aktiver Windows-Interop wählt die App bevorzugt den Windows-Player. `app/audio/windows_output.py` übergibt den lokalen Pfad einer vorbereiteten PCM-WAV-Datei als Base64-Daten per Standardeingabe an ein festes Windows-PowerShell-Programm. Dieses spielt über WPF ab und erhält Start, Lautstärke und Stummschaltung über dieselbe Leitung. Qt startet seine Zeitachse nach der Öffnungsbestätigung. Bei fehlender Windows-Ausgabe nutzt der Automatikmodus nach Möglichkeit `paplay`. `VIOLINTRANSCRIBER_AUDIO_BACKEND` erlaubt `auto`, `windows`, `paplay` und `qt`. Beide externen Ausgaben teilen sich den lokalen FFmpeg-Worker und die Abbruchlogik in `app/audio/paplay_player.py`.

Die Separation besitzt Modellinventar, Import/Download mit Zustimmung und SHA-256-Prüfung, einen Adapter-Vertrag sowie einen optionalen `audio-separator`-Adapter. Im unabhängigen Zwei-Modell-Workflow verarbeitet Voc_FT dieselbe Originaldatei für den Vocal-Primärstem, während Inst_HQ_4 die Originaldatei für den Instrumental-Primärstem verarbeitet. Gespeicherte Stems lassen sich im Hintergrund per Frequenzfilter, spektraler Maske, stationärer Rauschreduzierung, HPSS, Phasenauslöschung und Mid-Side bearbeiten. Hochpass und Tiefpass sind getrennt schaltbar; die Oberfläche beschreibt Wirkung und erzeugte Spuren. Ergebnisse werden als neue Stems gespeichert. HPSS trennt harmonische und perkussive Anteile, nicht Vocals. Phasenauslöschung und Mid-Side stehen für Stereo zur Verfügung und können zentrale Inhalte abschwächen. Ergebnisse werden mit Metadaten lokal gespeichert, beim nächsten App-Start wieder angezeigt und können als Stem-Bündel exportiert oder samt Dateien gelöscht werden. Die Vergleichsansicht kann mehrere Dateien laden und verwalten. Beide Modelldateien müssen installiert sein; der Model Manager lädt Gewichte nur nach separater Bestätigung.

Phase 4 bietet zwei Erkennungswege für die aktive Spur. Beide liefern ein `NoteDetectionResult` mit auswählbaren einstimmigen Linien für den Editor und den direkten Übergang zur Fingersatzberechnung.

**Hauptmelodie · Dettato** nutzt `transcribe_dettato` für die lokale polyphone Transkription und Evidenzkorrektur. Die gleichen Modelle werden in Phase 6 für den Abgleich wiederverwendet. `lead_melody.py` bewertet die Modellereignisse anhand von Konfidenz, Dauer und spektraler Stärke von Grundton und zwei Obertönen. Eine dynamische Programmierung sucht die beste zeitlich geordnete Linie mit Kosten für Sprünge und überlappende Ausklänge. Nach 0,8 Sekunden Pause genügt der beste abgeschlossene Pfad als Vorgänger. Bei kurzen Überlappungen endet der vorherige Ton am nächsten Anschlag. Die Hauptlinie sowie unterschiedliche höhere und mittlere Alternativen behalten die erkannten Startzeiten und Konfidenzen. Erst danach wird der Geigenumfang geprüft. Eine zusätzliche Oktavfassung verschiebt alle Tonhöhen um dasselbe Intervall und erhält das Original als Auswahl. Die Stimmenwahl ist eine deterministische Heuristik und kann bei gleichwertigen Stimmen die Begleitung bevorzugen.

**Klassische Analyse** erzeugt DSP-Melodiekandidaten. YIN, Autokorrelation, harmonische Spektrumbewertung, spektrale Grundton-Peaks, Onsets und Viterbi bleiben die nachvollziehbare Grundlage der Notenerkennung. Ein zusätzlicher Registerpfad verfolgt Oberstimme oder mittlere Stimme mit einer eigenen Pausenoption, sodass ein lauter Bass die leisere Melodie nicht schon aus der Kandidatenliste verdrängt. Ein zweiter Pfad pro Register berechnet aus dem zeitlichen Vorkommen jeder Tonhöhe eine deterministische Kostenstrafe für kontinuierlich gehaltene Töne über 0,8 Sekunden; sie steigt über 0,4 Sekunden auf den konfigurierten Maximalwert. Dadurch kann eine wechselnde Melodielinie gegen stationäre Akkordtöne gewinnen. Die ungewichteten Pfade bleiben erhalten, weil lange Melodietöne sonst verloren gehen können. Alle Registerpfade sind alternative Hypothesen: Der Nutzer wählt den Ziel-Stem und die beabsichtigte Stimme und korrigiert sie im Editor. Der Audioabgleich im Geigenarrangement kann auch eine klassische Analyse nachträglich prüfen.

Phase 5 überführt einen gewählten Kandidaten in `NoteSequence`, ein widgetunabhängiges, unveränderliches Datenmodell mit stabilen Notenkennungen und Revisionen. Der Piano-Roll kann Tonhöhe und Zeit verschieben, Notenlängen ändern und Noten hinzufügen, löschen, teilen oder zusammenführen. Mehrfachauswahl, konfigurierbares Ziehraster, Zoom, Quantisierung, Halbton- und Oktavtransposition, Legato und bis zu 100 Undo-Schritte ergänzen die Bearbeitung. Änderungen werden validiert; eine Melodielinie darf keine überlappenden Noten enthalten. Der Editor transportiert dieselbe Audio-Playerinstanz wie die Importseite mit Abspielen, Pause, Stopp und Suchleiste. Audio-Playhead und Piano-Roll bleiben synchron. Eine einzelne erkannte Note lässt sich als begrenzter Audio-Zeitabschnitt abspielen, automatisch bei Auswahl oder über die Abspiel-Schaltfläche. Das Projekt speichert die bearbeitete Notenfolge samt Revision.

Phase 6 bildet jede Note auf G-, D-, A- und E-Saite, Finger und bis zu elf modellierte Handlagen ab. `optimize_fingering` verwendet einen k-besten Dynamic-Programming-Pfad mit Kosten für Fingerbewegung, Saitenwechsel, Lagewechsel und Ruhepausen. Niedrige Lagen werden bevorzugt; notwendige höhere Lagen bleiben für den Spieler sichtbar. Bis zu drei Alternativen werden angezeigt. Im Modus „Freie Wahl“ speichert `FingeringOption.manual` beliebige Kombinationen aus den vier Saiten, den Lagen I–XI und Finger 0–4 bei unveränderter MIDI-Tonhöhe. Die Tabelle kennzeichnet Kombinationen außerhalb der berechneten Vorschläge mit „frei“. Die automatische Optimierung verwendet weiterhin ausschließlich die berechneten Kandidaten. Noten lassen sich auch um eine Oktave verschieben. Der Standard-Arrangementcheck nutzt lokal Dettato 2.0.1: Transcriber und Evidence Repairer analysieren die ausgewählte `NoteSequence` gegen ihren `source_path`. Der Repairer bewertet Notennachbarschaft, chord size und Beatphase mit den Audio-Pitchmaps, verwirft schwache Noten und verbessert Start und Ende. Die Integration richtet reparierte Evidenz mit gewichteter Sequenzzuordnung auf die bestehende monophone Linie aus. Ein Event kann nur eine Note bestätigen, wenn Tonhöhe, Zeitüberdeckung, Notenlänge und Modellsicherheit zusammenpassen. Die gesamte Folge muss zeitlich monoton zugeordnet werden; schwache Evidenz, kurze Events und nicht spielbare Oktavkorrekturen werden verworfen. Starke, nicht überlappende Dettato-Inserts werden einzeln als prüfbare Vorschläge angezeigt und erst nach Auswahl in die Geigenlinie übernommen. Ein kurzer Konturfilter entfernt schwache, kurze Ausreißer zwischen ähnlichen Nachbartönen. Mindestdauer ist in der UI wählbar. Dettato verarbeitet dabei den Vollmix und kann die Zielinstrumentstimme nicht sicher isolieren. Basic Pitch bleibt als schneller Vergleich verfügbar. Notenkennungen bleiben erhalten; danach wird die Geigenoptimierung neu ausgeführt und die aktualisierte Folge an Editor und Partitur gesendet. Beide Modelle werden erst nach Zustimmung geladen; Gewichte werden lokal geprüft und danach offline verwendet.

`manual_anchors.py` behandelt `NoteEvent.is_manual` als verbindliche Melodie-Anker. Dettato und Basic Pitch dürfen solche Noten weder entfernen noch in Tonhöhe oder Zeit verändern; angenommene Modellnoten werden bei Überlappungen um die Anker gekürzt oder verworfen. Das Modell ergänzt weiterhin keine fehlenden Noten automatisch.

Phase 7 erhält die aktuelle `NoteSequence` und die ausgewählte `ViolinFingeringPath` über ein Arrangement-Signal. `ScoreSettings` hält Tempo, Taktart, Tonart und Export-Quantisierung; Tempo und Taktart starten mit Vorschlägen aus Phase 4, bleiben aber manuell änderbar. `build_score_document` wandelt Zeiten deterministisch in Beats um, setzt sie auf das ausgewählte Raster, ergänzt Pausen und teilt Takte sowie gebundene Noten. Optionale Vorschlagsbögen werden zwischen Noten ohne erkennbare Lücke gruppiert und sind als Phrasierungsvorschlag gekennzeichnet. `musicxml_export.py` erzeugt MusicXML 4.0 mit Violinschlüssel, Tonart, Taktart, Tempo, Noten, Pausen, Bindungen, optionalen Bögen und technischen Saiten-/Lagen-/Fingerangaben. `midi_export.py` schreibt eine Standard-MIDI-Datei mit Tempo-, Takt- und Tonart-Metadaten. `score_renderer.py` zeichnet eine lokale Vorschau; `pdf_export.py` druckt denselben Renderer mehrseitig als A4-PDF. `score_audio.py` verwendet bei konfiguriertem lokalem SoundFont FluidSynths gesampeltes GM-Violin-Preset; ohne FluidSynth bleibt eine deterministische Saiten-Synthese als Fallback. Das Rendering der Violinvorschau läuft in einem abbrechbaren Hintergrundthread bei 44,1 kHz; der Tabulatur-Wiedergabekopf wartet auf den tatsächlichen Start des Medienplayers.

Phase 8 hält für jede Tabulaturspur ein eigenes `TabTrack` mit stabiler ID, Namen und ursprünglichem `ScoreDocument`. Geänderte und hinzugefügte Noten sowie entfernte IDs werden pro Spur verwaltet. `TabTrack.document()` liefert die zeitlich sortierten Noten der jeweiligen Fassung. Partitur und Piano-Roll bleiben unverändert. Ein vorübergehend leeres Partiturmodell beim Wechsel der Melodie lässt vorhandene Spuren bestehen.

`TabLibrary` speichert die geordnete Liste und die aktive Spur in `tablatures.json` unter `QStandardPaths.AppLocalDataLocation`. Beim Speichern ersetzt eine temporäre Datei im selben Verzeichnis die bisherige Datei atomar. Eine unlesbare Bibliothek bleibt vor automatischem Überschreiben geschützt. Die lokale Liste referenziert die Audiodateien über ihre Pfade. Projekte speichern die zugehörigen Spuren mit Verweisen auf die Projekt-Assets. Beim Öffnen bleiben andere lokale Spuren erhalten. Weicht die lokal bearbeitete Fassung von der gespeicherten mit derselben ID ab, bleibt sie zusätzlich als „Lokal“ erhalten. Ältere Projekte mit `tablature_overrides` werden als Einzelspur übernommen.

`TablaturePage` ordnet die Zeichenflächen untereinander in einer gemeinsamen Scrollansicht an. Alle Spuren verwenden denselben Maßstab in Sekunden und denselben Wiedergabekopf. Für die Umrechnung von Schlägen verwendet jede Spur ihr eigenes Tempo. Die Auswahl der aktiven Spur bestimmt das Ziel für Änderungen, Vorschau und Video. Ein Klick auf eine Note wählt sie aus. Klicken und Ziehen auf der freien Zeitachse positioniert die Vorschau.

Die Auswahl von Saite, Handlage und gültigem physischem Finger bestimmt in der Tabulatur die MIDI-Tonhöhe. `manual_grip_pitch` und `infer_finger_placement` verwenden dieselbe Zuordnung. In erster Lage sind `L1`, `1`, `L2`, `2`, `3`, `H3`, `4` und `H4` gültig; `H1`, `H2`, `L3` und `L4` werden nicht mehr angeboten. Alte gespeicherte Kombinationen werden bei `TabTrack`-Erstellung und beim Laden auf den gültigen physischen Finger für dieselbe Saite, Lage und Tonhöhe umgestellt. Tabulatur, Spielansicht, SVG und Video zeigen den gültigen Finger mit L/H-Zusatz. Die Violinvorschau folgt der MIDI-Note. Ein eigener Zeitblock stellt die tatsächliche Dauer dar, kurze Noten erhalten ein separates Fingeretikett. Auf derselben Saite verhindert der Editor zeitliche Überschneidungen.

`tab_document_changed` übermittelt die aktive Fassung an `PlayAlongPage`. Die lokale Vorschau erhält sie über `play_requested` und `seek_requested`. `playalong.py` rendert die Bilder mit QImage/QPainter und leitet sie an FFmpeg mit H.264/AAC-Unterstützung weiter. FFmpeg legt die zugehörige Aufnahme darunter und verwendet `atempo` für die Geschwindigkeitsanpassung. Videozeit und Notenposition verwenden denselben Geschwindigkeitsfaktor. Der Export läuft in einem QThread und lässt sich zwischen zwei Bildern abbrechen.

## Violin-Tabulatur- und Animationspipeline

```mermaid
flowchart LR
  A[Audio file] --> B[Audio loader]
  B --> C[Local stem separator]
  C --> D[DSP note detection]
  D --> E[Edited NoteSequence]
  E --> F[ScoreDocument]
  M[MIDI] --> I[Local score import]
  X[MusicXML or MXL] --> I
  J[Tab event JSON] --> I
  I --> F
  F --> N[Normalize to timestamped TablatureEvents]
  N --> O[Violin pitch and fingering optimizer]
  O --> P[Editable saved tab tracks]
  P --> Q[Vertical animated view]
  P --> R[Fingerboard view]
  P --> S[JSON and SVG export]
  P --> T[Timestamped video frames]
  T --> U[FFmpeg MP4]
  A -. optional synchronized source audio .-> U
```

`app/tablature/events.py` is the shared boundary between score notes and display/export. A `TablatureEvent` carries a stable ID, MIDI pitch/name/octave, optional string and physical finger, tablature symbol, semitone offset, hand position, start/end/duration in seconds, confidence and source labels. `pitch_source` and `timing_source` keep detected/imported/manual note information separate; `fingering_source` distinguishes inferred, imported and manual assignments. `to_record()` and `from_record()` provide JSON serialization.

### Tuning and labels

The default open MIDI pitches are G3 = 55, D4 = 62, A4 = 69 and E5 = 76. Frequencies are derived from configurable A4 = 440 Hz using equal temperament. For a selected string, the semitone offset is `target MIDI - open MIDI`. The visual chart labels are separate from physical finger and hand position:

| Offset | Symbol | Placement |
| ---: | --- | --- |
| 0 | `0` | Open string |
| 1 | `L1` | Low first finger |
| 2 | `1` | First finger |
| 3 | `L2` | Low second finger |
| 4 | `2` | Second finger |
| 5 | `3` | Third finger |
| 6 | `H3` | High third finger |
| 7 | `4` | Fourth finger |
| 8 | `H4` | Extended high fourth-finger location |
| 9, 10, 11, 12 | `5`, `6`, `H6`, `7` | Extended fingerboard locations |

The extended labels describe a location relative to the open string. They are never used as physical finger IDs. The optimizer separately stores the actual finger number, hand-position index and local low/normal/high placement. This preserves the example MIDI 76 candidates A-string position 4 and open E string.

### Fingering optimization and difficulty

`app/tablature/fingering.py` enumerates all candidate string/hand-position/finger combinations supported by the selected profile, caches pitch/profile/tuning candidate sets, and minimizes a complete line with deterministic dynamic programming. Its transition cost accounts for string changes and string jumps, finger movement, large finger jumps, hand shifts, semitone reach, open-string preference, fourth finger, extensions, difficult placements, legato string changes and available rest time. Backpointers keep the dynamic-programming storage linear in the note count; candidate transitions take O(notes × candidates²). Equal-cost paths use a stable candidate-order tie break. Notes outside a profile remain in the output with an unassigned fingering.

The beginner profile only permits first position. Intermediate allows positions I–V; advanced allows the currently modeled positions I–XI. Maximum position and the open-string preference are adjustable in the animated-tab controls. The underlying `FingeringWeights` dataclass can configure the rest of the cost function. Hand-position anchors use the existing arrangement model; they are deterministic approximate shift frames, not a biomechanical fingering simulator.

### Timing and playback

`EventTimeline` sorts events once and indexes note-end timestamps with a max-end segment tree. Queries return only notes intersecting the current/look-ahead interval, including active long notes while excluding expired notes behind them. For playback time `t`, line height `L`, and scroll scale `p`, the onset edge is `L - (start - t) × p`; block height is `(end - start) × p`. Activity is exactly `start ≤ t < end`. The audio player's position is the live clock; the 16 ms UI timer only samples it and never advances time itself. Click-to-seek maps the clicked screen position back to a timestamp. Seeking, pausing and playback-rate changes update the same player and timeline; supported rates are 0.25× through 1.5×.

Video rendering uses `frame_index / FPS` as video time and multiplies by playback speed for score time. It constructs one indexed event timeline for the export and passes that into each frame render. The optional source audio uses the same FFmpeg tempo factor. The MP4 writer supports 720p/1080p/4K, 24/30/60 FPS, lane order, color scheme, background color, look-ahead, scroll scale and optional fingerboard/labels.

### Inputs and polyphony

MIDI format 0 and 1, PPQN timing, partwise MusicXML and MXL are parsed locally. Tempo-map MIDI event timestamps are converted to the app's beat axis at the initial tempo to preserve absolute playback seconds. MXL is read directly from the ZIP container. Version-1 ViolinTranscriber tablature JSON can also be reopened and edited. These paths bypass audio analysis; ordinary audio still follows the existing separator and classical DSP note-detection stages.

When a notation file has multiple parts/channels/voices, the UI creates a separate persistent tab track for each voice. Chords within one voice remain intact. The overlap checker flags stacks above two notes, same-string stacks, nonadjacent/missing strings and two-finger combinations that do not share a modeled hand position. A likely double stop is limited to two distinct adjacent strings with known compatible fingers; the check is a conservative heuristic, not a proof of playability. Warnings do not delete or transpose notes. Confidence below 0.50 is shown in the track status. Manual pitch, timing, finger and string corrections continue to use the existing tab editor and saved-track library.

Supported score import currently excludes MIDI format 2, SMPTE-timed MIDI, quarter-tone pitches and MusicXML timewise documents. MusicXML export in this branch remains the existing score-page exporter; JSON/SVG and video use the event model above. Audio pitch tracking remains a monophonic melody-candidate process, so dense polyphonic audio can still contain octave errors or notes from accompaniment. Separation and transcription confidence remain review cues rather than proof of a correct instrument line.

### Tests

`tests/test_animated_tablature.py` covers standard tuning, first-position and extended labels, multiple fingering candidates, deterministic DP against a brute-force fixture, unsupported pitches, timing geometry, half-open activation, indexed long-note windows, MIDI/MusicXML/MXL/JSON import, overlap warnings, click-to-seek and frame rendering. The existing notation suite also runs an FFmpeg MP4 export test. Run all tests locally with:

```bash
SDL_AUDIODRIVER=dummy QT_QPA_PLATFORM=offscreen .venv/bin/python -B -m pytest -q -p no:cacheprovider
```

## Projekte

Phase 9 speichert alle aktiven Audiospuren, die bearbeitete NoteSequence, erkannte Kandidaten, Fingersatzalternativen, Partitureinstellungen, Separation-Metadaten und Exportverweise in einem versionierten JSON-Projekt. Der Projektmanager kopiert referenzierte Audiodateien, Stems und Exporte in einen benachbarten Asset-Ordner und hält SHA-256 sowie Dateigröße fest. Beim Laden werden Pfade auf den Projektordner begrenzt und Assets geprüft, bevor UI-Zustand restauriert wird. Die Audioansicht lädt Projektsounds im Hintergrund; nach dem letzten Track werden Noten, Arrangement und Partitur aufgebaut. Separation-Historie bleibt im Projekt sichtbar, während die Original-Separationsläufe weiterhin durch deren eigene lokale Verwaltungsregeln geschützt bleiben.

## Modulgrenzen

```text
app/
  main.py                 QApplication und Navigation
  audio/loader.py         AudioSummary und gestreamter Import
  audio/spectrum.py       deterministische FFT und Spektralkennzahlen
  audio/dsp.py            Filter, spektrale Bearbeitung, HPSS, Phasenauslöschung und Mid-Side
  detection/models.py     Pitch-, Noten- und Kandidaten-Datentypen
  detection/pitch_detection.py YIN, harmonische Spektrumbewertung und Viterbi-Pfade
  detection/onset_detection.py Spektralfluss und Onset-Peaks
  detection/note_segmentation.py zeitliche Notensegmentierung
  detection/tempo_detection.py Tempo-, Beat-, Takt- und Rhythmusvorschläge
  detection/pipeline.py   zusammenhängende lokale Notenerkennung
  detection/lead_melody.py einstimmige Pfadsuche und Oktavvorschläge
  detection/dettato_match.py Dettato-Evidence-Repair und Arrangementabgleich
  models/note_sequence.py stabiles internes Modell und Bearbeitungsoperationen
  arrangement/violin_fingering.py Geigensaiten, Handlagen und k-beste Optimierung
  tablature/events.py       serialisierbare, zeitbasierte Geigen-Tab-Events und tuning
  tablature/fingering.py    Kandidaten, Profile, Cost-Funktion und deterministische DP
  tablature/timing.py       max-end Index, Eventfenster und reine Zeit-/Geometrieabbildung
  tablature/importers.py    MIDI, MusicXML/MXL und Tabulatur-JSON
  tablature/export.py       Tabulatur-JSON und statisches SVG
  notation/score_model.py  Score-Einstellungen, Takte, Pausen und quantisierte Noten
  notation/musicxml_export.py MusicXML 4.0 Ausgabe mit Technikangaben
  notation/midi_export.py  Standard-MIDI Ausgabe
  notation/score_renderer.py gemeinsame Score-Vorschau-/PDF-Zeichnung
  notation/pdf_export.py   mehrseitige lokale PDF-Ausgabe mit Qt
  ui/audio_page.py        Import, Waveform, Transport und Spurvergleich
  ui/analysis_page.py     Analyseansicht und Hintergrundverarbeitung
  ui/separation_page.py   Separation-Workflow und Stem-Auswahl
  ui/dsp_dialog.py        DSP-Optionen und Hintergrundverarbeitung
  ui/note_detection_page.py Kandidatenauswahl, Messwerte und Notentabelle
  ui/note_editor_page.py   Piano-Roll, Notenaktionen und Audio-Synchronisierung
  ui/violin_arrangement_page.py Arrangement-KI-Abgleich, Fingersatzalternativen und manuelle Korrektur
  ui/score_page.py         Partitureinstellungen, Vorschau und Export
  core/tablature_library.py  Lokale Tabulaturspuren und Änderungen
  ui/tablature_page.py     Spurenvergleich, Notenbearbeitung und Wiedergabekopf
  ui/playalong_page.py     MP4-Export, Fortschritt und Abbruch
  ui/model_manager_page.py Katalog, Modellverwaltung und Auswahlroute
  ui/settings_page.py     QSettings für Audio-, Video- und lokale SoundFont-Werte
  video/playalong.py       Video-Frames und FFmpeg-Synchronisierung
  ui/model_manager_dialog.py Zustimmung, lokales Inventar und Modellimport
  separation/base_separator.py       adapterunabhängige Datentypen und Schnittstelle
  separation/model_registry.py       versionierter Modellkatalog
  separation/model_manager.py        Import, Download, Prüfsummen und Inventar
  separation/audio_separator_adapter.py lokaler Adapter mit Chunk/Crossfade
  separation/pipeline.py              Stem-Export und Verarbeitungshistorie
```

Notenerkennung und Editor hängen nur von AudioSummary und Notenfolgen-Datentypen ab, nicht von einer konkreten Separation-Implementierung. Das Geigenarrangement nimmt die NoteSequence als Eingabe und kennt weder Widgets noch Separation-Modelle.

## Nächste Meilensteine

1. Repräsentative Hör- und Qualitätsvergleiche der Separatoren und Notenerkennung.
2. Ergänzung besserer rhythmischer Gruppierung und exakterer höherer Handlagenmodelle.
3. Bedienungs- und Exportverbesserungen anhand realer Arbeitsabläufe.

## Reproduzierbarkeit

Jeder Separation-Lauf schreibt Modellkennung, Runtime-Version, Hash, Parameter, Backend, Dauer und Stem-Pfade in `separation.json`. DSP-Läufe speichern Eingabe-Stem, Einstellungen, Audioformat, NumPy-/SciPy-Version und Ausgabepfade. Projekte behalten Kopien der benötigten Dateien und eine eigene Asset-Prüfsumme; Separation-Metadaten bleiben als Historieneinträge erhalten.
