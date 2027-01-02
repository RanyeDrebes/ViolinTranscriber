# ViolinTranscriber

ViolinTranscriber verarbeitet lokale Aufnahmen, MIDI, MusicXML und gespeicherte Tabulaturen. Du kannst eine Melodie korrigieren, eine Geigenpartitur erstellen und die aktive Tabulatur als Play-Along-Video exportieren.

## Audio aus einem Video

Über **Audio importieren → YouTube → WAV** gelangst du zum Linkimport. Die App startet maximiert. Das Desktop-Symbol öffnet weiterhin die Dateien aus dem vorhandenen Projektordner.

1. Beim ersten Online-Import bei Bedarf **YouTube-Werkzeug installieren / aktualisieren** wählen. Nur diese Aktion lädt `yt-dlp[default]` mit `uv` in den separaten App-Datenordner `tools/youtube`. Vorhandene Installationen von `yt-dlp` im Suchpfad funktionieren ebenfalls. Für den Linkimport brauchst du [eine unterstützte JavaScript-Laufzeit](https://github.com/yt-dlp/yt-dlp/wiki/EJS) wie Deno ≥ 2.3 oder Node.js ≥ 22. [FFmpeg](https://ffmpeg.org/) wird für die WAV-Konvertierung benötigt.
2. Füge einen Einzelvideolink ein. Nutze ausschließlich Material, das du gemäß den [YouTube-Bedingungen](https://www.youtube.com/static?template=terms) und den Rechten am Material herunterladen und bearbeiten darfst. Bestätige die Berechtigung und wähle **WAV speichern und öffnen**. Die App fragt nach einem neuen Dateinamen und lädt die fertige WAV als **Original**.
3. Die beste verfügbare separate Tonspur wird lokal als 32-Bit-Float-WAV decodiert. Abtastrate und Kanalzahl bleiben erhalten. Es gibt keine zusätzliche verlustbehaftete Kodierung. Für die höchste Qualität nutze deine Originalaufnahme, da eine WAV bereits verlorene Details der YouTube-Kompression nicht zurückholt.
4. Über **Lokales Video …** kannst du eine schon vorhandene Mediendatei ohne Netzwerk mit FFmpeg umwandeln, z. B. einen [Export deines eigenen Videos aus YouTube Studio](https://support.google.com/youtube/answer/56100). In WSL ist das Windows-Laufwerk unter `/mnt/c` erreichbar.

Der Linkimport verwirft Zeitmarken und Playlistparameter, lädt höchstens eine Tonspur (Limit 1 GiB) und verwendet keine Browser-Cookies. Liveübertragungen und geschützte Inhalte werden nicht unterstützt. FFmpeg benötigt zusätzlichen Speicherplatz, bei 48 kHz Stereo ungefähr 1,38 GB pro Stunde. Ein Abbruch entfernt die temporären Audiodateien. Bereits gespeicherte Dateien werden nie überschrieben. Bei Änderungen des Dienstes kann eine Aktualisierung von [yt-dlp](https://github.com/yt-dlp/yt-dlp) nötig sein.

## Studio-Oberfläche

![Startansicht mit Audioimport und direktem Zugang zu Noten und Projekten](docs/studio-import.png)

1. Ziehe eine oder mehrere Aufnahmen auf die Startfläche. Die erste Datei wird zum Original, weitere Dateien erscheinen als Vergleichsspuren. Die zuletzt geladene Spur ist aktiv. Über **Noten importieren** öffnest du MIDI, MusicXML oder Tabulatur-JSON direkt in der Tabulatur.
2. In [Audiospuren](docs/studio-audio.png) haben alle Wellenformen dieselbe Zeitachse. Klicke zum Springen oder markiere durch Ziehen einen Bereich und starte ihn mit **Abschnitt**. Die normale Wiedergabe läuft ab der aktuellen Position weiter. Mit **Auswählen** wechselst du die aktive Spur. Die Analyse und die Notenerkennung folgen deiner Auswahl.
3. Im Noteneditor wechselst du zwischen **Pianorolle** und **Liste**. Korrigiere zuerst Tonhöhe und Dauer. Berechne dann im Geigenarrangement einen Fingersatz und prüfe die Partitur.
4. Öffne [Geigen-Tabulatur → Spuren](docs/studio-tabs.png), um mehrere Fassungen zu vergleichen. **Note bearbeiten** blendet die Werkzeuge ein oder aus. Die [Spielansicht](docs/studio-play.png) zeigt die Griffe auf vier Saiten und auf Wunsch das Griffbrett. Über **Optionen** passt du die Darstellung an.
5. Im **Play-Along-Export** prüfst du die aktive Fassung am Vorschauregler. Wähle bei Bedarf **Quell-Audio einbetten** und exportiere die MP4-Datei. Ohne Audioquelle ist ein stummes Video möglich.

Der Projektname oben öffnet das Projektmenü mit Verlauf und Werkzeugen. Der Dateiname rechts führt zur aktiven Audiospur. Bei schmalen Fenstern wird die Seitenleiste zur Symbolleiste. Die Beschriftungen erscheinen beim Überfahren mit der Maus.

| Tastenkürzel | Aktion |
|---|---|
| F1 | Tastenkürzel anzeigen |
| Strg+B | Seitenleiste ein- oder ausklappen |
| Alt+1 bis Alt+9 | Von Audioimport bis Play-Along-Export wechseln |
| Strg+O / Strg+S / Strg+Umschalt+S | Projekt öffnen, speichern oder unter neuem Namen speichern |
| Strg+Umschalt+M / Strg+, | Modellverwaltung oder Einstellungen öffnen |
| Strg+C / Strg+V / Entf | Noten kopieren, einsetzen oder löschen |
| 0 bis 4 | Finger für die ausgewählte Tabulaturnote setzen |

Die Abbildungen zeigen eine synthetische Übung. Für die Oberfläche werden keine zusätzlichen Pakete oder externen Schriftarten benötigt.

## Status

**Phase 1 – Grundgerüst:** PySide6-Oberfläche, Audioimport für WAV/MP3/FLAC/OGG, gestreamte Audiokennzahlen, Waveform, Wiedergabe, Abschnittswiedergabe und A/B-Spurwahl.

**Audioanalyse – Basis:** Die zweite Seite übernimmt den aktiven Track nach dem Import oder Spurwechsel. Sie zeigt Dateikennzahlen und berechnet ein durchschnittliches FFT-Spektrum sowie spektralen Schwerpunkt, 85-%-Rolloff und dominante Frequenzpeaks im Hintergrund.

**Source Separation – Grundintegration:** Das austauschbare lokale Separation-Backend bietet Voc_FT als Vocal-Primärmodell und Inst_HQ_4 als Instrumental-Primärmodell. Im Workflow **Zwei unabhängige Modelle** verarbeitet jedes Modell dieselbe Originaldatei separat. Gespeichert werden der Vocal-Primärstem von Voc_FT und der Instrumental-Primärstem von Inst_HQ_4. Gewichte werden niemals beim App-Start geladen; beide Modelle müssen über **Modelle verwalten** nach Bestätigung installiert werden. Vocal-Reste sind möglich.

**DSP-Nachbearbeitung – Grundintegration:** An jedem gespeicherten Stem lassen sich Frequenzfilter, spektrale Maske, stationäre Rauschreduzierung, HPSS, Phasenauslöschung und Mid-Side separat aktivieren. Bearbeitete Ergebnisse werden als neue Vergleichsspuren gespeichert; der Quell-Stem bleibt erhalten. HPSS teilt nach harmonischem und perkussivem Verhalten auf und trennt keinen Gesang. Phasenauslöschung und Mid-Side sind nur für Stereo verfügbar und können zentrale Instrumente abschwächen.

**Phase 4 – Notenerkennung:** Wähle in **Audiospuren** die Spur, die deine Melodie enthält. Für eine gesungene Melodie auf der Geige eignet sich die Gesangsspur. Für eine Instrumentalmelodie wähle die Instrumentalspur oder einen einzelnen Instrumenten-Stem.

1. Wähle **Notenerkennung → Hauptmelodie · Dettato → Melodie erkennen**. Bei installierter Laufzeit und vorhandenen Gewichten ist diese Methode vorausgewählt. Sie nutzt dieselben lokalen Modelle wie der Audioabgleich im Geigenarrangement. Fehlende Gewichte werden erst nach Zustimmung geladen.
2. Dettato erkennt gleichzeitig klingende Noten. Die App verfolgt daraus eine einzelne Stimme anhand von Tonsicherheit, Obertonspektrum, Tondauer und dem Übergang zwischen den Noten. Vergleiche bei dichter Begleitung die Hauptmelodie mit den angebotenen Ober- und Mittelstimmen. Zwei ähnlich deutliche Stimmen können zu Verwechslungen führen.
3. Liegt die Linie außerhalb des modellierten Geigenumfangs, erscheint zusätzlich eine oktavierte Fassung, sofern eine gemeinsame Verschiebung für alle Töne genügt. Die Originaltonhöhe bleibt auswählbar. **Für Geige arrangieren** berechnet den Fingersatz für die ausgewählte Fassung. Über den Noteneditor kannst du Tonhöhen und Zeiten vorher korrigieren.

**Klassische Analyse** funktioniert ohne Modell. YIN, Autokorrelation, harmonische Spektrumbewertung, spektrale Grundton-Peaks und Viterbi bilden DSP-Melodiekandidaten. Neben der dominanten Linie werden Oberstimme und mittlere Stimme separat verfolgt; Pausen in diesen Stimmen bleiben auch bei hörbarer Begleitung möglich. Die zusätzlichen Vorschläge **Bewegte Oberstimme** und **Bewegte mittlere Stimme** gewichten lang gehaltene Töne geringer. Das kann eine leisere, wechselnde Melodie über Akkorden sichtbar machen. Es kann aber auch lange echte Melodietöne auslassen; deshalb bleiben die ungewichteten Stimmen auswählbar. Wähle bei dichter Musik möglichst einen Stem mit dem Zielinstrument und vergleiche die Vorschläge durch Anhören, bevor du eine Linie im Noteneditor korrigierst. Eine automatische Erkennung kann aus einem polyphonen Mix nicht sicher ableiten, welche der gleichzeitig gespielten Stimmen du als Melodie meinst. Der zusätzliche KI-Abgleich im Geigenarrangement kann beide Erkennungswege nach der Bearbeitung prüfen.

**Phase 5 – Noteneditor:** Über **Im Noteneditor öffnen** gelangt der gewählte Kandidat in eine Piano-Roll-Ansicht. Noten lassen sich ziehen, in der Tonhöhe ändern, an den Rändern verlängern oder kürzen, hinzufügen, löschen, teilen und zusammenführen. Mehrfachauswahl, konfigurierbares Ziehraster, Zoom, Quantisierung, Halbton- und Oktavtransposition sowie Legato ergänzen die Bearbeitung. Undo/Redo ist über Schaltflächen und Strg+Z, Strg+Y oder Strg+Umschalt+Z verfügbar. Ein eingebauter Player steuert dieselbe aktive Audiospur wie der Audioimport und zeigt Position, Suchleiste, Wiedergabe, Pause und Stopp. Beim Auswählen einer einzelnen Note kann automatisch nur ihr Audio-Zeitabschnitt abgespielt werden; **Einzelne Note abspielen** wiederholt diesen Abschnitt. Ein eigenständiges, unveränderliches Notenfolgenmodell hält die Bearbeitung unabhängig von Widgets; Revisionen und manuell geänderte Noten werden in der Projektdatei gespeichert.

**Phase 6 – Geigenarrangement:** **Geigenarrangement** berechnet Saiten-, Lagen- und Fingeroptionen für die vier gestimmten Saiten G3, D4, A4 und E5. Der Optimierer berücksichtigt die ersten bis elften Lagen (bis etwa F7), bevorzugt niedrige Lagen und minimiert Fingerbewegung und Saitenwechsel. Bis zu drei Alternativen werden angezeigt. Für eine manuelle Korrektur wähle eine Tabellenzeile. Mit **Freie Wahl** kannst du jede Kombination aus Saite, Lage und Finger 0–4 einstellen. **Griff übernehmen** überträgt sie bei gleicher Tonhöhe in die Partitur und die daraus erzeugte Tabulatur. Die Tabelle kennzeichnet Griffe außerhalb der Vorschläge als „frei“. Noten außerhalb des modellierten Geigenumfangs können oktaviert werden. **Mit Audio abgleichen** prüft genau diese bearbeitete NoteSequence gegen ihre verknüpfte Audiodatei. Standard ist **Dettato**: Der lokale Transcriber plus Evidence Repairer bewertet Noten gemeinsam mit Notennachbarschaft, Beatposition und Audioevidenz. Die vorhandene Geigenlinie wird als zeitlich geordnete Folge abgeglichen; schwache oder zu kurze Noten und unpassende Ereignisse werden verworfen. Manuell korrigierte Noten bleiben dabei in Tonhöhe und Zeit erhalten, auch wenn das Modell sie nicht bestätigt. Starke, nicht überlappende Modell-Zusatznoten erscheinen als einzeln auswählbare Vorschläge; sie verändern die Geigenlinie erst nach deiner Auswahl. Die Mindestdauer ist einstellbar. Basic Pitch bleibt als leichtes Vergleichsmodell auswählbar. Anschließend werden alle Saiten- und Fingersatzpfade erneut optimiert und Partitur, Editor sowie Tabulatur aktualisiert. Das Modell prüft den Vollmix und kann die ursprüngliche Instrumentenstimme nicht sicher isolieren; das Ergebnis bleibt daher eine kontrollierbare Transkriptionshilfe. Beim ersten Lauf werden die Dettato-Gewichte (ca. 81 MB, Apache-2.0) erst nach Bestätigung geladen; danach läuft die Inferenz offline.

**Geigenarrangement → Audioabgleich → Dettato · Melodie** prüft bei fehlender Übereinstimmung auch andere Tonhöhen zwischen zwei gestützten oder manuell gesetzten Nachbartönen. Dafür müssen Beginn, zeitliche Überdeckung und Melodieverlauf passen. Bei ähnlich bewerteten Akkordtönen entfällt die automatische Korrektur. Das ist eine zusätzliche Auswertung derselben lokalen Modellgewichte. Übernommene Zusatznoten werden bei späteren Prüfungen wie manuell gesetzte Noten geschützt. Zum Vergleich mit externen Transkriptionen kannst du in der Tabulatur eine MIDI- oder MusicXML-Datei importieren und die gewünschte Stimme als eigene Spur auswählen.

**Phase 7 – Partitur:** Die Seite **Partitur** übernimmt die aktuell ausgewählte Fingersatzalternative. Tempo, Taktart, Tonart und Notationsraster lassen sich dort ändern. **Noten bearbeiten** führt zurück zur Piano-Roll; **Griffe bearbeiten** öffnet die Tabelle für manuelle Griffkorrekturen. Änderungen an Melodie und Griffen laufen in die Partiturvorschau und Tabulatur zurück. Die Vorschau und PDF-Ausgabe zeichnen Violinschlüssel, fünf Notenlinien, Vorzeichen, Taktart, Taktstriche, Pausen, Halte- und Vorschlagsbögen, Saiten, Lagen und Fingersätze. MusicXML 4.0 ist der primäre Export; zusätzlich gibt es MIDI und mehrseitiges PDF. **Partitur anhören** verwendet bevorzugt ein lokal installiertes SF2/SF3 mit dem GM-Violin-Preset über FluidSynth. SoundFont und FluidSynth werden nicht mitgeliefert und nicht automatisch geladen; in **Einstellungen** kann ein bereits vorhandener SoundFont gewählt werden. Ohne diese Laufzeit bleibt eine einfache, vollständig lokale Saiten-Synthese als Vorschau verfügbar. Die Score-Quantisierung verändert das Notenmodell nicht.

**Phase 8 – Tabulatur und Play-Along**

- **Spielansicht** zeigt vier getrennte Saitenspuren. Notenblöcke laufen zeitbasiert zur Spiellinie; ihre Höhe entspricht der Dauer, und die aktive Note sowie Saite werden hervorgehoben. Klicke in die Ansicht, um den gemeinsamen Audio- oder Partitur-Playhead an diese Zeit zu setzen.
- Die Blöcke zeigen den physischen Finger: `0` für die leere Saite sowie `1` bis `4`. In erster Lage sind `L1` und `1` die tiefere und normale erste-Finger-Stelle, `L2` und `2` die tiefere und normale zweite, `3` und `H3` die normale und hohe dritte sowie `4` und `H4` die normale und hohe vierte. `H1`, `H2`, `L3` und `L4` sind keine gültigen Tabulaturzeichen. Ältere gespeicherte Griffe werden beim Laden auf den passenden gültigen Finger umgestellt, ohne Tonhöhe oder Zeitpunkt zu ändern. Höhere Positionszeichen wie `5`, `6`, `H6` und `7` bezeichnen Griffbrettpositionen, keine physischen Finger. Die Handlage steht separat neben der Saite. Standardstimmung ist G3/D4/A4/E5 bei A4 = 440 Hz.
- Der reproduzierbare Optimierer berechnet alle Kandidaten innerhalb des gewählten Anfänger-, Mittel- oder Fortgeschrittenenprofils und optimiert die Folge per Dynamic Programming. Nicht spielbare Noten bleiben erhalten und werden als nicht zugewiesen gemeldet. Die Ansicht zeigt erkannte Melodie- und Konfidenzdaten getrennt von automatisch berechnetem oder manuell gewähltem Fingersatz.
- MIDI und MusicXML (partwise und MXL) sowie gespeicherte Tabulatur-JSON-Dateien können direkt importiert werden, ohne den Audioanalyseweg zu durchlaufen. Mehrere Stimmen werden als separate gespeicherte Tabulaturspuren angelegt. Mehrstimmige Stellen bleiben sichtbar und werden bei nicht benachbarten Saiten oder mehr als zwei überlappenden Noten markiert.
- **JSON** speichert die Eventdaten und **SVG** erzeugt eine statische Ansicht. Beide basieren auf demselben Eventmodell wie die Animation und der MP4-Export.
- **Geigen-Tabulatur** zeigt gespeicherte Spuren untereinander auf einer gemeinsamen Zeitachse. Ein Klick in eine Spur oder die Auswahl unter **Aktive Spur** bestimmt, welche Fassung du bearbeitest, abspielst und als Video exportierst. Ein Klick oder Ziehen auf der freien Zeitachse setzt die gemeinsame Wiedergabeposition. Ein Notenklick wählt die Note aus.
- Eine neue Partitur legt eine Spur an. **Aus Partitur** fügt eine unveränderte Fassung hinzu. **Duplizieren** kopiert die aktive Spur mit ihren Änderungen für den direkten Vergleich. Mit **Umbenennen** kannst du den Fassungen eigene Namen geben. Die App speichert die Spuren und übernommenen Änderungen automatisch lokal und lädt sie beim nächsten Start. **Spur löschen** entfernt nach Bestätigung nur die aktive Spur aus der lokalen Liste. Bereits gespeicherte Projektdateien bleiben erhalten.
- Klicke eine Note an und wähle den Finger mit einer der fünf Schaltflächen oder den Tasten **0–4**. Die Auswahl gilt sofort, auch wenn sie vom berechneten Griff abweicht. Saite und Lage lassen sich separat einstellen. **Griffvorschläge** bietet passende Kombinationen an. **Griffe prüfen** meldet fehlende oder ungültige Zuordnungen. Prüfe bei freien Griffen selbst die Spielbarkeit. In der Tabulatur berechnet jede Griffänderung die MIDI-Tonhöhe neu. Zum Hören wähle **Violinvorschau**. Die Wiedergabe der Audioquelle bleibt unverändert.
- **Übernehmen** speichert Änderungen an MIDI-Ton, Start und Dauer. Ziehe die Notenmitte zum Verschieben, den Rand zum Kürzen oder Verlängern und die Note vertikal zum Saitenwechsel. Bei kurzen Noten ändert Umschalt-Ziehen an der linken oder rechten Hälfte die jeweilige Grenze. Ein Doppelklick auf eine freie Stelle einer Saite fügt eine Note ein. Überlappungen auf derselben Saite werden verhindert.
- Das Papierkorb-Symbol im Notenbereich oder Entf/Rücktaste löscht die ausgewählte Note. **Note zurücksetzen** und **Ganze Tab auf Score zurücksetzen** beziehen sich nur auf die aktive Spur. Die Partitur und die anderen Fassungen bleiben unverändert.
- **Play-Along-Video** verwendet die aktive Tabulatur mit ihren Fingerzahlen und der zugehörigen lokalen Audiodatei. 720p, 1080p und 4K, 24/30/60 FPS, Tempo, Scrollgeschwindigkeit, Vorschaufenster, Saitenfolge, Farben, Hintergrundfarbe und optionale Griffbrett-/Notennamenanzeigen sind einstellbar. Jeder Frame wird aus `frame_index / FPS` berechnet und dann auf die Notenzeit abgebildet; der Export läuft mit FFmpeg im Hintergrund. Beim Speichern eines Projekts werden die zugehörigen Tabulaturen und vorhandenen Audioquellen mitgesichert.

**Phase 9 – Projekte und Integration:** Im Menü **Projekt** lassen sich Projekte öffnen und speichern. Die Projektdatei enthält Notenerkennung, Notenkorrekturen, Fingersatzalternativen, Partitureinstellungen, Separation-Metadaten und Exportverweise. Audiodateien, Stems und vorhandene Exporte liegen in einem benachbarten Asset-Ordner; jede Datei wird beim Öffnen anhand ihrer Größe und SHA-256-Prüfsumme geprüft. Öffnen stellt Vergleichsspuren, ausgewählte Spur, Noten, Griffwahl, Partitur und gespeicherte Analyseergebnisse wieder her. Die Verarbeitungshistorie eines Projekts lässt sich über **Projekt-Verarbeitungshistorie…** ansehen. **Modellverwaltung** und **Einstellungen** sind eigene erreichbare Navigationsseiten. Dort lassen sich lokale Modelle verwalten bzw. für die Separation auswählen sowie Wiedergabelautstärke, Play-Along-Standardwerte und ein lokaler ViolinsoundFont einstellen. Projekte und Einstellungen bleiben vollständig lokal.

Separation-Ergebnisse bleiben mit Metadaten lokal erhalten. Einzelne Läufe oder alle Ergebnisse lassen sich in der Separation-Ansicht samt Stems löschen; **Spuren exportieren** kopiert ein Ergebnis in einen gewählten Ordner. Bei älteren Läufen lässt sich `Instrumental` aus Originaldatei und gespeichertem Vocal-Stem nachträglich ergänzen. Im Audioimport lassen sich mehrere Vergleichsspuren gleichzeitig laden und auswählen; Notenerkennung und Editor folgen der gewählten Spur. **Werkzeuge → Modellverwaltung öffnen** und **Werkzeuge → Einstellungen öffnen** führen direkt zu den beiden Seiten; dafür gibt es auch die Tastenkürzel `Ctrl+Shift+M` und `Ctrl+,`. Für Inferenz müssen Runtime und Modellgewichte lokal installiert sein. Details zur Separation-Auswahl stehen in [`docs/separation-research.md`](docs/separation-research.md).

## Start

Voraussetzung ist Python 3.12 oder neuer. Im Projektordner:

```bash
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m app.main
```

Für die lokale Arrangement-Prüfung mit Dettato:

```bash
uv sync --extra dev --extra separation-cpu --extra transcription-dettato
```

Alternativ ist Basic Pitch als leichter Vergleich verfügbar: `uv sync --extra dev --extra separation-cpu --extra transcription-ai`.

Die Anwendung lädt Modelle nicht automatisch beim Start. Gewichte werden nur nach Bestätigung heruntergeladen; Audioanalyse und Inferenz laufen anschließend lokal ohne Cloud-Dienst. QtMultimedia spielt die Datei über das Medien-Backend des Betriebssystems ab. Die verfügbaren Codecs hängen von Plattform und Qt-Installation ab.

### Wiedergabe und Knistern

In der **Geigen-Tabulatur** steht die Zeitleiste über **Spuren** und **Spielansicht**. Klicke auf eine Stelle oder ziehe den Regler. Beim Ziehen siehst du die Zielposition sofort. Beim Loslassen springt die laufende Wiedergabe dorthin. Wenn du vorher pausiert hast, startet **Play** an der gewählten Stelle.

- **−5 s** und **+5 s** springen fünf Sekunden zurück oder vor. Mit dem Fokus auf der Zeitleiste springen die Pfeiltasten um eine Sekunde.
- In **Spuren** kannst du während der Wiedergabe mit dem horizontalen Scrollbalken, dem Touchpad oder **Umschalt + Mausrad** seitlich blättern. Bei nur einer sichtbaren Spur reicht das Mausrad. Die Musik läuft dabei weiter. Aktiviere **Abspielkopf folgen**, um zur aktuellen Position zurückzukehren und die Ansicht wieder mitlaufen zu lassen.
- **Tempo** regelt die Audioquelle und die Violinvorschau von 25 bis 150 %. Die Pfeile ändern das Tempo in Fünferschritten. Einen genauen Prozentwert kannst du eintippen. **1×** stellt 100 % wieder her. Die Anzeige zeigt jederzeit die Position im Originaltempo.
- Ein Sprung außerhalb des A/B-Bereichs schaltet den Loop aus. Beim Wechsel zwischen **Audioquelle** und **Violinvorschau** pausiert die bisherige Wiedergabe.

Die Lautstärke unter **Einstellungen → Wiedergabe** gilt für Audiospuren und Violinvorschau. Der normale Player startet mit 1× ohne Tonhöhenkompensation. Bei veränderter Wiedergabegeschwindigkeit wird sie aktiviert, sofern das Qt-Backend sie unterstützt.

Beim Start der Violinvorschau pausiert die Audiospur und umgekehrt. Ein A/B-Loop steuert nur die in der Tabulatur gestartete Wiedergabe. Bereits angeforderte Vergleichsspuren können im Hintergrund fertig laden, ohne eine neu gestartete Wiedergabe zu übernehmen.
Die Violinvorschau wartet nach dem Rendern, bis Qt die WAV-Datei geladen hat. Ein gewünschter Startpunkt wird vor dem Abspielen gesetzt.

Unter WSLg verwenden Audioimport und Violinvorschau bei verfügbarer Windows-Interop, Windows PowerShell, `wslpath` und FFmpeg automatisch die lokale Windows-Ausgabe. Sie umgeht die RDP-Audiobrücke von WSLg. Unter **Einstellungen → Lokale Dateien → Audioausgabe** steht dann **Windows · lokal**. FFmpeg bereitet den Abschnitt als Stereo-PCM-WAV mit 48 kHz vor. Der Windows-Player öffnet die Datei vor dem Start der Zeitachse. Lautstärke und Stummschaltung funktionieren im laufenden Stream. Start und Sprünge können durch die Vorbereitung etwas länger dauern. Bei Pfaden im Linux-Dateisystem puffert der Player die WAV-Datei vorübergehend im Windows-Temp-Ordner und löscht diese Kopie beim Schließen.

Bei fehlender Windows-Interop oder einem Fehler beim Öffnen verwendet der automatische Modus nach Möglichkeit `paplay` mit einem Puffer von 200 ms. Die Pufferlänge lässt sich mit `PULSE_LATENCY_MSEC` ändern. Für einen direkten Vergleich kannst du in WSL einen Ausgabepfad erzwingen. Im erzwungenen Windows-Modus wird ein Fehler direkt gemeldet.

```bash
VIOLINTRANSCRIBER_AUDIO_BACKEND=windows uv run python -m app.main
VIOLINTRANSCRIBER_AUDIO_BACKEND=paplay uv run python -m app.main
VIOLINTRANSCRIBER_AUDIO_BACKEND=qt uv run python -m app.main
```

Für laute Aufnahmen hält der Player 2 dB Reserve am Sample-Peak frei. Dateien unter dieser Grenze werden direkt vom Originalpfad abgespielt. Oberhalb der Grenze erstellt der Import im Hintergrund eine temporäre Float-WAV-Kopie mit reduziertem Pegel und unveränderter Sample-Rate. Im WSLg-`paplay`-Pfad wandelt FFmpeg diese Kopie vor der Ausgabe zusätzlich nach PCM-16 um. Dafür wird zusätzlicher lokaler Speicher benötigt. Der Dateiname zeigt beim Überfahren mit der Maus an, ob eine Wiedergabekopie verwendet wird. Originale, Analyse, gespeicherte Stems und Exporte bleiben unverändert.

Bei hörbarem Knistern vergleiche dieselbe Stelle bei 1× in **Audiospuren** und einem anderen Player. Prüfe bei der Tabulatur zusätzlich **Audioquelle** und **Violinvorschau** getrennt. Verzerrungen, die bereits in der Aufnahme enthalten sind, lassen sich durch Absenken der Wiedergabelautstärke nicht rückgängig machen.

Wenn das ganze Fenster bei der Wiedergabe stehen bleibt, starte die App mit `VIOLINTRANSCRIBER_PLAYBACK_TRACE=1 uv run python -m app.main`. Der Start meldet den Pfad einer lokalen Datei `/tmp/violintranscriber-playback-<pid>.log`. Die Datei protokolliert Medienstatus, Wiedergabeposition und einen GUI-Herzschlag. Bei einem blockierten Fenster schreibt ein unabhängiger Wächter nach zwei Sekunden den Python-Stack der Oberfläche. Warte nach dem Stillstand einige Sekunden und lies die Datei in einem zweiten Terminal. Ohne diese Umgebungsvariable bleibt die Diagnose ausgeschaltet.

Der [Qualitätsplan](docs/quality-plan.md) enthält Messungen, Abnahmekriterien und die Bewertung von PySide6 und Qt Quick.

## Projektübersicht

- [Navigation und Projektleiste](app/ui/studio.py), [gemeinsame Bedienelemente](app/ui/design.py) und [Qt-Stile](app/ui/studio.qss)
- [Importfläche](app/ui/import_surface.py) und [Werkzeuge für die Editoren](app/ui/editor_widgets.py)

- [`app/audio/loader.py`](app/audio/loader.py): read-only, blockweiser Import und Kennzahlen
- [`app/audio/playback.py`](app/audio/playback.py) bereitet Wiedergabekopien vor und schützt vor Übersteuerung.
- [`app/audio/paplay_player.py`](app/audio/paplay_player.py) stellt die alternative WSLg-Ausgabe mit explizitem PulseAudio-Puffer bereit.
- [`app/audio/spectrum.py`](app/audio/spectrum.py): deterministische FFT- und Spektralkennzahlen
- [`app/audio/dsp.py`](app/audio/dsp.py): lokale Filter, spektrale Maske, Rauschreduzierung, HPSS, Phasenauslöschung und Mid-Side
- [`app/ui/audio_page.py`](app/ui/audio_page.py): Waveform, Wiedergabe und Spurvergleich
- [`app/ui/dsp_dialog.py`](app/ui/dsp_dialog.py): DSP-Optionen für gespeicherte Stems
- [`app/detection/`](app/detection/): YIN-/HPS-Pitch-Kandidaten, Onsets, Tempo, Segmentierung und Analysepipeline
- [`app/detection/basic_pitch_match.py`](app/detection/basic_pitch_match.py): lokale Basic-Pitch-Inferenz, SHA-256-Modellprüfung und Geigen-Melodienabgleich
- [`app/detection/dettato_match.py`](app/detection/dettato_match.py): lokaler Dettato-Notenprüfer, Evidence-Repairer und konturbasierter Geigenabgleich
- [`app/ui/note_detection_page.py`](app/ui/note_detection_page.py): Kandidatenauswahl und Notenerkennung im Hintergrund
- [`app/models/note_sequence.py`](app/models/note_sequence.py): editierbares, widgetunabhängiges Notenfolgenmodell
- [`app/ui/note_editor_page.py`](app/ui/note_editor_page.py): Piano-Roll, Notenbearbeitung und Player-Synchronisierung
- [`app/arrangement/violin_fingering.py`](app/arrangement/violin_fingering.py): spielbare Erstlagenpositionen und k-beste Fingersatzoptimierung
- [`app/ui/violin_arrangement_page.py`](app/ui/violin_arrangement_page.py): Modellwahl, Mindestnotenlänge, Arrangement-Abgleich, Alternativen und Griffkorrektur
- [`app/notation/`](app/notation/): Score-Modell sowie MusicXML-, MIDI- und PDF-Export
- [`app/ui/score_page.py`](app/ui/score_page.py): Partitureinstellungen, Vorschau und Exportaktionen
- [`app/notation/score_audio.py`](app/notation/score_audio.py): lokale Violin-Klangvorschau der Partitur
- [`app/ui/tablature_page.py`](app/ui/tablature_page.py) zeigt und bearbeitet mehrere Geigen-Tabulaturen mit gemeinsamer Zeitachse.
- [`app/core/tablature_library.py`](app/core/tablature_library.py) speichert die Spuren und ihre unabhängigen Änderungen lokal.
- [`app/video/playalong.py`](app/video/playalong.py): Frame-Rendering und FFmpeg-MP4-Export
- [`app/ui/playalong_page.py`](app/ui/playalong_page.py): Videooptionen, Fortschritt und Abbruch
- [`app/ui/model_manager_page.py`](app/ui/model_manager_page.py): lokales Modellinventar und Auswahl für die Separation
- [`app/ui/settings_page.py`](app/ui/settings_page.py): lokal gespeicherte Audio- und Play-Along-Standards
- [`app/core/project_manager.py`](app/core/project_manager.py): versionierte Projektdatei, Assetkopien und Prüfsummen
- [`app/ui/analysis_page.py`](app/ui/analysis_page.py): Analyseansicht und Hintergrundverarbeitung
- [`app/separation/`](app/separation/): Trennschnittstelle, Model Manager, lokaler Adapter und Stem-Export
- [`app/ui/separation_page.py`](app/ui/separation_page.py): lokaler Separation-Workflow
- [`app/main.py`](app/main.py): Desktopfenster und Navigation
- [`docs/architecture.md`](docs/architecture.md): Modulgrenzen und nächste Meilensteine
- [`docs/separation-research.md`](docs/separation-research.md): Modellvergleich und Lizenzprüfung
- [`docs/licenses.md`](docs/licenses.md): Bibliotheks- und Modelllizenzübersicht

### Lokale Audio- und Separation-Laufzeit

Für Debian/WSL werden FFmpeg sowie `paplay` aus `pulseaudio-utils` benötigt:

```bash
sudo apt update
sudo apt install ffmpeg pulseaudio-utils
ffmpeg -version
paplay --version
```

Unter Debian/WSL braucht `diffq` beim Build die Python-Header. Falls die Installation mit `Python.h: No such file or directory` stoppt, installiere die Build-Voraussetzungen und starte den Sync erneut:

```bash
sudo apt update
sudo apt install python3.13-dev build-essential
uv sync --extra dev --extra separation-cpu
```

CPU:

```bash
uv sync --extra dev --extra separation-cpu
```

Für eine gesampelte Violin-Partiturwiedergabe installiere FluidSynth und einen lokalen SoundFont. Das SoundFont wird nicht vom Programm heruntergeladen:

```bash
uv sync --extra dev --extra separation-cpu
sudo apt install fluidsynth fluid-soundfont-gm
```

Danach **Einstellungen → Partitur-Klang · Violine → System-SoundFont automatisch nutzen** wählen. Das Debian-Paket legt `FluidR3_GM.sf2` üblicherweise unter `/usr/share/sounds/sf2/` ab; andernfalls lässt sich die Datei über **SoundFont auswählen…** setzen.

NVIDIA CUDA:

```bash
uv sync --extra dev --extra separation-gpu
```

Diese Befehle installieren Software, keine Modellgewichte. DirectML ist derzeit nicht angeboten, weil dessen upstream Torch-Abhängigkeiten mit der plattformübergreifenden Auflösung der Separation-Laufzeit kollidieren. Gewichte werden erst über **Modelle verwalten** nach einer separaten Bestätigung geladen.

## Datenschutz und Originaldateien

Die Analyse und die Separation laufen lokal. Der optionale Linkimport übermittelt beim ausdrücklichen Start die bereinigte Video-ID an YouTube und lädt die Tonspur über dessen Medienserver. Das Einfügen eines Links löst keine Anfrage aus. Beim Installieren des optionalen Werkzeugs kontaktiert uv den konfigurierten Paketindex. Lokale Aufnahmen werden nicht hochgeladen. Quelldateien werden nicht verändert; erzeugte Stems und Metadaten liegen zunächst im Anwendungsdatenordner und können anschließend exportiert werden.

## Lizenz

Projektcode steht unter MIT. Drittanbieterbibliotheken und optionale Modellgewichte behalten jeweils ihre eigenen Lizenzbedingungen; besonders bei Audio-Modellen werden diese getrennt dokumentiert.
