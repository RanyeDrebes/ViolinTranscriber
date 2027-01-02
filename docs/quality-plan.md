# Qualitätsplan für ViolinTranscriber

**Empfehlung**

PySide6 und Qt Widgets bleiben die Basis. Die größten beobachteten Kosten entstehen beim Laden, bei der Audiovorbereitung und beim Speichern. Ein Wechsel zu Electron, Tauri oder einer Weboberfläche würde zusätzlich die Verbindung zwischen Python, Audio und Editor erfordern. Zuerst sollten wir die Wartezeiten und die Zahl der nötigen Notenkorrekturen messen.

## 1. Start und Bedienbarkeit

**Messung im laufenden WSL-System.** Vorher lagen drei Starts bei 5,51 / 5,64 / 7,63 Sekunden. Nach dem Verschieben der SciPy-Importe in die jeweiligen Verarbeitungsjobs und der vereinfachten Anzeige der Modellverfügbarkeit dauerten fünf Starts 2,34 / 2,04 / 2,18 / 1,88 / 1,90 Sekunden. Der Median sank von 5,64 auf 2,04 Sekunden. Messgrenzen waren der Aufruf von `scripts/start-wsl.sh` und der erste Qt-Ereignisdurchlauf mit sichtbarem Fenster. Die Messung lief ohne Anzeige mit dem Qt-Offscreen-Backend, externer Audioausgabe und leerem Testprofil. Windows-Start, Hochfahren von WSL und sichtbares Zeichnen unter WSLg sind separat zu prüfen.

Im Importprofil entfielen etwa 3,8 Sekunden auf `scipy.signal`. Nach der Änderung brauchte die Konstruktion aller Seiten in einer separaten Messung knapp 0,45 Sekunden. Jede verdeckte Seite benötigte unter 15 ms. Das rechtfertigt derzeit keinen aufwendigen Umbau der Seitennavigation. Als Nächstes lohnt der Vergleich derselben virtuellen Umgebung auf dem [Linux-Dateisystem in WSL](https://learn.microsoft.com/en-us/windows/wsl/filesystems) mit der Umgebung unter `/mnt/c`. Das Projekt bleibt für diesen Versuch am bisherigen Ort. Die Modellintegrität wird weiterhin vor der Inferenz geprüft.

- Vom Doppelklick bis zum sichtbaren maximierten Fenster, zur ersten bedienbaren Importansicht und zum ersten Öffnen der Tabulatur getrennt messen. Zusätzlich eine leere und eine große Bibliothek vergleichen.
- Je zehn Starts mit laufendem und zuvor beendetem Debian auf demselben Windows-Rechner protokollieren. Median und langsamsten Lauf ausweisen. WSL-Start, Python-Importe und Aufbau der Seiten separat ausgeben. Ein Test ohne Bildschirm prüft die Fensterlogik. Die tatsächliche Wartezeit und das Maximieren müssen auch über das Desktop-Symbol auf dem Zielgerät geprüft werden.
- Abnahme für den Alltag: Import reagiert bei laufendem Debian in höchstens drei Sekunden im Median. Beim späteren Öffnen einer Seite gibt es sofort eine sichtbare Rückmeldung. Wiederherstellung, Einstellungen und Modelle bleiben zugänglich.

## 2. Üben ohne Aussetzer

**Befund.** Beim Erreichen von B setzt die Tabulatur den Player auf A zurück. Der externe Player bereitet bei Positions- und Tempowechseln die Ausgabe neu vor. FFmpeg rendert dabei bis zum Dateiende und die Ausgabe wartet auf die fertige Datei. Das kann bei einer kurzen Übung am Anfang einer langen Aufnahme die Pause zwischen Wiederholungen vergrößern. Siehe [Tabulatur](../app/ui/tablature_page.py) und [externe Audioausgabe](../app/audio/paplay_player.py).

- Zuerst tatsächliche Lücken in einer lokalen Testaufnahme messen. Die Position der Qt-Uhr allein erfasst die Verzögerung bis zur hörbaren Ausgabe nur teilweise.
- Einen A/B-Abschnitt einmal vorbereiten und im Ausgabepuffer wiederholen. Bei Änderungen von Quelle, Zeitgrenzen, Tempo oder Versatz den Abschnitt neu berechnen. Bei mehreren schnellen Sprüngen gilt nur das letzte Ziel. Die Anzeige folgt der Audiozeit.
- Abnahme: 100 Wiederholungen bei jeweils 50, 75, 100 und 150 Prozent mit Originalaufnahme und Violinvorschau. Keine ausgelassenen Wiederholungen, kein erneutes Rendern je Durchlauf, mindestens 95 % der Übergänge mit weniger als 50 ms zusätzlicher Lücke. Windows-Ausgabe und WSLg getrennt prüfen.

## 3. Lange Projekte flüssig bearbeiten

**Befund.** Nach einer Notenänderung schreibt [_publish_tab_document](../app/ui/tablature_page.py) über [TabLibrary.save](../app/core/tablature_library.py) alle Spuren synchron als JSON. Ein isolierter Test mit erzeugten Datensätzen und fünf Schreibvorgängen auf dem lokalen Linux-Temporärlaufwerk ergab im Median 1,5 ms bei 1.000, 15,2 ms bei 10.000 und 36,7 ms bei 25.000 Noten. Das misst nur das Speichern. Die Werte hängen vom Datenträger ab.

- Änderungen kurz bündeln. Ein einzelner Hintergrundprozess oder Worker schreibt einen unveränderlichen Stand atomar. Ältere Speichervorgänge dürfen neuere Änderungen nie überschreiben. Beim Schließen die letzte Fassung sichern und Schreibfehler sichtbar machen.
- Abnahme: Bei 25.000 Noten und laufender Wiedergabe erscheinen 95 % der Bearbeitungen innerhalb von 50 ms. Nach 100 schnellen Änderungen und sofortigem Schließen stimmt die wieder geöffnete Spur mit der letzten Bearbeitung überein. Alte Projekte weiter laden.
- SQLite erst prüfen, wenn das vollständige Schreiben der Bibliothek trotz Bündelung zu lange dauert. Das würde eine Datenmigration und einen zusätzlichen Wiederherstellungsweg erfordern.

## 4. Hauptmelodie gezielter korrigieren

**Befund.** Die [Stimmenwahl](../app/detection/lead_melody.py) gewichtet unter anderem Spektrum, Dauer und Tonhöhenverlauf. Die angezeigte Notensicherheit stammt aus der Transkription. Ein sicher erkannter Akkordton kann trotzdem zur falschen Stimme gehören. Der [bisherige Pipeline-Test](../tests/test_lead_melody.py) ersetzt die Modellantwort durch vorbereitete Ereignisse.

- Lokale Referenzfälle mit freigegebenen Aufnahmen und von Hand geprüften Zielstimmen anlegen. Leise Melodien, lange Haltetöne, Pausen, schnelle Tonwiederholungen und sich kreuzende Stimmen getrennt bewerten. Entwicklungs- und abschließende Testfälle trennen.
- Zuerst die aktuelle Version messen. Dann Passagen markieren, bei denen ähnlich bewertete Stimmen verschiedene Tonhöhen liefern. Den kurzen Abschnitt mit beiden Varianten anhören, einzeln übernehmen und manuelle Korrekturen bei erneuter Analyse erhalten.
- Abnahme: Tonhöhe und Einsatzzeit innerhalb von ±50 ms gemeinsam bewerten. Vor jeder Oktavverschiebung Präzision, Trefferquote und deren harmonisches Mittel (F1) ermitteln. Ziel sind mindestens 20 % weniger manuelle Korrekturen pro Minute bei gleichbleibender oder besserer Erkennung langer Töne. Erst anschließend weitere Transkriptionsmodelle mit denselben Aufnahmen vergleichen.

## 5. Wann sich andere Technik lohnt

- **[Qt Quick](https://doc.qt.io/qt-6/qtquick-performance.html)** nur als Versuch für die animierte [Spielansicht](../app/ui/animated_tab.py), falls die Messung einen Zeichenengpass zeigt. Vorher doppelte Aktualisierungen und das Zeichnen unsichtbarer Flächen reduzieren. Die gleiche lange Tabulatur in beiden Ansichten bei 1080p vergleichen. Für 60 Bilder pro Sekunde sollten 95 % der Bilder innerhalb von 16,7 ms fertig sein. Ein zusätzlicher QML-Teil erhöht Aufwand für Eingaben, Skalierung und Paketierung.
- **Natives Windows** mit dem [Qt-for-Python-Deployment-Werkzeug](https://doc.qt.io/qtforpython-6/deployment/deployment-pyside6-deploy.html) parallel als begrenzten Versuch prüfen. In einer eigenen Windows-Umgebung zunächst Import, Wiedergabe, Springen, A/B-Loop und Projektladen testen. Mit WSL auf demselben Rechner vergleichen. Eine native Installation kann den WSL-Start und die Audiobrücke einsparen. Python-Pakete, FFmpeg, Modellpfade und CPU-/GPU-Unterstützung müssen dafür unter Windows separat geprüft werden. Der bestehende WSL-Start bleibt verfügbar.

## Freigabe je Ausbaustufe

- Messwerte mit Softwareversion, Gerät, Ausgabeweg und Testfall festhalten. Bei jeder Änderung des Players oder der Stimmenwahl die betreffenden Regressionstests und anschließend die vollständige lokale Testsuite ausführen.
- Auf einer sauberen Installation mit lokal bereitgestellten Modellen die Netzwerkverbindung trennen. Import, verfügbare lokale Trennung, Melodieerkennung, Bearbeitung, Üben, Speichern, erneutes Öffnen und Export müssen ohne Upload und ohne Nachladen funktionieren.
- Vor der Weitergabe neue Abhängigkeiten, Qt-Module, FFmpeg-Build, native Bibliotheken, SoundFonts und Modellgewichte einzeln auf Version, Prüfsumme, Lizenz und Weitergaberechte prüfen. [Lizenzübersicht](licenses.md) und mitgelieferte Hinweise aktualisieren. Modell-Downloads bleiben zustimmungspflichtig.
