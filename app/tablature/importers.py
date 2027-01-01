"""Local Standard MIDI File and MusicXML import into the shared score model."""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
from io import BytesIO
import json
from math import isfinite
from pathlib import Path
import struct
import xml.etree.ElementTree as ET
from zipfile import BadZipFile, ZipFile

from app.notation.score_model import ScoreDocument, ScoreNote, ScoreSettings
from app.tablature.events import TablatureEvent
from app.tablature.fingering import FingeringProfile, optimize_tablature


_STEP_TO_SEMITONE = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_MIDI_TO_LETTER = (("C", 0), ("C#", 1), ("D", 2), ("D#", 3), ("E", 4), ("F", 5),
                   ("F#", 6), ("G", 7), ("G#", 8), ("A", 9), ("A#", 10), ("B", 11))


@dataclass(frozen=True)
class ImportedNote:
    event_id: str
    midi_pitch: int
    start_beats: float
    end_beats: float
    voice_id: str
    confidence: float | None = 1.0
    string: str | None = None
    physical_finger: int | None = None
    hand_position: int | None = None
    velocity: int | None = None
    pitch_source: str = "imported"
    timing_source: str = "imported"
    fingering_source: str = "unassigned"


@dataclass(frozen=True)
class ImportedScore:
    title: str
    source_path: Path
    tempo_bpm: float
    notes: tuple[ImportedNote, ...]
    time_numerator: int = 4
    time_denominator: int = 4
    key_fifths: int = 0
    key_mode: str = "major"
    warnings: tuple[str, ...] = ()

    @property
    def voices(self) -> tuple[str, ...]:
        return tuple(sorted({note.voice_id for note in self.notes}))

    def split_voices(self) -> tuple[ImportedScore, ...]:
        """Return one stable score per voice for independent tab-track review."""
        voices = self.voices
        return tuple(
            replace(
                self,
                title=f"{self.title} · {voice}" if len(voices) > 1 else self.title,
                notes=tuple(note for note in self.notes if note.voice_id == voice),
            )
            for voice in voices
        )

    def to_document(self, profile: FingeringProfile | None = None) -> ScoreDocument:
        """Create a deterministic score document, preserving every imported event."""
        selected_profile = profile or FingeringProfile.intermediate()
        by_voice: dict[str, list[ImportedNote]] = {}
        for note in self.notes:
            by_voice.setdefault(note.voice_id, []).append(note)
        assignments: dict[str, tuple[str, int, int]] = {}
        for voice_notes in by_voice.values():
            ordered = sorted(voice_notes, key=lambda note: (
                note.start_beats, note.end_beats, note.event_id,
            ))
            run: list[ImportedNote] = []

            def finish_run() -> None:
                if not run:
                    return
                result = optimize_tablature(
                    ((note.midi_pitch, note.start_beats * 60 / self.tempo_bpm,
                      note.end_beats * 60 / self.tempo_bpm) for note in run),
                    profile=selected_profile,
                )
                for note, choice in zip(run, result.assignments):
                    if choice is not None:
                        assignments[note.event_id] = (
                            choice.string, choice.physical_finger, choice.hand_position,
                        )
                run.clear()

            for note in ordered:
                has_source_grip = (
                    note.string is not None or note.physical_finger is not None
                    or note.hand_position is not None or note.fingering_source != "unassigned"
                )
                if has_source_grip:
                    finish_run()
                else:
                    run.append(note)
            finish_run()

        score_notes: list[ScoreNote] = []
        for item in self.notes:
            mapping = assignments.get(item.event_id)
            string = item.string if item.string is not None else (mapping[0] if mapping else None)
            finger = item.physical_finger if item.physical_finger is not None else (mapping[1] if mapping else None)
            position = item.hand_position if item.hand_position is not None else (mapping[2] if mapping else None)
            score_notes.append(ScoreNote(
                note_id=item.event_id,
                midi_note=item.midi_pitch,
                start_beat=item.start_beats,
                end_beat=item.end_beats,
                string=string,
                finger=finger,
                position=position,
                confidence=item.confidence,
                pitch_source=item.pitch_source,
                timing_source=item.timing_source,
                fingering_source=(
                    item.fingering_source if item.fingering_source != "unassigned"
                    else "imported" if (
                        item.string is not None or item.physical_finger is not None
                        or item.hand_position is not None
                    )
                    else "inferred" if mapping else "unassigned"
                ),
                voice_id=item.voice_id,
                velocity=item.velocity,
            ))
        settings = ScoreSettings(
            tempo_bpm=self.tempo_bpm,
            time_numerator=self.time_numerator,
            time_denominator=self.time_denominator,
            key_fifths=self.key_fifths,
            key_mode=self.key_mode,
            grid_beats=0.125,
        )
        return ScoreDocument(
            title=self.title,
            source_path=self.source_path,
            settings=settings,
            notes=tuple(sorted(score_notes, key=lambda note: (
                note.start_beat, note.end_beat, note.note_id,
            ))),
            measures=(),
            unassigned_fingering_count=sum(note.string is None or note.finger is None for note in score_notes),
        )


def _read_vlq(data: bytes, offset: int) -> tuple[int, int]:
    value = 0
    for _ in range(4):
        if offset >= len(data):
            raise ValueError("Truncated MIDI variable-length number.")
        byte = data[offset]
        offset += 1
        value = (value << 7) | (byte & 0x7F)
        if not byte & 0x80:
            return value, offset
    raise ValueError("MIDI variable-length number exceeds four bytes.")


def _midi_tracks(data: bytes):
    if len(data) < 14 or data[:4] != b"MThd":
        raise ValueError("File is not a Standard MIDI File.")
    header_len = struct.unpack_from(">I", data, 4)[0]
    if header_len < 6 or 8 + header_len > len(data):
        raise ValueError("Invalid MIDI header length.")
    file_format, track_count, division = struct.unpack_from(">HHH", data, 8)
    if file_format not in (0, 1, 2) or not 1 <= track_count <= 4096:
        raise ValueError("Unsupported MIDI format or track count.")
    if division & 0x8000 or division == 0:
        raise ValueError("SMPTE and zero-division MIDI files are not supported. Use PPQN timing.")
    offset = 8 + header_len
    tracks = []
    for track_index in range(track_count):
        if data[offset:offset + 4] != b"MTrk" or offset + 8 > len(data):
            raise ValueError(f"MIDI track {track_index + 1} is missing or truncated.")
        length = struct.unpack_from(">I", data, offset + 4)[0]
        payload = data[offset + 8:offset + 8 + length]
        if len(payload) != length:
            raise ValueError(f"MIDI track {track_index + 1} is truncated.")
        offset += 8 + length
        tracks.append((track_index, payload))
    return file_format, division, tracks


def read_midi(path: str | Path) -> ImportedScore:
    source = Path(path).expanduser().resolve()
    data = source.read_bytes()
    digest = sha256(data).hexdigest()[:16]
    file_format, division, tracks = _midi_tracks(data)
    if file_format == 2:
        raise ValueError("MIDI format 2 sequences are not supported. Merge them into a format 1 MIDI file first.")
    parsed_tracks = []
    global_tempos: list[tuple[int, int, int]] = []
    time_signature = (4, 4)
    key_signature = (0, "major")
    for track_index, payload in tracks:
        offset = 0
        tick = 0
        running_status = None
        name = f"Track {track_index + 1}"
        channel_notes = []
        tempos = []
        while offset < len(payload):
            delta, offset = _read_vlq(payload, offset)
            tick += delta
            if offset >= len(payload):
                raise ValueError("Truncated MIDI event.")
            if payload[offset] & 0x80:
                status = payload[offset]
                offset += 1
                if status < 0xF0:
                    running_status = status
            elif running_status is not None:
                status = running_status
            else:
                raise ValueError("MIDI running status has no preceding channel status.")
            if status == 0xFF:
                if offset >= len(payload):
                    raise ValueError("Truncated MIDI meta event.")
                meta_type = payload[offset]
                offset += 1
                size, offset = _read_vlq(payload, offset)
                meta = payload[offset:offset + size]
                if len(meta) != size:
                    raise ValueError("Truncated MIDI meta payload.")
                offset += size
                if meta_type == 0x03:
                    name = meta.decode("utf-8", errors="replace") or name
                elif meta_type == 0x51 and size == 3:
                    tempo = int.from_bytes(meta, "big")
                    if tempo:
                        tempos.append((tick, tempo))
                        global_tempos.append((tick, track_index, tempo))
                elif meta_type == 0x58 and size >= 2:
                    power = meta[1]
                    if power <= 4:
                        time_signature = (max(1, meta[0]), 1 << power)
                elif meta_type == 0x59 and size >= 2:
                    fifths = struct.unpack("b", meta[:1])[0]
                    key_signature = (max(-7, min(7, fifths)), "minor" if meta[1] else "major")
                if meta_type == 0x2F:
                    break
                continue
            if status in (0xF0, 0xF7):
                size, offset = _read_vlq(payload, offset)
                offset += size
                if offset > len(payload):
                    raise ValueError("Truncated MIDI system-exclusive event.")
                running_status = None
                continue
            if status >= 0xF0:
                raise ValueError(f"Unsupported MIDI system event 0x{status:02x}.")
            command = status & 0xF0
            channel = status & 0x0F
            needed = 1 if command in (0xC0, 0xD0) else 2
            if offset + needed > len(payload):
                raise ValueError("Truncated MIDI channel event.")
            first = payload[offset]
            second = payload[offset + 1] if needed == 2 else 0
            offset += needed
            if command in (0x80, 0x90):
                is_on = command == 0x90 and second > 0
                channel_notes.append((tick, channel, first, is_on, second))
        parsed_tracks.append((track_index, name, channel_notes, tempos))

    def convert_track(track_index, name, channel_notes, tempos, shared_tempos):
        tempo_map = sorted(tempos if file_format == 2 else shared_tempos, key=lambda row: row[0])
        if not tempo_map or tempo_map[0][0] != 0:
            tempo_map.insert(0, (0, 500_000))
        # Collapse simultaneous tempo updates deterministically in track order.
        collapsed = []
        for item in tempo_map:
            if collapsed and item[0] == collapsed[-1][0]:
                collapsed[-1] = item
            else:
                collapsed.append(item)
        def seconds_at(target_tick):
            elapsed = 0.0
            prior_tick = 0
            tempo = 500_000
            for change_tick, next_tempo in collapsed:
                if change_tick >= target_tick:
                    break
                if change_tick > prior_tick:
                    elapsed += (change_tick - prior_tick) * tempo / division / 1_000_000
                    prior_tick = change_tick
                tempo = next_tempo
            elapsed += (target_tick - prior_tick) * tempo / division / 1_000_000
            return elapsed
        pending: dict[tuple[int, int], list[tuple[int, int]]] = {}
        finished = []
        for event_tick, channel, pitch, is_on, velocity in channel_notes:
            key = channel, pitch
            if is_on:
                pending.setdefault(key, []).append((event_tick, velocity))
            elif pending.get(key):
                start_tick, start_velocity = pending[key].pop(0)
                if not pending[key]:
                    pending.pop(key)
                start = seconds_at(start_tick)
                end = seconds_at(event_tick)
                if end > start:
                    voice = f"{name} · Kanal {channel + 1}"
                    stable_id = f"midi-{digest}-{track_index}-{channel}-{pitch}-{start_tick}-{event_tick}-{len(finished)}"
                    finished.append(ImportedNote(
                        stable_id, pitch, start * default_tempo / 60.0, end * default_tempo / 60.0,
                        voice, velocity=start_velocity,
                    ))
        return finished

    # MIDI beat times are represented relative to the file tempo. Convert the
    # wall-clock map into a stable beat timeline using each tempo segment.
    initial_tempo = 500_000
    tempo_changes = sorted((tick, tempo) for tick, _track, tempo in global_tempos)
    if tempo_changes:
        initial_tempo = next((tempo for tick, tempo in tempo_changes if tick == 0), 500_000)
    default_tempo = 60_000_000 / initial_tempo
    # Preserve the source beat axis exactly by interpreting MIDI tick time with
    # the active tempo map and a default quarter-note beat for metadata.
    notes = []
    shared = [(tick, tempo) for tick, _track, tempo in sorted(global_tempos, key=lambda row: (row[0], row[1]))]
    if file_format != 2 and not shared:
        shared = [(0, 500_000)]
    for index, name, channel_events, tempos in parsed_tracks:
        notes.extend(convert_track(index, name, channel_events, tempos, shared))
    notes.sort(key=lambda note: (note.start_beats, note.end_beats, note.voice_id, note.event_id))
    if not notes:
        raise ValueError("The MIDI file contains no timed pitched notes.")
    # Derive a visible tempo from the initial MIDI tempo. Beat coordinates above
    # are generated from seconds at that same tempo, preserving absolute timing.
    return ImportedScore(
        source.stem, source, default_tempo, tuple(notes),
        time_signature[0], time_signature[1], key_signature[0], key_signature[1],
    )


def _tag(element: ET.Element) -> str:
    return element.tag.rsplit("}", 1)[-1]


def _child(element: ET.Element, name: str) -> ET.Element | None:
    return next((item for item in element if _tag(item) == name), None)


def _child_text(element: ET.Element, name: str, default: str | None = None) -> str | None:
    node = _child(element, name)
    if node is None or node.text is None:
        return default
    return node.text.strip()


def read_musicxml(path: str | Path) -> ImportedScore:
    source = Path(path).expanduser().resolve()
    data = source.read_bytes()
    digest = sha256(data).hexdigest()[:16]
    try:
        if source.suffix.lower() == ".mxl":
            with ZipFile(BytesIO(data)) as archive:
                try:
                    container = ET.fromstring(archive.read("META-INF/container.xml"))
                    root_path = next(
                        (element.attrib["full-path"] for element in container.iter()
                         if _tag(element) == "rootfile" and "full-path" in element.attrib),
                        None,
                    )
                    if root_path is None:
                        raise ValueError("Compressed MusicXML has no rootfile declaration.")
                    xml_data = archive.read(root_path)
                except KeyError as exc:
                    raise ValueError("Compressed MusicXML is missing its score document.") from exc
        else:
            xml_data = data
        root = ET.fromstring(xml_data)
    except BadZipFile as exc:
        raise ValueError("Invalid compressed MusicXML archive.") from exc
    except ET.ParseError as exc:
        raise ValueError(f"Invalid MusicXML: {exc}") from exc
    if _tag(root) not in ("score-partwise", "score-timewise"):
        raise ValueError("Expected a MusicXML score-partwise or score-timewise document.")
    if _tag(root) == "score-timewise":
        raise ValueError("MusicXML timewise files are not supported yet. Export as partwise first.")
    part_names: dict[str, str] = {}
    part_list = _child(root, "part-list")
    if part_list is not None:
        for score_part in part_list:
            part_id = score_part.attrib.get("id", "P1")
            part_names[part_id] = _child_text(score_part, "part-name", part_id) or part_id
    notes: list[ImportedNote] = []
    tempo_bpm = 120.0
    numerator, denominator = 4, 4
    key_fifths, key_mode = 0, "major"
    for part_index, part in enumerate(item for item in root if _tag(item) == "part"):
        part_id = part.attrib.get("id", f"P{part_index + 1}")
        voice_name = part_names.get(part_id, part_id)
        divisions = 1
        cursor = 0.0
        ordinal = 0
        for measure in (item for item in part if _tag(item) == "measure"):
            measure_start = cursor
            measure_max = cursor
            last_note_start: dict[str, float] = {}
            for item in measure:
                name = _tag(item)
                if name == "attributes":
                    divisions_text = _child_text(item, "divisions")
                    if divisions_text:
                        divisions = int(divisions_text)
                        if divisions <= 0:
                            raise ValueError("MusicXML divisions must be positive.")
                    time = _child(item, "time")
                    if time is not None:
                        numerator = int(_child_text(time, "beats", "4"))
                        denominator = int(_child_text(time, "beat-type", "4"))
                    key = _child(item, "key")
                    if key is not None:
                        key_fifths = int(_child_text(key, "fifths", "0"))
                        key_mode = "minor" if _child_text(key, "mode", "major") == "minor" else "major"
                elif name == "direction":
                    sound = _child(item, "sound")
                    if sound is not None and sound.attrib.get("tempo"):
                        tempo_bpm = float(sound.attrib["tempo"])
                    if sound is None:
                        sound = next((sub for sub in item.iter() if _tag(sub) == "sound"), None)
                        if sound is not None and sound.attrib.get("tempo"):
                            tempo_bpm = float(sound.attrib["tempo"])
                elif name == "backup":
                    cursor -= float(_child_text(item, "duration", "0")) / divisions
                    cursor = max(measure_start, cursor)
                elif name == "forward":
                    cursor += float(_child_text(item, "duration", "0")) / divisions
                    measure_max = max(measure_max, cursor)
                elif name == "note":
                    voice = _child_text(item, "voice", "1") or "1"
                    staff = _child_text(item, "staff", "1") or "1"
                    duration_node = _child_text(item, "duration", "0")
                    duration = float(duration_node) / divisions
                    if duration <= 0:
                        continue
                    chord = _child(item, "chord") is not None
                    start = last_note_start.get(voice, cursor) if chord else cursor
                    if not chord:
                        last_note_start[voice] = start
                    if _child(item, "rest") is None:
                        pitch_node = _child(item, "pitch")
                        if pitch_node is not None:
                            step = _child_text(pitch_node, "step")
                            octave_text = _child_text(pitch_node, "octave")
                            if step not in _STEP_TO_SEMITONE or octave_text is None:
                                raise ValueError("MusicXML note has an incomplete pitch.")
                            alter_text = _child_text(pitch_node, "alter", "0")
                            alter_float = float(alter_text)
                            if abs(alter_float - round(alter_float)) > 1e-8:
                                raise ValueError("Quarter-tone MusicXML pitches cannot be represented by MIDI.")
                            midi_pitch = 12 * (int(octave_text) + 1) + _STEP_TO_SEMITONE[step] + round(alter_float)
                            if not 0 <= midi_pitch <= 127:
                                raise ValueError("MusicXML pitch lies outside MIDI range.")
                            notations = _child(item, "notations")
                            technical = next((sub for sub in notations.iter() if _tag(sub) == "technical"), None) if notations is not None else None
                            physical_finger = None
                            string = None
                            if technical is not None:
                                finger_text = _child_text(technical, "fingering")
                                string_text = _child_text(technical, "string")
                                if finger_text and finger_text.isdigit() and int(finger_text) in range(5):
                                    physical_finger = int(finger_text)
                                if string_text and string_text.isdigit() and int(string_text) in range(1, 5):
                                    string = {1: "E", 2: "A", 3: "D", 4: "G"}[int(string_text)]
                            event_id = f"xml-{digest}-{part_index}-{ordinal}"
                            ordinal += 1
                            notes.append(ImportedNote(
                                event_id, midi_pitch, start, start + duration,
                                f"{voice_name} · Stimme {voice} · Notensystem {staff}",
                                string=string, physical_finger=physical_finger,
                            ))
                    if not chord:
                        cursor += duration
                    measure_max = max(measure_max, start + duration, cursor)
            cursor = measure_max
    if not notes:
        raise ValueError("The MusicXML file contains no timed pitched notes.")
    if not 30.0 <= tempo_bpm <= 300.0:
        raise ValueError("MusicXML tempo must be between 30 and 300 BPM.")
    if not 1 <= numerator <= 16 or denominator not in (2, 4, 8, 16):
        raise ValueError("MusicXML time signature is not supported.")
    title_node = next((item for item in root.iter() if _tag(item) == "work-title"), None)
    title = title_node.text.strip() if title_node is not None and title_node.text else source.stem
    notes.sort(key=lambda note: (note.start_beats, note.end_beats, note.voice_id, note.event_id))
    return ImportedScore(
        title, source, tempo_bpm, tuple(notes), numerator, denominator, key_fifths, key_mode,
    )


def import_score_file(path: str | Path) -> ImportedScore:
    source = Path(path)
    suffix = source.suffix.lower()
    if suffix in (".mid", ".midi"):
        return read_midi(source)
    if suffix in (".xml", ".musicxml", ".mxl"):
        return read_musicxml(source)
    if suffix == ".json":
        return read_tablature_json(source)
    raise ValueError("Choose MIDI, MusicXML, or a ViolinTranscriber tablature JSON file.")


def read_tablature_json(path: str | Path) -> ImportedScore:
    """Read the versioned event JSON export without changing its timestamps."""
    source = Path(path).expanduser().resolve()
    try:
        record = json.loads(source.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid tablature JSON: {exc}") from exc
    if not isinstance(record, dict) or record.get("format") != "violin-tablature-events":
        raise ValueError("JSON is not a ViolinTranscriber tablature event file.")
    if record.get("version") != 1 or record.get("timing_unit") != "seconds":
        raise ValueError("This tablature JSON version or time unit is not supported.")
    tempo = record.get("tempo_bpm")
    if not isinstance(tempo, (int, float)) or not isfinite(tempo) or not 30.0 <= tempo <= 300.0:
        raise ValueError("Tablature JSON tempo must be between 30 and 300 BPM.")
    raw_events = record.get("events")
    if not isinstance(raw_events, list) or not raw_events:
        raise ValueError("Tablature JSON needs at least one note event.")
    notes: list[ImportedNote] = []
    for raw in raw_events:
        try:
            event = TablatureEvent.from_record(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid tablature event: {exc}") from exc
        notes.append(ImportedNote(
            event_id=event.event_id,
            midi_pitch=event.midi_pitch,
            start_beats=event.start_seconds * tempo / 60.0,
            end_beats=event.end_seconds * tempo / 60.0,
            voice_id=event.voice_id or "Tabulatur",
            confidence=event.confidence,
            string=event.string,
            physical_finger=event.physical_finger,
            hand_position=event.hand_position,
            velocity=event.velocity,
            pitch_source=event.pitch_source,
            timing_source=event.timing_source,
            fingering_source=event.fingering_source,
        ))
    if len({note.event_id for note in notes}) != len(notes):
        raise ValueError("Tablature event IDs must be unique.")
    notes.sort(key=lambda note: (note.start_beats, note.end_beats, note.voice_id, note.event_id))
    title = record.get("title")
    if not isinstance(title, str) or not title.strip():
        title = source.stem
    return ImportedScore(title, source, float(tempo), tuple(notes))
