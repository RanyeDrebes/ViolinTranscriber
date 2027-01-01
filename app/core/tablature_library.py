"""Local tab tracks with immutable score sources and independent note edits."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import json
from math import isfinite
from pathlib import Path
from tempfile import NamedTemporaryFile
from uuid import uuid4

from app.arrangement.violin_fingering import MAX_POSITION
from app.notation.score_model import ScoreDocument, ScoreNote, ScoreSettings
from app.tablature.events import canonical_finger_for_legacy_grip


def _text(value: object) -> str:
    if not isinstance(value, str) or not value.strip() or "\0" in value:
        raise ValueError("Ungültige Kennung, Bezeichnung oder Audiodatei in der Tabulatur.")
    return value


def _read_note(record: object, note_id: str | None = None, source: ScoreNote | None = None) -> ScoreNote:
    if not isinstance(record, dict):
        raise ValueError("Ungültiger Noteneintrag in der Tabulatur.")
    data = {**vars(source), **record} if source else dict(record)
    if note_id is not None:
        data["note_id"] = note_id
    try:
        note = ScoreNote(**data)
        _text(note.note_id)
        if (
            type(note.midi_note) is not int or not 0 <= note.midi_note <= 127
            or not isfinite(note.start_beat) or not isfinite(note.end_beat)
            or not 0 <= note.start_beat < note.end_beat
            or note.string not in (None, "G", "D", "A", "E")
            or (note.finger is not None and (type(note.finger) is not int or not 0 <= note.finger <= 4))
            or (note.position is not None and (type(note.position) is not int or not 1 <= note.position <= MAX_POSITION))
        ):
            raise ValueError(f"Ungültige Tabulaturnote {note.note_id}.")
    except (TypeError, OverflowError) as exc:
        raise ValueError("Ungültige Notendaten in der Tabulatur.") from exc
    replacement = canonical_finger_for_legacy_grip(
        note.midi_note, note.string, note.finger, note.position,
    )
    return replace(note, finger=replacement) if replacement is not None else note


def _unassigned(notes: tuple[ScoreNote, ...]) -> int:
    return sum(note.string is None or note.finger is None for note in notes)


@dataclass
class TabTrack:
    track_id: str
    name: str
    source: ScoreDocument
    overrides: dict[str, ScoreNote] = field(default_factory=dict)
    removed: set[str] = field(default_factory=set)
    added: dict[str, ScoreNote] = field(default_factory=dict)
    selected_id: str | None = None

    @classmethod
    def create(cls, source: ScoreDocument, name: str | None = None) -> TabTrack:
        # Normalize legacy finger labels while creating a tab copy. The MIDI
        # pitch, timing and selected string stay untouched.
        notes = tuple(_read_note(vars(note)) for note in source.notes)
        if notes != source.notes:
            source = replace(
                source,
                notes=notes,
                unassigned_fingering_count=_unassigned(notes),
            )
        selected = source.notes[0].note_id if source.notes else None
        return cls(uuid4().hex, name or source.title, source, selected_id=selected)

    def matches_score(self, score: ScoreDocument) -> bool:
        return (
            self.source.source_path == score.source_path
            and self.source.settings == score.settings
            and self.source.notes == score.notes
        )

    def same_content(self, other: TabTrack) -> bool:
        """A project may move audio into its assets folder or change the selection."""
        return (
            self.name == other.name
            and self.source.settings == other.source.settings
            and self.source.notes == other.source.notes
            and self.overrides == other.overrides
            and self.added == other.added
            and self.removed == other.removed
        )

    def document(self) -> ScoreDocument:
        """Return the notes used for the tab, preview audio and Play-Along."""
        if not (self.overrides or self.removed or self.added) and self.name == self.source.title:
            return self.source
        visible = [
            self.overrides.get(note.note_id, note)
            for note in self.source.notes
            if note.note_id not in self.removed
        ]
        visible.extend(self.added.values())
        notes = tuple(sorted(visible, key=lambda note: note.start_beat))
        return replace(self.source, title=self.name, notes=notes, unassigned_fingering_count=_unassigned(notes))

    def edits_snapshot(self) -> dict[str, object]:
        def encode(notes: dict[str, ScoreNote]) -> dict[str, dict]:
            return {
                note_id: {
                    "midi_note": note.midi_note,
                    "start_beat": note.start_beat,
                    "end_beat": note.end_beat,
                    "string": note.string,
                    "finger": note.finger,
                    "position": note.position,
                    "pitch_source": note.pitch_source,
                    "timing_source": note.timing_source,
                    "fingering_source": note.fingering_source,
                }
                for note_id, note in notes.items()
            }

        return {
            "notes": encode(self.overrides),
            "removed_note_ids": sorted(self.removed),
            "added_notes": encode(self.added),
        }

    def restore_edits(self, payload: object) -> None:
        """Read both the original note-ID map and the later project wrapper."""
        if not isinstance(payload, dict):
            raise ValueError("Ungültige Tabulaturänderungen.")
        if not {"notes", "removed_note_ids", "added_notes"}.intersection(payload):
            payload = {"notes": payload}
        records = payload.get("notes", {})
        hidden = payload.get("removed_note_ids", [])
        extra = payload.get("added_notes", {})
        if not isinstance(records, dict) or not isinstance(hidden, list) or not isinstance(extra, dict):
            raise ValueError("Ungültige Tabulaturänderungen.")
        source = {note.note_id: note for note in self.source.notes}
        removed = {_text(key) for key in hidden}.intersection(source)
        overrides = {
            key: _read_note(record, key, source[key])
            for key, record in records.items()
            if key in source and key not in removed
        }
        if source.keys() & extra.keys():
            raise ValueError("Doppelte Notenkennung in der Tabulatur.")
        added = {key: _read_note(record, key) for key, record in extra.items()}
        self.overrides, self.removed, self.added = overrides, removed, added
        if self.selected_id not in added and (self.selected_id not in source or self.selected_id in removed):
            visible = self.document().notes
            self.selected_id = visible[0].note_id if visible else None

    def to_record(self) -> dict[str, object]:
        # Only the score page needs bar layout. Tabs render directly from timed notes.
        return {
            "track_id": self.track_id,
            "name": self.name,
            "source_path": str(self.source.source_path),
            "title": self.source.title,
            "settings": asdict(self.source.settings),
            "notes": [vars(note).copy() for note in self.source.notes],
            "edits": self.edits_snapshot(),
            "selected_id": self.selected_id,
        }

    @classmethod
    def from_record(cls, record: object) -> TabTrack:
        if not isinstance(record, dict) or not isinstance(record.get("notes"), list):
            raise ValueError("Ungültige Tabulaturspur.")
        try:
            settings = ScoreSettings(**record["settings"])
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError("Ungültige Einstellungen der Tabulaturspur.") from exc
        notes = tuple(_read_note(item) for item in record["notes"])
        if len({note.note_id for note in notes}) != len(notes):
            raise ValueError("Doppelte Notenkennung in der Tabulatur.")
        source = ScoreDocument(
            title=_text(record.get("title")),
            source_path=Path(_text(record.get("source_path"))),
            settings=settings,
            notes=notes,
            measures=(),
            unassigned_fingering_count=_unassigned(notes),
        )
        track = cls(_text(record.get("track_id")), _text(record.get("name")), source)
        if record.get("selected_id") is not None:
            track.selected_id = _text(record["selected_id"])
        track.restore_edits(record.get("edits", {}))
        return track


class TabLibrary:
    """Keep ordered tracks in one atomic JSON file, independent of open projects."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)

    def load(self) -> tuple[list[TabTrack], str | None]:
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return [], None
        if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("tracks"), list):
            raise ValueError("Unbekanntes Format der Tabulaturbibliothek.")
        tracks = [TabTrack.from_record(record) for record in data["tracks"]]
        ids = {track.track_id for track in tracks}
        if len(ids) != len(tracks):
            raise ValueError("Doppelte Spurkennung in der Tabulaturbibliothek.")
        active_id = data.get("active_id")
        if not isinstance(active_id, str) or active_id not in ids:
            active_id = tracks[0].track_id if tracks else None
        return tracks, active_id

    def save(self, tracks: list[TabTrack], active_id: str | None) -> None:
        if len({track.track_id for track in tracks}) != len(tracks):
            raise ValueError("Doppelte Spurkennung in der Tabulaturbibliothek.")
        data = {"version": 1, "active_id": active_id, "tracks": [track.to_record() for track in tracks]}
        try:
            encoded = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        except TypeError as exc:
            raise ValueError("Tabulaturdaten konnten nicht gespeichert werden.") from exc
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent, delete_on_close=False
        ) as temporary:
            temporary.write(encoded)
            temporary.close()
            Path(temporary.name).replace(self.path)
