"""Deterministic score layout from an edited melody and violin fingering."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import ceil, isfinite
from pathlib import Path
from typing import Mapping

from app.models.note_sequence import NoteSequence


@dataclass(frozen=True)
class ScoreSettings:
    tempo_bpm: float = 120.0
    time_numerator: int = 4
    time_denominator: int = 4
    key_fifths: int = 0
    key_mode: str = "major"
    grid_beats: float = 0.25
    include_legato_slurs: bool = False

    def __post_init__(self) -> None:
        if not isfinite(self.tempo_bpm) or not 30.0 <= self.tempo_bpm <= 300.0:
            raise ValueError("Das Tempo muss zwischen 30 und 300 BPM liegen.")
        if self.time_numerator < 1 or self.time_numerator > 16:
            raise ValueError("Der Zähler der Taktart muss zwischen 1 und 16 liegen.")
        if self.time_denominator not in (2, 4, 8, 16):
            raise ValueError("Der Nenner der Taktart muss 2, 4, 8 oder 16 sein.")
        if not -7 <= self.key_fifths <= 7:
            raise ValueError("Eine Tonart darf höchstens sieben Vorzeichen haben.")
        if self.key_mode not in ("major", "minor"):
            raise ValueError("Der Tonartmodus muss Dur oder Moll sein.")
        if self.grid_beats not in (0.125, 0.25, 0.5, 1.0):
            raise ValueError("Das Notationsraster muss Viertel, Achtel, Sechzehntel oder Zweiunddreißigstel sein.")

    @property
    def beats_per_measure(self) -> float:
        return self.time_numerator * 4.0 / self.time_denominator


def key_description(key_fifths: int, mode: str) -> str:
    major = {
        -7: "Ces", -6: "Ges", -5: "Des", -4: "As", -3: "Es", -2: "B", -1: "F",
        0: "C", 1: "G", 2: "D", 3: "A", 4: "E", 5: "H", 6: "Fis", 7: "Cis",
    }
    minor = {
        -7: "As", -6: "Es", -5: "B", -4: "F", -3: "C", -2: "G", -1: "D",
        0: "A", 1: "E", 2: "H", 3: "Fis", 4: "Cis", 5: "Gis", 6: "Dis", 7: "Ais",
    }
    return f"{(minor if mode == 'minor' else major)[key_fifths]} {'Moll' if mode == 'minor' else 'Dur'}"


def key_alteration(step: str, key_fifths: int) -> int:
    if key_fifths > 0:
        order = ("F", "C", "G", "D", "A", "E", "B")
        return 1 if step in order[:key_fifths] else 0
    if key_fifths < 0:
        order = ("B", "E", "A", "D", "G", "C", "F")
        return -1 if step in order[: -key_fifths] else 0
    return 0


@dataclass(frozen=True)
class ScoreNote:
    note_id: str
    midi_note: int
    start_beat: float
    end_beat: float
    string: str | None = None
    finger: int | None = None
    position: int | None = None
    slur_start: bool = False
    slur_stop: bool = False
    confidence: float | None = None
    pitch_source: str = "imported"
    timing_source: str = "imported"
    fingering_source: str = "unassigned"
    voice_id: str | None = None
    velocity: int | None = None

    def __post_init__(self) -> None:
        if self.finger is not None and (type(self.finger) is not int or self.finger not in range(5)):
            raise ValueError("A violin's physical finger number must be 0 to 4, or unassigned.")


@dataclass(frozen=True)
class MeasureEvent:
    """One note or rest, with beat offsets relative to the containing bar."""

    start_beat: float
    end_beat: float
    midi_note: int | None = None
    note_id: str | None = None
    string: str | None = None
    finger: int | None = None
    position: int | None = None
    tie_start: bool = False
    tie_stop: bool = False
    slur_start: bool = False
    slur_stop: bool = False

    @property
    def duration_beats(self) -> float:
        return self.end_beat - self.start_beat


@dataclass(frozen=True)
class ScoreMeasure:
    number: int
    events: tuple[MeasureEvent, ...]


@dataclass(frozen=True)
class ScoreDocument:
    title: str
    source_path: Path
    settings: ScoreSettings
    notes: tuple[ScoreNote, ...]
    measures: tuple[ScoreMeasure, ...]
    unassigned_fingering_count: int = 0


def build_score_document(
    sequence: NoteSequence,
    settings: ScoreSettings,
    fingerings: Mapping[str, tuple[str, int] | tuple[str, int, int]] | None = None,
) -> ScoreDocument:
    """Map audio seconds to a quantized score beat grid and split bars/ties."""
    fingerings = fingerings or {}
    seconds_per_beat = 60.0 / settings.tempo_bpm
    score_notes: list[ScoreNote] = []
    previous_end = 0.0
    for event in sequence.events:
        raw_start = event.start_seconds / seconds_per_beat
        raw_end = event.end_seconds / seconds_per_beat
        start = max(previous_end, round(raw_start / settings.grid_beats) * settings.grid_beats)
        end = max(start + settings.grid_beats, round(raw_end / settings.grid_beats) * settings.grid_beats)
        fingering = fingerings.get(event.note_id)
        if fingering is None:
            string, finger, position = None, None, None
        elif len(fingering) == 2:
            string, finger = fingering
            position = 1
        else:
            string, finger, position = fingering
        score_notes.append(
            ScoreNote(
                note_id=event.note_id,
                midi_note=event.midi_note,
                start_beat=start,
                end_beat=end,
                string=string,
                finger=finger,
                position=position,
                confidence=event.confidence,
                pitch_source="manual" if event.is_manual else "detected",
                timing_source="manual" if event.is_manual else "detected",
                fingering_source="inferred" if fingering is not None else "unassigned",
                voice_id="melody",
            )
        )
        previous_end = end

    if settings.include_legato_slurs and len(score_notes) > 1:
        slur_starts: set[int] = set()
        slur_stops: set[int] = set()
        active_start: int | None = None
        maximum_gap = settings.grid_beats * 0.25
        for index in range(len(score_notes) - 1):
            connected = score_notes[index + 1].start_beat - score_notes[index].end_beat <= maximum_gap + 1e-8
            if connected:
                if active_start is None:
                    active_start = index
            elif active_start is not None:
                slur_starts.add(active_start)
                slur_stops.add(index)
                active_start = None
        if active_start is not None:
            slur_starts.add(active_start)
            slur_stops.add(len(score_notes) - 1)
        score_notes = [
            replace(note, slur_start=index in slur_starts, slur_stop=index in slur_stops)
            for index, note in enumerate(score_notes)
        ]

    beats_per_measure = settings.beats_per_measure
    measure_pieces: dict[int, list[MeasureEvent]] = {}
    for note in score_notes:
        cursor = note.start_beat
        while cursor < note.end_beat - 1e-9:
            measure_index = max(0, int(cursor // beats_per_measure))
            measure_end = (measure_index + 1) * beats_per_measure
            piece_end = min(note.end_beat, measure_end)
            measure_pieces.setdefault(measure_index, []).append(
                MeasureEvent(
                    start_beat=cursor - measure_index * beats_per_measure,
                    end_beat=piece_end - measure_index * beats_per_measure,
                    midi_note=note.midi_note,
                    note_id=note.note_id,
                    string=note.string,
                    finger=note.finger,
                    position=note.position,
                    tie_start=piece_end < note.end_beat - 1e-9,
                    tie_stop=cursor > note.start_beat + 1e-9,
                    slur_start=note.slur_start and cursor <= note.start_beat + 1e-9,
                    slur_stop=note.slur_stop and piece_end >= note.end_beat - 1e-9,
                )
            )
            cursor = piece_end

    if not score_notes:
        measure_pieces[0] = []
        last_measure_index = 0
    else:
        last_measure_index = max(0, int((score_notes[-1].end_beat - 1e-9) // beats_per_measure))
        if score_notes[-1].end_beat % beats_per_measure < 1e-9 and score_notes[-1].end_beat > 0:
            last_measure_index = max(0, last_measure_index - 1)

    measures: list[ScoreMeasure] = []
    for measure_index in range(last_measure_index + 1):
        pieces = sorted(measure_pieces.get(measure_index, ()), key=lambda item: item.start_beat)
        complete: list[MeasureEvent] = []
        cursor = 0.0
        for piece in pieces:
            if piece.start_beat > cursor + 1e-7:
                complete.append(MeasureEvent(cursor, piece.start_beat))
            if piece.start_beat < cursor - 1e-7:
                raise ValueError("Quantisierte Noten überlappen sich. Wähle ein feineres Notationsraster.")
            complete.append(piece)
            cursor = piece.end_beat
        if measure_index < last_measure_index and cursor < beats_per_measure - 1e-7:
            complete.append(MeasureEvent(cursor, beats_per_measure))
        elif not complete:
            complete.append(MeasureEvent(0.0, beats_per_measure))
        measures.append(ScoreMeasure(measure_index + 1, tuple(complete)))

    assigned = sum(note.string is not None and note.finger is not None for note in score_notes)
    return ScoreDocument(
        title=sequence.source_path.stem,
        source_path=sequence.source_path,
        settings=settings,
        notes=tuple(score_notes),
        measures=tuple(measures),
        unassigned_fingering_count=len(score_notes) - assigned,
    )


def spell_midi_note(midi_note: int, key_fifths: int) -> tuple[str, int, int]:
    """Return MusicXML pitch step, alteration, and octave with key-aware spelling."""
    sharp_names = (("C", 0), ("C", 1), ("D", 0), ("D", 1), ("E", 0), ("F", 0), ("F", 1), ("G", 0), ("G", 1), ("A", 0), ("A", 1), ("B", 0))
    flat_names = (("C", 0), ("D", -1), ("D", 0), ("E", -1), ("E", 0), ("F", 0), ("G", -1), ("G", 0), ("A", -1), ("A", 0), ("B", -1), ("B", 0))
    step, alter = (flat_names if key_fifths < 0 else sharp_names)[midi_note % 12]
    return step, alter, midi_note // 12 - 1


def decompose_duration(duration_beats: float, grid_beats: float) -> tuple[float, ...]:
    """Split a quantized duration into standard, optionally dotted note values."""
    remaining = max(grid_beats, round(duration_beats / grid_beats) * grid_beats)
    values = (4.0, 3.0, 2.0, 1.5, 1.0, 0.75, 0.5, 0.375, 0.25, 0.1875, 0.125, 0.09375, 0.0625)
    usable = [value for value in values if abs(value / grid_beats - round(value / grid_beats)) < 1e-8]
    result: list[float] = []
    while remaining > 1e-8:
        choice = next((value for value in usable if value <= remaining + 1e-8), usable[-1])
        result.append(choice)
        remaining = max(0.0, remaining - choice)
    return tuple(result)


def duration_type(duration_beats: float) -> tuple[str, int]:
    """Return MusicXML note type and dot count for a standard beat duration."""
    values = (
        (4.0, "whole", 0),
        (3.0, "half", 1),
        (2.0, "half", 0),
        (1.5, "quarter", 1),
        (1.0, "quarter", 0),
        (0.75, "eighth", 1),
        (0.5, "eighth", 0),
        (0.375, "16th", 1),
        (0.25, "16th", 0),
        (0.1875, "32nd", 1),
        (0.125, "32nd", 0),
        (0.09375, "64th", 1),
        (0.0625, "64th", 0),
    )
    return next((kind, dots) for value, kind, dots in values if abs(value - duration_beats) < 1e-7)
