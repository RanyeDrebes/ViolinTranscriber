"""Editable, widget-independent note sequence used by the piano-roll editor."""

from __future__ import annotations

from dataclasses import dataclass, replace
from math import isfinite
from pathlib import Path
from uuid import uuid4

from app.detection.models import MelodyCandidate


MIN_NOTE_LENGTH_SECONDS = 0.04
MAX_MIDI_NOTE = 127


@dataclass(frozen=True)
class NoteEvent:
    note_id: str
    midi_note: int
    start_seconds: float
    end_seconds: float
    confidence: float = 0.0
    is_manual: bool = False
    rhythmic_value: str = "—"
    rhythm_confidence: float = 0.0

    def __post_init__(self) -> None:
        if not self.note_id:
            raise ValueError("Jede Note braucht eine stabile Kennung.")
        if not 0 <= self.midi_note <= MAX_MIDI_NOTE:
            raise ValueError("Die MIDI-Tonhöhe muss zwischen 0 und 127 liegen.")
        if (
            not isfinite(self.start_seconds)
            or not isfinite(self.end_seconds)
            or self.start_seconds < 0
            or self.end_seconds <= self.start_seconds
        ):
            raise ValueError("Eine Note braucht eine positive Länge und einen Start ab 0.")
        if self.end_seconds - self.start_seconds < MIN_NOTE_LENGTH_SECONDS:
            raise ValueError("Eine Note muss mindestens 40 ms lang sein.")
        if not isfinite(self.confidence) or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("Notensicherheit muss zwischen 0 und 1 liegen.")
        if not isfinite(self.rhythm_confidence) or not 0.0 <= self.rhythm_confidence <= 1.0:
            raise ValueError("Rhythmussicherheit muss zwischen 0 und 1 liegen.")

    @classmethod
    def create(
        cls,
        midi_note: int,
        start_seconds: float,
        end_seconds: float,
        *,
        confidence: float = 0.0,
        is_manual: bool = False,
        rhythmic_value: str = "—",
        rhythm_confidence: float = 0.0,
    ) -> NoteEvent:
        return cls(
            note_id=uuid4().hex,
            midi_note=midi_note,
            start_seconds=float(start_seconds),
            end_seconds=float(end_seconds),
            confidence=float(confidence),
            is_manual=is_manual,
            rhythmic_value=rhythmic_value,
            rhythm_confidence=float(rhythm_confidence),
        )

    @property
    def duration_seconds(self) -> float:
        return self.end_seconds - self.start_seconds

    @property
    def note_name(self) -> str:
        names = ("C", "Cis", "D", "Dis", "E", "F", "Fis", "G", "Gis", "A", "B", "H")
        return f"{names[self.midi_note % 12]}{self.midi_note // 12 - 1}"


@dataclass(frozen=True)
class NoteSequence:
    source_path: Path
    sample_rate: int
    duration_seconds: float
    events: tuple[NoteEvent, ...]
    revision: int = 0

    def __post_init__(self) -> None:
        source = Path(self.source_path).expanduser().resolve()
        object.__setattr__(self, "source_path", source)
        if self.sample_rate <= 0:
            raise ValueError("Die Sample-Rate muss größer als 0 sein.")
        if not isfinite(self.duration_seconds) or self.duration_seconds <= 0:
            raise ValueError("Die Audiolänge muss größer als 0 sein.")
        if self.revision < 0:
            raise ValueError("Die Revisionsnummer darf nicht negativ sein.")
        ordered = tuple(sorted(self.events, key=lambda event: (event.start_seconds, event.end_seconds)))
        if ordered != self.events:
            object.__setattr__(self, "events", ordered)
        if len({event.note_id for event in ordered}) != len(ordered):
            raise ValueError("Notenkennungen müssen eindeutig sein.")
        previous_end = 0.0
        for event in ordered:
            if event.end_seconds > self.duration_seconds + 1e-9:
                raise ValueError("Eine Note liegt hinter dem Ende der Audiodatei.")
            if event.start_seconds < previous_end - 1e-7:
                raise ValueError("Noten dürfen sich in einer Melodielinie nicht überlappen.")
            previous_end = event.end_seconds

    @classmethod
    def from_candidate(
        cls,
        source_path: str | Path,
        sample_rate: int,
        duration_seconds: float,
        candidate: MelodyCandidate,
    ) -> NoteSequence:
        events: list[NoteEvent] = []
        previous_end = 0.0
        for note in sorted(candidate.notes, key=lambda item: item.start_seconds):
            start = max(previous_end, note.start_seconds)
            end = min(duration_seconds, note.end_seconds)
            if end - start < MIN_NOTE_LENGTH_SECONDS:
                continue
            events.append(
                NoteEvent.create(
                    note.midi_note,
                    start,
                    end,
                    confidence=note.confidence,
                    rhythmic_value=note.rhythmic_value,
                    rhythm_confidence=note.rhythm_confidence,
                )
            )
            previous_end = end
        return cls(Path(source_path), sample_rate, duration_seconds, tuple(events))

    def get(self, note_id: str) -> NoteEvent:
        for event in self.events:
            if event.note_id == note_id:
                return event
        raise KeyError(f"Note nicht gefunden: {note_id}")

    def _updated(self, events: tuple[NoteEvent, ...]) -> NoteSequence:
        return replace(
            self,
            events=tuple(sorted(events, key=lambda event: event.start_seconds)),
            revision=self.revision + 1,
        )

    def add_note(self, midi_note: int, start_seconds: float, duration_seconds: float) -> NoteSequence:
        start = max(0.0, float(start_seconds))
        end = min(self.duration_seconds, start + float(duration_seconds))
        if end - start < MIN_NOTE_LENGTH_SECONDS:
            raise ValueError("Am Audiende ist nicht genug Platz für eine Note.")
        event = NoteEvent.create(midi_note, start, end, is_manual=True)
        delta = event.duration_seconds
        shifted = tuple(
            replace(
                existing,
                start_seconds=round(existing.start_seconds + delta, 9),
                end_seconds=round(existing.end_seconds + delta, 9),
            )
            if existing.start_seconds >= start - 1e-9 else existing
            for existing in self.events
        )
        return self._updated((*shifted, event))

    def paste_events(
        self,
        copied_events: tuple[NoteEvent, ...],
        start_seconds: float,
    ) -> NoteSequence:
        """Paste a copied note group, preserving spacing and duration."""
        if not copied_events:
            return self
        if not isfinite(start_seconds) or start_seconds < 0:
            raise ValueError("Der Einfügezeitpunkt muss ab 0 Sekunden liegen.")
        anchor = min(event.start_seconds for event in copied_events)
        shift = float(start_seconds) - anchor
        inserted_span = max(event.end_seconds for event in copied_events) - anchor
        pasted = tuple(
            replace(
                event,
                note_id=uuid4().hex,
                start_seconds=round(event.start_seconds + shift, 9),
                end_seconds=round(event.end_seconds + shift, 9),
                is_manual=True,
                rhythmic_value="—",
                rhythm_confidence=0.0,
            )
            for event in copied_events
        )
        shifted = tuple(
            replace(
                event,
                start_seconds=round(event.start_seconds + inserted_span, 9),
                end_seconds=round(event.end_seconds + inserted_span, 9),
            )
            if event.start_seconds >= start_seconds - 1e-9 else event
            for event in self.events
        )
        return self._updated((*shifted, *pasted))

    def update_note(
        self,
        note_id: str,
        *,
        midi_note: int | None = None,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
        ripple: bool = True,
    ) -> NoteSequence:
        current = self.get(note_id)
        updated = replace(
            current,
            midi_note=current.midi_note if midi_note is None else int(midi_note),
            start_seconds=current.start_seconds if start_seconds is None else float(start_seconds),
            end_seconds=current.end_seconds if end_seconds is None else float(end_seconds),
            is_manual=True,
            rhythmic_value="—",
            rhythm_confidence=0.0,
        )
        duration_extension = updated.duration_seconds - current.duration_seconds
        should_ripple = (
            ripple
            and abs(updated.start_seconds - current.start_seconds) < 1e-9
            and duration_extension > 1e-9
        )
        delta = duration_extension if should_ripple else 0.0
        revised = tuple(
            updated if event.note_id == note_id else replace(
                event,
                start_seconds=round(event.start_seconds + delta, 9),
                end_seconds=round(event.end_seconds + delta, 9),
            ) if should_ripple and event.start_seconds >= current.end_seconds - 1e-9 else event
            for event in self.events
        )
        return self._updated(revised)

    def move_note(self, note_id: str, delta_seconds: float, semitones: int = 0) -> NoteSequence:
        event = self.get(note_id)
        start = min(max(0.0, event.start_seconds + delta_seconds), self.duration_seconds - event.duration_seconds)
        return self.update_note(
            note_id,
            midi_note=event.midi_note + int(semitones),
            start_seconds=start,
            end_seconds=start + event.duration_seconds,
            ripple=False,
        )

    def resize_note(
        self,
        note_id: str,
        *,
        start_seconds: float | None = None,
        end_seconds: float | None = None,
    ) -> NoteSequence:
        return self.update_note(note_id, start_seconds=start_seconds, end_seconds=end_seconds)

    def transpose_notes(self, note_ids: tuple[str, ...] | set[str], semitones: int) -> NoteSequence:
        requested = set(note_ids)
        if not requested:
            return self
        known = {event.note_id for event in self.events}
        missing = requested - known
        if missing:
            raise KeyError(f"Note nicht gefunden: {next(iter(missing))}")
        updated = tuple(
            replace(
                event,
                midi_note=event.midi_note + int(semitones),
                is_manual=True,
                rhythmic_value="—",
                rhythm_confidence=0.0,
            )
            if event.note_id in requested
            else event
            for event in self.events
        )
        return self._updated(updated)

    def quantize_notes(self, note_ids: tuple[str, ...] | set[str], grid_seconds: float) -> NoteSequence:
        requested = set(note_ids)
        if not requested:
            return self
        if not isfinite(grid_seconds) or grid_seconds <= 0:
            raise ValueError("Das Raster muss größer als 0 sein.")
        known = {event.note_id for event in self.events}
        missing = requested - known
        if missing:
            raise KeyError(f"Note nicht gefunden: {next(iter(missing))}")
        updated: list[NoteEvent] = []
        for event in self.events:
            if event.note_id not in requested:
                updated.append(event)
                continue
            start = round(event.start_seconds / grid_seconds) * grid_seconds
            end = round(event.end_seconds / grid_seconds) * grid_seconds
            start = max(0.0, min(start, self.duration_seconds - MIN_NOTE_LENGTH_SECONDS))
            end = max(start + MIN_NOTE_LENGTH_SECONDS, min(end, self.duration_seconds))
            updated.append(
                replace(
                    event,
                    start_seconds=start,
                    end_seconds=end,
                    is_manual=True,
                    rhythmic_value="—",
                    rhythm_confidence=0.0,
                )
            )
        return self._updated(tuple(updated))

    def legato_note(self, note_id: str) -> NoteSequence:
        index = next((index for index, event in enumerate(self.events) if event.note_id == note_id), None)
        if index is None:
            raise KeyError(f"Note nicht gefunden: {note_id}")
        event = self.events[index]
        end = self.events[index + 1].start_seconds if index + 1 < len(self.events) else self.duration_seconds
        return self.update_note(note_id, end_seconds=end, ripple=False)

    def delete_notes(self, note_ids: tuple[str, ...] | set[str]) -> NoteSequence:
        requested = set(note_ids)
        if not requested:
            return self
        known = {event.note_id for event in self.events}
        missing = requested - known
        if missing:
            raise KeyError(f"Note nicht gefunden: {next(iter(missing))}")
        return self._updated(tuple(event for event in self.events if event.note_id not in requested))

    def split_note(self, note_id: str, split_seconds: float) -> NoteSequence:
        event = self.get(note_id)
        split_at = float(split_seconds)
        if (
            split_at - event.start_seconds < MIN_NOTE_LENGTH_SECONDS
            or event.end_seconds - split_at < MIN_NOTE_LENGTH_SECONDS
        ):
            raise ValueError("Der Teilungspunkt muss mindestens 40 ms von beiden Notenenden entfernt sein.")
        left = replace(event, end_seconds=split_at, is_manual=True, rhythmic_value="—", rhythm_confidence=0.0)
        right = NoteEvent.create(
            event.midi_note,
            split_at,
            event.end_seconds,
            confidence=event.confidence,
            is_manual=True,
        )
        return self._updated(tuple(item for item in self.events if item.note_id != note_id) + (left, right))

    def merge_notes(self, note_ids: tuple[str, ...] | set[str]) -> NoteSequence:
        requested = set(note_ids)
        if len(requested) < 2:
            raise ValueError("Wähle mindestens zwei benachbarte Noten aus.")
        indexes = [index for index, event in enumerate(self.events) if event.note_id in requested]
        if len(indexes) != len(requested) or indexes != list(range(indexes[0], indexes[-1] + 1)):
            raise ValueError("Zum Zusammenführen müssen die ausgewählten Noten direkt nebeneinander liegen.")
        selected = self.events[indexes[0] : indexes[-1] + 1]
        if any(event.midi_note != selected[0].midi_note for event in selected[1:]):
            raise ValueError("Zum Zusammenführen müssen alle Noten dieselbe Tonhöhe haben.")
        if any(right.start_seconds - left.end_seconds > 0.15 for left, right in zip(selected, selected[1:])):
            raise ValueError("Zwischen den ausgewählten Noten liegt eine zu lange Pause.")
        merged = replace(
            selected[0],
            end_seconds=selected[-1].end_seconds,
            confidence=sum(event.confidence for event in selected) / len(selected),
            is_manual=True,
            rhythmic_value="—",
            rhythm_confidence=0.0,
        )
        return self._updated(
            tuple(event for event in self.events if event.note_id not in requested) + (merged,)
        )
