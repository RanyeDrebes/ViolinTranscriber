"""Keep user-edited melody notes intact when applying model suggestions."""

from __future__ import annotations

from dataclasses import replace
from typing import Mapping

from app.models.note_sequence import MIN_NOTE_LENGTH_SECONDS, NoteEvent, NoteSequence


def preserve_manual_anchors(
    sequence: NoteSequence,
    accepted: Mapping[int, NoteEvent],
    *,
    minimum_duration_seconds: float = MIN_NOTE_LENGTH_SECONDS,
) -> tuple[tuple[int, NoteEvent], ...]:
    """Merge supported notes with untouched manual notes in original order.

    Model timing may cross a manually edited note. Only model-derived notes are
    trimmed around those anchors; a fragment too short to play is discarded.
    The input sequence already guarantees that manual anchors do not overlap.
    """
    minimum_duration_seconds = max(MIN_NOTE_LENGTH_SECONDS, minimum_duration_seconds)
    next_manual_start: list[float] = [sequence.duration_seconds] * len(sequence.events)
    upcoming = sequence.duration_seconds
    for index in range(len(sequence.events) - 1, -1, -1):
        next_manual_start[index] = upcoming
        if sequence.events[index].is_manual:
            upcoming = sequence.events[index].start_seconds

    kept: list[tuple[int, NoteEvent]] = []
    previous_end = 0.0
    for index, original in enumerate(sequence.events):
        if original.is_manual:
            kept.append((index, original))
            previous_end = original.end_seconds
            continue
        model_note = accepted.get(index)
        if model_note is None:
            continue
        start = max(0.0, previous_end, model_note.start_seconds)
        end = min(sequence.duration_seconds, next_manual_start[index], model_note.end_seconds)
        if end - start < minimum_duration_seconds:
            continue
        note = replace(model_note, start_seconds=start, end_seconds=end)
        kept.append((index, note))
        previous_end = end
    return tuple(kept)
