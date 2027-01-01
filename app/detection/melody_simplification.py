"""Conservative, deterministic cleanup for a single melody candidate."""

from __future__ import annotations

from dataclasses import replace

from app.detection.models import DetectedNote
from app.detection.tempo_detection import suggest_rhythmic_value


def extract_core_melody(
    notes: tuple[DetectedNote, ...],
    tempo_bpm: float | None,
    *,
    fragment_seconds: float = 0.075,
    merge_gap_seconds: float = 0.045,
) -> tuple[DetectedNote, ...]:
    """Remove obvious short pitch-tracker flicker without inventing notes.

    The cleanup only joins same-pitch splits and removes a very short, weak
    excursion between two instances of the same pitch. Real passing notes and
    octave changes are otherwise retained for the user to judge in the editor.
    """
    ordered = tuple(sorted(notes, key=lambda note: (note.start_seconds, note.end_seconds)))
    if not ordered:
        return ()

    cleaned: list[DetectedNote] = []
    index = 0
    while index < len(ordered):
        current = ordered[index]

        # A low-confidence, brief pitch blip between matching notes is a common
        # monophonic tracker error on polyphonic material.
        if index + 2 < len(ordered):
            middle = ordered[index + 1]
            following = ordered[index + 2]
            same_pitch_bridge = (
                current.midi_note == following.midi_note
                and middle.duration_seconds <= 0.14
                and middle.confidence < 0.55
                and current.confidence >= middle.confidence
                and following.confidence >= middle.confidence
                and middle.start_seconds - current.end_seconds <= 0.10
                and following.start_seconds - middle.end_seconds <= 0.10
            )
            if same_pitch_bridge:
                cleaned.append(_join_notes(current, following, tempo_bpm))
                index += 3
                continue

        if cleaned:
            previous = cleaned[-1]
            gap = current.start_seconds - previous.end_seconds
            split_same_pitch = (
                current.midi_note == previous.midi_note
                and -1e-7 <= gap <= merge_gap_seconds
                and (
                    min(current.duration_seconds, previous.duration_seconds) < 0.12
                    or min(current.confidence, previous.confidence) < 0.5
                )
            )
            if split_same_pitch:
                cleaned[-1] = _join_notes(previous, current, tempo_bpm)
                index += 1
                continue

        # Remove only an isolated fragment shorter than the editor's minimum
        # note length when its tracker confidence is also very low.
        if current.duration_seconds < fragment_seconds and current.confidence < 0.42:
            index += 1
            continue

        cleaned.append(current)
        index += 1

    # Keep events valid for the monophonic sequence model. Candidate paths are
    # normally non-overlapping; this is a guard for edge cases after merging.
    result: list[DetectedNote] = []
    for note in cleaned:
        if result and note.start_seconds < result[-1].end_seconds:
            if note.midi_note == result[-1].midi_note:
                result[-1] = _join_notes(result[-1], note, tempo_bpm)
                continue
            note = replace(note, start_seconds=result[-1].end_seconds)
        if note.end_seconds > note.start_seconds:
            result.append(note)
    return tuple(result)


def _join_notes(first: DetectedNote, last: DetectedNote, tempo_bpm: float | None) -> DetectedNote:
    first_duration = first.duration_seconds
    last_duration = last.duration_seconds
    duration = max(1e-6, first_duration + last_duration)
    confidence = (first.confidence * first_duration + last.confidence * last_duration) / duration
    end = max(first.end_seconds, last.end_seconds)
    rhythmic_value, rhythm_confidence = suggest_rhythmic_value(end - first.start_seconds, tempo_bpm)
    return replace(
        first,
        end_seconds=end,
        confidence=min(1.0, confidence),
        rhythmic_value=rhythmic_value,
        rhythm_confidence=rhythm_confidence,
    )
