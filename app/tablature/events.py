"""Serializable performance events derived from score notes and fingering data."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import isfinite
from typing import Any, Mapping

from app.arrangement.violin_fingering import POSITION_SHIFTS, VIOLIN_STRINGS
from app.notation.score_model import ScoreDocument


_PITCH_NAMES = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
_FIRST_POSITION_SYMBOLS = {
    0: ("0", "open"),
    1: ("L1", "low"),
    2: ("1", "standard"),
    3: ("L2", "low"),
    4: ("2", "standard"),
    5: ("3", "standard"),
    6: ("H3", "high"),
    7: ("4", "standard"),
    8: ("H4", "high"),
    9: ("5", "standard"),
    10: ("6", "standard"),
    11: ("H6", "high"),
    12: ("7", "standard"),
}
_OPEN_MIDI = dict(VIOLIN_STRINGS)
FINGER_PLACEMENT_OFFSETS = {
    0: {"open": 0},
    1: {"low": 1, "normal": 2},
    2: {"low": 3, "normal": 4},
    3: {"normal": 5, "high": 6},
    4: {"normal": 7, "high": 8},
}
_LEGACY_NON_CHART_OFFSETS = {1: 3, 2: 5, 3: 4, 4: 6}


def canonical_finger_for_legacy_grip(
    midi_pitch: int,
    string: str | None,
    physical_finger: int | None,
    hand_position: int | None,
    *,
    tuning: ViolinTuning | None = None,
) -> int | None:
    """Map obsolete H1/H2/L3/L4 to a chart grip without changing pitch.

    The string and hand position stay fixed. Other mismatched grips are left
    unassigned for review rather than silently changing the selected note.
    """
    strings = tuning.open_midi if tuning else _OPEN_MIDI
    position = 1 if hand_position is None else hand_position
    if (
        string not in strings
        or type(midi_pitch) is not int
        or type(physical_finger) is not int
        or physical_finger not in _LEGACY_NON_CHART_OFFSETS
        or type(position) is not int
        or not 1 <= position <= len(POSITION_SHIFTS)
    ):
        return None
    local_offset = midi_pitch - strings[string] - POSITION_SHIFTS[position - 1]
    if local_offset != _LEGACY_NON_CHART_OFFSETS[physical_finger]:
        return None
    return next(
        (
            finger for finger, placements in FINGER_PLACEMENT_OFFSETS.items()
            if local_offset in placements.values()
        ),
        None,
    )


def infer_finger_placement(
    midi_pitch: int,
    string: str | None,
    physical_finger: int | None,
    hand_position: int | None,
    *,
    tuning: ViolinTuning | None = None,
) -> str | None:
    """Infer low/normal/high placement from the exact selected grip and pitch."""
    strings = tuning.open_midi if tuning else _OPEN_MIDI
    if (
        string not in strings
        or type(physical_finger) is not int
        or physical_finger not in range(5)
    ):
        return None
    if physical_finger == 0:
        return "open" if midi_pitch == strings[string] else None
    position = 1 if hand_position is None else hand_position
    if type(position) is not int or not 1 <= position <= len(POSITION_SHIFTS):
        return None
    local_offset = (
        midi_pitch - strings[string] - POSITION_SHIFTS[position - 1]
    )
    return next(
        (
            placement
            for placement, offset in FINGER_PLACEMENT_OFFSETS[physical_finger].items()
            if offset == local_offset
        ),
        None,
    )


def compact_finger_symbol(physical_finger: int | None, placement: str | None = None) -> str:
    """Return a valid physical-finger label; unknown or obsolete grips show ?."""
    if type(physical_finger) is not int or physical_finger not in range(5):
        return "?"
    if physical_finger == 0:
        return "0" if placement in (None, "open") else "?"
    if placement not in FINGER_PLACEMENT_OFFSETS[physical_finger]:
        return "?"
    prefix = {"low": "L", "high": "H"}.get(placement, "")
    return f"{prefix}{physical_finger}"


def finger_symbol_for_grip(
    midi_pitch: int,
    string: str | None,
    physical_finger: int | None,
    hand_position: int | None,
    *,
    tuning: ViolinTuning | None = None,
) -> str:
    placement = infer_finger_placement(
        midi_pitch, string, physical_finger, hand_position, tuning=tuning,
    )
    # Older saved tabs represented these same pitches as H1, H2, L3 or L4.
    # Show the valid physical finger and placement while preserving the pitch.
    if placement is None:
        replacement = canonical_finger_for_legacy_grip(
            midi_pitch, string, physical_finger, hand_position, tuning=tuning,
        )
        if replacement is not None:
            placement = infer_finger_placement(
                midi_pitch, string, replacement, hand_position, tuning=tuning,
            )
            return compact_finger_symbol(replacement, placement)
    return compact_finger_symbol(physical_finger, placement)


@dataclass(frozen=True)
class ViolinTuning:
    """Open-string MIDI values derived from A4 and equal temperament."""

    reference_a4_hz: float = 440.0
    string_offsets: tuple[tuple[str, int], ...] = (("G", -14), ("D", -7), ("A", 0), ("E", 7))

    def __post_init__(self) -> None:
        if not isfinite(self.reference_a4_hz) or self.reference_a4_hz <= 0:
            raise ValueError("A4 tuning reference must be a positive finite frequency.")
        if tuple(name for name, _ in self.string_offsets) != ("G", "D", "A", "E"):
            raise ValueError("Violin tuning must define strings G, D, A, E in that order.")
        if any(type(offset) is not int for _, offset in self.string_offsets):
            raise ValueError("String tuning offsets must be integers.")
        pitches = tuple(69 + offset for _, offset in self.string_offsets)
        if any(not 0 <= pitch <= 127 for pitch in pitches) or tuple(sorted(pitches)) != pitches:
            raise ValueError("Violin open-string MIDI pitches must be ascending and in range 0–127.")

    @property
    def open_midi(self) -> dict[str, int]:
        a4_midi = 69
        return {name: a4_midi + offset for name, offset in self.string_offsets}

    @property
    def open_frequencies(self) -> dict[str, float]:
        return {
            name: self.reference_a4_hz * 2.0 ** (offset / 12.0)
            for name, offset in self.string_offsets
        }

    def midi_to_frequency(self, midi_pitch: float) -> float:
        if not isfinite(midi_pitch):
            raise ValueError("MIDI pitch must be finite.")
        return self.reference_a4_hz * 2.0 ** ((midi_pitch - 69.0) / 12.0)

    def frequency_to_midi(self, frequency_hz: float) -> float:
        if not isfinite(frequency_hz) or frequency_hz <= 0:
            raise ValueError("Frequency must be a positive finite value.")
        from math import log2

        return 69.0 + 12.0 * log2(frequency_hz / self.reference_a4_hz)


def midi_pitch_name(midi_pitch: int) -> str:
    if type(midi_pitch) is not int or not 0 <= midi_pitch <= 127:
        raise ValueError("MIDI pitch must be an integer from 0 to 127.")
    return f"{_PITCH_NAMES[midi_pitch % 12]}{midi_pitch // 12 - 1}"


def position_for_offset(semitone_offset: int) -> tuple[str, str]:
    """Return the chart's fingerboard label and placement class.

    The label is deliberately not a physical-finger number. The physical finger
    and hand position are selected separately by the fingering engine.
    """
    if type(semitone_offset) is not int or semitone_offset < 0:
        raise ValueError("A string semitone offset must be a non-negative integer.")
    if semitone_offset in _FIRST_POSITION_SYMBOLS:
        return _FIRST_POSITION_SYMBOLS[semitone_offset]
    return f"+{semitone_offset}", "extended"


@dataclass(frozen=True)
class TablatureEvent:
    event_id: str
    midi_pitch: int
    note_name: str
    octave: int
    string: str | None
    physical_finger: int | None
    tab_position: str | None
    semitone_offset: int | None
    hand_position: int | None
    start_seconds: float
    end_seconds: float
    duration_seconds: float
    confidence: float | None = None
    pitch_source: str = "imported"
    timing_source: str = "imported"
    fingering_source: str = "unassigned"
    voice_id: str | None = None
    velocity: int | None = None
    articulation: str | None = None
    bow_direction: str | None = None
    slur_id: str | None = None
    dynamic: str | None = None
    finger_placement: str | None = None

    def __post_init__(self) -> None:
        if not self.event_id:
            raise ValueError("A tablature event needs a stable ID.")
        if type(self.midi_pitch) is not int or not 0 <= self.midi_pitch <= 127:
            raise ValueError("MIDI pitch must be an integer from 0 to 127.")
        if self.note_name != midi_pitch_name(self.midi_pitch):
            raise ValueError("Note name must match the MIDI pitch.")
        if self.octave != self.midi_pitch // 12 - 1:
            raise ValueError("Octave must match the MIDI pitch.")
        if not all(isfinite(x) for x in (self.start_seconds, self.end_seconds, self.duration_seconds)):
            raise ValueError("Event times must be finite.")
        if self.start_seconds < 0 or self.end_seconds <= self.start_seconds:
            raise ValueError("A tablature event needs a positive duration and non-negative start.")
        if abs(self.duration_seconds - (self.end_seconds - self.start_seconds)) > 1e-8:
            raise ValueError("Duration must equal end time minus start time.")
        if self.string is not None and self.string not in ("G", "D", "A", "E"):
            raise ValueError("Violin string must be G, D, A, E or unassigned.")
        if self.physical_finger is not None and (
            type(self.physical_finger) is not int or self.physical_finger not in range(5)
        ):
            raise ValueError("Physical finger must be 0 to 4 or unassigned.")
        if self.finger_placement not in (None, "open", "low", "normal", "high"):
            raise ValueError("Finger placement must be open, low, normal, high or unassigned.")
        if self.semitone_offset is not None and (
            type(self.semitone_offset) is not int or not -127 <= self.semitone_offset <= 127
        ):
            raise ValueError("String semitone offset must be a signed MIDI-range integer or unassigned.")
        if self.hand_position is not None and (
            type(self.hand_position) is not int or self.hand_position < 1
        ):
            raise ValueError("Hand position must be a positive integer or unassigned.")
        if self.confidence is not None and (not isfinite(self.confidence) or not 0 <= self.confidence <= 1):
            raise ValueError("Confidence must be between zero and one.")
        if self.velocity is not None and (type(self.velocity) is not int or self.velocity not in range(128)):
            raise ValueError("Velocity must be between zero and 127.")

    def to_record(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def finger_symbol(self) -> str:
        placement = self.finger_placement
        if placement is None:
            placement = infer_finger_placement(
                self.midi_pitch, self.string, self.physical_finger, self.hand_position,
            )
        return compact_finger_symbol(self.physical_finger, placement)

    @classmethod
    def from_record(cls, record: Mapping[str, Any]) -> TablatureEvent:
        if not isinstance(record, Mapping):
            raise ValueError("Tablature event must be an object.")
        data = dict(record)
        replacement = canonical_finger_for_legacy_grip(
            data.get("midi_pitch"), data.get("string"),
            data.get("physical_finger"), data.get("hand_position"),
        )
        if replacement is not None:
            data["physical_finger"] = replacement
            data["finger_placement"] = infer_finger_placement(
                data["midi_pitch"], data["string"], replacement, data.get("hand_position"),
            )
        return cls(**data)


def events_from_document(
    document: ScoreDocument,
    *,
    confidence_by_id: Mapping[str, float] | None = None,
    pitch_source: str = "imported",
    manually_assigned_ids: frozenset[str] = frozenset(),
    tuning: ViolinTuning | None = None,
) -> tuple[TablatureEvent, ...]:
    """Convert score beats into timestamped events without changing pitch or timing."""
    strings = tuning.open_midi if tuning else _OPEN_MIDI
    seconds_per_beat = 60.0 / document.settings.tempo_bpm
    result: list[TablatureEvent] = []
    for note in sorted(document.notes, key=lambda item: (item.start_beat, item.end_beat, item.note_id)):
        start = note.start_beat * seconds_per_beat
        end = note.end_beat * seconds_per_beat
        offset = note.midi_note - strings[note.string] if note.string in strings else None
        symbol = None
        physical_finger = note.finger if type(note.finger) is int and note.finger in range(5) else None
        replacement = canonical_finger_for_legacy_grip(
            note.midi_note, note.string, physical_finger, note.position, tuning=tuning,
        )
        if replacement is not None:
            physical_finger = replacement
        finger_placement = infer_finger_placement(
            note.midi_note, note.string, physical_finger, note.position, tuning=tuning,
        )
        if offset is not None and offset >= 0:
            symbol, _placement = position_for_offset(offset)
        result.append(TablatureEvent(
            event_id=note.note_id,
            midi_pitch=note.midi_note,
            note_name=midi_pitch_name(note.midi_note),
            octave=note.midi_note // 12 - 1,
            string=note.string,
            physical_finger=physical_finger,
            tab_position=symbol,
            semitone_offset=offset,
            hand_position=note.position,
            start_seconds=start,
            end_seconds=end,
            duration_seconds=end - start,
            confidence=(confidence_by_id or {}).get(note.note_id, note.confidence),
            pitch_source=note.pitch_source or pitch_source,
            timing_source=note.timing_source,
            fingering_source=(
                "manual" if note.note_id in manually_assigned_ids or note.fingering_source == "manual"
                else note.fingering_source if note.string is not None and physical_finger is not None
                else "unassigned"
            ),
            voice_id=note.voice_id,
            velocity=note.velocity,
            finger_placement=finger_placement,
        ))
    return tuple(result)
