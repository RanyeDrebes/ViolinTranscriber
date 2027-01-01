"""Playable violin string/position candidates and k-best dynamic optimization."""

from __future__ import annotations

from dataclasses import dataclass
from collections.abc import Callable

from app.models.note_sequence import NoteSequence


VIOLIN_STRINGS: tuple[tuple[str, int], ...] = (("G", 55), ("D", 62), ("A", 69), ("E", 76))
FIRST_POSITION_MAX_OFFSET = 7
# Shift of the hand frame relative to the first-position pattern. These position
# anchors follow practical whole-tone/half-tone shifts and reach the upper violin
# register while keeping the first position as the optimizer's default preference.
POSITION_SHIFTS = (0, 2, 4, 5, 7, 9, 11, 12, 14, 16, 18)
MAX_POSITION = len(POSITION_SHIFTS)
ROMAN_POSITIONS = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")
FINGER_OFFSETS: dict[int, tuple[int, ...]] = {
    0: (0,),
    1: (1,),
    2: (1,),
    3: (1, 2),
    4: (2,),
    5: (2, 3),
    6: (3,),
    7: (4,),
}
FINGER_LABELS = {0: "0 (leere Saite)", 1: "1", 2: "2", 3: "3", 4: "4"}


@dataclass(frozen=True)
class FingeringOption:
    midi_note: int
    string: str
    finger: int
    semitone_offset: int
    position: int = 1
    position_shift: int = 0

    @classmethod
    def manual(cls, midi_note: int, string: str, finger: int, position: int) -> FingeringOption:
        """Store a player's annotation independently of the optimizer's candidates."""
        tuning = dict(VIOLIN_STRINGS)
        if string not in tuning or finger not in FINGER_LABELS or not 1 <= position <= MAX_POSITION:
            raise ValueError("Ungültige Saite, Lage oder Fingerzahl.")
        if not 0 <= midi_note <= 127:
            raise ValueError("Ungültige MIDI-Tonhöhe.")
        return cls(midi_note, string, finger, midi_note - tuning[string], position, POSITION_SHIFTS[position - 1])

    @property
    def label(self) -> str:
        position_name = ROMAN_POSITIONS[self.position - 1] if 1 <= self.position <= len(ROMAN_POSITIONS) else str(self.position)
        return f"{self.string}-Saite · {position_name}. Lage · Finger {FINGER_LABELS[self.finger]}"


@dataclass(frozen=True)
class FingeringAssignment:
    note_id: str
    midi_note: int
    option: FingeringOption | None
    is_manual: bool = False


@dataclass(frozen=True)
class ViolinFingeringPath:
    label: str
    cost: float
    assignments: tuple[FingeringAssignment, ...]
    has_manual_overrides: bool = False


@dataclass(frozen=True)
class ViolinFingeringResult:
    source_revision: int
    paths: tuple[ViolinFingeringPath, ...]
    unplayable_note_ids: tuple[str, ...]


@dataclass(frozen=True)
class _PathNode:
    previous: _PathNode | None
    choice_index: int


def enumerate_fingerings(midi_note: int, *, maximum_position: int = 1) -> tuple[FingeringOption, ...]:
    """List string/finger combinations through the requested violin position."""
    if not 0 <= midi_note <= 127:
        return ()
    if not 1 <= maximum_position <= MAX_POSITION:
        raise ValueError(f"Die höchste unterstützte Lage ist {MAX_POSITION}.")
    options: list[FingeringOption] = []
    for string, open_midi in VIOLIN_STRINGS:
        offset = midi_note - open_midi
        if offset == 0:
            options.append(FingeringOption(midi_note, string, 0, 0, 1, 0))
            continue
        if offset < 0:
            continue
        for position, shift in enumerate(POSITION_SHIFTS[:maximum_position], start=1):
            first_position_offset = offset - shift
            if not 1 <= first_position_offset <= FIRST_POSITION_MAX_OFFSET:
                continue
            for finger in FINGER_OFFSETS[first_position_offset]:
                options.append(FingeringOption(midi_note, string, finger, offset, position, shift))
    return tuple(options)


def find_fingering(
    midi_note: int,
    string: str,
    finger: int,
    *,
    position: int = 1,
    maximum_position: int = MAX_POSITION,
) -> FingeringOption:
    for option in enumerate_fingerings(midi_note, maximum_position=maximum_position):
        if option.string == string and option.finger == finger and option.position == position:
            return option
    raise ValueError(
        f"{midi_note} ist mit Finger {finger} auf der {string}-Saite in Lage {position} nicht erreichbar."
    )


def _option_cost(option: FingeringOption | None) -> float:
    if option is None:
        return 20.0
    if option.finger == 0:
        return -0.15
    finger_cost = {1: 0.0, 2: 0.03, 3: 0.10, 4: 0.34}.get(option.finger, 0.0)
    position_cost = 0.70 * (option.position - 1)
    return finger_cost + position_cost


def fingering_transition_cost(
    previous: FingeringOption | None,
    current: FingeringOption | None,
    *,
    gap_seconds: float = 0.0,
) -> float:
    """Movement, string crossing and hand-shift cost for one transition."""
    if previous is None or current is None:
        return 0.0 if previous is current else 1.0
    previous_string = next(index for index, (name, _open) in enumerate(VIOLIN_STRINGS) if name == previous.string)
    current_string = next(index for index, (name, _open) in enumerate(VIOLIN_STRINGS) if name == current.string)
    string_distance = abs(current_string - previous_string)
    string_change_cost = 0.0 if string_distance == 0 else 1.8 + 0.45 * (string_distance - 1)
    finger_distance = abs(current.finger - previous.finger)
    finger_movement_cost = 0.65 * finger_distance + 0.25 * max(0, finger_distance - 2) ** 2
    hand_reach_cost = 0.22 * abs(current.semitone_offset - previous.semitone_offset)
    position_distance = abs(current.position - previous.position)
    rest_relief = min(0.65, max(0.0, gap_seconds) / 0.8)
    position_shift_cost = (2.4 + 0.95 * max(0, position_distance - 1)) * position_distance
    position_shift_cost *= 1.0 - rest_relief
    return string_change_cost + finger_movement_cost + hand_reach_cost + position_shift_cost


def optimize_fingering(
    sequence: NoteSequence,
    *,
    maximum_paths: int = 3,
    maximum_position: int = 1,
    progress: Callable[[float], None] | None = None,
) -> ViolinFingeringResult:
    """Use a k-best dynamic program to prefer low shifts and comfortable grips."""
    if maximum_paths < 1:
        raise ValueError("maximum_paths muss mindestens 1 sein.")
    if not sequence.events:
        if progress is not None:
            progress(1.0)
        return ViolinFingeringResult(sequence.revision, (), ())

    choices: list[tuple[FingeringOption | None, ...]] = []
    unplayable: list[str] = []
    if progress is not None:
        progress(0.0)
    for event_index, event in enumerate(sequence.events):
        options = enumerate_fingerings(event.midi_note, maximum_position=maximum_position)
        if not options:
            choices.append((None,))
            unplayable.append(event.note_id)
        else:
            choices.append(options)
        if progress is not None:
            progress(0.2 * (event_index + 1) / len(sequence.events))

    # Each option state retains its best distinct paths so the UI can present
    # practical alternatives without enumerating every possible combination.
    states: list[list[tuple[float, _PathNode]]] = [
        [(_option_cost(option), _PathNode(None, index))] for index, option in enumerate(choices[0])
    ]
    for event_index in range(1, len(choices)):
        current_states: list[list[tuple[float, _PathNode]]] = []
        for current_index, current in enumerate(choices[event_index]):
            paths: list[tuple[float, _PathNode]] = []
            for previous_index, previous in enumerate(choices[event_index - 1]):
                gap = max(
                    0.0,
                    sequence.events[event_index].start_seconds - sequence.events[event_index - 1].end_seconds,
                )
                transition = fingering_transition_cost(previous, current, gap_seconds=gap)
                for previous_cost, previous_node in states[previous_index]:
                    paths.append(
                        (
                            previous_cost + transition + _option_cost(current),
                            _PathNode(previous_node, current_index),
                        )
                    )
            paths.sort(key=lambda item: item[0])
            current_states.append(paths[:maximum_paths])
        states = current_states
        if progress is not None:
            progress(0.2 + 0.75 * event_index / max(1, len(choices) - 1))

    final_paths = sorted(
        (path for state in states for path in state),
        key=lambda item: item[0],
    )
    paths: list[ViolinFingeringPath] = []
    for cost, node in final_paths:
        route = [0] * len(choices)
        current_node: _PathNode | None = node
        for event_index in range(len(choices) - 1, -1, -1):
            if current_node is None:
                raise RuntimeError("Dynamischer Pfad ist unvollständig.")
            route[event_index] = current_node.choice_index
            current_node = current_node.previous
        assignments = tuple(
            FingeringAssignment(
                note_id=event.note_id,
                midi_note=event.midi_note,
                option=choices[index][choice_index],
            )
            for index, (event, choice_index) in enumerate(zip(sequence.events, route, strict=True))
        )
        label = "Bequemster Fingersatz" if not paths else f"Alternative {len(paths)}"
        paths.append(ViolinFingeringPath(label, float(cost), assignments))
        if len(paths) >= maximum_paths:
            break
    if progress is not None:
        progress(1.0)
    return ViolinFingeringResult(sequence.revision, tuple(paths), tuple(unplayable))
