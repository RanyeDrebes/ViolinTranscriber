"""Deterministic violin pitch mapping, difficulty profiles and sequence optimization."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import heapq
from math import isfinite
from typing import Iterable
from collections.abc import Callable

from app.arrangement.violin_fingering import POSITION_SHIFTS, VIOLIN_STRINGS
from app.tablature.events import FINGER_PLACEMENT_OFFSETS, ViolinTuning, position_for_offset


_LOCAL_PLACEMENTS = {
    1: ((1, "low"),),
    2: ((1, "standard"),),
    3: ((2, "low"),),
    4: ((2, "standard"),),
    5: ((3, "standard"),),
    6: ((3, "high"),),
    7: ((4, "standard"),),
    8: ((4, "high"),),
}
_STRING_ORDER = {name: index for index, (name, _pitch) in enumerate(VIOLIN_STRINGS)}


def placements_for_finger(finger: int | None, *, include_extensions: bool = False) -> tuple[str, ...]:
    """Return chart placements for one physical finger.

    The historical ``include_extensions`` argument is retained for existing
    editor callers. It never adds non-chart grips such as H1, H2, L3 or L4.
    """
    if finger is None:
        return ()
    if type(finger) is not int or finger not in FINGER_PLACEMENT_OFFSETS:
        raise ValueError("Physical finger must be 0 to 4 or unassigned.")
    return tuple(FINGER_PLACEMENT_OFFSETS[finger])


def manual_grip_pitch(
    string: str,
    finger: int,
    hand_position: int = 1,
    placement: str | None = None,
    *,
    tuning: ViolinTuning | None = None,
) -> int:
    """Map a manually chosen string, physical finger and placement to MIDI pitch.

    Fingerboard placement is interpreted relative to the selected hand-position
    anchor. Open strings always sound at their tuned open pitch.
    """
    active_tuning = tuning or ViolinTuning()
    if string not in active_tuning.open_midi:
        raise ValueError("Violin string must be G, D, A or E.")
    if type(finger) is not int or finger not in FINGER_PLACEMENT_OFFSETS:
        raise ValueError("Physical finger must be 0 to 4.")
    if type(hand_position) is not int or not 1 <= hand_position <= len(POSITION_SHIFTS):
        raise ValueError("Hand position is outside the supported range.")
    selected_placement = "open" if finger == 0 else placement
    offsets = FINGER_PLACEMENT_OFFSETS[finger]
    if selected_placement not in offsets:
        raise ValueError(f"Finger {finger} does not support the {selected_placement!r} placement.")
    if finger == 0:
        pitch = active_tuning.open_midi[string]
    else:
        pitch = (
            active_tuning.open_midi[string]
            + POSITION_SHIFTS[hand_position - 1]
            + offsets[selected_placement]
        )
    if not 0 <= pitch <= 127:
        raise ValueError("The selected grip is outside the MIDI pitch range.")
    return pitch


@dataclass(frozen=True)
class FingeringWeights:
    string_change: float = 1.8
    string_jump: float = 0.45
    finger_movement: float = 0.65
    large_finger_jump: float = 0.25
    hand_shift: float = 2.4
    multi_position_shift: float = 0.95
    hand_position_preference: float = 0.08
    hand_reach: float = 0.22
    open_string_preference: float = -0.15
    fourth_finger: float = 0.34
    extension: float = 0.2
    difficult_transition: float = 0.7
    legato_string_change: float = 0.45
    rest_relief_seconds: float = 0.8

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if not isfinite(value):
                raise ValueError(f"Fingering weight {name} must be finite.")
            if name != "open_string_preference" and value < 0:
                raise ValueError(f"Fingering weight {name} cannot be negative.")
        if self.rest_relief_seconds <= 0:
            raise ValueError("Rest relief duration must be positive.")


@dataclass(frozen=True)
class FingeringProfile:
    name: str
    maximum_hand_position: int
    weights: FingeringWeights = FingeringWeights()

    def __post_init__(self) -> None:
        if self.name not in ("beginner", "intermediate", "advanced"):
            raise ValueError("Profile must be beginner, intermediate or advanced.")
        if type(self.maximum_hand_position) is not int or not 1 <= self.maximum_hand_position <= len(POSITION_SHIFTS):
            raise ValueError("Maximum hand position is outside the supported range.")

    @classmethod
    def beginner(cls, weights: FingeringWeights | None = None) -> FingeringProfile:
        return cls("beginner", 1, weights or FingeringWeights(
            string_change=2.2, finger_movement=0.85, hand_shift=3.0, extension=0.5,
        ))

    @classmethod
    def intermediate(cls, weights: FingeringWeights | None = None) -> FingeringProfile:
        return cls("intermediate", 5, weights or FingeringWeights())

    @classmethod
    def advanced(cls, weights: FingeringWeights | None = None) -> FingeringProfile:
        return cls("advanced", len(POSITION_SHIFTS), weights or FingeringWeights(
            string_change=1.2, finger_movement=0.45, hand_shift=1.5, fourth_finger=0.18,
        ))


@dataclass(frozen=True)
class ViolinFingering:
    midi_pitch: int
    string: str
    physical_finger: int
    tab_position: str
    semitone_offset: int
    hand_position: int
    placement: str
    frequency_hz: float

    @property
    def key(self) -> tuple[str, int, int, int, str]:
        return (self.string, self.hand_position, self.physical_finger, self.semitone_offset, self.placement)


@dataclass(frozen=True)
class FingeringResult:
    profile: FingeringProfile
    assignments: tuple[ViolinFingering | None, ...]
    total_cost: float
    unplayable_indices: tuple[int, ...]
    candidate_counts: tuple[int, ...]
    transition_costs: tuple[float, ...]


@dataclass(frozen=True)
class SimultaneousWarning:
    start_seconds: float
    end_seconds: float
    event_ids: tuple[str, ...]
    message: str


@lru_cache(maxsize=16384)
def _cached_fingering_candidates(
    midi_pitch: int,
    selected_profile: FingeringProfile,
    selected_tuning: ViolinTuning,
) -> tuple[ViolinFingering, ...]:
    result: list[ViolinFingering] = []
    for string, open_pitch in selected_tuning.open_midi.items():
        offset = midi_pitch - open_pitch
        if offset < 0:
            continue
        if offset == 0:
            result.append(ViolinFingering(
                midi_pitch, string, 0, "0", 0, 1, "open",
                selected_tuning.midi_to_frequency(midi_pitch),
            ))
            continue
        symbol, _global_placement = position_for_offset(offset)
        for hand_position, shift in enumerate(POSITION_SHIFTS[:selected_profile.maximum_hand_position], start=1):
            local = offset - shift
            for finger, placement in _LOCAL_PLACEMENTS.get(local, ()):
                result.append(ViolinFingering(
                    midi_pitch, string, finger, symbol, offset, hand_position, placement,
                    selected_tuning.midi_to_frequency(midi_pitch),
                ))
    result.sort(key=lambda item: (
        item.hand_position, item.string, item.physical_finger,
        item.semitone_offset, item.placement, item.tab_position,
    ))
    return tuple(result)


def fingering_candidates(
    midi_pitch: int,
    *,
    profile: FingeringProfile | None = None,
    tuning: ViolinTuning | None = None,
) -> tuple[ViolinFingering, ...]:
    """Return all distinct playable string, hand-position and finger candidates."""
    if type(midi_pitch) is not int or not 0 <= midi_pitch <= 127:
        return ()
    return _cached_fingering_candidates(
        midi_pitch, profile or FingeringProfile.beginner(), tuning or ViolinTuning(),
    )


def transition_cost(
    previous: ViolinFingering,
    current: ViolinFingering,
    *,
    gap_seconds: float,
    weights: FingeringWeights,
    legato: bool = False,
) -> float:
    string_distance = abs(_STRING_ORDER[current.string] - _STRING_ORDER[previous.string])
    string = 0.0 if string_distance == 0 else (
        weights.string_change + weights.string_jump * max(0, string_distance - 1)
    )
    if legato and string_distance:
        string += weights.legato_string_change
    finger_distance = abs(current.physical_finger - previous.physical_finger)
    finger = weights.finger_movement * finger_distance
    finger += weights.large_finger_jump * max(0, finger_distance - 2) ** 2
    reach = weights.hand_reach * abs(current.semitone_offset - previous.semitone_offset)
    position_distance = abs(current.hand_position - previous.hand_position)
    relief = min(0.9, max(0.0, gap_seconds) / weights.rest_relief_seconds)
    shift = (
        weights.hand_shift + weights.multi_position_shift * max(0, position_distance - 1)
    ) * position_distance * (1.0 - relief)
    transition = string + finger + reach + shift
    if current.placement != "standard" or previous.placement != "standard":
        transition += weights.difficult_transition
    return transition


def _candidate_cost(candidate: ViolinFingering, weights: FingeringWeights) -> float:
    if candidate.physical_finger == 0:
        return weights.open_string_preference
    return (
        (weights.fourth_finger if candidate.physical_finger == 4 else 0.0)
        + (weights.extension if candidate.placement in ("low", "high") else 0.0)
        + weights.hand_position_preference * (candidate.hand_position - 1)
    )


def optimize_tablature(
    notes: Iterable[tuple[int, float, float]],
    *,
    profile: FingeringProfile | None = None,
    tuning: ViolinTuning | None = None,
    progress: Callable[[float], None] | None = None,
) -> FingeringResult:
    """Minimize complete-line cost with deterministic dynamic programming.

    Input tuples are (MIDI pitch, start seconds, end seconds). Unplayable pitches
    remain explicit None assignments. No note is transposed or discarded.
    """
    selected_profile = profile or FingeringProfile.beginner()
    selected_tuning = tuning or ViolinTuning()
    items = tuple(notes)
    if any(not (isfinite(start) and isfinite(end) and 0 <= start < end) for _pitch, start, end in items):
        raise ValueError("Fingering notes need finite, positive time ranges.")
    if any(type(pitch) is not int or not 0 <= pitch <= 127 for pitch, _start, _end in items):
        raise ValueError("Fingering pitches must be MIDI integers from 0 to 127.")
    if any(items[index][1] > items[index + 1][1] for index in range(len(items) - 1)):
        raise ValueError("Fingering notes must be ordered by nondecreasing start time.")
    if not items:
        if progress is not None:
            progress(1.0)
        return FingeringResult(selected_profile, (), 0.0, (), (), ())
    if progress is not None:
        progress(0.0)
    candidate_lists = []
    for index, (pitch, _start, _end) in enumerate(items):
        candidate_lists.append(
            fingering_candidates(pitch, profile=selected_profile, tuning=selected_tuning)
        )
        if progress is not None:
            progress(0.15 * (index + 1) / len(items))
    choices = tuple(candidate_lists)
    # Store only one backpointer per layer/state. This keeps memory linear in the
    # number of notes instead of copying a complete path at every transition.
    costs = [_candidate_cost(item, selected_profile.weights) for item in choices[0]]
    state_candidates: list[int | None] = list(range(len(choices[0])))
    if not costs:
        costs, state_candidates = [1000.0], [None]
    ranks = list(range(len(costs)))
    candidate_layers: list[tuple[int | None, ...]] = [tuple(state_candidates)]
    back_layers: list[tuple[int, ...]] = [tuple(-1 for _ in costs)]
    transition_layers: list[tuple[float, ...]] = [tuple(0.0 for _ in costs)]
    for note_index in range(1, len(items)):
        current_candidates = choices[note_index]
        previous_candidates = choices[note_index - 1]
        raw_gap = items[note_index][1] - items[note_index - 1][2]
        gap = max(0.0, raw_gap)
        legato = -1e-8 <= raw_gap <= 0.05
        next_costs: list[float] = []
        next_back: list[int] = []
        next_transitions: list[float] = []
        next_state_candidates: list[int | None] = []
        if not current_candidates:
            prior_index = min(range(len(costs)), key=lambda index: (round(costs[index], 12), ranks[index]))
            next_costs.append(costs[prior_index] + 1000.0)
            next_back.append(prior_index)
            next_transitions.append(0.0)
            next_state_candidates.append(None)
        else:
            for current_index, current in enumerate(current_candidates):
                best_key = None
                best_values = None
                for prior_state_index, prior_candidate_index in enumerate(state_candidates):
                    transition = 0.0
                    if prior_candidate_index is not None and previous_candidates:
                        transition = transition_cost(
                            previous_candidates[prior_candidate_index], current,
                            gap_seconds=gap, weights=selected_profile.weights, legato=legato,
                        )
                    total = costs[prior_state_index] + transition + _candidate_cost(
                        current, selected_profile.weights,
                    )
                    key = (round(total, 12), ranks[prior_state_index])
                    if best_key is None or key < best_key:
                        best_key = key
                        best_values = (total, prior_state_index, transition)
                assert best_values is not None
                next_costs.append(best_values[0])
                next_back.append(best_values[1])
                next_transitions.append(best_values[2])
                next_state_candidates.append(current_index)
        # A rank is the lexicographic order of complete candidate-index paths.
        order = sorted(
            range(len(next_costs)),
            key=lambda index: (
                ranks[next_back[index]],
                -1 if next_state_candidates[index] is None else next_state_candidates[index],
            ),
        )
        next_ranks = [0] * len(order)
        for rank, state_index in enumerate(order):
            next_ranks[state_index] = rank
        costs, ranks = next_costs, next_ranks
        state_candidates = next_state_candidates
        candidate_layers.append(tuple(state_candidates))
        back_layers.append(tuple(next_back))
        transition_layers.append(tuple(next_transitions))
        if progress is not None:
            progress(0.15 + 0.8 * note_index / max(1, len(items) - 1))
    final_state = min(range(len(costs)), key=lambda index: (round(costs[index], 12), ranks[index]))
    best_cost = costs[final_state]
    assignment_indices: list[int | None] = [None] * len(items)
    transitions = [0.0] * len(items)
    for note_index in range(len(items) - 1, -1, -1):
        assignment_indices[note_index] = candidate_layers[note_index][final_state]
        transitions[note_index] = transition_layers[note_index][final_state]
        if note_index:
            final_state = back_layers[note_index][final_state]
    assignments = tuple(
        None if index is None else choices[note_index][index]
        for note_index, index in enumerate(assignment_indices)
    )
    unplayable = tuple(index for index, candidate in enumerate(assignments) if candidate is None)
    if progress is not None:
        progress(1.0)
    return FingeringResult(
        selected_profile, assignments, best_cost, unplayable,
        tuple(len(candidate_list) for candidate_list in choices), transitions,
    )


def simultaneous_warnings(events: Iterable[object]) -> tuple[SimultaneousWarning, ...]:
    """Flag stacks above two notes and double stops with incomplete grips.

    The check is intentionally conservative: two notes are accepted as a likely
    double stop only on distinct adjacent strings, with known fingers, and with
    a shared hand position unless one of the strings is open.
    """
    ordered = sorted(events, key=lambda event: (event.start_seconds, event.end_seconds, event.event_id))
    warnings: list[SimultaneousWarning] = []
    seen: set[tuple[str, ...]] = set()
    active: dict[str, object] = {}
    ending: list[tuple[float, str]] = []
    for item in ordered:
        while ending and ending[0][0] <= item.start_seconds + 1e-9:
            _end, expired_id = heapq.heappop(ending)
            active.pop(expired_id, None)
        if active:
            overlapping = (*active.values(), item)
            ids = tuple(sorted(note.event_id for note in overlapping))
            if ids not in seen:
                seen.add(ids)
                strings = [note.string for note in overlapping]
                distinct = [_STRING_ORDER[value] for value in strings if value in _STRING_ORDER]
                adjacent = (
                    len(distinct) == len(overlapping)
                    and len(set(distinct)) == len(distinct)
                    and max(distinct) - min(distinct) <= 1
                )
                compatible = adjacent
                if len(overlapping) == 2 and adjacent:
                    first, second = overlapping
                    if first.physical_finger is None or second.physical_finger is None:
                        compatible = False
                    elif first.physical_finger != 0 and second.physical_finger != 0:
                        compatible = (
                            first.hand_position is not None
                            and first.hand_position == second.hand_position
                            and abs(first.physical_finger - second.physical_finger) <= 2
                        )
                if len(overlapping) > 2 or not compatible:
                    warnings.append(SimultaneousWarning(
                        max(note.start_seconds for note in overlapping),
                        min(note.end_seconds for note in overlapping),
                        ids,
                        "More than two notes overlap or the strings are not adjacent. Review this passage as separate voices.",
                    ))
        active[item.event_id] = item
        heapq.heappush(ending, (item.end_seconds, item.event_id))
    return tuple(warnings)
