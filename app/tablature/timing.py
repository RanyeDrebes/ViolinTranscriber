"""Pure timestamp-to-screen mapping for animated tablature."""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from math import isfinite
from typing import Iterable

from app.tablature.events import TablatureEvent


@dataclass(frozen=True)
class NoteGeometry:
    event: TablatureEvent
    left: float
    top: float
    width: float
    height: float
    leading_edge_y: float
    trailing_edge_y: float
    active: bool


def note_geometry(
    event: TablatureEvent,
    current_time: float,
    *,
    playback_line_y: float,
    pixels_per_second: float,
    left: float = 0.0,
    width: float = 1.0,
) -> NoteGeometry:
    """Map exact event timestamps to the descending block geometry."""
    if not isfinite(current_time) or not isfinite(playback_line_y):
        raise ValueError("Timeline and playback-line coordinates must be finite.")
    if (
        not isfinite(pixels_per_second) or pixels_per_second <= 0
        or not isfinite(left) or not isfinite(width) or width <= 0
    ):
        raise ValueError("Scroll speed and block width must be positive.")
    leading = playback_line_y - (event.start_seconds - current_time) * pixels_per_second
    height = event.duration_seconds * pixels_per_second
    trailing = leading - height
    return NoteGeometry(
        event, left, trailing, width, height, leading, trailing,
        event.start_seconds <= current_time < event.end_seconds,
    )


class EventTimeline:
    """Sorted, indexed events for efficient time-window rendering."""

    def __init__(self, events: Iterable[TablatureEvent]) -> None:
        self.events = tuple(sorted(events, key=lambda event: (
            event.start_seconds, event.end_seconds, event.event_id,
        )))
        if len({event.event_id for event in self.events}) != len(self.events):
            raise ValueError("Tablature event IDs must be unique.")
        self.starts = tuple(event.start_seconds for event in self.events)
        tree_size = 1
        while tree_size < len(self.events):
            tree_size <<= 1
        self._tree_size = tree_size
        tree = [float("-inf")] * (2 * tree_size)
        for index, event in enumerate(self.events):
            tree[tree_size + index] = event.end_seconds
        for index in range(tree_size - 1, 0, -1):
            tree[index] = max(tree[index * 2], tree[index * 2 + 1])
        self._max_end_tree = tuple(tree)
        self.duration_seconds = tree[1] if self.events else 0.0

    def overlapping(self, start_seconds: float, end_seconds: float) -> tuple[TablatureEvent, ...]:
        """Return events intersecting a time window in O(log n + k log n)."""
        if not isfinite(start_seconds) or not isfinite(end_seconds) or start_seconds < 0 or end_seconds < start_seconds:
            raise ValueError("Timeline window must have finite, ordered non-negative times.")
        # Half-open note intervals [start, end): an event ending at the left
        # boundary is inactive, while an onset exactly at the right boundary is
        # included for a look-ahead display.
        exclusive = bisect_right(self.starts, end_seconds)
        indices: list[int] = []

        def collect(node: int, left: int, right: int) -> None:
            if left >= exclusive or self._max_end_tree[node] <= start_seconds:
                return
            if right - left == 1:
                if left < len(self.events):
                    indices.append(left)
                return
            middle = (left + right) // 2
            collect(node * 2, left, middle)
            collect(node * 2 + 1, middle, right)

        if self.events:
            collect(1, 0, self._tree_size)
        return tuple(self.events[index] for index in indices)

    def visible(self, current_time: float, *, look_ahead: float) -> tuple[TablatureEvent, ...]:
        if not isfinite(current_time) or not isfinite(look_ahead) or look_ahead < 0:
            raise ValueError("Visible timeline range must be finite and look-ahead non-negative.")
        return self.overlapping(current_time, current_time + look_ahead)

    def active(self, current_time: float) -> tuple[TablatureEvent, ...]:
        return tuple(
            event for event in self.visible(current_time, look_ahead=0.0)
            if event.start_seconds <= current_time < event.end_seconds
        )

    def visible_geometries(
        self,
        current_time: float,
        *,
        playback_line_y: float,
        pixels_per_second: float,
        look_ahead: float,
        lane_lefts: dict[str, float],
        lane_width: float,
        canvas_height: float,
    ) -> tuple[NoteGeometry, ...]:
        if not isfinite(canvas_height) or canvas_height <= 0:
            raise ValueError("Canvas height must be positive.")
        return tuple(
            geometry
            for event in self.visible(current_time, look_ahead=look_ahead)
            if event.string in lane_lefts
            for geometry in (note_geometry(
                event, current_time, playback_line_y=playback_line_y,
                pixels_per_second=pixels_per_second,
                left=lane_lefts[event.string], width=lane_width,
            ),)
            if geometry.leading_edge_y >= 0.0 and geometry.trailing_edge_y <= canvas_height
        )
