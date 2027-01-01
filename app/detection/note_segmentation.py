"""Turn frame-level melody hypotheses into editable note events."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import median_filter

from app.detection.models import DetectedNote, PitchFrame
from app.detection.tempo_detection import suggest_rhythmic_value


def segment_melody(
    pitch_frames: tuple[PitchFrame, ...],
    midi_sequence: tuple[int | None, ...],
    onset_times: tuple[float, ...],
    duration_seconds: float,
    tempo_bpm: float | None,
) -> tuple[DetectedNote, ...]:
    if not pitch_frames or len(pitch_frames) != len(midi_sequence):
        return ()
    values = np.array([-1 if midi is None else midi for midi in midi_sequence], dtype=np.int16)
    if len(values) >= 3:
        values = median_filter(values, size=3, mode="nearest")
    times = np.array([frame.time_seconds for frame in pitch_frames], dtype=np.float64)
    frame_step = float(np.median(np.diff(times))) if len(times) > 1 else 0.01
    onset_array = np.asarray(onset_times, dtype=np.float64)

    boundaries = [0]
    for index in range(1, len(values)):
        current = int(values[index])
        previous = int(values[index - 1])
        if current != previous:
            boundaries.append(index)
            continue
        if current >= 0:
            left = times[index - 1] + frame_step * 0.15
            right = times[index] + frame_step * 0.55
            if np.any((onset_array >= left) & (onset_array < right)):
                boundaries.append(index)
    boundaries.append(len(values))

    notes: list[DetectedNote] = []
    for start_index, end_index in zip(boundaries[:-1], boundaries[1:], strict=True):
        if start_index >= end_index:
            continue
        midi = int(values[start_index])
        if midi < 0:
            continue
        start = max(0.0, float(times[start_index] - frame_step * 0.5))
        end = min(duration_seconds, float(times[end_index - 1] + frame_step * 0.5))
        if end - start < 0.045:
            continue
        nearby_onsets = onset_array[
            (onset_array >= start - 0.08) & (onset_array <= start + 0.08)
        ]
        if len(nearby_onsets):
            start = max(0.0, float(nearby_onsets[np.argmin(np.abs(nearby_onsets - start))]))
        confidence_values = []
        for frame in pitch_frames[start_index:end_index]:
            candidate = next((item for item in frame.candidates if item.midi_note == midi), None)
            if candidate is not None:
                confidence_values.append(candidate.confidence)
        confidence = float(np.mean(confidence_values)) if confidence_values else 0.0
        rhythmic_value, rhythm_confidence = suggest_rhythmic_value(end - start, tempo_bpm)
        notes.append(
            DetectedNote(
                midi_note=midi,
                start_seconds=start,
                end_seconds=max(start, end),
                confidence=confidence,
                rhythmic_value=rhythmic_value,
                rhythm_confidence=rhythm_confidence,
            )
        )

    return tuple(notes)
