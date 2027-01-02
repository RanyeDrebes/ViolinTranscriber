"""Decode one foreground voice from local polyphonic transcription evidence."""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np

from app.arrangement.violin_fingering import MAX_POSITION, enumerate_fingerings
from app.detection.dettato_match import CancelCheck, DettatoEvent
from app.detection.models import DetectedNote, MelodyCandidate
from app.detection.tempo_detection import suggest_rhythmic_value
from app.models.note_sequence import MIN_NOTE_LENGTH_SECONDS


def _prominence(samples: np.ndarray, event: DettatoEvent, window: np.ndarray) -> float:
    """Compare the fundamental and two partials to other peaks during this note."""
    # The model waveform is mono at 16 kHz. Probe away from the attack, which
    # often includes drums, and avoid giving a long chord unlimited weight.
    center = round(16_000 * (event.start_seconds + min(0.14, event.duration_seconds * 0.5)))
    left = max(0, center - len(window) // 2)
    chunk = samples[left:left + len(window)]
    if not len(chunk):
        return 0.0
    spectrum = np.abs(np.fft.rfft(chunk * window[:len(chunk)], n=4096))
    peak = float(spectrum[20:].max())
    if peak < 1e-6:
        return 0.0
    fundamental = 440 * 2 ** ((event.midi_note - 69) / 12)
    strength = 0.0
    for harmonic, weight in ((1, 0.70), (2, 0.20), (3, 0.10)):
        center_bin = round(fundamental * harmonic * 4096 / 16_000)
        radius = max(2, round(center_bin * 0.02))
        band = spectrum[max(1, center_bin - radius):center_bin + radius + 1]
        strength += weight * float(band.max(initial=0)) / peak
    return min(1.0, strength)


def _path(
    notes: list[DettatoEvent],
    prominence: list[float],
    register: int | None,
    cancelled: CancelCheck | None,
) -> list[DettatoEvent]:
    """Maximum-score monophonic path, with a rest allowed between any two phrases."""
    # Every event can start a phrase. After a long gap only the best completed
    # prefix matters. Compare individual transitions within the last 0.8 s.
    scores: list[float] = []
    parents: list[int] = []
    by_end = sorted(range(len(notes)), key=lambda i: (notes[i].end_seconds, i))
    expired = 0
    active: dict[int, None] = {}
    prefix_score, prefix_index = 0.0, -1
    for index, event in enumerate(notes):
        if cancelled and cancelled():
            raise InterruptedError("Melodieerkennung abgebrochen.")
        start = event.start_seconds
        while expired < len(by_end) and notes[by_end[expired]].end_seconds <= start - 0.8:
            prior = by_end[expired]
            active.pop(prior, None)
            if scores[prior] > prefix_score:
                prefix_score, prefix_index = scores[prior], prior
            expired += 1
        duration = event.duration_seconds
        # Accumulate support throughout a held note so repeated backing hits
        # do not win simply by earning more attacks.
        support = 0.60 * event.confidence + 0.40 * prominence[index]
        reward = (0.18 + duration) * (0.48 + support)
        reward -= 0.13 + (0.10 if event.inserted else 0.0)
        if duration < 0.09:
            reward -= 0.08
        pitch = event.midi_note
        if register is None:
            # Soft prior only. Score low voices before considering violin range.
            reward -= min(0.65, max(0, 60 - pitch) * 0.028) * (duration + 0.1)
        else:
            reward -= min(0.85, abs(pitch - register) * 0.045) * (duration + 0.1)
        best, parent = prefix_score, prefix_index
        for prior in active:
            previous = notes[prior]
            gap = start - previous.end_seconds
            if (start - previous.start_seconds < MIN_NOTE_LENGTH_SECONDS
                    or gap < -min(0.12, previous.duration_seconds * 0.38)):
                continue
            distance = abs(pitch - previous.midi_note)
            continuity = 0.26 - 0.033 * distance - 0.065 * max(0, distance - 5)
            if distance == 0:
                continuity = 0.01
            # A rest relaxes the pitch constraint. Do not fill it with a
            # distant bass attack just to cover every instant of the song.
            connection = continuity * max(0.0, 1.0 - max(0, gap) / 0.8)
            connection -= 0.40 * max(0, -gap) / previous.duration_seconds
            value = scores[prior] + connection
            if value > best:
                best, parent = value, prior
        scores.append(best + reward)
        parents.append(parent)
        active[index] = None

    last = max(range(len(notes)), key=scores.__getitem__)
    path = []
    while last >= 0 and scores[last] > 0:
        path.append(notes[last])
        last = parents[last]
    return path[::-1]


@lru_cache(maxsize=128)
def _playable(pitch: int) -> bool:
    return bool(enumerate_fingerings(pitch, maximum_position=MAX_POSITION))


def violin_octave(notes: tuple[DetectedNote, ...]) -> int:
    """Preserve intervals. Shift the whole line only if every pitch fits."""
    pitches = {n.midi_note for n in notes}
    for octaves in (0, 1, -1, 2, -2, 3, -3, 4, -4):
        if all(_playable(p + 12 * octaves) for p in pitches):
            return octaves
    return 0


def lead_candidates(
    evidence: tuple[DettatoEvent, ...],
    mono_16k: np.ndarray,
    duration_seconds: float,
    tempo_bpm: float | None,
    *,
    cancelled: CancelCheck | None = None,
) -> tuple[MelodyCandidate, ...]:
    """Rank the lead and distinct register alternatives with original attack times."""
    notes = []
    for event in evidence:
        start, end = max(0.0, event.start_seconds), min(duration_seconds, event.end_seconds)
        if (event.confidence >= 0.45 and 0 <= event.midi_note <= 127
                and end - start >= 0.06):
            notes.append(replace(event, start_seconds=start, end_seconds=end))
    if not notes:
        return ()
    notes.sort(key=lambda e: (e.start_seconds, e.midi_note, e.end_seconds, -e.confidence, e.inserted))
    window = np.hanning(1536)
    salience = []
    for event in notes:
        if cancelled and cancelled():
            raise InterruptedError("Melodieerkennung abgebrochen.")
        salience.append(_prominence(mono_16k, event, window))

    lines: list[MelodyCandidate] = []
    for label, register in (("Hauptmelodie", None), ("Oberstimme", 77), ("Mittlere Stimme", 63)):
        path = _path(notes, salience, register, cancelled)
        events = []
        for i, event in enumerate(path):
            end = event.end_seconds
            if i + 1 < len(path):
                end = min(end, path[i + 1].start_seconds)
            rhythmic, certainty = suggest_rhythmic_value(end - event.start_seconds, tempo_bpm)
            events.append(DetectedNote(
                event.midi_note, event.start_seconds, end, event.confidence, rhythmic, certainty,
            ))
        original = tuple(events)
        if not original or any(line.notes == original for line in lines):
            continue
        score = sum(n.confidence * n.duration_seconds for n in original) / sum(n.duration_seconds for n in original)
        octaves = violin_octave(original)
        if octaves:
            shifted = tuple(replace(n, midi_note=n.midi_note + octaves * 12) for n in original)
            lines.append(MelodyCandidate(f"{label} · Geige ({octaves:+d} Okt.)", score, shifted))
        lines.append(MelodyCandidate(f"{label} · Originaltonhöhe", score, original))
    return tuple(lines)
