"""Data models for pitch, onset, rhythm and melody analysis."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PitchCandidate:
    midi_note: int
    confidence: float
    yin_confidence: float
    harmonic_score: float

    @property
    def frequency_hz(self) -> float:
        return 440.0 * 2.0 ** ((self.midi_note - 69) / 12.0)


@dataclass(frozen=True)
class PitchFrame:
    time_seconds: float
    rms: float
    candidates: tuple[PitchCandidate, ...]


@dataclass(frozen=True)
class DetectedNote:
    midi_note: int
    start_seconds: float
    end_seconds: float
    confidence: float
    rhythmic_value: str = "—"
    rhythm_confidence: float = 0.0

    @property
    def note_name(self) -> str:
        names = ("C", "Cis", "D", "Dis", "E", "F", "Fis", "G", "Gis", "A", "B", "H")
        pitch_class = self.midi_note % 12
        octave = self.midi_note // 12 - 1
        return f"{names[pitch_class]}{octave}"

    @property
    def frequency_hz(self) -> float:
        return 440.0 * 2.0 ** ((self.midi_note - 69) / 12.0)

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


@dataclass(frozen=True)
class MelodyCandidate:
    label: str
    score: float
    notes: tuple[DetectedNote, ...]


@dataclass(frozen=True)
class NoteDetectionResult:
    source_path: Path
    sample_rate: int
    duration_seconds: float
    frames_analyzed: int
    onset_times: tuple[float, ...]
    beat_times: tuple[float, ...]
    tempo_bpm: float | None
    tempo_confidence: float
    meter_suggestion: str | None
    meter_confidence: float
    candidates: tuple[MelodyCandidate, ...]
