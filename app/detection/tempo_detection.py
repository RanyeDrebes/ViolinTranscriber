"""Tempo, beat-grid and tentative meter proposals from an onset envelope."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import fftconvolve, find_peaks

from app.detection.onset_detection import OnsetAnalysis


@dataclass(frozen=True)
class TempoEstimate:
    bpm: float | None
    confidence: float
    beat_times: tuple[float, ...]
    meter_suggestion: str | None
    meter_confidence: float


def estimate_tempo(
    onset_analysis: OnsetAnalysis,
    duration_seconds: float,
    *,
    minimum_bpm: float = 45.0,
    maximum_bpm: float = 220.0,
) -> TempoEstimate:
    # A couple of attacks cannot establish a recurring pulse. Avoid returning
    # a confident-looking BPM from a lone note change or a short clip.
    if len(onset_analysis.onset_times) < 4:
        return TempoEstimate(None, 0.0, (), None, 0.0)
    times = np.asarray(onset_analysis.frame_times, dtype=np.float64)
    strength = np.asarray(onset_analysis.strength, dtype=np.float64)
    if len(times) < 8 or float(np.max(strength, initial=0.0)) < 1e-5:
        return TempoEstimate(None, 0.0, (), None, 0.0)
    sample_period = float(np.median(np.diff(times)))
    if sample_period <= 0:
        return TempoEstimate(None, 0.0, (), None, 0.0)
    centered = strength - float(np.mean(strength))
    autocorrelation = fftconvolve(centered, centered[::-1], mode="full")[len(centered) - 1 :]
    zero_lag = max(float(autocorrelation[0]), 1e-12)
    minimum_lag = max(1, int(60.0 / maximum_bpm / sample_period))
    maximum_lag = min(len(autocorrelation) - 1, int(60.0 / minimum_bpm / sample_period))
    if maximum_lag <= minimum_lag:
        return TempoEstimate(None, 0.0, (), None, 0.0)
    lag_region = autocorrelation[minimum_lag : maximum_lag + 1]
    peak_indices, _ = find_peaks(lag_region)
    if len(peak_indices) == 0:
        peak_indices = np.array([int(np.argmax(lag_region))])
    lag = int(peak_indices[np.argmax(lag_region[peak_indices])]) + minimum_lag
    bpm = 60.0 / (lag * sample_period)
    confidence = float(np.clip(autocorrelation[lag] / zero_lag, 0.0, 1.0))

    beat_period = 60.0 / bpm
    step = max(sample_period, min(0.02, beat_period / 32.0))
    offsets = np.arange(0.0, beat_period, step)
    best_phase = 0.0
    best_score = -np.inf
    for phase in offsets:
        beat_grid = phase + np.arange(max(1, int((duration_seconds - phase) / beat_period) + 1)) * beat_period
        beat_grid = beat_grid[beat_grid < duration_seconds]
        if len(beat_grid) == 0:
            continue
        score = float(np.sum(np.interp(beat_grid, times, strength, left=0.0, right=0.0)))
        if score > best_score:
            best_score = score
            best_phase = float(phase)
    beat_count = max(0, int(np.floor((duration_seconds - best_phase) / beat_period)) + 1)
    beat_times = tuple(float(best_phase + index * beat_period) for index in range(beat_count))

    meter_suggestion: str | None = None
    meter_confidence = 0.0
    if len(beat_times) >= 8:
        accents = np.interp(np.asarray(beat_times), times, strength, left=0.0, right=0.0)
        meter_scores: list[tuple[float, int]] = []
        for beats_per_bar in (2, 3, 4):
            beat_groups = [accents[index::beats_per_bar] for index in range(beats_per_bar)]
            group_means = np.array(
                [float(np.mean(group)) if len(group) else 0.0 for group in beat_groups],
                dtype=np.float64,
            )
            other_mean = float(np.mean(group_means[1:])) if beats_per_bar > 1 else 0.0
            score = (float(group_means[0]) - other_mean) / max(float(np.mean(group_means)), 1e-8)
            meter_scores.append((score, beats_per_bar))
        meter_score, beats_per_bar = max(meter_scores)
        meter_suggestion = f"{beats_per_bar}/4"
        meter_confidence = float(np.clip((meter_score + 0.25) / 1.25, 0.0, 1.0))
    return TempoEstimate(bpm, confidence, beat_times, meter_suggestion, meter_confidence)


def suggest_rhythmic_value(duration_seconds: float, bpm: float | None) -> tuple[str, float]:
    """Quantize a detected duration to a nearby conventional note value as a proposal."""
    if bpm is None or bpm <= 0 or duration_seconds <= 0:
        return "—", 0.0
    beat_duration = duration_seconds * bpm / 60.0
    values = (
        (0.25, "Sechzehntel"),
        (0.5, "Achtel"),
        (0.75, "punktiertes Achtel"),
        (1.0, "Viertel"),
        (1.5, "punktiertes Viertel"),
        (2.0, "Halbe"),
        (3.0, "punktierte Halbe"),
        (4.0, "Ganze"),
    )
    closest, label = min(values, key=lambda item: abs(item[0] - beat_duration))
    error = abs(closest - beat_duration) / max(closest, 0.25)
    confidence = float(np.clip(1.0 - error, 0.0, 1.0))
    if error > 0.35:
        return f"≈ {beat_duration:.1f} Schläge", confidence
    return label, confidence
