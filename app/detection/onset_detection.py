"""Spectral-flux onset detection using a short-time FFT."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks


@dataclass(frozen=True)
class OnsetAnalysis:
    frame_times: tuple[float, ...]
    strength: tuple[float, ...]
    onset_times: tuple[float, ...]
    onset_strengths: tuple[float, ...]


def detect_onsets(
    audio: np.ndarray,
    sample_rate: int,
    *,
    fft_size: int = 2048,
    hop_size: int = 256,
) -> OnsetAnalysis:
    """Detect note attacks from positive spectral change and adaptive peak picking."""
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1, dtype=np.float64).astype(np.float32)
    if mono.ndim != 1 or len(mono) == 0 or sample_rate <= 0:
        raise ValueError("Onset-Erkennung benötigt nichtleeres Mono-Audio und eine gültige Sample-Rate.")
    if fft_size < 256 or hop_size < 1:
        raise ValueError("fft_size muss mindestens 256 und hop_size positiv sein.")

    window = np.hanning(fft_size).astype(np.float32)
    centers = np.arange(0, len(mono), hop_size, dtype=np.int64)
    strength = np.zeros(len(centers), dtype=np.float64)
    previous_magnitude: np.ndarray | None = None
    for index, center in enumerate(centers):
        start = int(center) - fft_size // 2
        frame = np.zeros(fft_size, dtype=np.float32)
        source_left = max(0, start)
        source_right = min(len(mono), start + fft_size)
        if source_right > source_left:
            target_left = source_left - start
            frame[target_left : target_left + source_right - source_left] = mono[source_left:source_right]
        magnitude = np.abs(np.fft.rfft(frame * window)).astype(np.float32)
        if previous_magnitude is not None:
            positive_change = np.maximum(magnitude - previous_magnitude, 0.0)
            strength[index] = float(positive_change.sum() / max(float(magnitude.sum()), 1e-12))
        previous_magnitude = magnitude

    if len(strength) >= 5:
        smoothed = median_filter(strength, size=5, mode="nearest")
    else:
        smoothed = strength
    center_value = float(np.median(smoothed))
    deviation = float(np.median(np.abs(smoothed - center_value)))
    percentile_floor = float(np.percentile(smoothed, 75.0))
    threshold = max(center_value + 3.0 * deviation, percentile_floor * 1.25, 1e-5)
    minimum_distance = max(1, round(0.075 * sample_rate / hop_size))
    peak_indices, _ = find_peaks(
        smoothed,
        height=threshold,
        prominence=max(deviation, threshold * 0.2),
        distance=minimum_distance,
    )
    onset_indices = peak_indices.tolist()
    if float(np.max(np.abs(mono))) > 1e-7 and (not onset_indices or onset_indices[0] > minimum_distance):
        onset_indices.insert(0, 0)
    onset_times = tuple(float(centers[index] / sample_rate) for index in onset_indices)
    onset_strengths = tuple(float(smoothed[index]) for index in onset_indices)
    return OnsetAnalysis(
        frame_times=tuple(float(center / sample_rate) for center in centers),
        strength=tuple(float(value) for value in smoothed),
        onset_times=onset_times,
        onset_strengths=onset_strengths,
    )
