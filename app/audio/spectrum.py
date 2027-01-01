"""Deterministic classical spectrum analysis for imported audio."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from app.audio.loader import AudioLoadError


@dataclass(frozen=True)
class SpectrumAnalysis:
    sample_rate: int
    frequencies_hz: tuple[float, ...]
    levels_db: tuple[float, ...]
    centroid_hz: float
    rolloff_85_hz: float
    dominant_peaks_hz: tuple[float, ...]
    windows_analyzed: int


def analyze_spectrum(path: str | Path, fft_size: int = 4096) -> SpectrumAnalysis:
    """Average Hann-window FFT power from deterministic sections of a file."""
    if fft_size < 256 or fft_size & (fft_size - 1):
        raise ValueError("fft_size muss eine Zweierpotenz ab 256 sein.")

    audio_path = Path(path)
    try:
        with sf.SoundFile(audio_path, mode="r") as source:
            frame_count = len(source)
            sample_rate = int(source.samplerate)
            if frame_count == 0 or sample_rate <= 0:
                raise AudioLoadError("Die Audiodatei enthält keine analysierbaren Samples.")

            section_frames = min(frame_count, sample_rate * 4)
            section_starts = sorted(
                {
                    0,
                    max(0, (frame_count - section_frames) // 2),
                    max(0, frame_count - section_frames),
                }
            )
            hop_size = fft_size // 2
            window = np.hanning(fft_size).astype(np.float64)
            power_sum = np.zeros(fft_size // 2 + 1, dtype=np.float64)
            windows_analyzed = 0

            for start in section_starts:
                source.seek(start)
                audio = source.read(frames=section_frames, dtype="float32", always_2d=True)
                if audio.size == 0:
                    continue
                if not np.isfinite(audio).all():
                    raise AudioLoadError("Die Datei enthält ungültige Samples (NaN oder unendlich).")
                mono = audio.mean(axis=1, dtype=np.float64)

                offsets = range(0, max(1, len(mono) - fft_size + 1), hop_size)
                for offset in offsets:
                    frame = np.zeros(fft_size, dtype=np.float64)
                    part = mono[offset : offset + fft_size]
                    frame[: len(part)] = part
                    magnitude = np.abs(np.fft.rfft(frame * window))
                    power_sum += magnitude * magnitude
                    windows_analyzed += 1
    except AudioLoadError:
        raise
    except (OSError, RuntimeError) as exc:
        raise AudioLoadError(f"Spektrumanalyse fehlgeschlagen: {exc}") from exc

    if windows_analyzed == 0:
        raise AudioLoadError("Es konnten keine FFT-Fenster aus der Datei gelesen werden.")

    mean_power = power_sum / windows_analyzed
    frequencies = np.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
    peak_power = float(mean_power.max())
    if peak_power <= 0.0:
        levels_db = np.full(mean_power.shape, -90.0, dtype=np.float64)
    else:
        levels_db = np.maximum(10.0 * np.log10(np.maximum(mean_power / peak_power, 1e-9)), -90.0)

    total_power = float(mean_power.sum())
    centroid = float(np.dot(frequencies, mean_power) / total_power) if total_power > 0 else 0.0
    cumulative = np.cumsum(mean_power)
    rolloff_index = int(np.searchsorted(cumulative, total_power * 0.85)) if total_power > 0 else 0
    rolloff_index = min(rolloff_index, len(frequencies) - 1)

    local_peaks = np.flatnonzero(
        (mean_power[1:-1] > mean_power[:-2]) & (mean_power[1:-1] >= mean_power[2:])
    ) + 1
    local_peaks = local_peaks[frequencies[local_peaks] >= 40.0]
    peak_order = sorted(local_peaks.tolist(), key=lambda index: float(mean_power[index]), reverse=True)
    dominant = tuple(float(frequencies[index]) for index in peak_order[:5])

    return SpectrumAnalysis(
        sample_rate=sample_rate,
        frequencies_hz=tuple(float(value) for value in frequencies),
        levels_db=tuple(float(value) for value in levels_db),
        centroid_hz=centroid,
        rolloff_85_hz=float(frequencies[rolloff_index]),
        dominant_peaks_hz=dominant,
        windows_analyzed=windows_analyzed,
    )
