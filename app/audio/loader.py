"""Read audio metadata and a compact waveform without changing source files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import math

import numpy as np
import soundfile as sf


SUPPORTED_SUFFIXES = {".wav", ".mp3", ".flac", ".ogg"}


class AudioLoadError(Exception):
    """An audio file could not be opened or summarized."""


@dataclass(frozen=True)
class AudioSummary:
    path: Path
    duration_seconds: float
    sample_rate: int
    channels: int
    bit_depth: int | None
    rms_dbfs: float
    peak_dbfs: float
    stereo_correlation: float | None
    waveform_min: tuple[float, ...]
    waveform_max: tuple[float, ...]


def _dbfs(amplitude: float) -> float:
    if amplitude <= 0.0:
        return float("-inf")
    return 20.0 * math.log10(amplitude)


def _bit_depth(subtype: str) -> int | None:
    parts = subtype.rsplit("_", maxsplit=1)
    if len(parts) == 2 and parts[1].isdigit():
        return int(parts[1])
    if subtype == "FLOAT":
        return 32
    if subtype == "PCM_U8":
        return 8
    return None


def load_audio_summary(path: str | Path, waveform_bins: int = 1800) -> AudioSummary:
    """Summarize an audio file in bounded memory using streamed reads.

    Only statistics and min/max waveform points are retained. The source file is
    opened read-only and is never rewritten or normalized.
    """
    audio_path = Path(path).expanduser().resolve()
    if audio_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise AudioLoadError("Unterstützt werden WAV, MP3, FLAC und OGG.")
    if waveform_bins < 1:
        raise ValueError("waveform_bins muss mindestens 1 sein.")

    try:
        with sf.SoundFile(audio_path, mode="r") as source:
            frame_count = len(source)
            sample_rate = int(source.samplerate)
            channels = int(source.channels)
            subtype = source.subtype
            if frame_count == 0 or sample_rate <= 0 or channels <= 0:
                raise AudioLoadError("Die Audiodatei enthält keine abspielbaren Samples.")

            bin_count = min(waveform_bins, frame_count)
            frames_per_bin = math.ceil(frame_count / bin_count)
            minima: list[float] = []
            maxima: list[float] = []
            sum_squares = 0.0
            sample_count = 0
            peak = 0.0
            left_sum = right_sum = left_sq = right_sq = cross_sum = 0.0
            stereo_count = 0

            while True:
                block = source.read(frames=frames_per_bin, dtype="float32", always_2d=True)
                if block.size == 0:
                    break
                if not np.isfinite(block).all():
                    raise AudioLoadError("Die Datei enthält ungültige Samples (NaN oder unendlich).")

                mix = block.mean(axis=1, dtype=np.float64)
                minima.append(float(mix.min()))
                maxima.append(float(mix.max()))
                sum_squares += float(np.square(block, dtype=np.float64).sum())
                sample_count += int(block.size)
                peak = max(peak, float(np.max(np.abs(block))))

                if channels >= 2:
                    left = block[:, 0].astype(np.float64, copy=False)
                    right = block[:, 1].astype(np.float64, copy=False)
                    left_sum += float(left.sum())
                    right_sum += float(right.sum())
                    left_sq += float(np.dot(left, left))
                    right_sq += float(np.dot(right, right))
                    cross_sum += float(np.dot(left, right))
                    stereo_count += len(block)

    except AudioLoadError:
        raise
    except (OSError, RuntimeError) as exc:
        raise AudioLoadError(
            f"Die Audiodatei konnte nicht gelesen werden: {exc}. "
            "Prüfe, ob die Datei vollständig und das Audioformat lokal unterstützt ist."
        ) from exc

    rms = math.sqrt(sum_squares / sample_count) if sample_count else 0.0
    correlation: float | None = None
    if stereo_count:
        covariance = cross_sum - (left_sum * right_sum / stereo_count)
        left_variance = left_sq - (left_sum * left_sum / stereo_count)
        right_variance = right_sq - (right_sum * right_sum / stereo_count)
        denominator = math.sqrt(max(left_variance, 0.0) * max(right_variance, 0.0))
        if denominator > 1e-12:
            correlation = max(-1.0, min(1.0, covariance / denominator))

    return AudioSummary(
        path=audio_path,
        duration_seconds=frame_count / sample_rate,
        sample_rate=sample_rate,
        channels=channels,
        bit_depth=_bit_depth(subtype),
        rms_dbfs=_dbfs(rms),
        peak_dbfs=_dbfs(peak),
        stereo_correlation=correlation,
        waveform_min=tuple(minima),
        waveform_max=tuple(maxima),
    )
