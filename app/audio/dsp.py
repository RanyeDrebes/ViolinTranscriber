"""Optional, local DSP post-processing for saved audio stems."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np


ProgressCallback = Callable[[float, str], None]


@dataclass(frozen=True)
class DSPSettings:
    frequency_filter_enabled: bool = False
    low_cut_hz: float = 0.0
    high_cut_hz: float = 0.0
    spectral_mask_enabled: bool = False
    spectral_threshold_db: float = -48.0
    noise_reduction_enabled: bool = False
    noise_strength: float = 0.8
    hpss_enabled: bool = False
    phase_cancel_enabled: bool = False
    mid_side_enabled: bool = False

    def __post_init__(self) -> None:
        if self.low_cut_hz < 0 or self.high_cut_hz < 0:
            raise ValueError("Frequenzgrenzen dürfen nicht negativ sein.")
        if self.frequency_filter_enabled and not (self.low_cut_hz or self.high_cut_hz):
            raise ValueError("Für den Frequenzfilter muss mindestens eine Grenzfrequenz gesetzt sein.")
        if not -100 <= self.spectral_threshold_db <= -6:
            raise ValueError("Der Maskierungs-Schwellwert muss zwischen −100 und −6 dB liegen.")
        if not 0 <= self.noise_strength <= 2:
            raise ValueError("Die Rauschreduzierung muss zwischen 0 und 2 liegen.")

    @property
    def has_frequency_filter(self) -> bool:
        return self.frequency_filter_enabled

    @property
    def has_linear_processing(self) -> bool:
        return (
            self.has_frequency_filter
            or self.spectral_mask_enabled
            or self.noise_reduction_enabled
        )


def _validate_audio(audio: np.ndarray, sample_rate: int) -> np.ndarray:
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 1:
        samples = samples[:, None]
    if samples.ndim != 2 or samples.shape[0] == 0 or samples.shape[1] not in (1, 2):
        raise ValueError("Erwartet wird nichtleeres Mono- oder Stereo-Audio.")
    if sample_rate <= 0:
        raise ValueError("Die Sample-Rate muss größer als 0 sein.")
    if not np.isfinite(samples).all():
        raise ValueError("Die Eingabe enthält ungültige Samples.")
    return np.ascontiguousarray(samples)


def _frequency_filter(audio: np.ndarray, sample_rate: int, settings: DSPSettings) -> np.ndarray:
    from scipy.signal import butter, sosfilt, sosfiltfilt

    nyquist = sample_rate / 2.0
    low = settings.low_cut_hz
    high = settings.high_cut_hz
    if low >= nyquist or high >= nyquist:
        raise ValueError(f"Frequenzgrenzen müssen unterhalb der Nyquist-Frequenz ({nyquist:.0f} Hz) liegen.")
    if low and high and low >= high:
        raise ValueError("Der Hochpass muss unterhalb des Tiefpasses liegen.")

    if low and high:
        critical, filter_type = [low, high], "bandpass"
    elif low:
        critical, filter_type = low, "highpass"
    else:
        critical, filter_type = high, "lowpass"
    sections = butter(4, critical, btype=filter_type, fs=sample_rate, output="sos")
    try:
        filtered = sosfiltfilt(sections, audio, axis=0)
    except ValueError:
        # Very short selections can be shorter than filtfilt's reflection pad.
        filtered = sosfilt(sections, audio, axis=0)
    return np.asarray(filtered, dtype=np.float32)


def _stft_map(
    audio: np.ndarray,
    sample_rate: int,
    transform: Callable[[np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply a complex-STFT transform channel by channel with bounded temporaries."""
    from scipy.signal import stft

    frame_size = min(2048, len(audio))
    hop_size = max(1, frame_size // 2)
    overlap = frame_size - hop_size
    reconstructed_channels: list[np.ndarray] = []
    for channel in range(audio.shape[1]):
        _, _, spectrum = stft(
            audio[:, channel],
            fs=sample_rate,
            window="hann",
            nperseg=frame_size,
            noverlap=overlap,
            boundary="zeros",
            padded=True,
        )
        transformed = transform(spectrum)
        reconstructed_channels.append(
            _istft_channel(transformed, sample_rate, frame_size, overlap, len(audio))
        )
    return np.column_stack(reconstructed_channels)


def _istft_channel(
    spectrum: np.ndarray,
    sample_rate: int,
    frame_size: int,
    overlap: int,
    sample_count: int,
) -> np.ndarray:
    from scipy.signal import istft

    _, reconstructed = istft(
        spectrum,
        fs=sample_rate,
        window="hann",
        nperseg=frame_size,
        noverlap=overlap,
        boundary=True,
    )
    if len(reconstructed) < sample_count:
        reconstructed = np.pad(reconstructed, (0, sample_count - len(reconstructed)))
    return np.asarray(reconstructed[:sample_count], dtype=np.float32)


def _spectral_mask(audio: np.ndarray, sample_rate: int, threshold_db: float) -> np.ndarray:
    def apply(spectrum: np.ndarray) -> np.ndarray:
        magnitude = np.abs(spectrum)
        frame_peak = np.maximum(np.max(magnitude, axis=0, keepdims=True), 1e-12)
        relative_db = 20.0 * np.log10(np.maximum(magnitude, 1e-12) / frame_peak)
        fade_start = threshold_db - 6.0
        mask = np.clip((relative_db - fade_start) / 12.0, 0.0, 1.0)
        return spectrum * mask

    return _stft_map(audio, sample_rate, apply)


def _reduce_stationary_noise(audio: np.ndarray, sample_rate: int, strength: float) -> np.ndarray:
    def apply(spectrum: np.ndarray) -> np.ndarray:
        magnitude = np.abs(spectrum)
        # A low percentile across time estimates the stationary spectral floor.
        noise_floor = np.percentile(magnitude, 20.0, axis=1, keepdims=True)
        remaining = np.maximum(magnitude - strength * noise_floor, 0.0)
        mask = remaining / np.maximum(magnitude, 1e-12)
        return spectrum * mask

    return _stft_map(audio, sample_rate, apply)


def _hpss(audio: np.ndarray, sample_rate: int) -> tuple[np.ndarray, np.ndarray]:
    from scipy.ndimage import median_filter
    from scipy.signal import stft

    frame_size = min(2048, len(audio))
    hop_size = max(1, frame_size // 2)
    overlap = frame_size - hop_size
    harmonic_channels: list[np.ndarray] = []
    percussive_channels: list[np.ndarray] = []
    for channel in range(audio.shape[1]):
        _, _, spectrum = stft(
            audio[:, channel],
            fs=sample_rate,
            window="hann",
            nperseg=frame_size,
            noverlap=overlap,
            boundary="zeros",
            padded=True,
        )
        magnitude = np.abs(spectrum)
        harmonic_estimate = median_filter(magnitude, size=(1, 15), mode="reflect")
        percussive_estimate = median_filter(magnitude, size=(17, 1), mode="reflect")
        harmonic_power = np.square(harmonic_estimate)
        percussive_power = np.square(percussive_estimate)
        harmonic_mask = harmonic_power / np.maximum(harmonic_power + percussive_power, 1e-12)
        harmonic_channels.append(
            _istft_channel(spectrum * harmonic_mask, sample_rate, frame_size, overlap, len(audio))
        )
        percussive_channels.append(
            _istft_channel(spectrum * (1.0 - harmonic_mask), sample_rate, frame_size, overlap, len(audio))
        )
    return np.column_stack(harmonic_channels), np.column_stack(percussive_channels)


def process_audio(
    audio: np.ndarray,
    sample_rate: int,
    settings: DSPSettings,
    progress: ProgressCallback | None = None,
) -> dict[str, np.ndarray]:
    """Return processed and optional analysis stems without modifying the input."""
    source = _validate_audio(audio, sample_rate)
    if not (
        settings.has_linear_processing
        or settings.hpss_enabled
        or settings.phase_cancel_enabled
        or settings.mid_side_enabled
    ):
        raise ValueError("Aktiviere mindestens einen DSP-Schritt.")
    if (settings.mid_side_enabled or settings.phase_cancel_enabled) and source.shape[1] != 2:
        raise ValueError("Mid-Side und Phasenauslöschung benötigen eine Stereoquelle mit zwei Kanälen.")

    processed = source.copy()
    total_steps = (
        int(settings.has_frequency_filter)
        + int(settings.spectral_mask_enabled)
        + int(settings.noise_reduction_enabled)
        + int(settings.hpss_enabled)
        + int(settings.phase_cancel_enabled)
        + int(settings.mid_side_enabled)
    )
    completed = 0

    def report(message: str) -> None:
        nonlocal completed
        completed += 1
        if progress:
            progress(completed / total_steps, message)

    def announce(message: str) -> None:
        if progress:
            progress(completed / total_steps, message)

    if settings.has_frequency_filter:
        announce("Frequenzfilter läuft …")
        processed = _frequency_filter(processed, sample_rate, settings)
        report("Frequenzfilter angewendet")
    if settings.spectral_mask_enabled:
        announce("Spektrale Maske läuft …")
        processed = _spectral_mask(processed, sample_rate, settings.spectral_threshold_db)
        report("Spektrale Maske angewendet")
    if settings.noise_reduction_enabled:
        announce("Rauschreduzierung läuft …")
        processed = _reduce_stationary_noise(processed, sample_rate, settings.noise_strength)
        report("Stationäre Rauschanteile reduziert")

    outputs: dict[str, np.ndarray] = {}
    if settings.has_linear_processing:
        outputs["Processed (DSP)"] = processed
    if settings.hpss_enabled:
        announce("HPSS berechnet harmonische und perkussive Anteile …")
        harmonic, percussive = _hpss(processed, sample_rate)
        outputs["Harmonic"] = harmonic
        outputs["Percussive"] = percussive
        report("Harmonic/Percussive-Split abgeschlossen")
    if settings.phase_cancel_enabled:
        announce("Phasenauslöschung berechnet L−R …")
        outputs["Center-cancelled (L-R)/2"] = ((processed[:, 0] - processed[:, 1]) * 0.5).astype(
            np.float32
        )[:, None]
        report("Phasenauslöschung abgeschlossen")
    if settings.mid_side_enabled:
        announce("Mid-Side wird getrennt …")
        left, right = processed[:, 0], processed[:, 1]
        outputs["Mid"] = ((left + right) * 0.5).astype(np.float32)[:, None]
        outputs["Side"] = ((left - right) * 0.5).astype(np.float32)[:, None]
        report("Mid-Side-Split abgeschlossen")

    if progress:
        progress(1.0, "DSP-Nachbearbeitung abgeschlossen")
    return {name: _validate_audio(samples, sample_rate) for name, samples in outputs.items()}
