"""Adapter for the optional, local-only audio-separator Python runtime."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
import hashlib
from math import gcd
import time

import numpy as np

from app.separation.base_separator import (
    AudioSeparator,
    CancelCheck,
    ModelInfo,
    ProgressCallback,
    SeparationResult,
    SeparationSettings,
    StemAudio,
)


class SeparationError(Exception):
    """Separation failed or the optional local runtime is unavailable."""


class AudioSeparatorAdapter(AudioSeparator):
    def __init__(self, model: ModelInfo) -> None:
        self._model = model
        self._last_stems: tuple[str, ...] = ()

    def get_available_stems(self) -> tuple[str, ...]:
        return self._last_stems

    def get_model_info(self) -> ModelInfo:
        return self._model

    @staticmethod
    def _describe_backend(separator) -> str:
        instance = getattr(separator, "model_instance", None)
        if instance is not None:
            for name in dir(instance):
                try:
                    value = getattr(instance, name)
                except Exception:
                    continue
                provider_reader = getattr(value, "get_providers", None)
                if callable(provider_reader):
                    try:
                        providers = provider_reader()
                    except Exception:
                        providers = []
                    if providers:
                        return "ONNX Runtime · " + ", ".join(str(provider) for provider in providers)
            torch_device = getattr(instance, "torch_device", None)
            if torch_device is not None:
                return f"PyTorch · {torch_device}"
        return "audio-separator · automatischer Backend-Fallback (Provider nicht auslesbar)"

    @staticmethod
    def _sha256(path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    @staticmethod
    def _crossfade(previous: np.ndarray, current: np.ndarray, overlap: int) -> np.ndarray:
        overlap = max(0, min(overlap, len(previous), len(current)))
        if overlap == 0:
            return np.concatenate((previous, current), axis=0)
        ramp = np.linspace(0.0, 1.0, overlap, endpoint=True, dtype=np.float32)[:, None]
        blended = previous[-overlap:] * (1.0 - ramp) + current[:overlap] * ramp
        return np.concatenate((previous[:-overlap], blended, current[overlap:]), axis=0)

    @staticmethod
    def _mix_minus_vocals(
        source: np.ndarray,
        source_rate: int,
        vocals: np.ndarray,
        output_rate: int,
    ) -> np.ndarray:
        """Build a clearly labeled DSP residual aligned to the model's vocal stem."""
        if source_rate <= 0 or output_rate <= 0:
            raise SeparationError("Ungültige Sample-Rate für den DSP-Instrumentalvergleich.")
        if source.ndim != 2 or vocals.ndim != 2:
            raise SeparationError("Originalmix und Vocal-Stem müssen als Audio-Arrays vorliegen.")
        source_channels = source
        if source_channels.shape[1] == 1 and vocals.shape[1] == 2:
            source_channels = np.repeat(source_channels, 2, axis=1)
        elif source_channels.shape[1] == 2 and vocals.shape[1] == 1:
            source_channels = np.mean(source_channels, axis=1, keepdims=True)
        elif source_channels.shape[1] != vocals.shape[1]:
            raise SeparationError("Die Kanäle von Originalmix und Vocal-Stem lassen sich nicht angleichen.")

        target_length = round(len(source_channels) * output_rate / source_rate)
        if source_rate == output_rate:
            mix = source_channels.copy()
        else:
            try:
                from scipy.signal import resample_poly

                divisor = gcd(source_rate, output_rate)
                mix = resample_poly(
                    source_channels,
                    output_rate // divisor,
                    source_rate // divisor,
                    axis=0,
                ).astype(np.float32, copy=False)
            except ImportError:
                # The separation extra includes SciPy. This fallback keeps custom
                # separator implementations usable without making it a base dependency.
                old_positions = np.arange(len(source_channels), dtype=np.float64)
                new_positions = np.arange(target_length, dtype=np.float64) * source_rate / output_rate
                mix = np.column_stack(
                    [np.interp(new_positions, old_positions, source_channels[:, channel])
                     for channel in range(source_channels.shape[1])]
                ).astype(np.float32)

        if len(mix) > target_length:
            mix = mix[:target_length]
        elif len(mix) < target_length:
            mix = np.pad(mix, ((0, target_length - len(mix)), (0, 0)))
        aligned_mix = np.zeros_like(vocals, dtype=np.float32)
        common_length = min(len(vocals), len(mix))
        aligned_mix[:common_length] = mix[:common_length]
        vocal_energy = float(np.sum(vocals.astype(np.float64) ** 2))
        if vocal_energy > 1e-12:
            fitted_gain = float(
                np.sum(aligned_mix.astype(np.float64) * vocals.astype(np.float64)) / vocal_energy
            )
            fitted_gain = float(np.clip(fitted_gain, 0.5, 2.0))
        else:
            fitted_gain = 1.0
        return aligned_mix - vocals * fitted_gain

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int,
        settings: SeparationSettings,
        progress: ProgressCallback | None = None,
        cancelled: CancelCheck | None = None,
    ) -> SeparationResult:
        started = time.perf_counter()
        model_path = settings.model_path.expanduser().resolve()
        if not model_path.is_file():
            raise SeparationError(
                "Modelldatei fehlt. Der Adapter lädt niemals selbstständig Modellgewichte herunter."
            )
        if self._model.sha256 and self._sha256(model_path) != self._model.sha256:
            raise SeparationError("SHA-256 der lokalen Modelldatei stimmt nicht mehr mit dem Inventar überein.")
        if sample_rate <= 0:
            raise SeparationError("Ungültige Audio-Sample-Rate.")
        source = np.asarray(audio, dtype=np.float32)
        if source.ndim == 1:
            source = source[:, None]
        if source.ndim != 2 or source.shape[0] == 0 or source.shape[1] not in (1, 2):
            raise SeparationError("Erwartet wird nichtleeres Mono- oder Stereo-Audio.")
        if not np.isfinite(source).all():
            raise SeparationError("Die Eingabe enthält ungültige Samples.")

        if progress:
            progress(0.02, "Lokale Separation-Laufzeit wird geladen …")
        try:
            from audio_separator.separator import Separator
        except ImportError as exc:
            raise SeparationError(
                "Die optionale Separation-Laufzeit fehlt. Installiere sie mit "
                "`uv sync --extra separation-cpu` oder `uv sync --extra separation-gpu`."
            ) from exc

        try:
            separator = Separator(
                model_file_dir=str(model_path.parent),
                output_single_stem=None,
                sample_rate=44100,
                log_level=30,
            )
            if progress:
                progress(0.05, "Modell wird lokal geladen …")
            separator.load_model(model_filename=model_path.name)
        except Exception as exc:
            raise SeparationError(f"Lokales Modell konnte nicht geladen werden: {exc}") from exc

        output_rate = int(getattr(separator, "sample_rate", 44100))
        chunk_frames = max(1, round(settings.chunk_seconds * sample_rate))
        overlap_frames = round(settings.overlap_seconds * sample_rate)
        step = max(1, chunk_frames - overlap_frames)
        starts = [0]
        while starts[-1] + chunk_frames < len(source):
            starts.append(starts[-1] + step)
        assembled: dict[str, np.ndarray] = {}
        previous_end = 0

        try:
            for chunk_number, start in enumerate(starts, start=1):
                if cancelled and cancelled():
                    raise SeparationError("Separation wurde abgebrochen.")
                end = min(len(source), start + chunk_frames)
                chunk = np.ascontiguousarray(source[start:end])
                stems = separator.separate_numpy(chunk, sample_rate=sample_rate)
                if not stems:
                    raise SeparationError("Das Modell hat keine Stems zurückgegeben.")
                names = tuple(str(name) for name in stems)
                if chunk_number == 1:
                    self._last_stems = names
                elif set(names) != set(assembled):
                    raise SeparationError("Das Modell hat zwischen Segmenten unterschiedliche Stems geliefert.")

                overlap_seconds = max(0.0, (previous_end - start) / sample_rate)
                output_overlap = round(overlap_seconds * output_rate)
                for name, samples in stems.items():
                    stem = np.asarray(samples, dtype=np.float32)
                    if stem.ndim == 1:
                        stem = stem[:, None]
                    if stem.ndim != 2 or not np.isfinite(stem).all():
                        raise SeparationError(f"Stem '{name}' enthält ungültige Audiodaten.")
                    key = str(name)
                    assembled[key] = (
                        stem if chunk_number == 1 else self._crossfade(assembled[key], stem, output_overlap)
                    )
                previous_end = end
                if progress:
                    progress(0.08 + 0.90 * chunk_number / len(starts), f"Abschnitt {chunk_number}/{len(starts)}")
        except SeparationError:
            raise
        except Exception as exc:
            raise SeparationError(f"Separation fehlgeschlagen: {exc}") from exc

        if not assembled:
            raise SeparationError("Das Modell hat keine verwendbaren Stems erzeugt.")
        model_stem_names = tuple(assembled)
        try:
            runtime_version = version("audio-separator")
        except PackageNotFoundError:
            runtime_version = "unbekannt"
        backend = self._describe_backend(separator)
        derived_stems: tuple[str, ...] = ()
        vocals_name = next((name for name in assembled if name.casefold() == "vocals"), None)
        if vocals_name is not None:
            native_instrumental_name = next(
                (name for name in assembled if name.casefold() == "instrumental"),
                None,
            )
            vocal_primary = (self._model.primary_stem or "").casefold() == "vocals"
            if native_instrumental_name is not None and vocal_primary:
                native_samples = assembled.pop(native_instrumental_name)
                native_label = "Instrumental (Modell)"
                while native_label in assembled:
                    native_label += " (2)"
                assembled[native_label] = native_samples

            residual_name = "Instrumental" if vocal_primary else "Instrumental (Mix - Vocals)"
            while residual_name in assembled:
                residual_name += " (DSP)"
            assembled[residual_name] = self._mix_minus_vocals(
                source,
                sample_rate,
                assembled[vocals_name],
                output_rate,
            )
            derived_stems = (residual_name,)

        return SeparationResult(
            stems={name: StemAudio(name, samples, output_rate) for name, samples in assembled.items()},
            model=self._model,
            model_version=runtime_version,
            backend=backend,
            settings=settings,
            processing_seconds=time.perf_counter() - started,
            derived_stems=derived_stems,
            model_stems=model_stem_names,
        )
