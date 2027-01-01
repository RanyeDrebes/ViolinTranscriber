"""Stable separation contracts shared by UI, adapters, and processing code."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Protocol

import numpy as np


ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


@dataclass(frozen=True)
class ModelInfo:
    model_id: str
    name: str
    filename: str
    family: str
    source_url: str
    sha256: str | None
    size_bytes: int | None
    license_status: str
    license_note: str
    attribution: str
    downloadable: bool
    installed_path: Path | None = None
    enabled: bool = True
    primary_stem: str | None = None


@dataclass(frozen=True)
class SeparationSettings:
    model_path: Path
    device: str = "auto"
    chunk_seconds: float = 60.0
    overlap_seconds: float = 3.0

    def __post_init__(self) -> None:
        if self.device != "auto":
            raise ValueError("Das Gerät wird derzeit automatisch vom lokalen Runtime-Backend gewählt.")
        if self.chunk_seconds <= 0:
            raise ValueError("chunk_seconds muss größer als 0 sein.")
        if self.overlap_seconds < 0 or self.overlap_seconds >= self.chunk_seconds:
            raise ValueError("overlap_seconds muss zwischen 0 und chunk_seconds liegen.")


@dataclass(frozen=True)
class StemAudio:
    name: str
    samples: np.ndarray
    sample_rate: int


@dataclass(frozen=True)
class SeparationResult:
    stems: Mapping[str, StemAudio]
    model: ModelInfo
    model_version: str
    backend: str
    settings: SeparationSettings
    processing_seconds: float
    derived_stems: tuple[str, ...] = ()
    model_stems: tuple[str, ...] = ()


class AudioSeparator(Protocol):
    """Model-agnostic inference API; implementations must report real stems."""

    def separate(
        self,
        audio: np.ndarray,
        sample_rate: int,
        settings: SeparationSettings,
        progress: ProgressCallback | None = None,
        cancelled: CancelCheck | None = None,
    ) -> SeparationResult: ...

    def get_available_stems(self) -> tuple[str, ...]: ...

    def get_model_info(self) -> ModelInfo: ...
