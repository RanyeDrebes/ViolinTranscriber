"""Prepare playback files with headroom without changing source files."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import soundfile as sf

from app.audio.loader import AudioSummary


# Leave a little room for peaks between samples when converting to the device format.
PREVIEW_PEAK = 10 ** (-2 / 20)


@dataclass
class PlaybackSource:
    path: Path
    volume_scale: float
    # Hold the temporary file for as long as its track remains loaded.
    directory: TemporaryDirectory | None = None
    warning: str = ""


def prepare_playback(summary: AudioSummary) -> PlaybackSource:
    """Keep low-level media direct and attenuate hot media before Qt decodes it."""
    peak = 10 ** (summary.peak_dbfs / 20)
    scale = PREVIEW_PEAK / peak if peak > PREVIEW_PEAK else 1.0
    if peak <= PREVIEW_PEAK:
        return PlaybackSource(summary.path, 1.0)

    # Qt may resample and convert to its device format before QAudioOutput's
    # volume is applied. Attenuate even a near-full-scale integer file before
    # that conversion; an output-volume reduction cannot undo prior clipping.
    directory = None
    try:
        directory = TemporaryDirectory(prefix="violintranscriber-play-", ignore_cleanup_errors=True)
        path = Path(directory.name) / "preview.wav"
        with sf.SoundFile(summary.path) as source, sf.SoundFile(
            path, "w", samplerate=source.samplerate, channels=source.channels, subtype="FLOAT",
        ) as preview:
            for block in source.blocks(blocksize=131072, dtype="float32", always_2d=True):
                preview.write(block * scale)
    except (OSError, RuntimeError, ValueError) as exc:
        if directory is not None:
            directory.cleanup()
        # A full temporary disk must not prevent read-only import and analysis.
        return PlaybackSource(summary.path, scale, warning=f"Direkte Wiedergabe ohne Vorschaukopie: {exc}")
    return PlaybackSource(path, 1.0, directory)
