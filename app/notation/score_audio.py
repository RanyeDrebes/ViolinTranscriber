"""Local violin score preview, using a sampled GM violin when available."""

from __future__ import annotations

from math import ceil, pi
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Callable

import numpy as np
import soundfile as sf

from app.audio.playback import PREVIEW_PEAK
from app.notation.score_model import ScoreDocument
from app.notation.midi_export import export_midi


SOUNDFONT_SUFFIXES = {".sf2", ".sf3"}


class ScoreRenderCancelled(Exception):
    """The caller no longer needs this preview."""


def _check_cancelled(cancelled: Callable[[], bool] | None) -> None:
    if cancelled is not None and cancelled():
        raise ScoreRenderCancelled
_DEFAULT_SOUNDFONTS = (
    "/usr/share/sounds/sf2/FluidR3_GM.sf2",
    "/usr/share/sounds/sf2/FluidR3_GS.sf2",
    "/usr/share/sounds/sf2/TimGM6mb.sf2",
    "/usr/share/sounds/sf3/FluidR3Mono_GM.sf3",
    "/usr/local/share/sounds/sf2/FluidR3_GM.sf2",
    "/opt/homebrew/share/sounds/sf2/FluidR3_GM.sf2",
)


def find_default_soundfont() -> Path | None:
    """Find a locally installed General MIDI SoundFont without searching the disk."""
    return next((Path(candidate) for candidate in _DEFAULT_SOUNDFONTS if Path(candidate).is_file()), None)


def fluidsynth_status() -> tuple[bool, str]:
    """Report whether the local FluidSynth renderer is installed."""
    executable = shutil.which("fluidsynth")
    if executable is None:
        return False, "Das FluidSynth-Programm wurde nicht im PATH gefunden."
    return True, f"FluidSynth ist verfügbar: {executable}"


def render_score_audio(
    document: ScoreDocument,
    destination: str | Path,
    *,
    sample_rate: int = 44_100,
    soundfont_path: str | Path | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Render notes with a sampled GM violin, or a deterministic bowed-string fallback.

    An explicitly selected SoundFont must be usable. Automatic system SoundFonts
    are only used when FluidSynth can be loaded; otherwise the local fallback is
    kept available so the score remains playable without extra packages.
    """
    if sample_rate < 8_000:
        raise ValueError("Die Vorschau benötigt mindestens 8 kHz Sample-Rate.")
    _check_cancelled(cancelled)
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)

    explicit_soundfont = soundfont_path is not None
    selected_soundfont = Path(soundfont_path).expanduser().resolve() if explicit_soundfont else find_default_soundfont()
    if selected_soundfont is not None:
        if not selected_soundfont.is_file():
            raise ValueError(f"Die ausgewählte SoundFont-Datei wurde nicht gefunden: {selected_soundfont}")
        if selected_soundfont.suffix.lower() not in SOUNDFONT_SUFFIXES:
            raise ValueError("Für die Violinvorschau wird eine lokale .sf2- oder .sf3-Datei benötigt.")
        executable = shutil.which("fluidsynth")
        if executable is None:
            if explicit_soundfont:
                raise RuntimeError(
                    "Der SoundFont ist ausgewählt, aber `fluidsynth` ist nicht im PATH. "
                    "Installiere die lokale FluidSynth-Laufzeit und starte die Anwendung erneut."
                )
        else:
            audio = _render_with_fluidsynth(document, executable, selected_soundfont, sample_rate, cancelled)
            _check_cancelled(cancelled)
            _write_audio(audio, destination, sample_rate)
            return destination

    audio = _render_bowed_string_fallback(document, sample_rate, cancelled)
    _check_cancelled(cancelled)
    _write_audio(audio, destination, sample_rate)
    return destination


def _render_with_fluidsynth(
    document: ScoreDocument,
    executable: str,
    soundfont: Path,
    sample_rate: int,
    cancelled: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Use FluidSynth's offline MIDI renderer and the SoundFont's GM Violin patch."""
    with tempfile.TemporaryDirectory(prefix="violintranscriber-render-") as temp_dir:
        temp_path = Path(temp_dir)
        midi_path = export_midi(document, temp_path / "score.mid")
        wav_path = temp_path / "score.wav"
        command = [
            executable,
            "-ni",
            "-r",
            str(sample_rate),
            "-g",
            "0.55",
            "-o",
            "synth.chorus.active=0",
            "-O",
            "float",  # Retain peaks until the whole mix is levelled below.
            "-F",
            str(wav_path),
            str(soundfont),
            str(midi_path),
        ]
        duration = max((note.end_beat for note in document.notes), default=0.0) * 60.0 / document.settings.tempo_bpm
        _check_cancelled(cancelled)
        process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        deadline = time.monotonic() + max(30.0, duration * 4.0 + 15.0)
        try:
            while True:
                _check_cancelled(cancelled)
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise RuntimeError("FluidSynth hat den Partiturklang nicht rechtzeitig gerendert.")
                try:
                    stdout, stderr = process.communicate(timeout=min(0.1, remaining))
                    break
                except subprocess.TimeoutExpired:
                    continue
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.communicate(timeout=1.0)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.communicate()
        _check_cancelled(cancelled)
        if process.returncode != 0 or not wav_path.is_file():
            details = (stderr or stdout or "keine FluidSynth-Fehlermeldung").strip()
            raise RuntimeError(f"FluidSynth konnte den Violin-SoundFont nicht rendern: {details[-1200:]}")
        audio, rendered_rate = sf.read(wav_path, dtype="float32", always_2d=True)
        _check_cancelled(cancelled)
        if rendered_rate != sample_rate:
            raise RuntimeError(f"FluidSynth lieferte {rendered_rate} Hz statt der angeforderten {sample_rate} Hz.")
        if audio.shape[1] == 1:
            audio = np.repeat(audio, 2, axis=1)
        elif audio.shape[1] > 2:
            audio = audio[:, :2]
        if audio.size == 0 or not np.isfinite(audio).all():
            raise RuntimeError("FluidSynth lieferte eine leere oder ungültige Audiodatei.")
        return audio


def _render_bowed_string_fallback(
    document: ScoreDocument,
    sample_rate: int,
    cancelled: Callable[[], bool] | None = None,
) -> np.ndarray:
    """Render an offline bowed-string approximation when no SoundFont is set up."""
    seconds_per_beat = 60.0 / document.settings.tempo_bpm
    score_end = max((note.end_beat for note in document.notes), default=0.0) * seconds_per_beat
    total_frames = max(1, ceil((score_end + 0.25) * sample_rate))
    output = np.zeros(total_frames, dtype=np.float64)
    rng = np.random.default_rng(20261228)

    for note in document.notes:
        _check_cancelled(cancelled)
        start_seconds = note.start_beat * seconds_per_beat
        end_seconds = note.end_beat * seconds_per_beat
        start_frame = max(0, round(start_seconds * sample_rate))
        end_frame = min(total_frames, max(start_frame + 1, round(end_seconds * sample_rate)))
        frame_count = end_frame - start_frame
        local_time = np.arange(frame_count, dtype=np.float64) / sample_rate
        frequency = 440.0 * 2.0 ** ((note.midi_note - 69) / 12.0)
        if frequency >= sample_rate * 0.495:
            raise ValueError(f"Die Abtastrate ist für MIDI-Ton {note.midi_note} zu niedrig.")
        note_duration = max(1.0 / sample_rate, frame_count / sample_rate)

        vibrato_delay = min(0.18, note_duration * 0.45)
        vibrato_time = np.maximum(0.0, local_time - vibrato_delay)
        # Integrate the pitch modulation so its onset cannot jump the phase.
        vibrato = 0.0035 * np.minimum(1.0, vibrato_time / 0.22) * np.sin(2.0 * pi * 5.1 * vibrato_time)
        phase = 2.0 * pi * frequency * (local_time + np.cumsum(vibrato) / sample_rate)

        attack_seconds = min(0.045, note_duration * 0.32)
        release_seconds = min(0.075, note_duration * 0.34)
        attack_frames = min(frame_count, max(1, round(attack_seconds * sample_rate)))
        release_frames = min(frame_count, max(2, round(release_seconds * sample_rate)))
        envelope = np.ones(frame_count, dtype=np.float64)
        envelope[:attack_frames] = np.sin(np.linspace(0.0, pi / 2.0, attack_frames, endpoint=True)) ** 1.4
        envelope[-release_frames:] *= np.sin(np.linspace(pi / 2.0, 0.0, release_frames, endpoint=True)) ** 1.2

        tone = np.zeros(frame_count, dtype=np.float64)
        # Real bowed strings have a changing spectrum. Bright partials are
        # strongest at the bow attack and settle over the first few tenths.
        brightness = 0.45 * np.exp(-local_time / 0.24) + 0.55
        for harmonic in range(1, 11):
            _check_cancelled(cancelled)
            # Fade upper partials out before Nyquist, leaving room for vibrato.
            # Otherwise they fold back as inharmonic whistles on high notes.
            fraction = harmonic * frequency / sample_rate
            if harmonic > 1 and fraction >= 0.48:
                break
            weight = 1.0 / (harmonic**1.18)
            if harmonic > 1 and fraction > 0.38:
                weight *= 0.5 * (1 + np.cos(pi * (fraction - 0.38) / 0.10))
            if harmonic % 2 == 0:
                weight *= 0.82
            tone += weight * brightness ** (harmonic * 0.32) * np.sin(phase * harmonic + 0.11 * harmonic)
        tone /= max(1.0, sum(1.0 / (harmonic**1.18) for harmonic in range(1, 11)))

        # Retain a little bow texture without amplifying high-frequency hiss.
        noise = rng.standard_normal(frame_count + 4)
        tone += 0.003 * np.convolve(noise, (0.0625, 0.25, 0.375, 0.25, 0.0625), mode="valid")
        output[start_frame:end_frame] += tone * envelope * 0.3

    stereo = np.column_stack((output, np.zeros_like(output)))
    stereo[9:, 1] = output[:-9] * 0.985
    return stereo.astype(np.float32)


def _write_audio(audio: np.ndarray, destination: Path, sample_rate: int) -> None:
    peak = float(np.max(np.abs(audio), initial=0.0))
    if peak > 1e-6:
        audio = audio * min(8.0, PREVIEW_PEAK / peak)
    sf.write(destination, audio, sample_rate, subtype="PCM_16")
