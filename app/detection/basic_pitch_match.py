"""Local Basic Pitch ONNX inference and cautious violin-melody reconciliation."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import os
from pathlib import Path
import tempfile
from typing import Callable
from urllib.request import Request, urlopen

import numpy as np
import soundfile as sf

from app.arrangement.violin_fingering import MAX_POSITION, enumerate_fingerings
from app.detection.manual_anchors import preserve_manual_anchors
from app.detection.models import DetectedNote, MelodyCandidate
from app.models.note_sequence import NoteSequence


MODEL_VERSION = "Spotify Basic Pitch ICASSP 2022 · ONNX"
MODEL_FILENAME = "basic-pitch-nmp.onnx"
MODEL_SIZE_BYTES = 230_444
MODEL_SHA256 = "2c3c1d144bfa61ad236e92e169c13535c880469a12a047d4e73451f2c059a0ec"
MODEL_URL = (
    "https://raw.githubusercontent.com/spotify/basic-pitch/"
    "fa5997af0a8210982619003269994a1be25eddf3/"
    "basic_pitch/saved_models/icassp_2022/nmp.onnx"
)

TARGET_SAMPLE_RATE = 22_050
MODEL_WINDOW_SAMPLES = 43_844
MODEL_WINDOW_FRAMES = 172
MODEL_OVERLAP_FRAMES = 30
MODEL_HOP_SAMPLES = MODEL_WINDOW_SAMPLES - MODEL_OVERLAP_FRAMES * 256
MODEL_LEADING_PADDING = MODEL_OVERLAP_FRAMES * 256 // 2
MODEL_FRAME_HOP = 256
MIDI_BASE = 21
VIOLIN_LOW_MIDI = 55
VIOLIN_HIGH_MIDI = 101

ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


class BasicPitchError(RuntimeError):
    """The local AI model could not run or reconcile a melody."""


class BasicPitchConsentRequired(BasicPitchError):
    """The user must approve a model download before it can start."""


@dataclass(frozen=True)
class BasicPitchEvent:
    start_seconds: float
    end_seconds: float
    midi_note: int
    confidence: float

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


@dataclass(frozen=True)
class BasicPitchMatch:
    source_path: Path
    candidate: MelodyCandidate
    model_version: str
    execution_provider: str
    matched_notes: int
    corrected_notes: int
    removed_notes: int
    kept_unconfirmed_notes: int
    original_note_count: int
    source_indices: tuple[int, ...] = ()
    sequence: NoteSequence | None = None


class BasicPitchModelStore:
    """Pinned, consent-based storage for the small official Basic Pitch ONNX file."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.model_path = self.directory / MODEL_FILENAME

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def is_installed(self) -> bool:
        return (
            self.model_path.is_file()
            and self.model_path.stat().st_size == MODEL_SIZE_BYTES
            and self._sha256(self.model_path) == MODEL_SHA256
        )

    def ensure_installed(
        self,
        *,
        approved: bool,
        progress: ProgressCallback | None = None,
        cancelled: CancelCheck | None = None,
    ) -> Path:
        if self.is_installed():
            return self.model_path
        if not approved:
            raise BasicPitchConsentRequired("Download des lokalen Basic Pitch-Modells nicht bestätigt.")

        temporary_fd, temporary_name = tempfile.mkstemp(
            prefix=f".{MODEL_FILENAME}.", suffix=".part", dir=self.directory
        )
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        received = 0
        try:
            request = Request(MODEL_URL, headers={"User-Agent": "ViolinTranscriber/0.1"})
            with os.fdopen(temporary_fd, "wb") as output, urlopen(request, timeout=60) as response:
                while True:
                    if cancelled and cancelled():
                        raise InterruptedError("KI-Abgleich abgebrochen.")
                    block = response.read(64 * 1024)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    received += len(block)
                    if progress:
                        progress(min(0.15, 0.15 * received / MODEL_SIZE_BYTES), "Lokales KI-Modell wird geladen …")
                output.flush()
                os.fsync(output.fileno())
            if received != MODEL_SIZE_BYTES:
                raise BasicPitchError("Die Modelldatei hat eine unerwartete Größe und wurde verworfen.")
            if digest.hexdigest() != MODEL_SHA256:
                raise BasicPitchError("SHA-256-Prüfung des KI-Modells fehlgeschlagen; Datei wurde verworfen.")
            os.replace(temporary, self.model_path)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            if isinstance(exc, (BasicPitchError, InterruptedError)):
                raise
            raise BasicPitchError(f"Lokales KI-Modell konnte nicht geladen werden: {exc}") from exc
        return self.model_path


def match_candidate_with_basic_pitch(
    audio_path: str | Path,
    candidate: MelodyCandidate,
    model_path: str | Path,
    *,
    protected_indices: frozenset[int] = frozenset(),
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> BasicPitchMatch:
    """Verify a selected melody against local polyphonic Basic Pitch evidence.

    AI events are used as independent evidence for existing notes. Only close,
    playable pitch alternatives can correct a note; low-confidence unsupported
    notes and unsupported out-of-range notes are removed. The model's other
    simultaneous accompaniment events are never inserted into the violin line.
    """
    source_path = Path(audio_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Audiodatei fehlt: {source_path}")
    if not candidate.notes:
        raise BasicPitchError("Der gewählte Kandidat enthält keine Noten zum Abgleichen.")

    if progress:
        progress(0.16, "Audiodatei wird für die lokale KI vorbereitet …")
    audio, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    if audio.size == 0 or sample_rate <= 0 or not np.isfinite(audio).all():
        raise BasicPitchError("Die ausgewählte Audiodatei enthält keine gültigen Audiodaten.")
    mono = audio.mean(axis=1, dtype=np.float64).astype(np.float32)
    if sample_rate != TARGET_SAMPLE_RATE:
        from scipy.signal import resample_poly

        divisor = int(np.gcd(sample_rate, TARGET_SAMPLE_RATE))
        mono = resample_poly(
            mono,
            TARGET_SAMPLE_RATE // divisor,
            sample_rate // divisor,
        ).astype(np.float32, copy=False)

    note_frames, onset_frames, frame_times, provider = _run_onnx(
        mono,
        model_path,
        progress=progress,
        cancelled=cancelled,
    )
    if progress:
        progress(0.84, "KI-Pitches werden mit der Melodielinie verglichen …")
    evidence = _decode_violin_events(
        note_frames,
        onset_frames,
        frame_times,
        len(mono) / TARGET_SAMPLE_RATE,
    )
    if not evidence and not protected_indices:
        raise BasicPitchError("Basic Pitch hat im Geigenumfang keine stabilen Töne erkannt.")

    output: list[DetectedNote] = []
    source_indices: list[int] = []
    matched = corrected = removed = unconfirmed = 0
    for index, note in enumerate(candidate.notes):
        if cancelled and cancelled():
            raise InterruptedError("KI-Abgleich abgebrochen.")
        if index in protected_indices:
            output.append(note)
            source_indices.append(index)
            unconfirmed += 1
            continue
        exact_playable = _is_playable(note.midi_note)
        options = _matching_events(note, evidence)
        best = options[0] if options else None
        chosen_pitch = note.midi_note
        confidence = note.confidence

        if best is not None:
            model_note, overlap_ratio, _event_ratio = best
            distance = abs(model_note.midi_note - note.midi_note)
            if model_note.midi_note == note.midi_note:
                matched += 1
                confidence = max(confidence, model_note.confidence * 0.9)
            elif (
                (distance == 12 or (distance <= 2 and distance > 0))
                and model_note.confidence >= 0.60
                and overlap_ratio >= 0.42
                and (distance == 12 or note.confidence < 0.68)
            ):
                chosen_pitch = model_note.midi_note
                corrected += 1
                confidence = max(confidence, model_note.confidence * 0.88)
            elif (
                not exact_playable
                and distance <= 12
                and model_note.confidence >= 0.68
                and overlap_ratio >= 0.46
            ):
                chosen_pitch = model_note.midi_note
                corrected += 1
                confidence = max(confidence, model_note.confidence * 0.86)
            else:
                best = None

        if best is None:
            # A high-confidence DSP note can survive a model disagreement, but
            # a weak unsupported note is removed from the corrected melody.
            competing_support = bool(options and options[0][0].confidence >= 0.74)
            if not exact_playable or note.confidence < 0.58 or competing_support:
                removed += 1
                continue
            unconfirmed += 1
        if not _is_playable(chosen_pitch):
            removed += 1
            continue
        output.append(replace(note, midi_note=chosen_pitch, confidence=min(1.0, confidence)))
        source_indices.append(index)
        if progress and (index % 12 == 0 or index + 1 == len(candidate.notes)):
            progress(0.84 + 0.14 * (index + 1) / len(candidate.notes), "Geigenspielbarkeit wird geprüft …")

    if not output:
        raise BasicPitchError(
            "Der KI-Abgleich hat keine ausreichend gestützten, im Geigenumfang spielbaren Noten übrig gelassen. "
            "Der ursprüngliche Kandidat wurde beibehalten."
        )
    support_rate = (matched + corrected) / max(1, len(candidate.notes))
    label = (
        f"KI-Abgleich · Basic Pitch 2022 · {support_rate:.0%} gestützt · {corrected} korrigiert · "
        f"{removed} entfernt"
    )
    result_candidate = MelodyCandidate(label, support_rate, tuple(output))
    if progress:
        progress(1.0, "Lokaler KI-Abgleich abgeschlossen")
    return BasicPitchMatch(
        source_path=source_path,
        candidate=result_candidate,
        model_version=MODEL_VERSION,
        execution_provider=provider,
        matched_notes=matched,
        corrected_notes=corrected,
        removed_notes=removed,
        kept_unconfirmed_notes=unconfirmed,
        original_note_count=len(candidate.notes),
        source_indices=tuple(source_indices),
    )


def match_sequence_with_basic_pitch(
    sequence: NoteSequence,
    model_path: str | Path,
    *,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> BasicPitchMatch:
    """Check an actual violin arrangement and preserve IDs of surviving notes."""
    candidate = MelodyCandidate(
        "Geigenarrangement",
        0.0,
        tuple(
            DetectedNote(
                midi_note=event.midi_note,
                start_seconds=event.start_seconds,
                end_seconds=event.end_seconds,
                confidence=event.confidence,
                rhythmic_value=event.rhythmic_value,
                rhythm_confidence=event.rhythm_confidence,
            )
            for event in sequence.events
        ),
    )
    match = match_candidate_with_basic_pitch(
        sequence.source_path,
        candidate,
        model_path,
        protected_indices=frozenset(
            index for index, event in enumerate(sequence.events) if event.is_manual
        ),
        progress=progress,
        cancelled=cancelled,
    )
    accepted = {
        source_index: replace(
            sequence.events[source_index],
            midi_note=corrected_note.midi_note,
            confidence=corrected_note.confidence,
        )
        for source_index, corrected_note in zip(match.source_indices, match.candidate.notes, strict=True)
    }
    updated_events = tuple(
        event for _index, event in preserve_manual_anchors(sequence, accepted)
    )
    checked_sequence = replace(
        sequence,
        events=updated_events,
        revision=sequence.revision + 1,
    )
    return replace(match, sequence=checked_sequence)


def _run_onnx(
    mono: np.ndarray,
    model_path: str | Path,
    *,
    progress: ProgressCallback | None,
    cancelled: CancelCheck | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    try:
        import onnxruntime as ort
    except ImportError as exc:
        raise BasicPitchError(
            "ONNX Runtime fehlt. Installiere die optionale KI-Laufzeit mit "
            "`uv sync --extra dev --extra separation-cpu --extra transcription-ai`."
        ) from exc

    providers = ort.get_available_providers()
    try:
        if "CUDAExecutionProvider" in providers:
            try:
                session = ort.InferenceSession(
                    str(model_path),
                    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
                )
            except Exception:
                session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        else:
            session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
    except Exception as exc:
        raise BasicPitchError(f"Basic Pitch ONNX-Modell konnte nicht gestartet werden: {exc}") from exc
    input_name = session.get_inputs()[0].name
    output_names = [output.name for output in session.get_outputs()]
    note_name = next((name for name in output_names if name.endswith(":1")), None)
    onset_name = next((name for name in output_names if name.endswith(":2")), None)
    if note_name is None or onset_name is None:
        raise BasicPitchError("Das lokale Basic Pitch-Modell hat ein unbekanntes Ausgabeformat.")

    padded = np.pad(mono, (MODEL_LEADING_PADDING, 0))
    all_notes: list[np.ndarray] = []
    all_onsets: list[np.ndarray] = []
    all_times: list[np.ndarray] = []
    window_starts = range(0, len(padded), MODEL_HOP_SAMPLES)
    total_windows = max(1, len(window_starts))
    for window_index, window_start in enumerate(window_starts):
        if cancelled and cancelled():
            raise InterruptedError("KI-Abgleich abgebrochen.")
        window = padded[window_start : window_start + MODEL_WINDOW_SAMPLES]
        if len(window) < MODEL_WINDOW_SAMPLES:
            window = np.pad(window, (0, MODEL_WINDOW_SAMPLES - len(window)))
        batch = np.asarray(window, dtype=np.float32)[None, :, None]
        try:
            outputs = session.run(output_names, {input_name: batch})
        except Exception as exc:
            raise BasicPitchError(f"Basic Pitch-Inferenz fehlgeschlagen: {exc}") from exc
        mapped = dict(zip(output_names, outputs, strict=True))
        notes = np.asarray(mapped[note_name], dtype=np.float32)[0]
        onsets = np.asarray(mapped[onset_name], dtype=np.float32)[0]
        if notes.shape != (MODEL_WINDOW_FRAMES, 88) or onsets.shape != (MODEL_WINDOW_FRAMES, 88):
            raise BasicPitchError("Basic Pitch lieferte unerwartete Pitch-Frames.")
        edge = MODEL_OVERLAP_FRAMES // 2
        all_notes.append(notes[edge:-edge])
        all_onsets.append(onsets[edge:-edge])
        all_times.append(
            window_start / TARGET_SAMPLE_RATE
            + np.arange(MODEL_WINDOW_FRAMES - 2 * edge, dtype=np.float64)
            * (MODEL_FRAME_HOP / TARGET_SAMPLE_RATE)
        )
        if progress:
            progress(0.16 + 0.66 * (window_index + 1) / total_windows, "Basic Pitch analysiert die Basisdatei …")
    provider = session.get_providers()[0] if session.get_providers() else "CPUExecutionProvider"
    return np.concatenate(all_notes), np.concatenate(all_onsets), np.concatenate(all_times), provider


def _decode_violin_events(
    note_frames: np.ndarray,
    onset_frames: np.ndarray,
    frame_times: np.ndarray,
    audio_duration: float,
) -> tuple[BasicPitchEvent, ...]:
    frame_seconds = MODEL_FRAME_HOP / TARGET_SAMPLE_RATE
    events: list[BasicPitchEvent] = []
    for midi_note in range(VIOLIN_LOW_MIDI, VIOLIN_HIGH_MIDI + 1):
        pitch_index = midi_note - MIDI_BASE
        if pitch_index < 0 or pitch_index >= note_frames.shape[1]:
            continue
        activation = note_frames[:, pitch_index]
        onsets = onset_frames[:, pitch_index]
        start: int | None = None
        quiet_count = 0

        def append_event(end_frame: int) -> None:
            if start is None or end_frame <= start:
                return
            start_time = max(0.0, float(frame_times[start]))
            end_time = (
                float(frame_times[end_frame])
                if end_frame < len(frame_times)
                else float(frame_times[-1] + frame_seconds)
            )
            end_time = min(audio_duration, end_time)
            if end_time - start_time < 0.075:
                return
            confidence = float(np.mean(activation[start:end_frame]))
            if confidence >= 0.28:
                events.append(BasicPitchEvent(start_time, end_time, midi_note, min(1.0, confidence)))

        for frame_index, (value, onset) in enumerate(zip(activation, onsets, strict=True)):
            if start is None:
                if value >= 0.44 or (value >= 0.30 and onset >= 0.58):
                    start = frame_index
                    quiet_count = 0
                continue
            if onset >= 0.78 and value >= 0.30 and frame_index - start >= 12:
                append_event(frame_index)
                start = frame_index
                quiet_count = 0
            elif value < 0.22:
                quiet_count += 1
                if quiet_count >= 5:
                    end_frame = frame_index - quiet_count + 1
                    append_event(end_frame)
                    start = None
                    quiet_count = 0
            else:
                quiet_count = 0
        if start is not None:
            append_event(len(activation))

    events.sort(key=lambda item: (item.start_seconds, item.end_seconds, item.midi_note))
    return tuple(events)


def _matching_events(
    note: DetectedNote,
    evidence: tuple[BasicPitchEvent, ...],
) -> list[tuple[BasicPitchEvent, float, float]]:
    matches: list[tuple[BasicPitchEvent, float, float]] = []
    duration = max(0.001, note.duration_seconds)
    for event in evidence:
        overlap = max(0.0, min(note.end_seconds, event.end_seconds) - max(note.start_seconds, event.start_seconds))
        if overlap < min(0.06, duration * 0.20):
            continue
        note_coverage = min(1.0, overlap / duration)
        event_coverage = min(1.0, overlap / max(0.001, event.duration_seconds))
        distance = abs(event.midi_note - note.midi_note)
        pitch_compatibility = 1.0 if distance == 0 else 0.64 if distance == 12 else 0.42 if distance <= 2 else 0.0
        if pitch_compatibility == 0.0 and _is_playable(note.midi_note):
            continue
        score = 0.50 * event.confidence + 0.30 * note_coverage + 0.12 * event_coverage + 0.08 * pitch_compatibility
        matches.append((event, note_coverage, event_coverage))
    matches.sort(
        key=lambda item: (
            0.50 * item[0].confidence + 0.30 * item[1] + 0.12 * item[2]
            + 0.08 * (1.0 if item[0].midi_note == note.midi_note else 0.64 if abs(item[0].midi_note - note.midi_note) == 12 else 0.42),
            -abs(item[0].midi_note - note.midi_note),
        ),
        reverse=True,
    )
    return matches


def _is_playable(midi_note: int) -> bool:
    return bool(enumerate_fingerings(midi_note, maximum_position=MAX_POSITION))
