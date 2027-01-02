"""Local Dettato note repair and cautious melody alignment."""

from __future__ import annotations

from dataclasses import dataclass, replace
from bisect import bisect_left, bisect_right
import hashlib
import json
import os
from pathlib import Path
import tempfile
from threading import Lock
from typing import Callable
from urllib.request import Request, urlopen

import numpy as np

from app.arrangement.violin_fingering import MAX_POSITION, enumerate_fingerings
from app.detection.manual_anchors import preserve_manual_anchors
from app.detection.models import DetectedNote, MelodyCandidate
from app.models.note_sequence import NoteEvent, NoteSequence


DETTATO_VERSION = "Dettato 2.0.1 · transcriber + evidence repairer"
DETTATO_DOWNLOAD_BYTES_APPROX = 81_000_000
DETTATO_MODELS = (
    {
        "folder": "dettato",
        "repo": "kobimusic/dettato",
        "revision": "main",
        "config_size": 915,
        "config_name": "dettato",
        "config_stage": "transcriber",
        "config_parameters": 15_285_216,
        "config_checks": {
            "sample_rate": 16_000,
            "frame_s": 0.02,
            "model.n_fft": 2048,
            "model.n_lanes": 88,
            "thresholds": {"on_th": 0.25, "off_th": 0.3, "fr_th": 0.4, "fr_low_frames": 2, "on_nms": 3, "v2_th": 0.3},
        },
        "weights_size": 61_200_000,
        "weights_sha256": "696d22c5341c6e3df1bdb5670cb7945b65aa36f06811dfa5dfe73dc06cd53be5",
    },
    {
        "folder": "dettato-evidence",
        "repo": "kobimusic/dettato-evidence",
        "revision": "main",
        "config_size": 251,
        "config_name": "dettato-evidence",
        "config_stage": "evidence",
        "config_parameters": 4_930_929,
        "config_checks": {"keep_th": 0.4, "insert_th": 0.6, "window_s": 8.0, "transcriber": "kobimusic/dettato"},
        "weights_size": 19_700_000,
        "weights_sha256": "25f06767a6ad72a9d409701b11ae500bd54622b3d7ddde8dd51152a148a3833a",
    },
)

ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


# Both UI workers load from the same package, which reads its model path from
# the process environment. Avoid changing another worker's path as it loads.
_MODEL_LOAD_LOCK = Lock()


class DettatoError(RuntimeError):
    """The local Dettato model could not run or reconcile a melody."""


@dataclass(frozen=True)
class DettatoEvent:
    start_seconds: float
    end_seconds: float
    midi_note: int
    confidence: float
    inserted: bool

    @property
    def duration_seconds(self) -> float:
        return max(0.0, self.end_seconds - self.start_seconds)


@dataclass(frozen=True)
class DettatoMatch:
    source_path: Path
    candidate: MelodyCandidate
    model_version: str
    execution_provider: str
    matched_notes: int
    corrected_notes: int
    removed_notes: int
    kept_unconfirmed_notes: int
    original_note_count: int
    source_indices: tuple[int, ...]
    sequence: NoteSequence
    model_inserted_notes: int
    suggested_notes: tuple[DettatoEvent, ...]


class DettatoModelStore:
    """Explicit, hash-checked local install for Dettato's two note models."""

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.directory.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _valid_repo(self, model: dict[str, object]) -> bool:
        repo_dir = self.directory / str(model["folder"])
        config_path = repo_dir / "config.json"
        weights_path = repo_dir / "model.safetensors"
        if not config_path.is_file() or config_path.stat().st_size != model["config_size"]:
            return False
        if not weights_path.is_file() or self._sha256(weights_path) != model["weights_sha256"]:
            return False
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            config.get("name") == model["config_name"]
            and config.get("stage") == model["config_stage"]
            and config.get("params") == model["config_parameters"]
            and all(_config_value_matches(config, key, value) for key, value in model["config_checks"].items())
        )

    def has_local_files(self) -> bool:
        """Fast UI availability check. The worker verifies hashes before inference."""
        return all(
            (self.directory / model["folder"] / name).is_file()
            for model in DETTATO_MODELS for name in ("config.json", "model.safetensors")
        )

    def is_installed(self) -> bool:
        return all(self._valid_repo(model) for model in DETTATO_MODELS)

    def ensure_installed(
        self,
        *,
        approved: bool,
        progress: ProgressCallback | None = None,
        cancelled: CancelCheck | None = None,
    ) -> Path:
        if self.is_installed():
            return self.directory
        if not approved:
            raise DettatoError("Download der lokalen Dettato-Modelle wurde nicht bestätigt.")

        file_count = len(DETTATO_MODELS) * 2
        file_index = 0
        for model in DETTATO_MODELS:
            repo_dir = self.directory / str(model["folder"])
            repo_dir.mkdir(parents=True, exist_ok=True)
            for filename in ("config.json", "model.safetensors"):
                if cancelled and cancelled():
                    raise InterruptedError("Dettato-Modell-Download abgebrochen.")
                destination = repo_dir / filename
                if filename == "config.json" and self._valid_config(model, destination):
                    file_index += 1
                    continue
                if filename == "model.safetensors" and self._valid_weights(model, destination):
                    file_index += 1
                    continue
                url = (
                    f"https://huggingface.co/{model['repo']}/resolve/{model['revision']}/{filename}"
                )
                self._download_file(
                    url,
                    destination,
                    expected_size=(model["config_size"] if filename == "config.json" else None),
                    expected_sha256=(model["weights_sha256"] if filename == "model.safetensors" else None),
                    progress=progress,
                    cancelled=cancelled,
                    progress_start=file_index / file_count,
                    progress_span=1.0 / file_count,
                    label=f"Dettato: {model['folder']} / {filename} wird geladen …",
                )
                file_index += 1
        if not self.is_installed():
            raise DettatoError("Dettato-Modellprüfung fehlgeschlagen; unvollständige Dateien bleiben deaktiviert.")
        if progress:
            progress(1.0, "Dettato-Modelle geladen und geprüft")
        return self.directory

    @staticmethod
    def _valid_config(model: dict[str, object], path: Path) -> bool:
        if not path.is_file() or path.stat().st_size != model["config_size"]:
            return False
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        return (
            config.get("name") == model["config_name"]
            and config.get("stage") == model["config_stage"]
            and config.get("params") == model["config_parameters"]
            and all(_config_value_matches(config, key, value) for key, value in model["config_checks"].items())
        )

    def _valid_weights(self, model: dict[str, object], path: Path) -> bool:
        return path.is_file() and self._sha256(path) == model["weights_sha256"]

    @staticmethod
    def _download_file(
        url: str,
        destination: Path,
        *,
        expected_size: int | None,
        expected_sha256: str | None,
        progress: ProgressCallback | None,
        cancelled: CancelCheck | None,
        progress_start: float,
        progress_span: float,
        label: str,
    ) -> None:
        file_descriptor, temporary_name = tempfile.mkstemp(
            prefix=f".{destination.name}.", suffix=".part", dir=destination.parent
        )
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        received = 0
        try:
            request = Request(url, headers={"User-Agent": "ViolinTranscriber/0.1"})
            with os.fdopen(file_descriptor, "wb") as output, urlopen(request, timeout=90) as response:
                raw_length = response.headers.get("Content-Length")
                total_bytes = int(raw_length) if raw_length and raw_length.isdigit() else expected_size
                while True:
                    if cancelled and cancelled():
                        raise InterruptedError("Dettato-Modell-Download abgebrochen.")
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    received += len(block)
                    if progress and total_bytes:
                        fraction = min(1.0, received / total_bytes)
                        progress(progress_start + progress_span * fraction, label)
                output.flush()
                os.fsync(output.fileno())
            if expected_size is not None and received != expected_size:
                raise DettatoError(f"Unerwartete Größe für {destination.name}; Datei verworfen.")
            if expected_sha256 is not None and digest.hexdigest() != expected_sha256:
                raise DettatoError(f"SHA-256-Prüfung für {destination.name} fehlgeschlagen; Datei verworfen.")
            os.replace(temporary, destination)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            if isinstance(exc, (DettatoError, InterruptedError)):
                raise
            raise DettatoError(f"Lokales Dettato-Modell konnte nicht geladen werden: {exc}") from exc


def _config_value_matches(config: dict[str, object], key: str, expected: object) -> bool:
    actual: object = config
    for part in key.split("."):
        if not isinstance(actual, dict) or part not in actual:
            return False
        actual = actual[part]
    return actual == expected


def transcribe_dettato(
    source_path: Path,
    weights_directory: str | Path,
    *,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> tuple[tuple[DettatoEvent, ...], str, np.ndarray]:
    """Get all pitched events and the model's 16 kHz waveform before voice selection."""
    if cancelled and cancelled():
        raise InterruptedError("Dettato-Analyse abgebrochen.")
    if progress:
        progress(0.03, "Dettato bereitet die lokale Audioanalyse vor …")
    try:
        import torch
        from dettato.audio import load
        from dettato.evidence import EvidenceRepairer
        from dettato.transcriber import Transcriber
    except ImportError as exc:
        raise DettatoError(
            "Dettato fehlt. Installiere die optionale lokale Laufzeit mit "
            "`uv sync --extra dev --extra separation-cpu --extra transcription-dettato`."
        ) from exc

    if torch.cuda.is_available():
        device = "cuda"
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    if progress:
        progress(0.10, f"Dettato lädt die Notenmodelle auf {device.upper()} …")
    with _MODEL_LOAD_LOCK:
        previous_directory = os.environ.get("DETTATO_WEIGHTS")
        try:
            os.environ["DETTATO_WEIGHTS"] = str(Path(weights_directory).expanduser().resolve())
            transcriber = Transcriber.from_pretrained(device)
            if cancelled and cancelled():
                raise InterruptedError("Dettato-Abgleich abgebrochen.")
            repairer = EvidenceRepairer.from_pretrained(device)
        finally:
            if previous_directory is None:
                os.environ.pop("DETTATO_WEIGHTS", None)
            else:
                os.environ["DETTATO_WEIGHTS"] = previous_directory
    audio = load(str(source_path)).at(16_000)
    if progress:
        progress(0.22, "Dettato erkennt Noten, Notenenden und musikalische Nachbarschaft …")
    repaired, _original, _info = repairer(transcriber, audio)
    if cancelled and cancelled():
        raise InterruptedError("Dettato-Abgleich abgebrochen.")
    evidence = _read_events(repaired)
    return evidence, device, audio


def match_sequence_with_dettato(
    sequence: NoteSequence,
    weights_directory: str | Path,
    *,
    minimum_duration_seconds: float = 0.08,
    follow_melody: bool = False,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> DettatoMatch:
    """Repair the audio evidence, then retain only notes aligned to this arrangement.

    Dettato's repairer receives neighboring notes, beat phase and note-level
    transcriber evidence. Strong model-added notes in unoccupied gaps are
    returned as reviewable suggestions; they never alter the arrangement on
    their own.
    """
    if not sequence.events:
        raise DettatoError("Das Geigenarrangement enthält keine Noten zum Prüfen.")
    if not 0.03 <= minimum_duration_seconds <= 0.30:
        raise ValueError("Die Mindestnotenlänge muss zwischen 30 und 300 ms liegen.")
    if cancelled and cancelled():
        raise InterruptedError("Dettato-Abgleich abgebrochen.")

    source_path = sequence.source_path
    if not source_path.is_file():
        raise FileNotFoundError(f"Audiodatei fehlt: {source_path}")
    evidence, device, _samples = transcribe_dettato(
        source_path, weights_directory, progress=progress, cancelled=cancelled,
    )
    del _samples
    if not evidence and not any(note.is_manual for note in sequence.events):
        raise DettatoError("Dettato hat keine stabilen Noten im Audio gefunden.")
    proposals = _align_melody_in_order(
        sequence,
        evidence,
        minimum_duration_seconds=minimum_duration_seconds,
        cancelled=cancelled,
        progress=progress,
    )

    if follow_melody:
        proposals = _follow_melody(
            sequence, evidence, proposals, minimum_duration_seconds, cancelled,
        )
    proposals = _remove_brief_melodic_outliers(proposals, sequence)
    accepted: dict[int, NoteEvent] = {}
    for index, model_event, chosen_pitch, alignment_score in proposals:
        original = sequence.events[index]
        if original.is_manual:
            continue
        start = max(model_event.start_seconds, 0.0)
        end = min(sequence.duration_seconds, model_event.end_seconds)
        if end - start < minimum_duration_seconds:
            continue
        if not _is_playable(chosen_pitch):
            continue
        confidence = min(1.0, max(original.confidence, alignment_score))
        accepted[index] = replace(
            original,
            midi_note=chosen_pitch,
            start_seconds=start,
            end_seconds=end,
            confidence=confidence,
        )

    kept = preserve_manual_anchors(
        sequence, accepted, minimum_duration_seconds=minimum_duration_seconds,
    )
    if not kept:
        raise DettatoError(
            "Der Dettato-Abgleich hat keine ausreichend langen, zur Audiospur passenden Geigennoten übrig gelassen. "
            "Das bisherige Arrangement bleibt erhalten."
        )
    output_events = tuple(note for _index, note in kept)
    suggested_notes = _suggest_insertions(
        evidence,
        output_events,
        duration_seconds=sequence.duration_seconds,
        minimum_duration_seconds=minimum_duration_seconds,
    )
    source_indices = tuple(index for index, _note in kept)
    matched = sum(
        index in accepted and note.midi_note == sequence.events[index].midi_note
        for index, note in kept
    )
    corrected = sum(
        index in accepted and note.midi_note != sequence.events[index].midi_note
        for index, note in kept
    )
    output_notes = tuple(
        DetectedNote(
            midi_note=note.midi_note,
            start_seconds=note.start_seconds,
            end_seconds=note.end_seconds,
            confidence=note.confidence,
            rhythmic_value=note.rhythmic_value,
            rhythm_confidence=note.rhythm_confidence,
        )
        for note in output_events
    )
    retained_rate = len(output_events) / max(1, len(sequence.events))
    support_rate = (matched + corrected) / max(1, len(sequence.events))
    candidate = MelodyCandidate(
        f"Dettato-Abgleich · {retained_rate:.0%} behalten · {len(sequence.events) - len(output_events)} entfernt",
        support_rate,
        output_notes,
    )
    updated_sequence = replace(
        sequence,
        events=output_events,
        revision=sequence.revision + 1,
    )
    inserted_count = sum(event.inserted for event in evidence)
    if progress:
        progress(1.0, "Dettato-Arrangementprüfung abgeschlossen")
    return DettatoMatch(
        source_path=source_path,
        candidate=candidate,
        model_version=DETTATO_VERSION + (" · Melodielinie" if follow_melody else ""),
        execution_provider=device,
        matched_notes=matched,
        corrected_notes=corrected,
        removed_notes=len(sequence.events) - len(output_events),
        kept_unconfirmed_notes=sum(note.is_manual for note in output_events),
        original_note_count=len(sequence.events),
        source_indices=source_indices,
        sequence=updated_sequence,
        model_inserted_notes=inserted_count,
        suggested_notes=suggested_notes,
    )


def _suggest_insertions(
    evidence: tuple[DettatoEvent, ...],
    arranged: tuple[NoteEvent, ...],
    *,
    duration_seconds: float,
    minimum_duration_seconds: float,
    minimum_confidence: float = 0.78,
) -> tuple[DettatoEvent, ...]:
    """Keep high-confidence Dettato insertions that fit empty melody gaps.

    This is deliberately a proposal list, not automatic transcription. Dense
    accompaniment can also produce valid notes, so each insertion must be
    approved in the arrangement view.
    """
    suggestions: list[DettatoEvent] = []
    for event in evidence:
        if (
            not event.inserted
            or event.confidence < minimum_confidence
            or event.duration_seconds < minimum_duration_seconds
            or event.start_seconds < 0
            or event.end_seconds > duration_seconds + 1e-6
            or not _is_playable(event.midi_note)
        ):
            continue
        if any(
            min(event.end_seconds, note.end_seconds) - max(event.start_seconds, note.start_seconds) > 1e-7
            for note in arranged
        ):
            continue
        if any(
            min(event.end_seconds, item.end_seconds) - max(event.start_seconds, item.start_seconds) > 1e-7
            for item in suggestions
        ):
            continue
        suggestions.append(event)
    return tuple(sorted(suggestions, key=lambda event: (event.start_seconds, event.midi_note)))


def _read_events(notes: dict[str, object]) -> tuple[DettatoEvent, ...]:
    try:
        starts = np.asarray(notes["onset"], dtype=np.float64).reshape(-1)
        ends = np.asarray(notes["offset"], dtype=np.float64).reshape(-1)
        pitches = np.asarray(notes["pitch"], dtype=np.int64).reshape(-1)
        scores = np.asarray(notes.get("score", np.full(len(starts), 0.5)), dtype=np.float64).reshape(-1)
        inserted = np.asarray(notes.get("inserted", np.zeros(len(starts))), dtype=bool).reshape(-1)
    except (KeyError, TypeError, ValueError) as exc:
        raise DettatoError("Dettato lieferte ein unbekanntes Notenformat.") from exc
    if len({len(starts), len(ends), len(pitches), len(scores), len(inserted)}) != 1:
        raise DettatoError("Dettato lieferte unterschiedlich lange Notenfelder.")
    events = []
    for start, end, pitch, score, was_inserted in zip(starts, ends, pitches, scores, inserted, strict=True):
        if not np.isfinite((start, end, score)).all() or end <= start or not 21 <= pitch <= 108:
            continue
        events.append(
            DettatoEvent(
                start_seconds=float(start),
                end_seconds=float(end),
                midi_note=int(pitch),
                confidence=min(1.0, max(0.0, float(score))),
                inserted=bool(was_inserted),
            )
        )
    return tuple(sorted(events, key=lambda event: (event.start_seconds, event.end_seconds, event.midi_note)))


def _align_melody_in_order(
    sequence: NoteSequence,
    evidence: tuple[DettatoEvent, ...],
    *,
    minimum_duration_seconds: float,
    cancelled: CancelCheck | None,
    progress: ProgressCallback | None,
) -> list[tuple[int, DettatoEvent, int, float]]:
    """Find the strongest monotonic match between the arrangement and audio notes.

    Evidence Repairer may return many simultaneous notes from accompaniment. A
    weighted sequence alignment prevents an early, weak chord note from being
    greedily consumed by the melody and only lets non-inserted, sufficiently
    confident notes support the existing violin line.
    """
    arranged = sequence.events
    evidence_starts = [event.start_seconds for event in evidence]
    pair_rows: list[dict[int, tuple[float, int]]] = []
    relevant_indices: set[int] = set()
    for note_index, note in enumerate(arranged):
        if cancelled and cancelled():
            raise InterruptedError("Dettato-Abgleich abgebrochen.")
        row: dict[int, tuple[float, int]] = {}
        if not note.is_manual:
            duration = note.duration_seconds
            maximum_shift = max(0.16, min(0.40, duration * 0.50))
            left = bisect_left(evidence_starts, note.start_seconds - maximum_shift)
            right = bisect_right(evidence_starts, note.start_seconds + maximum_shift)
            for evidence_index in range(left, right):
                pair = _alignment_score(note, evidence[evidence_index], minimum_duration_seconds)
                if pair is not None:
                    row[evidence_index] = pair
                    relevant_indices.add(evidence_index)
        pair_rows.append(row)
        if progress and (note_index % 8 == 0 or note_index + 1 == len(arranged)):
            progress(
                0.25 + 0.15 * (note_index + 1) / max(1, len(arranged)),
                "Zeit-, Tonhöhen- und Längenkandidaten werden verglichen …",
            )

    compact_indices = sorted(relevant_indices)
    compact_map = {original: compact for compact, original in enumerate(compact_indices)}
    pair_rows = [
        {compact_map[evidence_index]: pair for evidence_index, pair in row.items()}
        for row in pair_rows
    ]
    matched_evidence = tuple(evidence[index] for index in compact_indices)
    choices = np.zeros((len(arranged) + 1, len(matched_evidence) + 1), dtype=np.uint8)
    previous = np.zeros(len(matched_evidence) + 1, dtype=np.float64)
    for note_index, note in enumerate(arranged, start=1):
        if cancelled and cancelled():
            raise InterruptedError("Dettato-Abgleich abgebrochen.")
        current = np.empty_like(previous)
        current[0] = previous[0]
        pair_row = pair_rows[note_index - 1]
        for evidence_index in range(1, len(matched_evidence) + 1):
            best_score = previous[evidence_index]
            action = 0
            if current[evidence_index - 1] > best_score:
                best_score = current[evidence_index - 1]
                action = 1
            pair = pair_row.get(evidence_index - 1)
            if pair is not None:
                pair_score, _pitch = pair
                match_score = previous[evidence_index - 1] + pair_score
                if match_score >= best_score:
                    best_score = match_score
                    action = 2
            current[evidence_index] = best_score
            choices[note_index, evidence_index] = action
        previous = current
        if progress and (note_index % 8 == 0 or note_index == len(arranged)):
            progress(
                0.40 + 0.38 * note_index / max(1, len(arranged)),
                "Melodielinie wird in zeitlicher Reihenfolge mit der Audioevidenz verglichen …",
            )

    matches: list[tuple[int, DettatoEvent, int, float]] = []
    note_index, evidence_index = len(arranged), len(matched_evidence)
    while note_index and evidence_index:
        action = int(choices[note_index, evidence_index])
        if action == 2:
            note = arranged[note_index - 1]
            model_event = matched_evidence[evidence_index - 1]
            pair = pair_rows[note_index - 1].get(evidence_index - 1)
            if pair is not None:
                score, pitch = pair
                matches.append((note_index - 1, model_event, pitch, score))
            note_index -= 1
            evidence_index -= 1
        elif action == 1:
            evidence_index -= 1
        else:
            note_index -= 1
    matches.reverse()
    return matches


def _alignment_score(
    note: NoteEvent,
    evidence: DettatoEvent,
    minimum_duration_seconds: float,
) -> tuple[float, int] | None:
    """Score one possible arrangement-to-audio note correspondence."""
    # Insertions are useful suggestions, but cannot independently confirm a
    # note that the transcriber itself did not find.
    if evidence.inserted or evidence.confidence < 0.42:
        return None
    start_seconds = note.start_seconds
    end_seconds = note.end_seconds
    midi_note = note.midi_note
    duration = max(0.001, end_seconds - start_seconds)
    evidence_duration = evidence.duration_seconds
    if evidence_duration < minimum_duration_seconds:
        return None

    pitch_distance = abs(evidence.midi_note - midi_note)
    if pitch_distance == 0:
        chosen_pitch = midi_note
        pitch_quality = 1.0
    elif pitch_distance == 12 and evidence.confidence >= 0.78:
        chosen_pitch = evidence.midi_note
        pitch_quality = 0.70
    else:
        # A nearby semitone is not sufficient proof; accepting it would change
        # the melody to a chord neighbor or a pitch-tracking error.
        return None

    maximum_onset_shift = max(0.16, min(0.40, duration * 0.50))
    onset_distance = abs(evidence.start_seconds - start_seconds)
    if onset_distance > maximum_onset_shift:
        return None
    overlap = max(0.0, min(end_seconds, evidence.end_seconds) - max(start_seconds, evidence.start_seconds))
    minimum_overlap = min(0.055, max(0.025, duration * 0.18))
    if overlap < minimum_overlap:
        return None
    overlap_ratio = overlap / max(0.001, min(duration, evidence_duration))
    duration_similarity = max(
        0.0,
        1.0 - abs(evidence_duration - duration) / max(duration, evidence_duration, minimum_duration_seconds),
    )
    onset_quality = max(0.0, 1.0 - onset_distance / maximum_onset_shift)
    score = (
        0.36 * evidence.confidence
        + 0.28 * min(1.0, overlap_ratio)
        + 0.18 * duration_similarity
        + 0.10 * onset_quality
        + 0.08 * pitch_quality
    )
    if score < 0.58:
        return None
    return score, chosen_pitch


def _follow_melody(
    sequence: NoteSequence,
    evidence: tuple[DettatoEvent, ...],
    aligned: list[tuple[int, DettatoEvent, int, float]],
    minimum_duration: float,
    cancelled: CancelCheck | None,
) -> list[tuple[int, DettatoEvent, int, float]]:
    """Review unsupported pitches between two independently supported neighbors.

    Use the original guide's timing, never a free-running chain of corrections.
    A chord tone may be very confident. Require a clear winner on both timing
    and melodic continuity and keep ambiguous intervals for manual review.
    """
    supported = {
        index: pitch for index, _, pitch, score in aligned if score >= 0.75
    }
    supported.update({i: n.midi_note for i, n in enumerate(sequence.events) if n.is_manual})
    starts = [event.start_seconds for event in evidence]
    used = {event for _, event, _, _ in aligned}
    result = list(aligned)
    assigned = {index for index, _, _, _ in aligned}
    for index in range(1, len(sequence.events) - 1):
        if cancelled and cancelled():
            raise InterruptedError("Dettato-Abgleich abgebrochen.")
        if (index in assigned or sequence.events[index].is_manual
                or index - 1 not in supported or index + 1 not in supported):
            continue
        left, note, right = sequence.events[index - 1:index + 2]
        if note.duration_seconds < minimum_duration:
            continue
        if note.start_seconds - left.end_seconds > 0.30 or right.start_seconds - note.end_seconds > 0.30:
            continue
        before, after = supported[index - 1], supported[index + 1]
        if abs(before - after) > 7:
            continue
        tolerance = min(0.10, note.duration_seconds * 0.35)
        first = bisect_left(starts, note.start_seconds - tolerance)
        last = bisect_right(starts, note.start_seconds + tolerance)
        candidates: dict[int, tuple[float, DettatoEvent]] = {}
        for event in evidence[first:last]:
            pitch = event.midi_note
            if (event.inserted or event in used or event.confidence < 0.82
                    or event.start_seconds < 0 or event.end_seconds > sequence.duration_seconds
                    or event.duration_seconds < minimum_duration or not _is_playable(pitch)
                    or abs(pitch - note.midi_note) in (0, 12)):
                continue
            movement = abs(pitch - before) + abs(pitch - after)
            if movement > abs(before - after) + 4 or max(abs(pitch - before), abs(pitch - after)) > 5:
                continue
            overlap = min(event.end_seconds, note.end_seconds) - max(event.start_seconds, note.start_seconds)
            coverage = overlap / max(note.duration_seconds, event.duration_seconds)
            if coverage < 0.65:
                continue
            attack = 1 - abs(event.start_seconds - note.start_seconds) / tolerance
            score = 0.45 * event.confidence + 0.30 * coverage + 0.15 * attack + 0.10 * (1 - movement / 12)
            if pitch not in candidates or score > candidates[pitch][0]:
                candidates[pitch] = score, event
        ranked = sorted(candidates.values(), key=lambda pair: (-pair[0], pair[1].midi_note))
        if not ranked or ranked[0][0] < 0.80:
            continue
        if len(ranked) > 1 and ranked[0][0] - ranked[1][0] < 0.08:
            continue
        score, event = ranked[0]
        used.add(event)
        result.append((index, event, event.midi_note, score))
    return sorted(result, key=lambda proposal: proposal[0])


def _remove_brief_melodic_outliers(
    proposals: list[tuple[int, DettatoEvent, int, float]],
    sequence: NoteSequence,
) -> list[tuple[int, DettatoEvent, int, float]]:
    if len(proposals) < 3:
        return proposals
    kept = []
    for position, proposal in enumerate(proposals):
        index, model_event, pitch, score = proposal
        if 0 < position < len(proposals) - 1:
            previous = proposals[position - 1]
            following = proposals[position + 1]
            note_duration = model_event.duration_seconds
            previous_pitch = previous[2]
            following_pitch = following[2]
            original_gap_left = sequence.events[index].start_seconds - sequence.events[previous[0]].end_seconds
            original_gap_right = sequence.events[following[0]].start_seconds - sequence.events[index].end_seconds
            short_excursion = (
                previous[0] + 1 == index
                and index + 1 == following[0]
                and note_duration <= 0.18
                and abs(pitch - previous_pitch) >= 7
                and abs(pitch - following_pitch) >= 7
                and abs(previous_pitch - following_pitch) <= 2
                and original_gap_left <= 0.10
                and original_gap_right <= 0.10
                and score < 0.78
            )
            if short_excursion:
                continue
        kept.append(proposal)
    return kept


def _is_playable(midi_note: int) -> bool:
    return bool(enumerate_fingerings(midi_note, maximum_position=MAX_POSITION))
