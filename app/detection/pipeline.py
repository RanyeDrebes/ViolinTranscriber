"""Run pitch, onset, rhythm and alternative-melody analysis on a local audio file."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from app.detection.models import DetectedNote, MelodyCandidate, NoteDetectionResult
from app.detection.melody_simplification import extract_core_melody
from app.detection.note_segmentation import segment_melody
from app.detection.onset_detection import detect_onsets
from app.detection.pitch_detection import analyze_pitch_frames, trace_candidate_sequences, trace_register_sequence
from app.detection.tempo_detection import estimate_tempo


ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


def detect_notes(
    audio_path: str | Path,
    *,
    lead_weights: Path | None = None,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> NoteDetectionResult:
    """Run the selected local detector on the active source or stem."""
    source_path = Path(audio_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Audiodatei fehlt: {source_path}")
    if lead_weights is not None:
        return _detect_lead(source_path, lead_weights, progress, cancelled)
    try:
        audio, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"Audiodatei konnte nicht für die Notenerkennung gelesen werden: {exc}") from exc
    if audio.size == 0 or sample_rate <= 0 or not np.isfinite(audio).all():
        raise ValueError("Die Audiodatei enthält keine gültigen Audiodaten.")
    mono = audio.mean(axis=1, dtype=np.float64).astype(np.float32)
    duration = len(mono) / sample_rate

    frames = analyze_pitch_frames(
        mono,
        int(sample_rate),
        progress=(lambda fraction, label: progress(fraction * 0.72, label)) if progress else None,
        cancelled=cancelled,
    )
    if cancelled and cancelled():
        raise InterruptedError("Notenerkennung wurde abgebrochen.")
    if progress:
        progress(0.74, "Onsets werden gesucht …")
    onset_analysis = detect_onsets(mono, int(sample_rate))
    if progress:
        progress(0.84, "Tempo und Beat-Vorschlag werden berechnet …")
    tempo = estimate_tempo(onset_analysis, duration)
    sequences = trace_candidate_sequences(frames, maximum_paths=3)
    raw_candidates: list[MelodyCandidate] = []
    for rank, (sequence, score) in enumerate(sequences, start=1):
        notes = segment_melody(
            frames,
            sequence,
            onset_analysis.onset_times,
            duration,
            tempo.bpm,
        )
        if not notes:
            continue
        raw_candidates.append(MelodyCandidate("Dominante Linie", score, notes))

    candidates: list[MelodyCandidate] = []
    if raw_candidates:
        dominant = raw_candidates[0]
        core_notes = extract_core_melody(dominant.notes, tempo.bpm)
        if not core_notes:
            core_notes = dominant.notes
        candidates.append(MelodyCandidate("Kernmelodie (empfohlen)", dominant.score, core_notes))
        if _note_signature(core_notes) != _note_signature(dominant.notes):
            candidates.append(
                MelodyCandidate("Dominante Linie (detailliert)", dominant.score, dominant.notes)
            )

        # A louder bass or chord can win full-mixture YIN/HPS even when a
        # quieter lead is audible. Track separate violin registers from the
        # same frame evidence; these are selectable hypotheses, not a claim
        # that the highest note is always the intended melody.
        for label, minimum_midi, maximum_midi, sustained_penalty in (
            ("Oberstimme (G4–E6)", 67, 88, 0.0),
            ("Bewegte Oberstimme (G4–E6)", 67, 88, 2.0),
            ("Mittlere Stimme (C4–G5)", 60, 79, 0.0),
            ("Bewegte mittlere Stimme (C4–G5)", 60, 79, 2.0),
        ):
            register_path = trace_register_sequence(
                frames, minimum_midi, maximum_midi,
                minimum_confidence=0.10 if sustained_penalty else 0.15,
                sustained_penalty=sustained_penalty,
            )
            if register_path is None:
                continue
            register_sequence, register_score = register_path
            register_notes = segment_melody(
                frames, register_sequence, onset_analysis.onset_times, duration, tempo.bpm,
            )
            register_notes = extract_core_melody(register_notes, tempo.bpm)
            if len(register_notes) < 2:
                continue
            signature = _note_signature(register_notes)
            if any(_note_signature(candidate.notes) == signature for candidate in candidates):
                continue
            candidates.append(MelodyCandidate(label, register_score, register_notes))

        for rank, raw_candidate in enumerate(raw_candidates[1:], start=1):
            core_alternative = extract_core_melody(raw_candidate.notes, tempo.bpm)
            if not core_alternative:
                core_alternative = raw_candidate.notes
            signature = _note_signature(core_alternative)
            if any(_note_signature(candidate.notes) == signature for candidate in candidates):
                continue
            candidates.append(
                MelodyCandidate(f"Alternative {rank} · bereinigt", raw_candidate.score, core_alternative)
            )
        if any(candidate.label.startswith(("Bewegte", "Oberstimme", "Mittlere Stimme"))
               for candidate in candidates):
            first = candidates[0]
            candidates[0] = MelodyCandidate("Dominante Linie (bereinigt)", first.score, first.notes)
    if progress:
        progress(1.0, "Notenerkennung abgeschlossen")
    return NoteDetectionResult(
        source_path=source_path,
        sample_rate=int(sample_rate),
        duration_seconds=duration,
        frames_analyzed=len(frames),
        onset_times=onset_analysis.onset_times,
        beat_times=tempo.beat_times,
        tempo_bpm=tempo.bpm,
        tempo_confidence=tempo.confidence,
        meter_suggestion=tempo.meter_suggestion,
        meter_confidence=tempo.meter_confidence,
        candidates=tuple(candidates),
    )


def _detect_lead(
    source_path: Path,
    weights: Path,
    progress: ProgressCallback | None,
    cancelled: CancelCheck | None,
) -> NoteDetectionResult:
    from app.detection.dettato_match import transcribe_dettato
    from app.detection.lead_melody import lead_candidates

    info = sf.info(source_path)
    if info.frames <= 0 or info.samplerate <= 0:
        raise ValueError("Die Spur enthält keine gültigen Audiodaten.")
    evidence, _device, samples = transcribe_dettato(
        source_path, weights, progress=progress, cancelled=cancelled,
    )
    if progress:
        progress(0.73, "Tempo und Notenanfänge der aktiven Spur …")
    onsets = detect_onsets(samples, 16_000)
    tempo = estimate_tempo(onsets, info.duration)
    if progress:
        progress(0.84, "Hauptmelodie durch die Begleitung verfolgen …")
    candidates = lead_candidates(
        evidence, samples, info.duration, tempo.bpm, cancelled=cancelled,
    )
    if cancelled and cancelled():
        raise InterruptedError("Melodieerkennung abgebrochen.")
    if progress:
        progress(1.0, "Hauptmelodie analysiert")
    return NoteDetectionResult(
        source_path=source_path,
        sample_rate=info.samplerate,
        duration_seconds=info.duration,
        frames_analyzed=len(onsets.frame_times),
        onset_times=onsets.onset_times,
        beat_times=tempo.beat_times,
        tempo_bpm=tempo.bpm,
        tempo_confidence=tempo.confidence,
        meter_suggestion=tempo.meter_suggestion,
        meter_confidence=tempo.meter_confidence,
        candidates=candidates,
    )


def _note_signature(notes: tuple[DetectedNote, ...]) -> tuple[tuple[int, int, int], ...]:
    """Compare note sequences while ignoring tiny floating-point timing noise."""
    return tuple(
        (
            note.midi_note,
            round(note.start_seconds * 1000),
            round(note.end_seconds * 1000),
        )
        for note in notes
    )
