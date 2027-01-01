"""YIN, autocorrelation and harmonic-product pitch candidates with Viterbi paths."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from scipy.signal import find_peaks

from app.detection.models import PitchCandidate, PitchFrame


ProgressCallback = Callable[[float, str], None]
CancelCheck = Callable[[], bool]


def _yin_candidates(
    frame: np.ndarray,
    sample_rate: int,
    minimum_hz: float,
    maximum_hz: float,
    limit: int = 5,
) -> tuple[tuple[float, float], ...]:
    """Return frequency/confidence pairs using YIN's cumulative difference function."""
    centered = np.asarray(frame, dtype=np.float64) - float(np.mean(frame))
    if float(np.dot(centered, centered)) < 1e-12:
        return ()
    fft_size = 1 << (2 * len(centered) - 1).bit_length()
    spectrum = np.fft.rfft(centered, n=fft_size)
    autocorrelation = np.fft.irfft(spectrum * spectrum.conjugate(), n=fft_size)[: len(centered)]
    cumulative_energy = np.concatenate(([0.0], np.cumsum(np.square(centered))))

    minimum_lag = max(2, int(sample_rate / maximum_hz))
    maximum_lag = min(len(centered) - 2, int(np.ceil(sample_rate / minimum_hz)))
    if maximum_lag <= minimum_lag:
        return ()
    lags = np.arange(1, maximum_lag + 1)
    difference = (
        cumulative_energy[len(centered) - lags]
        + cumulative_energy[-1]
        - cumulative_energy[lags]
        - 2.0 * autocorrelation[lags]
    )
    difference = np.maximum(difference, 0.0)
    running_mean = np.cumsum(difference)
    cmnd = np.ones(maximum_lag + 1, dtype=np.float64)
    cmnd[1:] = difference * lags / np.maximum(running_mean, 1e-12)

    search = cmnd[minimum_lag : maximum_lag + 1]
    local_minima, _ = find_peaks(-search)
    if len(local_minima) == 0:
        local_minima = np.array([int(np.argmin(search))])
    local_minima = local_minima + minimum_lag
    ordered = sorted(local_minima.tolist(), key=lambda lag: float(cmnd[lag]))
    # YIN's first sufficiently deep local minimum is the fundamental period.
    # Later minima often describe octave/subharmonic multiples of the same tone.
    threshold_minima = [lag for lag in local_minima if cmnd[lag] < 0.15]
    if threshold_minima:
        primary = int(min(threshold_minima))
        ordered = [primary, *(lag for lag in ordered if lag != primary)]
    candidates: list[tuple[float, float]] = []
    for lag in ordered:
        confidence = float(np.clip(1.0 - cmnd[lag], 0.0, 1.0))
        if confidence < 0.05:
            continue
        frequency = sample_rate / lag
        if minimum_hz <= frequency <= maximum_hz:
            candidates.append((float(frequency), confidence))
        if len(candidates) >= limit:
            break
    return tuple(candidates)


def _harmonic_product_scores(
    magnitude: np.ndarray,
    sample_rate: int,
    fft_size: int,
    midi_notes: np.ndarray,
    harmonics: int = 6,
) -> np.ndarray:
    """Compute a log-domain harmonic product spectrum over the MIDI candidate grid."""
    fundamental_hz = 440.0 * np.power(2.0, (midi_notes - 69.0) / 12.0)
    harmonic_numbers = np.arange(1, harmonics + 1, dtype=np.float64)
    frequencies = fundamental_hz[:, None] * harmonic_numbers[None, :]
    valid = frequencies < sample_rate / 2.0
    bin_positions = frequencies * fft_size / sample_rate
    lower = np.clip(np.floor(bin_positions).astype(np.int64), 0, len(magnitude) - 1)
    upper = np.minimum(lower + 1, len(magnitude) - 1)
    fraction = bin_positions - lower
    amplitudes = magnitude[lower] * (1.0 - fraction) + magnitude[upper] * fraction
    normalized = amplitudes / max(float(np.max(magnitude)), 1e-12)
    log_amplitudes = np.log(np.maximum(normalized, 1e-8))
    weighted = log_amplitudes / np.sqrt(harmonic_numbers)[None, :]
    totals = np.where(valid, weighted, 0.0).sum(axis=1)
    counts = np.maximum(valid.sum(axis=1), 1)
    return np.exp(totals / counts)


def _spectral_peak_scores(
    magnitude: np.ndarray,
    sample_rate: int,
    fft_size: int,
    minimum_midi: int,
    maximum_midi: int,
) -> dict[int, float]:
    """Retain pitched peaks that a full-mixture YIN/HPS estimate can miss.

    A near-sine melody has a strong fundamental but weak upper harmonics, so
    the geometric-mean HPS score alone can bury it beneath a loud bass. A
    strong lower octave reduces (but never deletes) a possible overtone vote.
    """
    peak_amplitude = float(np.max(magnitude, initial=0.0))
    if peak_amplitude <= 1e-12:
        return {}
    peaks, _ = find_peaks(magnitude, prominence=peak_amplitude * 0.015)
    scores: dict[int, float] = {}
    for peak in peaks:
        frequency = float(peak) * sample_rate / fft_size
        if frequency <= 0:
            continue
        midi = round(69.0 + 12.0 * np.log2(frequency / 440.0))
        if not minimum_midi <= midi <= maximum_midi:
            continue
        amplitude = float(magnitude[peak]) / peak_amplitude
        lower_bin = round(peak / 2)
        lower_octave = float(np.max(magnitude[max(0, lower_bin - 1) : lower_bin + 2], initial=0.0))
        lower_octave /= peak_amplitude
        # An octave may also be a real second voice, so the penalty is capped.
        score = 0.55 * amplitude * (1.0 - 0.65 * lower_octave)
        scores[midi] = max(scores.get(midi, 0.0), score)
    return scores


def analyze_pitch_frames(
    audio: np.ndarray,
    sample_rate: int,
    *,
    frame_size: int = 4096,
    hop_size: int = 512,
    minimum_midi: int = 48,
    maximum_midi: int = 96,
    maximum_candidates: int = 5,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> tuple[PitchFrame, ...]:
    """Analyze overlapping frames using YIN plus a harmonic-product spectrum."""
    mono = np.asarray(audio, dtype=np.float32)
    if mono.ndim == 2:
        mono = mono.mean(axis=1, dtype=np.float64).astype(np.float32)
    if mono.ndim != 1 or len(mono) == 0 or sample_rate <= 0:
        raise ValueError("Pitch-Analyse benötigt nichtleeres Mono-Audio und eine gültige Sample-Rate.")
    if frame_size < 512 or hop_size < 1:
        raise ValueError("frame_size muss mindestens 512 und hop_size positiv sein.")

    frame_size = min(frame_size, len(mono))
    window = np.hanning(frame_size).astype(np.float32)
    centers = np.arange(0, len(mono), hop_size, dtype=np.int64)
    starts = centers - frame_size // 2
    prefix_energy = np.concatenate(([0.0], np.cumsum(np.square(mono, dtype=np.float64))))
    clipped_left = np.maximum(starts, 0)
    clipped_right = np.minimum(starts + frame_size, len(mono))
    rms_values = np.sqrt(
        np.maximum(prefix_energy[clipped_right] - prefix_energy[clipped_left], 0.0) / frame_size
    )
    active_threshold = max(1e-7, float(rms_values.max(initial=0.0)) * 10.0 ** (-50.0 / 20.0))
    midi_grid = np.arange(minimum_midi, maximum_midi + 1, dtype=np.float64)
    minimum_hz = 440.0 * 2.0 ** ((minimum_midi - 69) / 12.0)
    maximum_hz = 440.0 * 2.0 ** ((maximum_midi - 69) / 12.0)
    pitch_frames: list[PitchFrame] = []

    for index, (center, start, rms) in enumerate(zip(centers, starts, rms_values, strict=True)):
        if cancelled and cancelled():
            raise InterruptedError("Notenerkennung wurde abgebrochen.")
        center_seconds = float(center / sample_rate)
        if rms < active_threshold:
            pitch_frames.append(PitchFrame(center_seconds, float(rms), ()))
            if progress and (index % 128 == 0 or index + 1 == len(centers)):
                progress((index + 1) / len(centers), f"YIN/HPS · Fenster {index + 1}/{len(centers)}")
            continue

        frame = np.zeros(frame_size, dtype=np.float32)
        source_left = max(0, int(start))
        source_right = min(len(mono), int(start + frame_size))
        if source_right > source_left:
            target_left = source_left - int(start)
            frame[target_left : target_left + source_right - source_left] = mono[source_left:source_right]
        frame *= window
        magnitude = np.abs(np.fft.rfft(frame, n=frame_size)).astype(np.float32)
        harmonic_scores = _harmonic_product_scores(
            magnitude,
            sample_rate,
            frame_size,
            midi_grid,
        )
        harmonic_scores /= max(float(harmonic_scores.max(initial=0.0)), 1e-12)

        yin = _yin_candidates(frame, sample_rate, minimum_hz, maximum_hz)
        yin_by_midi: dict[int, float] = {}
        for frequency, confidence in yin:
            midi = int(np.clip(round(69.0 + 12.0 * np.log2(frequency / 440.0)), minimum_midi, maximum_midi))
            yin_by_midi[midi] = max(yin_by_midi.get(midi, 0.0), confidence)

        # A harmonic product can strongly prefer a subharmonic when only an
        # upper partial is prominent. Keep it as supporting evidence while the
        # first YIN minimum supplies the fundamental-period vote.
        combined = 0.24 * harmonic_scores
        primary_midi = (
            int(np.clip(round(69.0 + 12.0 * np.log2(yin[0][0] / 440.0)), minimum_midi, maximum_midi))
            if yin
            else None
        )
        for midi, confidence in yin_by_midi.items():
            grid_index = midi - minimum_midi
            yin_weight = 0.72 if midi == primary_midi else 0.30
            combined[grid_index] = max(
                combined[grid_index],
                yin_weight * confidence + 0.24 * harmonic_scores[grid_index],
            )
        for midi, score in _spectral_peak_scores(
            magnitude, sample_rate, frame_size, minimum_midi, maximum_midi,
        ).items():
            combined[midi - minimum_midi] = max(combined[midi - minimum_midi], score)
        ordered_indices = np.argsort(combined)[::-1]
        selected: list[int] = []
        for candidate_index in ordered_indices:
            midi = int(midi_grid[candidate_index])
            if combined[candidate_index] <= 0:
                break
            # Neighbouring MIDI bins of the same strong bass should not fill
            # every candidate slot and hide a weaker independent voice.
            if any(abs(midi - int(midi_grid[chosen])) <= 1 for chosen in selected):
                continue
            selected.append(candidate_index)
            if len(selected) >= maximum_candidates:
                break
        for midi in yin_by_midi:
            candidate_index = midi - minimum_midi
            if candidate_index not in selected:
                selected.append(candidate_index)
        selected = selected[: maximum_candidates + 2]
        best_score = max(float(combined[selected[0]]) if selected else 0.0, 1e-12)
        candidates = tuple(
            PitchCandidate(
                midi_note=int(midi_grid[candidate_index]),
                confidence=float(np.clip(combined[candidate_index] / best_score, 0.0, 1.0)),
                yin_confidence=float(yin_by_midi.get(int(midi_grid[candidate_index]), 0.0)),
                harmonic_score=float(harmonic_scores[candidate_index]),
            )
            for candidate_index in selected
        )
        pitch_frames.append(PitchFrame(center_seconds, float(rms), candidates))
        if progress and (index % 128 == 0 or index + 1 == len(centers)):
            progress((index + 1) / len(centers), f"YIN/HPS · Fenster {index + 1}/{len(centers)}")
    return tuple(pitch_frames)


def trace_candidate_sequences(
    pitch_frames: tuple[PitchFrame, ...],
    *,
    maximum_paths: int = 3,
    maximum_step_semitones: int = 24,
) -> tuple[tuple[tuple[int | None, ...], float], ...]:
    """Return distinct low-cost melody paths with a k-best Viterbi search."""
    if not pitch_frames:
        return ()
    options: list[tuple[PitchCandidate | None, ...]] = [
        tuple(frame.candidates[:5]) if frame.candidates else (None,) for frame in pitch_frames
    ]
    parents: list[np.ndarray] = []
    previous_scores: np.ndarray | None = None
    previous_options: tuple[PitchCandidate | None, ...] = ()

    for frame_index, current_options in enumerate(options):
        current_scores = np.full((len(current_options), maximum_paths), np.inf, dtype=np.float64)
        current_parents = np.full((len(current_options), maximum_paths, 2), -1, dtype=np.int16)
        for current_index, current in enumerate(current_options):
            emission = 0.0 if current is None else -2.0 * np.log(max(current.confidence, 1e-5))
            if frame_index == 0:
                current_scores[current_index, 0] = emission
                continue
            possible: list[tuple[float, int, int]] = []
            assert previous_scores is not None
            for previous_index, previous in enumerate(previous_options):
                if current is None and previous is None:
                    transition = 0.0
                elif current is None or previous is None:
                    transition = 0.8
                else:
                    distance = abs(current.midi_note - previous.midi_note)
                    transition = 0.035 * distance + 0.018 * max(0, distance - 2) ** 2
                    if distance > maximum_step_semitones:
                        transition += 4.0
                for rank in range(maximum_paths):
                    score = float(previous_scores[previous_index, rank])
                    if np.isfinite(score):
                        possible.append((score + transition + emission, previous_index, rank))
            possible.sort(key=lambda item: item[0])
            for rank, (score, parent_state, parent_rank) in enumerate(possible[:maximum_paths]):
                current_scores[current_index, rank] = score
                current_parents[current_index, rank] = (parent_state, parent_rank)
        parents.append(current_parents)
        previous_scores = current_scores
        previous_options = current_options

    assert previous_scores is not None
    endings = sorted(
        (
            (float(previous_scores[state, rank]), state, rank)
            for state in range(previous_scores.shape[0])
            for rank in range(maximum_paths)
            if np.isfinite(previous_scores[state, rank])
        ),
        key=lambda item: item[0],
    )
    sequences: list[tuple[tuple[int | None, ...], float]] = []
    seen: set[tuple[int | None, ...]] = set()
    for total_cost, state, rank in endings:
        sequence: list[int | None] = [None] * len(options)
        for frame_index in range(len(options) - 1, -1, -1):
            candidate = options[frame_index][state]
            sequence[frame_index] = candidate.midi_note if candidate is not None else None
            if frame_index:
                parent_state, parent_rank = parents[frame_index][state, rank]
                state, rank = int(parent_state), int(parent_rank)
        item = tuple(sequence)
        if item in seen:
            continue
        seen.add(item)
        mean_cost = total_cost / len(options)
        score = float(np.exp(-mean_cost))
        sequences.append((item, score))
        if len(sequences) >= maximum_paths:
            break
    return tuple(sequences)


def trace_register_sequence(
    pitch_frames: tuple[PitchFrame, ...],
    minimum_midi: int,
    maximum_midi: int,
    *,
    minimum_confidence: float = 0.15,
    maximum_step_semitones: int = 24,
    sustained_penalty: float = 0.0,
    sustained_after_seconds: float = 0.8,
) -> tuple[tuple[int | None, ...], float] | None:
    """Follow an optional melodic register without filling its rests with bass.

    This is an alternative hypothesis, not a claim that the highest voice is
    always the melody. Its rest state is available even while accompaniment
    remains audible outside the requested register.
    """
    if (minimum_midi > maximum_midi or not 0.0 <= minimum_confidence <= 1.0
            or sustained_penalty < 0.0 or sustained_after_seconds <= 0.0):
        raise ValueError("Invalid melodic register or confidence threshold.")
    if not pitch_frames:
        return None
    options: list[tuple[PitchCandidate | None, ...]] = []
    for frame in pitch_frames:
        in_range = tuple(
            candidate for candidate in frame.candidates
            if minimum_midi <= candidate.midi_note <= maximum_midi
            and candidate.confidence >= minimum_confidence
        )
        options.append((*in_range[:5], None))
    if not any(len(frame_options) > 1 for frame_options in options):
        return None

    # A held accompaniment tone can dominate every frame while a quieter lead
    # changes notes above it. For the optional moving-voice hypothesis, reduce
    # the emission advantage of pitches that persist continuously for longer
    # than a typical short melody note. The ordinary register path keeps the
    # original evidence, so a genuine sustained melody remains selectable.
    persistence_cost = np.zeros((len(options), maximum_midi - minimum_midi + 1), dtype=np.float32)
    if sustained_penalty:
        present = np.zeros_like(persistence_cost, dtype=np.bool_)
        for frame_index, frame_options in enumerate(options):
            for candidate in frame_options:
                if candidate is not None:
                    present[frame_index, candidate.midi_note - minimum_midi] = True
        frame_step = (
            float(np.median(np.diff([frame.time_seconds for frame in pitch_frames])))
            if len(pitch_frames) > 1 else 0.01
        )
        for column in range(present.shape[1]):
            edges = np.diff(np.r_[False, present[:, column], False].astype(np.int8))
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1), strict=True):
                duration = pitch_frames[end - 1].time_seconds - pitch_frames[start].time_seconds + frame_step
                fraction = min(1.0, max(0.0, (duration - sustained_after_seconds) / 0.4))
                persistence_cost[start:end, column] = sustained_penalty * fraction

    parents: list[np.ndarray] = []
    previous_scores: np.ndarray | None = None
    previous_options: tuple[PitchCandidate | None, ...] = ()
    for frame_index, current_options in enumerate(options):
        current_scores = np.full(len(current_options), np.inf, dtype=np.float64)
        current_parents = np.full(len(current_options), -1, dtype=np.int16)
        has_pitch = len(current_options) > 1
        for current_index, current in enumerate(current_options):
            emission = (
                1.85 if has_pitch else 0.0
            ) if current is None else (
                -np.log(max(current.confidence, 1e-5))
                + float(persistence_cost[frame_index, current.midi_note - minimum_midi])
            )
            if frame_index == 0:
                current_scores[current_index] = emission
                continue
            assert previous_scores is not None
            possible: list[tuple[float, int, int]] = []
            for previous_index, previous in enumerate(previous_options):
                if current is None and previous is None:
                    transition = 0.0
                elif current is None or previous is None:
                    transition = 0.7
                else:
                    distance = abs(current.midi_note - previous.midi_note)
                    transition = 0.035 * distance + 0.018 * max(0, distance - 2) ** 2
                    if distance > maximum_step_semitones:
                        transition += 4.0
                previous_midi = previous.midi_note if previous is not None else -1
                possible.append((float(previous_scores[previous_index]) + transition + emission,
                                 previous_midi, previous_index))
            best_cost, _best_midi, best_parent = min(possible)
            current_scores[current_index] = best_cost
            current_parents[current_index] = best_parent
        parents.append(current_parents)
        previous_scores = current_scores
        previous_options = current_options

    assert previous_scores is not None
    end_index = min(
        range(len(options[-1])),
        key=lambda index: (float(previous_scores[index]),
                           options[-1][index] is None,
                           options[-1][index].midi_note if options[-1][index] is not None else -1),
    )
    cost = float(previous_scores[end_index])
    sequence: list[int | None] = [None] * len(options)
    for frame_index in range(len(options) - 1, -1, -1):
        candidate = options[frame_index][end_index]
        sequence[frame_index] = candidate.midi_note if candidate is not None else None
        if frame_index:
            end_index = int(parents[frame_index][end_index])
    if all(midi is None for midi in sequence):
        return None
    return tuple(sequence), float(np.exp(-cost / len(options)))
