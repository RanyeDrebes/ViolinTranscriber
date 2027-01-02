"""Run local separation and publish stems plus a reproducibility record."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import time

import numpy as np
import soundfile as sf

from app.audio.dsp import DSPSettings, process_audio
from app.separation.audio_separator_adapter import AudioSeparatorAdapter
from app.separation.base_separator import (
    CancelCheck,
    ModelInfo,
    ProgressCallback,
    SeparationSettings,
    StemAudio,
)


@dataclass(frozen=True)
class SavedSeparation:
    folder: Path
    stem_paths: dict[str, Path]
    metadata_path: Path
    processing_seconds: float
    model_name: str
    model_version: str
    backend: str
    source_path: Path | None = None
    derived_stems: tuple[str, ...] = ()
    model_stems: tuple[str, ...] = ()
    model_primary_stem: str | None = None


def _safe_name(value: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._-]+", "_", value).strip("._-")
    return cleaned or "audio"


def separate_file(
    audio_path: str | Path,
    model: ModelInfo,
    output_root: str | Path,
    *,
    device: str = "auto",
    chunk_seconds: float = 60.0,
    overlap_seconds: float = 3.0,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> SavedSeparation:
    source_path = Path(audio_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Audiodatei fehlt: {source_path}")
    if model.installed_path is None or not model.installed_path.is_file():
        raise FileNotFoundError(f"Modelldatei ist nicht installiert: {model.filename}")
    if not model.enabled:
        raise ValueError(f"Modell ist deaktiviert: {model.name}")

    audio, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    if audio.shape[1] > 2:
        raise ValueError("Mehr als zwei Audiokanäle werden von dieser Separation-Route nicht unterstützt.")
    settings = SeparationSettings(
        model_path=model.installed_path,
        device=device,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    result = AudioSeparatorAdapter(model).separate(
        np.ascontiguousarray(audio),
        int(sample_rate),
        settings,
        progress=progress,
        cancelled=cancelled,
    )

    now = datetime.now(timezone.utc)
    output_folder = Path(output_root).expanduser().resolve() / (
        f"{_safe_name(source_path.stem)}_{now.strftime('%Y%m%dT%H%M%S%fZ')}"
    )
    output_folder.mkdir(parents=True, exist_ok=False)
    stem_paths: dict[str, Path] = {}
    for stem_name, stem in result.stems.items():
        stem_path = output_folder / f"{_safe_name(stem_name.lower())}.wav"
        sf.write(stem_path, stem.samples, stem.sample_rate, subtype="FLOAT")
        stem_paths[stem_name] = stem_path

    metadata_path = output_folder / "separation.json"
    metadata = {
        "schema_version": 1,
        "created_at_utc": now.isoformat(),
        "source_path": str(source_path),
        "source_sample_rate": int(sample_rate),
        "source_channels": int(audio.shape[1]),
        "model": {
            "id": model.model_id,
            "name": model.name,
            "filename": model.filename,
            "version": result.model_version,
            "sha256": model.sha256,
            "license_status": model.license_status,
            "primary_stem": model.primary_stem,
        },
        "parameters": {
            "device_selection": result.settings.device,
            "chunk_seconds": result.settings.chunk_seconds,
            "overlap_seconds": result.settings.overlap_seconds,
        },
        "backend": result.backend,
        "processing_seconds": result.processing_seconds,
        "model_stems": list(result.model_stems),
        "stems": {name: str(path) for name, path in stem_paths.items()},
        "derived_stems": {
            name: "Originalmix minus Vocal-Stem mit angepasstem Gain (DSP-Differenz, kein Modell-Output)"
            for name in result.derived_stems
        },
        "quality_review": "Not assessed automatically; listen to the stems before use.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return SavedSeparation(
        folder=output_folder,
        stem_paths=stem_paths,
        metadata_path=metadata_path,
        processing_seconds=result.processing_seconds,
        model_name=model.name,
        model_version=result.model_version,
        backend=result.backend,
        source_path=source_path,
        derived_stems=result.derived_stems,
        model_stems=result.model_stems,
        model_primary_stem=model.primary_stem,
    )


def separate_file_independent(
    audio_path: str | Path,
    vocal_model: ModelInfo,
    instrumental_model: ModelInfo,
    output_root: str | Path,
    *,
    device: str = "auto",
    chunk_seconds: float = 60.0,
    overlap_seconds: float = 3.0,
    progress: ProgressCallback | None = None,
    cancelled: CancelCheck | None = None,
) -> SavedSeparation:
    """Run the vocal and instrumental models independently on the original audio."""
    source_path = Path(audio_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Audiodatei fehlt: {source_path}")
    for model in (vocal_model, instrumental_model):
        if model.installed_path is None or not model.installed_path.is_file():
            raise FileNotFoundError(f"Modelldatei ist nicht installiert: {model.filename}")
        if not model.enabled:
            raise ValueError(f"Modell ist deaktiviert: {model.name}")
    if (vocal_model.primary_stem or "").casefold() != "vocals":
        raise ValueError("Das erste Modell muss Vocals als Primärstem liefern.")
    if (instrumental_model.primary_stem or "").casefold() != "instrumental":
        raise ValueError("Das zweite Modell muss Instrumental als Primärstem liefern.")

    audio, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    if audio.shape[1] > 2:
        raise ValueError("Mehr als zwei Audiokanäle werden von dieser Separation-Route nicht unterstützt.")
    vocal_settings = SeparationSettings(
        model_path=vocal_model.installed_path,
        device=device,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    instrumental_settings = SeparationSettings(
        model_path=instrumental_model.installed_path,
        device=device,
        chunk_seconds=chunk_seconds,
        overlap_seconds=overlap_seconds,
    )
    original_audio = np.ascontiguousarray(audio)
    vocal_result = AudioSeparatorAdapter(vocal_model).separate(
        original_audio,
        int(sample_rate),
        vocal_settings,
        progress=(lambda fraction, label: progress(fraction * 0.48, f"Vocals · {label}"))
        if progress
        else None,
        cancelled=cancelled,
    )
    instrumental_result = AudioSeparatorAdapter(instrumental_model).separate(
        original_audio,
        int(sample_rate),
        instrumental_settings,
        progress=(lambda fraction, label: progress(0.52 + fraction * 0.48, f"Instrumental · {label}"))
        if progress
        else None,
        cancelled=cancelled,
    )
    vocals_stem = next(
        (stem for name, stem in vocal_result.stems.items() if name.casefold() == "vocals"),
        None,
    )
    instrumental_stem = next(
        (stem for name, stem in instrumental_result.stems.items() if name.casefold() == "instrumental"),
        None,
    )
    if vocals_stem is None:
        raise ValueError("Das Vocal-Modell hat keinen Vocal-Primärstem erzeugt.")
    if instrumental_stem is None:
        raise ValueError("Das Instrumental-Modell hat keinen Instrumental-Primärstem erzeugt.")

    stems = {
        "Vocals (Voc_FT)": StemAudio("Vocals (Voc_FT)", vocals_stem.samples, vocals_stem.sample_rate),
        "Instrumental (Inst_HQ_4)": StemAudio(
            "Instrumental (Inst_HQ_4)", instrumental_stem.samples, instrumental_stem.sample_rate
        ),
    }

    now = datetime.now(timezone.utc)
    output_folder = Path(output_root).expanduser().resolve() / (
        f"{_safe_name(source_path.stem)}_independent_{now.strftime('%Y%m%dT%H%M%S%fZ')}"
    )
    output_folder.mkdir(parents=True, exist_ok=False)
    stem_paths: dict[str, Path] = {}
    for stem_name, stem in stems.items():
        stem_path = output_folder / f"{_safe_name(stem_name.lower())}.wav"
        sf.write(stem_path, stem.samples, stem.sample_rate, subtype="FLOAT")
        stem_paths[stem_name] = stem_path

    model_name = f"{vocal_model.name} (Vocals) + {instrumental_model.name} (Instrumental)"
    model_version = f"{vocal_result.model_version}; {instrumental_result.model_version}"
    backend = f"Vocals: {vocal_result.backend}; Instrumental: {instrumental_result.backend}"
    processing_seconds = vocal_result.processing_seconds + instrumental_result.processing_seconds
    models = []
    for role, model, model_result, selected_stem in (
        ("vocals", vocal_model, vocal_result, "Vocals"),
        ("instrumental", instrumental_model, instrumental_result, "Instrumental"),
    ):
        models.append(
            {
                "role": role,
                "id": model.model_id,
                "name": model.name,
                "filename": model.filename,
                "version": model_result.model_version,
                "sha256": model.sha256,
                "license_status": model.license_status,
                "primary_stem": model.primary_stem,
                "input": "original",
                "selected_stem": selected_stem,
                "available_stems": list(model_result.model_stems),
            }
        )
    metadata_path = output_folder / "separation.json"
    metadata = {
        "schema_version": 1,
        "created_at_utc": now.isoformat(),
        "source_path": str(source_path),
        "source_sample_rate": int(sample_rate),
        "source_channels": int(audio.shape[1]),
        "workflow": "independent_vocals_and_instrumental",
        "models": models,
        "model": {
            "id": "independent-vocal-instrumental",
            "name": model_name,
            "version": model_version,
            "primary_stem": "Vocals + Instrumental",
        },
        "parameters": {
            "device_selection": device,
            "chunk_seconds_per_model": chunk_seconds,
            "overlap_seconds_per_model": overlap_seconds,
            "model_input": "Each model receives the original audio independently.",
        },
        "backend": backend,
        "processing_seconds": processing_seconds,
        "model_stems": [
            *[f"Voc_FT: {name}" for name in vocal_result.model_stems],
            *[f"Inst_HQ_4: {name}" for name in instrumental_result.model_stems],
        ],
        "stems": {name: str(path) for name, path in stem_paths.items()},
        "derived_stems": {},
        "quality_review": "Not assessed automatically; listen to the stems before use.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return SavedSeparation(
        folder=output_folder,
        stem_paths=stem_paths,
        metadata_path=metadata_path,
        processing_seconds=processing_seconds,
        model_name=model_name,
        model_version=model_version,
        backend=backend,
        source_path=source_path,
        derived_stems=(),
        model_stems=tuple(metadata["model_stems"]),
        model_primary_stem=None,
    )


def process_saved_stem(
    audio_path: str | Path,
    stem_name: str,
    parent_result: SavedSeparation,
    output_root: str | Path,
    settings: DSPSettings,
    *,
    progress: ProgressCallback | None = None,
) -> SavedSeparation:
    """Apply selected classic DSP steps and save new files beside separation runs."""
    import scipy

    source_path = Path(audio_path).expanduser().resolve()
    if not source_path.is_file():
        raise FileNotFoundError(f"Stem-Datei fehlt: {source_path}")
    if source_path not in {path.expanduser().resolve() for path in parent_result.stem_paths.values()}:
        raise ValueError("Der gewählte Stem gehört nicht zum ausgewählten Separation-Ergebnis.")

    started = time.perf_counter()
    audio, sample_rate = sf.read(source_path, dtype="float32", always_2d=True)
    outputs = process_audio(audio, int(sample_rate), settings, progress=progress)
    now = datetime.now(timezone.utc)
    output_folder = Path(output_root).expanduser().resolve() / (
        f"{_safe_name(source_path.stem)}_dsp_{now.strftime('%Y%m%dT%H%M%S%fZ')}"
    )
    output_folder.mkdir(parents=True, exist_ok=False)
    stem_paths: dict[str, Path] = {}
    for output_name, samples in outputs.items():
        output_path = output_folder / f"{_safe_name(output_name.lower())}.wav"
        sf.write(output_path, samples, int(sample_rate), subtype="FLOAT")
        stem_paths[output_name] = output_path

    processing_seconds = time.perf_counter() - started
    model_name = f"DSP-Nachbearbeitung · {stem_name}"
    metadata_path = output_folder / "separation.json"
    metadata = {
        "schema_version": 1,
        "created_at_utc": now.isoformat(),
        "source_path": str(parent_result.source_path) if parent_result.source_path else None,
        "workflow": "dsp_postprocessing",
        "parent_result_folder": str(parent_result.folder),
        "input_stem_name": stem_name,
        "input_stem_path": str(source_path),
        "model": {
            "id": "dsp-postprocessing",
            "name": model_name,
            "version": scipy.__version__,
            "primary_stem": None,
        },
        "parameters": asdict(settings),
        "audio": {
            "sample_rate": int(sample_rate),
            "input_channels": int(audio.shape[1]),
        },
        "software": {"numpy": np.__version__, "scipy": scipy.__version__},
        "backend": "NumPy/SciPy CPU",
        "processing_seconds": processing_seconds,
        "model_stems": list(stem_paths),
        "stems": {name: str(path) for name, path in stem_paths.items()},
        "derived_stems": {},
        "quality_review": "Not assessed automatically; listen to the processed stems before use.",
    }
    metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return SavedSeparation(
        folder=output_folder,
        stem_paths=stem_paths,
        metadata_path=metadata_path,
        processing_seconds=processing_seconds,
        model_name=model_name,
        model_version=f"NumPy {np.__version__}; SciPy {scipy.__version__}",
        backend="NumPy/SciPy CPU",
        source_path=parent_result.source_path,
        model_stems=tuple(stem_paths),
    )


def load_saved_separations(output_root: str | Path) -> list[SavedSeparation]:
    """Read available separation runs from their local reproducibility records."""
    root = Path(output_root).expanduser()
    if not root.is_dir():
        return []
    saved: list[tuple[str, SavedSeparation]] = []
    for metadata_path in root.glob("*/separation.json"):
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            stem_paths: dict[str, Path] = {}
            for name, path in metadata.get("stems", {}).items():
                stem_path = Path(path)
                if not stem_path.is_absolute():
                    stem_path = metadata_path.parent / stem_path
                if stem_path.is_file():
                    stem_paths[str(name)] = stem_path
            if not stem_paths:
                continue
            model = metadata.get("model", {})
            source_path = metadata.get("source_path")
            model_primary_stem = model.get("primary_stem")
            if model_primary_stem is None:
                model_primary_stem = {
                    "uvr-mdx-voc-ft": "Vocals",
                    "uvr-mdx-inst-hq-4": "Instrumental",
                }.get(model.get("id"))
            result = SavedSeparation(
                folder=metadata_path.parent.resolve(),
                stem_paths=stem_paths,
                metadata_path=metadata_path.resolve(),
                processing_seconds=float(metadata.get("processing_seconds", 0.0)),
                model_name=str(model.get("name", "Unbekanntes Modell")),
                model_version=str(model.get("version", "unbekannt")),
                backend=str(metadata.get("backend", "unbekannt")),
                source_path=Path(source_path) if source_path else None,
                derived_stems=tuple(str(name) for name in metadata.get("derived_stems", {})),
                model_stems=tuple(str(name) for name in metadata.get("model_stems", ())),
                model_primary_stem=model_primary_stem,
            )
            saved.append((str(metadata.get("created_at_utc", "")), result))
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            continue
    saved.sort(key=lambda item: item[0], reverse=True)
    return [result for _created, result in saved]


def create_vocal_cancelled_instrumental(result: SavedSeparation) -> SavedSeparation:
    """Promote a DSP vocal-cancelled stem to the standard Instrumental output."""
    derived_name = "Instrumental"
    if result.model_primary_stem == "Instrumental":
        return result
    if derived_name in result.derived_stems:
        return result
    vocals_path = next(
        (path for name, path in result.stem_paths.items() if name.casefold() == "vocals"),
        None,
    )
    residual_name = next(
        (
            name
            for name in result.stem_paths
            if name.casefold() == "instrumental (mix - vocals)"
        ),
        None,
    )
    stem_paths = dict(result.stem_paths)
    if vocals_path is None and residual_name is None:
        raise ValueError("Dieser Separation-Lauf enthält keinen Vocal-Stem.")
    if vocals_path is not None and result.source_path is not None and result.source_path.is_file():
        source_audio, source_rate = sf.read(result.source_path, dtype="float32", always_2d=True)
        vocals_audio, vocals_rate = sf.read(vocals_path, dtype="float32", always_2d=True)
        if source_audio.shape[1] > 2:
            raise ValueError("Mehr als zwei Originalkanäle werden für den DSP-Vergleich nicht unterstützt.")
        residual = AudioSeparatorAdapter._mix_minus_vocals(
            np.ascontiguousarray(source_audio),
            int(source_rate),
            np.ascontiguousarray(vocals_audio),
            int(vocals_rate),
        )
        residual_path = (
            stem_paths[residual_name]
            if residual_name is not None
            else result.folder / "instrumental_mix_minus_vocals.wav"
        )
        sf.write(residual_path, residual, int(vocals_rate), subtype="FLOAT")
    elif residual_name is not None:
        residual_path = stem_paths[residual_name]
    else:
        raise FileNotFoundError("Originaldatei oder Vocal-Stem aus diesem Lauf ist nicht verfügbar.")

    if residual_name is not None:
        stem_paths.pop(residual_name)
    native_name = next((name for name in stem_paths if name.casefold() == "instrumental"), None)
    if native_name is not None:
        native_label = "Instrumental (Modell)"
        suffix = 2
        while native_label in stem_paths:
            native_label = f"Instrumental (Modell {suffix})"
            suffix += 1
        stem_paths[native_label] = stem_paths.pop(native_name)
    stem_paths[derived_name] = residual_path

    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    metadata["stems"] = {name: str(path) for name, path in stem_paths.items()}
    metadata["derived_stems"] = {
        derived_name: (
            "Originalmix minus Vocal-Stem mit angepasstem Gain (DSP-Differenz, kein Modell-Output)"
        )
    }
    metadata["postprocessing"] = (
        "Originalmix minus Vocal-Stem; Least-Squares-Gain auf 0.5 bis 2.0 begrenzt."
    )
    result.metadata_path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return SavedSeparation(
        folder=result.folder,
        stem_paths=stem_paths,
        metadata_path=result.metadata_path,
        processing_seconds=result.processing_seconds,
        model_name=result.model_name,
        model_version=result.model_version,
        backend=result.backend,
        source_path=result.source_path,
        derived_stems=(derived_name,),
        model_stems=result.model_stems,
        model_primary_stem=result.model_primary_stem,
    )


def delete_saved_separation(result: SavedSeparation, output_root: str | Path) -> None:
    """Delete one app-owned separation run, refusing paths outside its result root."""
    root = Path(output_root).expanduser().resolve()
    folder = result.folder.expanduser().resolve()
    if folder.parent != root or folder == root:
        raise ValueError("Der Ergebnisordner liegt nicht direkt im lokalen Separation-Speicher.")
    if not folder.is_dir():
        raise FileNotFoundError(f"Separation-Ergebnis fehlt: {folder}")
    shutil.rmtree(folder)


def export_saved_separation(result: SavedSeparation, destination_root: str | Path) -> Path:
    """Copy all stems and a portable metadata record into a user-chosen directory."""
    destination_root = Path(destination_root).expanduser().resolve()
    destination_root.mkdir(parents=True, exist_ok=True)
    export_folder = destination_root / result.folder.name
    if export_folder.exists():
        raise FileExistsError(f"Der Zielordner existiert bereits: {export_folder}")
    export_folder.mkdir()
    try:
        exported_stems: dict[str, str] = {}
        used_filenames: set[str] = set()
        for stem_name, stem_path in result.stem_paths.items():
            if not stem_path.is_file():
                raise FileNotFoundError(f"Stem-Datei fehlt: {stem_path}")
            filename = f"{_safe_name(stem_name.lower())}.wav"
            suffix = 2
            while filename in used_filenames:
                filename = f"{_safe_name(stem_name.lower())}_{suffix}.wav"
                suffix += 1
            used_filenames.add(filename)
            exported_path = export_folder / filename
            shutil.copy2(stem_path, exported_path)
            exported_stems[stem_name] = exported_path.name

        metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
        metadata["stems"] = exported_stems
        metadata["exported_at_utc"] = datetime.now(timezone.utc).isoformat()
        (export_folder / "separation.json").write_text(
            json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
        )
    except Exception:
        shutil.rmtree(export_folder, ignore_errors=True)
        raise
    return export_folder
