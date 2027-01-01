"""Portable JSON project files with separately stored, checksummed assets."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Mapping


PROJECT_FORMAT = "ViolinTranscriber"
PROJECT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ProjectBundle:
    path: Path
    state: dict[str, Any]
    assets: dict[str, Path]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def save_project(
    project_path: str | Path,
    state: Mapping[str, Any],
    assets: Mapping[str, str | Path],
) -> Path:
    """Copy referenced files beside a project and atomically write its JSON."""
    destination = Path(project_path).expanduser().resolve()
    if destination.suffix.lower() not in (".vtranscriber", ".json"):
        destination = destination.with_suffix(".vtranscriber")
    destination.parent.mkdir(parents=True, exist_ok=True)
    asset_folder = destination.with_suffix(".assets")
    asset_folder.mkdir(parents=True, exist_ok=True)

    encoded_assets: dict[str, dict[str, Any]] = {}
    for asset_id, raw_source in assets.items():
        source = Path(raw_source).expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Projektdatei fehlt: {source}")
        digest = _sha256(source)
        suffix = source.suffix.lower() or ".bin"
        asset_name = f"{digest[:20]}{suffix}"
        target = asset_folder / asset_name
        if not target.is_file() or _sha256(target) != digest:
            temporary = target.with_name(f".{target.name}.tmp")
            shutil.copy2(source, temporary)
            os.replace(temporary, target)
        encoded_assets[str(asset_id)] = {
            "path": target.relative_to(destination.parent).as_posix(),
            "sha256": digest,
            "size_bytes": target.stat().st_size,
        }

    payload = {
        "format": PROJECT_FORMAT,
        "schema_version": PROJECT_SCHEMA_VERSION,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "assets": encoded_assets,
        "state": dict(state),
    }
    temporary_project = destination.with_name(f".{destination.name}.tmp")
    temporary_project.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_project, destination)
    return destination


def load_project(project_path: str | Path, *, verify_hashes: bool = True) -> ProjectBundle:
    """Read and validate a project, rejecting unsupported schemas and bad assets."""
    source = Path(project_path).expanduser().resolve()
    payload = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Die Projektdatei muss ein JSON-Objekt enthalten.")
    if payload.get("format") != PROJECT_FORMAT:
        raise ValueError("Die Datei ist kein ViolinTranscriber-Projekt.")
    if payload.get("schema_version") != PROJECT_SCHEMA_VERSION:
        raise ValueError(f"Nicht unterstützte Projektversion: {payload.get('schema_version')!r}")
    state = payload.get("state")
    asset_records = payload.get("assets")
    if not isinstance(state, dict) or not isinstance(asset_records, dict):
        raise ValueError("Das Projekt enthält keine gültigen Zustands- oder Assetdaten.")

    assets: dict[str, Path] = {}
    project_root = source.parent.resolve()
    for asset_id, record in asset_records.items():
        if not isinstance(record, dict) or not isinstance(record.get("path"), str):
            raise ValueError(f"Ungültiger Asset-Eintrag: {asset_id}")
        resolved = (project_root / record["path"]).resolve()
        if not resolved.is_relative_to(project_root):
            raise ValueError(f"Asset-Pfad verlässt den Projektordner: {asset_id}")
        if not resolved.is_file():
            raise FileNotFoundError(f"Projekt-Asset fehlt: {resolved}")
        expected_size = record.get("size_bytes")
        if expected_size is not None and resolved.stat().st_size != expected_size:
            raise ValueError(f"Projekt-Asset hat eine unerwartete Größe: {resolved.name}")
        expected_hash = record.get("sha256")
        if verify_hashes and expected_hash and _sha256(resolved) != expected_hash:
            raise ValueError(f"Prüfsumme des Projekt-Assets stimmt nicht: {resolved.name}")
        assets[str(asset_id)] = resolved
    return ProjectBundle(source, state, assets)
