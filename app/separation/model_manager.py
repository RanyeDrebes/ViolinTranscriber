"""Local model inventory, explicit downloads, and SHA-256 verification."""

from __future__ import annotations

from dataclasses import asdict, replace
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Callable
from urllib.request import Request, urlopen

from app.separation.base_separator import ModelInfo
from app.separation.model_registry import BUILTIN_MODELS


class ModelManagerError(Exception):
    """A model could not be installed, verified, or removed."""


class ModelConsentRequired(ModelManagerError):
    """The caller did not explicitly approve a model download or import."""


DownloadProgress = Callable[[int, int | None], None]


class LocalModelManager:
    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.manifest_path = self.model_dir / "models.json"
        self._installed = self._read_manifest()

    @staticmethod
    def _sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
        return digest.hexdigest()

    def _read_manifest(self) -> dict[str, ModelInfo]:
        if not self.manifest_path.exists():
            return {}
        try:
            raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
            installed: dict[str, ModelInfo] = {}
            builtins = {model.model_id: model for model in BUILTIN_MODELS}
            for item in raw.get("models", []):
                model_path = Path(item["installed_path"]).resolve()
                if model_path.is_file():
                    model_id = item["model_id"]
                    defaults = asdict(builtins[model_id]) if model_id in builtins else {}
                    installed[model_id] = ModelInfo(**{**defaults, **item, "installed_path": model_path})
            return installed
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ModelManagerError(f"Modelinventar ist beschädigt: {exc}") from exc

    def _save_manifest(self) -> None:
        models = []
        for model in self._installed.values():
            item = asdict(model)
            item["installed_path"] = str(model.installed_path) if model.installed_path else None
            models.append(item)
        payload = {"schema_version": 1, "models": models}
        temporary = self.manifest_path.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, self.manifest_path)

    def catalog(self) -> tuple[ModelInfo, ...]:
        return tuple(
            replace(model, installed_path=self._installed.get(model.model_id, model).installed_path)
            for model in BUILTIN_MODELS
        )

    def installed_models(self, include_disabled: bool = False) -> tuple[ModelInfo, ...]:
        values = tuple(self._installed.values())
        return values if include_disabled else tuple(model for model in values if model.enabled)

    def get(self, model_id: str) -> ModelInfo:
        try:
            return self._installed[model_id]
        except KeyError as exc:
            raise ModelManagerError(f"Modell ist nicht installiert: {model_id}") from exc

    def import_local_model(
        self,
        source_path: str | Path,
        *,
        approved: bool,
        model_id: str | None = None,
    ) -> ModelInfo:
        if not approved:
            raise ModelConsentRequired("Import eines lokalen Modells wurde nicht bestätigt.")
        source = Path(source_path).expanduser().resolve()
        if not source.is_file() or source.suffix.lower() not in {".onnx", ".pth", ".ckpt"}:
            raise ModelManagerError("Wähle eine lokale ONNX-, PTH- oder CKPT-Modelldatei.")
        digest = self._sha256(source)
        catalog_match = next(
            (model for model in BUILTIN_MODELS if model.filename == source.name), None
        )
        if catalog_match and catalog_match.sha256 and digest != catalog_match.sha256:
            raise ModelManagerError(
                "SHA-256 stimmt nicht mit dem registrierten Modell überein; Datei wurde nicht importiert."
            )
        resolved_id = model_id or (catalog_match.model_id if catalog_match else f"local-{digest[:16]}")
        destination = self.model_dir / source.name
        if source != destination:
            temporary = self.model_dir / f".{source.name}.importing"
            shutil.copyfile(source, temporary)
            if self._sha256(temporary) != digest:
                temporary.unlink(missing_ok=True)
                raise ModelManagerError("Die Modelldatei änderte sich während des Imports.")
            os.replace(temporary, destination)

        if catalog_match:
            model = replace(catalog_match, installed_path=destination, enabled=True)
        else:
            model = ModelInfo(
                model_id=resolved_id,
                name=source.stem,
                filename=source.name,
                family="Lokales ONNX/PyTorch-Modell",
                source_url=f"file://{source}",
                sha256=digest,
                size_bytes=destination.stat().st_size,
                license_status="Vom Nutzer bereitgestellt",
                license_note="Lizenz und Nutzungsrechte wurden nicht unabhängig geprüft.",
                attribution="Vom Nutzer bereitgestellte Modelldatei",
                downloadable=False,
                installed_path=destination,
                enabled=True,
            )
        self._installed[resolved_id] = model
        self._save_manifest()
        return model

    def download_model(
        self,
        model_id: str,
        *,
        approved: bool,
        progress: DownloadProgress | None = None,
    ) -> ModelInfo:
        if not approved:
            raise ModelConsentRequired("Modelldownload wurde nicht bestätigt.")
        model = next((entry for entry in BUILTIN_MODELS if entry.model_id == model_id), None)
        if model is None or not model.downloadable or not model.sha256:
            raise ModelManagerError("Dieses Modell ist nicht zum Download freigegeben.")
        destination = self.model_dir / model.filename
        if destination.is_file() and self._sha256(destination) == model.sha256:
            installed = replace(model, installed_path=destination, enabled=True)
            self._installed[model_id] = installed
            self._save_manifest()
            return installed

        temporary_fd, temporary_name = tempfile.mkstemp(
            prefix=f".{model.filename}.", suffix=".part", dir=self.model_dir
        )
        temporary = Path(temporary_name)
        digest = hashlib.sha256()
        received = 0
        try:
            request = Request(model.source_url, headers={"User-Agent": "ViolinTranscriber/0.1"})
            with os.fdopen(temporary_fd, "wb") as output, urlopen(request, timeout=60) as response:
                total_header = response.headers.get("Content-Length")
                total = int(total_header) if total_header and total_header.isdigit() else model.size_bytes
                while True:
                    block = response.read(1024 * 1024)
                    if not block:
                        break
                    output.write(block)
                    digest.update(block)
                    received += len(block)
                    if progress:
                        progress(received, total)
                output.flush()
                os.fsync(output.fileno())
            if digest.hexdigest() != model.sha256:
                raise ModelManagerError("SHA-256-Prüfung fehlgeschlagen; Download wurde verworfen.")
            if model.size_bytes is not None and received != model.size_bytes:
                raise ModelManagerError("Dateigröße stimmt nicht; Download wurde verworfen.")
            os.replace(temporary, destination)
        except Exception as exc:
            temporary.unlink(missing_ok=True)
            if isinstance(exc, ModelManagerError):
                raise
            raise ModelManagerError(f"Modelldownload fehlgeschlagen: {exc}") from exc

        installed = replace(model, installed_path=destination, enabled=True)
        self._installed[model_id] = installed
        self._save_manifest()
        return installed

    def set_enabled(self, model_id: str, enabled: bool) -> ModelInfo:
        model = replace(self.get(model_id), enabled=enabled)
        self._installed[model_id] = model
        self._save_manifest()
        return model

    def remove(self, model_id: str) -> None:
        model = self.get(model_id)
        if model.installed_path:
            model.installed_path.unlink(missing_ok=True)
        self._installed.pop(model_id, None)
        self._save_manifest()
