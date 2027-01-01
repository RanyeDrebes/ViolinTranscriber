from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
from types import ModuleType

import numpy as np
import pytest
import soundfile as sf

from app.separation.audio_separator_adapter import AudioSeparatorAdapter
from app.separation.base_separator import (
    ModelInfo,
    SeparationResult,
    SeparationSettings,
    StemAudio,
)
from app.separation.model_manager import LocalModelManager, ModelConsentRequired
from app.separation.model_registry import INST_HQ_4_MODEL, VOC_FT_MODEL
from app.separation.pipeline import (
    SavedSeparation,
    create_vocal_cancelled_instrumental,
    delete_saved_separation,
    export_saved_separation,
    load_saved_separations,
    separate_file,
    separate_file_independent,
)


def test_local_model_import_is_explicit_and_records_checksum(tmp_path):
    model_dir = tmp_path / "models"
    source = tmp_path / "custom.onnx"
    source.write_bytes(b"local model fixture")
    manager = LocalModelManager(model_dir)

    with pytest.raises(ModelConsentRequired):
        manager.import_local_model(source, approved=False)
    assert not (model_dir / source.name).exists()

    model = manager.import_local_model(source, approved=True)
    assert model.installed_path == model_dir / source.name
    assert model.sha256 == hashlib.sha256(source.read_bytes()).hexdigest()
    assert LocalModelManager(model_dir).get(model.model_id).sha256 == model.sha256


def test_catalog_download_cannot_start_without_user_approval(tmp_path):
    manager = LocalModelManager(tmp_path / "models")
    with pytest.raises(ModelConsentRequired):
        manager.download_model(VOC_FT_MODEL.model_id, approved=False)
    assert not (manager.model_dir / VOC_FT_MODEL.filename).exists()


def test_instrumental_model_catalog_and_legacy_manifest_keep_primary_stem(tmp_path):
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    installed_path = model_dir / VOC_FT_MODEL.filename
    installed_path.write_bytes(b"existing weights")
    (model_dir / "models.json").write_text(
        json.dumps(
            {
                "models": [
                    {
                        "model_id": VOC_FT_MODEL.model_id,
                        "installed_path": str(installed_path),
                        "enabled": True,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )

    manager = LocalModelManager(model_dir)

    assert manager.get(VOC_FT_MODEL.model_id).primary_stem == "Vocals"
    assert INST_HQ_4_MODEL.primary_stem == "Instrumental"
    assert INST_HQ_4_MODEL.sha256 == "3c4b5b9b05090fdf238f38ba5046813982d50e2a652e9cb3324ea79720c3c9c8"


def test_approved_model_download_is_verified_before_install(tmp_path, monkeypatch):
    payload = b"verified local weights"
    model = ModelInfo(
        model_id="download-fixture",
        name="Download fixture",
        filename="fixture.onnx",
        family="test",
        source_url="https://example.invalid/fixture.onnx",
        sha256=hashlib.sha256(payload).hexdigest(),
        size_bytes=len(payload),
        license_status="test",
        license_note="test",
        attribution="test",
        downloadable=True,
    )

    class FakeResponse:
        headers = {"Content-Length": str(len(payload))}

        def __init__(self):
            self.sent = False

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def read(self, _size):
            if self.sent:
                return b""
            self.sent = True
            return payload

    monkeypatch.setattr("app.separation.model_manager.BUILTIN_MODELS", (model,))
    monkeypatch.setattr(
        "app.separation.model_manager.urlopen", lambda _request, timeout: FakeResponse()
    )
    manager = LocalModelManager(tmp_path / "models")
    progress = []

    installed = manager.download_model(
        model.model_id,
        approved=True,
        progress=lambda received, total: progress.append((received, total)),
    )

    assert installed.installed_path is not None
    assert installed.installed_path.read_bytes() == payload
    assert installed.sha256 == hashlib.sha256(payload).hexdigest()
    assert progress == [(len(payload), len(payload))]


def test_audio_separator_adapter_crossfades_segments_and_reports_real_stems(tmp_path, monkeypatch):
    package = ModuleType("audio_separator")
    separator_module = ModuleType("audio_separator.separator")

    class FakeSeparator:
        def __init__(self, **kwargs):
            self.sample_rate = kwargs["sample_rate"]

        def load_model(self, model_filename):
            assert model_filename == "fixture.onnx"

        def separate_numpy(self, samples, sample_rate):
            assert sample_rate == self.sample_rate
            stereo = np.repeat(samples, 2, axis=1)
            return {"Vocals": stereo, "Instrumental": -stereo}

    separator_module.Separator = FakeSeparator
    package.separator = separator_module
    monkeypatch.setitem(sys.modules, "audio_separator", package)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", separator_module)

    model_path = tmp_path / "fixture.onnx"
    model_path.write_bytes(b"fixture")
    model = ModelInfo(
        model_id="fixture",
        name="Fixture model",
        filename=model_path.name,
        family="test",
        source_url="local",
        sha256=hashlib.sha256(b"fixture").hexdigest(),
        size_bytes=7,
        license_status="test",
        license_note="test",
        attribution="test",
        downloadable=False,
        installed_path=model_path,
        primary_stem="Vocals",
    )
    audio = (np.arange(21, dtype=np.float32) / 100.0)[:, None]
    settings = SeparationSettings(
        model_path=model_path,
        chunk_seconds=8 / 44100,
        overlap_seconds=2 / 44100,
    )
    progress = []

    result = AudioSeparatorAdapter(model).separate(
        audio, 44100, settings, progress=lambda value, label: progress.append((value, label))
    )

    expected = np.repeat(audio, 2, axis=1)
    assert set(result.stems) == {"Vocals", "Instrumental (Modell)", "Instrumental"}
    assert result.derived_stems == ("Instrumental",)
    assert result.model_stems == ("Vocals", "Instrumental")
    assert result.stems["Vocals"].samples.shape == expected.shape
    assert np.allclose(result.stems["Vocals"].samples, expected)
    assert np.allclose(result.stems["Instrumental (Modell)"].samples, -expected)
    assert np.allclose(result.stems["Instrumental"].samples, 0.0)
    assert result.stems["Vocals"].sample_rate == 44100
    assert progress[-1][0] > progress[0][0]


def test_mix_minus_vocals_fits_underestimated_vocal_level():
    sample_rate = 8000
    time_axis = np.arange(sample_rate, dtype=np.float32) / sample_rate
    voice = np.sin(2 * np.pi * 200 * time_axis)
    accompaniment = np.sin(2 * np.pi * 500 * time_axis)
    mix = (voice + accompaniment)[:, None]
    estimated_vocals = (voice * 0.5)[:, None]

    residual = AudioSeparatorAdapter._mix_minus_vocals(
        mix,
        sample_rate,
        estimated_vocals,
        sample_rate,
    )

    assert np.allclose(residual[:, 0], accompaniment, atol=1e-5)


def test_separation_pipeline_exports_stems_and_history_without_modifying_source(tmp_path, monkeypatch):
    source = tmp_path / "original.wav"
    samples = np.linspace(-0.25, 0.25, 800, dtype=np.float32)
    sf.write(source, samples, 8000, subtype="PCM_16")
    before = hashlib.sha256(source.read_bytes()).hexdigest()
    model_path = tmp_path / "fixture.onnx"
    model_path.write_bytes(b"fixture")
    model = ModelInfo(
        model_id="fixture",
        name="Fixture model",
        filename=model_path.name,
        family="test",
        source_url="local",
        sha256=hashlib.sha256(b"fixture").hexdigest(),
        size_bytes=7,
        license_status="test",
        license_note="test",
        attribution="test",
        downloadable=False,
        installed_path=model_path,
    )

    class FakeAdapter:
        def __init__(self, selected_model):
            self.model = selected_model

        def separate(self, audio, sample_rate, settings, progress=None, cancelled=None):
            if progress:
                progress(1.0, "done")
            return SeparationResult(
                stems={
                    "Vocals": StemAudio("Vocals", audio, sample_rate),
                    "Instrumental": StemAudio("Instrumental", -audio, sample_rate),
                },
                model=self.model,
                model_version="fixture-runtime",
                backend="CPU test",
                settings=settings,
                processing_seconds=0.25,
            )

    monkeypatch.setattr("app.separation.pipeline.AudioSeparatorAdapter", FakeAdapter)
    result = separate_file(source, model, tmp_path / "separated")

    after = hashlib.sha256(source.read_bytes()).hexdigest()
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert before == after
    assert result.stem_paths["Vocals"].is_file()
    assert result.stem_paths["Instrumental"].is_file()
    assert metadata["backend"] == "CPU test"
    assert metadata["model"]["sha256"] == model.sha256
    assert metadata["quality_review"].startswith("Not assessed")
    assert load_saved_separations(tmp_path / "separated")[0].folder == result.folder

    monkeypatch.undo()
    updated = create_vocal_cancelled_instrumental(result)
    assert updated.stem_paths["Instrumental"].is_file()
    assert updated.stem_paths["Instrumental (Modell)"] == result.stem_paths["Instrumental"]
    updated_metadata = json.loads(updated.metadata_path.read_text(encoding="utf-8"))
    assert "Instrumental" in updated_metadata["derived_stems"]
    export_folder = export_saved_separation(updated, tmp_path / "user-export")
    export_metadata = json.loads((export_folder / "separation.json").read_text(encoding="utf-8"))
    assert (export_folder / "vocals.wav").is_file()
    assert (export_folder / "instrumental.wav").is_file()
    assert Path(export_metadata["stems"]["Instrumental"]) == Path("instrumental.wav")
    delete_saved_separation(updated, tmp_path / "separated")
    assert not result.folder.exists()


def test_legacy_instrumental_mix_minus_vocals_is_promoted_to_default_name(tmp_path):
    folder = tmp_path / "separated" / "legacy-run"
    folder.mkdir(parents=True)
    source = tmp_path / "original.wav"
    sf.write(source, np.zeros(32, dtype=np.float32), 8000)
    vocals_path = folder / "vocals.wav"
    model_path = folder / "instrumental.wav"
    residual_path = folder / "instrumental_mix_-_vocals.wav"
    for path in (vocals_path, model_path, residual_path):
        sf.write(path, np.zeros(32, dtype=np.float32), 8000)
    metadata_path = folder / "separation.json"
    metadata_path.write_text(
        json.dumps(
            {
                "source_path": str(source),
                "stems": {
                    "Vocals": str(vocals_path),
                    "Instrumental": str(model_path),
                    "Instrumental (Mix - Vocals)": str(residual_path),
                },
                "derived_stems": {"Instrumental (Mix - Vocals)": "DSP"},
            }
        ),
        encoding="utf-8",
    )
    result = SavedSeparation(
        folder=folder,
        stem_paths={
            "Vocals": vocals_path,
            "Instrumental": model_path,
            "Instrumental (Mix - Vocals)": residual_path,
        },
        metadata_path=metadata_path,
        processing_seconds=1.0,
        model_name="Legacy fixture",
        model_version="old",
        backend="CPU",
        source_path=source,
        derived_stems=("Instrumental (Mix - Vocals)",),
    )

    promoted = create_vocal_cancelled_instrumental(result)

    assert promoted.stem_paths["Instrumental"] == residual_path
    assert promoted.stem_paths["Instrumental (Modell)"] == model_path
    assert promoted.derived_stems == ("Instrumental",)


def test_independent_models_both_receive_original_and_save_their_primary_stems(tmp_path, monkeypatch):
    source = tmp_path / "independent-input.wav"
    source_audio = np.linspace(-0.2, 0.2, 256, dtype=np.float32)
    sf.write(source, source_audio, 8000)
    vocal_path = tmp_path / "vocals.onnx"
    instrumental_path = tmp_path / "instrumental.onnx"
    vocal_path.write_bytes(b"vocals")
    instrumental_path.write_bytes(b"instrumental")
    vocal_model = ModelInfo(
        model_id="vocal-stage",
        name="Voc_FT",
        filename=vocal_path.name,
        family="test",
        source_url="local",
        sha256=None,
        size_bytes=None,
        license_status="test",
        license_note="test",
        attribution="test",
        downloadable=False,
        installed_path=vocal_path,
        primary_stem="Vocals",
    )
    instrumental_model = ModelInfo(
        model_id="instrumental-stage",
        name="Inst_HQ_4",
        filename=instrumental_path.name,
        family="test",
        source_url="local",
        sha256=None,
        size_bytes=None,
        license_status="test",
        license_note="test",
        attribution="test",
        downloadable=False,
        installed_path=instrumental_path,
        primary_stem="Instrumental",
    )
    calls = []

    class FakeAdapter:
        def __init__(self, model):
            self.model = model

        def separate(self, audio, sample_rate, settings, progress=None, cancelled=None):
            calls.append((self.model.model_id, np.array(audio, copy=True)))
            if self.model.model_id == "vocal-stage":
                stems = {
                    "Vocals": StemAudio("Vocals", audio * 0.25, 44100),
                    "Instrumental (Modell)": StemAudio("Instrumental (Modell)", audio * 0.7, 44100),
                    "Instrumental": StemAudio("Instrumental", audio * 0.75, 44100),
                }
                return SeparationResult(
                    stems=stems,
                    model=self.model,
                    model_version="test-v1",
                    backend="CPU test",
                    settings=settings,
                    processing_seconds=0.1,
                    derived_stems=("Instrumental",),
                    model_stems=("Vocals", "Instrumental"),
                )
            return SeparationResult(
                stems={"Instrumental": StemAudio("Instrumental", audio * 0.8, 44100)},
                model=self.model,
                model_version="test-v2",
                backend="CPU test",
                settings=settings,
                processing_seconds=0.2,
                model_stems=("Instrumental", "Vocals"),
            )

    monkeypatch.setattr("app.separation.pipeline.AudioSeparatorAdapter", FakeAdapter)
    result = separate_file_independent(source, vocal_model, instrumental_model, tmp_path / "runs")

    assert calls[0][0] == "vocal-stage"
    assert calls[1][0] == "instrumental-stage"
    assert np.allclose(calls[0][1], calls[1][1])
    original = sf.read(source, dtype="float32")
    assert np.allclose(calls[0][1][:, 0], original[0])
    assert result.model_primary_stem is None
    assert set(result.stem_paths) == {"Vocals (Voc_FT)", "Instrumental (Inst_HQ_4)"}
    assert result.stem_paths["Vocals (Voc_FT)"].is_file()
    assert result.stem_paths["Instrumental (Inst_HQ_4)"].is_file()
    vocals_audio = sf.read(result.stem_paths["Vocals (Voc_FT)"], dtype="float32")[0]
    assert np.allclose(vocals_audio, original[0] * 0.25)
    instrumental_audio = sf.read(result.stem_paths["Instrumental (Inst_HQ_4)"], dtype="float32")[0]
    assert np.allclose(
        instrumental_audio, original[0] * 0.8
    )
    metadata = json.loads(result.metadata_path.read_text(encoding="utf-8"))
    assert metadata["workflow"] == "independent_vocals_and_instrumental"
    assert metadata["parameters"]["model_input"] == "Each model receives the original audio independently."
    assert [model["input"] for model in metadata["models"]] == ["original", "original"]
