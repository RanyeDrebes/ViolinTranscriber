from __future__ import annotations

import json

import pytest

from app.core.project_manager import load_project, save_project


def test_project_round_trip_copies_assets_and_preserves_state(tmp_path):
    audio = tmp_path / "source.wav"
    audio.write_bytes(b"local audio payload")
    score = tmp_path / "score.musicxml"
    score.write_text("<score-partwise />", encoding="utf-8")
    project_path = save_project(
        tmp_path / "session.vtranscriber",
        {"active_track": "Instrumental", "notes": [{"midi": 69}]},
        {"audio": audio, "score": score},
    )

    bundle = load_project(project_path)

    assert bundle.state["active_track"] == "Instrumental"
    assert bundle.assets["audio"].read_bytes() == audio.read_bytes()
    assert bundle.assets["score"].read_text(encoding="utf-8") == "<score-partwise />"
    assert bundle.assets["audio"].parent.name == "session.assets"


def test_project_loader_rejects_modified_and_path_traversing_assets(tmp_path):
    audio = tmp_path / "source.wav"
    audio.write_bytes(b"original")
    project_path = save_project(tmp_path / "session.vtranscriber", {}, {"audio": audio})
    bundle = load_project(project_path)
    bundle.assets["audio"].write_bytes(b"tampered")

    with pytest.raises(ValueError, match="Prüfsumme"):
        load_project(project_path)

    payload = json.loads(project_path.read_text(encoding="utf-8"))
    payload["assets"]["audio"]["path"] = "../outside.wav"
    project_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="verlässt den Projektordner"):
        load_project(project_path, verify_hashes=False)
