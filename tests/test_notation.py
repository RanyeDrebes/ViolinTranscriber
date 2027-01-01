from __future__ import annotations

import json
import os
import shutil
import struct
import subprocess
from dataclasses import replace
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pytest
import soundfile as sf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtMultimedia import QMediaPlayer
from PySide6.QtWidgets import QApplication

from app.models.note_sequence import NoteEvent, NoteSequence
from app.notation.midi_export import export_midi
from app.notation.musicxml_export import export_musicxml
from app.notation.pdf_export import export_pdf
from app.notation.score_audio import render_score_audio
from app.notation.score_model import ScoreSettings, build_score_document
from app.ui.score_page import ScorePage
from app.video.playalong import export_playalong_video, render_playalong_frame


def _document(tmp_path: Path):
    first = NoteEvent.create(69, 0.0, 1.0)
    second = NoteEvent.create(71, 1.5, 5.0)
    third = NoteEvent.create(70, 5.5, 6.0)
    sequence = NoteSequence(
        source_path=tmp_path / "score-source.wav",
        sample_rate=44_100,
        duration_seconds=8.0,
        events=(first, second, third),
    )
    document = build_score_document(
        sequence,
        ScoreSettings(tempo_bpm=60, time_numerator=4, time_denominator=4, key_fifths=1, grid_beats=0.25),
        {first.note_id: ("A", 0), second.note_id: ("E", 1)},
    )
    return document, first, second, third


def test_score_model_quantizes_adds_rests_splits_bars_and_preserves_fingering(tmp_path):
    document, first, second, _third = _document(tmp_path)

    assert len(document.measures) == 2
    assert document.notes[0].start_beat == 0
    assert document.notes[1].string == "E"
    assert document.notes[1].finger == 1
    first_measure = document.measures[0]
    assert any(event.midi_note is None for event in first_measure.events)
    tied_note_pieces = [event for measure in document.measures for event in measure.events if event.note_id == second.note_id]
    assert len(tied_note_pieces) == 2
    assert tied_note_pieces[0].tie_start
    assert tied_note_pieces[1].tie_stop
    assert document.unassigned_fingering_count == 1


def test_optional_connected_note_slurs_are_represented_in_the_score_model(tmp_path):
    first = NoteEvent.create(69, 0.0, 0.5)
    second = NoteEvent.create(71, 0.5, 1.0)
    sequence = NoteSequence(tmp_path / "slur.wav", 8000, 2.0, (first, second))
    document = build_score_document(
        sequence,
        ScoreSettings(tempo_bpm=120, include_legato_slurs=True),
    )

    assert document.notes[0].slur_start
    assert document.notes[1].slur_stop
    path = export_musicxml(document, tmp_path / "slur.musicxml")
    root = ET.parse(path).getroot()
    assert root.find(".//slur[@type='start']") is not None
    assert root.find(".//slur[@type='stop']") is not None


def test_musicxml_export_contains_violin_score_metadata_and_technical_marks(tmp_path):
    document, _first, _second, _third = _document(tmp_path)
    path = export_musicxml(document, tmp_path / "score.musicxml")
    root = ET.parse(path).getroot()
    part = root.find("part")
    assert part is not None
    assert root.findtext(".//clef/sign") == "G"
    assert root.findtext(".//key/fifths") == "1"
    assert root.findtext(".//time/beat-type") == "4"
    assert root.findtext(".//per-minute") == "60"
    assert root.findtext(".//technical/fingering") == "0"
    assert root.findtext(".//technical/string") == "2"
    assert root.find(".//tie[@type='start']") is not None
    assert root.find(".//tie[@type='stop']") is not None
    assert root.find(".//rest") is not None


def test_midi_export_is_a_two_track_standard_midi_file(tmp_path):
    document, _first, _second, _third = _document(tmp_path)
    path = export_midi(document, tmp_path / "score.mid")
    payload = path.read_bytes()

    assert payload[:4] == b"MThd"
    header_length, midi_format, track_count, resolution = struct.unpack(">IHHH", payload[4:14])
    assert header_length == 6
    assert midi_format == 1
    assert track_count == 2
    assert resolution == 960
    assert payload.count(b"MTrk") == 2
    assert b"\xff\x51\x03" in payload
    assert bytes((0xC0, 40)) in payload
    assert bytes((0x90, 69, 82)) in payload


def test_pdf_export_writes_paginated_pdf_using_the_shared_renderer(tmp_path):
    app = QApplication.instance() or QApplication([])
    document, _first, _second, _third = _document(tmp_path)
    path = export_pdf(document, tmp_path / "score.pdf")

    assert path.read_bytes().startswith(b"%PDF-")
    app.processEvents()


def test_score_audio_preview_is_audible_pcm_with_expected_duration(tmp_path, monkeypatch):
    monkeypatch.setattr("app.notation.score_audio.find_default_soundfont", lambda: None)
    document, _first, _second, _third = _document(tmp_path)
    destination = render_score_audio(document, tmp_path / "score-preview.wav")
    audio, sample_rate = sf.read(destination)

    assert sample_rate == 44_100
    assert audio.size >= sample_rate * 6
    assert np.isfinite(audio).all()
    assert float(np.max(np.abs(audio))) > 0.05


def test_score_page_starts_local_preview_with_a_lazy_player(tmp_path, monkeypatch):
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr("app.notation.score_audio.find_default_soundfont", lambda: None)
    document, _first, _second, _third = _document(tmp_path)

    class _PlayerStub:
        source = None
        plays = 0
        position = None
        status = QMediaPlayer.MediaStatus.LoadingMedia

        def mediaStatus(self):
            return self.status

        def playbackState(self):
            return QMediaPlayer.PlaybackState.StoppedState

        def playbackRate(self):
            return 1.0

        def setSource(self, source):
            self.source = source

        def setPosition(self, position):
            self.position = position
            # Qt may emit LoadedMedia synchronously inside a seek.
            page._media_status_changed(QMediaPlayer.MediaStatus.LoadedMedia)

        def play(self):
            assert self.position == 750
            self.plays += 1

        def stop(self):
            pass

    page = ScorePage()
    page.document = document
    player = _PlayerStub()
    page._player = player
    monkeypatch.setattr(page, "_ensure_player", lambda: player)
    try:
        page.play_score()
        page.seek_document(document, 0.75)

        assert page.is_rendering_document(document)
        assert player.plays == 0
        import time

        deadline = time.monotonic() + 5.0
        while page._playback_path is None and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert page._playback_path is not None
        assert player.plays == 0
        player.status = QMediaPlayer.MediaStatus.LoadedMedia
        page._media_status_changed(player.status)
        assert player.position == 750
        assert player.plays == 1
        assert player.source.isLocalFile()
        assert page._playback_path is not None and page._playback_path.is_file()
    finally:
        page.close()
        app.processEvents()


def test_score_render_does_not_block_ui_and_seeks_to_latest_position(tmp_path, monkeypatch):
    import threading
    import time

    from PySide6.QtCore import QTimer
    from PySide6.QtMultimedia import QMediaPlayer
    from app.ui import score_page

    app = QApplication.instance() or QApplication([])
    document, _first, _second, _third = _document(tmp_path)
    release = threading.Event()
    entered = threading.Event()

    def delayed_render(_document, destination, **_kwargs):
        entered.set()
        release.wait(5)
        sf.write(destination, np.zeros(4000, dtype=np.float32), 8000)
        return destination

    class PlayerStub:
        def __init__(self):
            self.source = None
            self.position = None
            self.played = False

        def setSource(self, source):
            self.source = source

        def mediaStatus(self):
            return QMediaPlayer.MediaStatus.LoadedMedia

        def setPosition(self, value):
            self.position = value

        def play(self):
            self.played = True

        def stop(self):
            pass

    monkeypatch.setattr(score_page, "render_score_audio", delayed_render)
    page = ScorePage()
    player = PlayerStub()
    monkeypatch.setattr(page, "_ensure_player", lambda: player)
    try:
        start = time.monotonic()
        page.play_document(document)
        assert time.monotonic() - start < 0.5
        assert entered.wait(1)
        heartbeat = []
        QTimer.singleShot(0, lambda: heartbeat.append(True))
        app.processEvents()
        assert heartbeat and page.is_rendering_document(document)
        page.seek_document(document, 0.75)
        assert page._pending_seek_ms == 750
        release.set()
        deadline = time.monotonic() + 5
        while not player.played and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert player.played and player.position == 750
    finally:
        release.set()
        page.close()
        app.processEvents()


def test_stale_score_render_cannot_replace_newer_document(tmp_path, monkeypatch):
    import threading
    import time

    from PySide6.QtMultimedia import QMediaPlayer
    from app.ui import score_page

    app = QApplication.instance() or QApplication([])
    first, _a, _b, _c = _document(tmp_path)
    second = replace(first, title="Updated notes")
    first_started = threading.Event()
    release_first = threading.Event()
    written = []

    def delayed_render(document, destination, **_kwargs):
        if document == first:
            first_started.set()
            release_first.wait(5)
        sf.write(destination, np.zeros(4000, dtype=np.float32), 8000)
        written.append((document, Path(destination)))
        return destination

    class PlayerStub:
        source = None
        plays = 0

        def setSource(self, source):
            self.source = source

        def mediaStatus(self):
            return QMediaPlayer.MediaStatus.LoadedMedia

        def play(self):
            self.plays += 1

        def stop(self):
            pass

    monkeypatch.setattr(score_page, "render_score_audio", delayed_render)
    page = ScorePage()
    player = PlayerStub()
    monkeypatch.setattr(page, "_ensure_player", lambda: player)
    try:
        page.play_document(first)
        assert first_started.wait(1)
        page.play_document(second)
        assert page.is_rendering_document(second)
        release_first.set()
        deadline = time.monotonic() + 5
        while player.plays < 1 and time.monotonic() < deadline:
            app.processEvents()
            time.sleep(0.01)
        assert player.plays == 1
        assert page._playback_document == second
        assert len(written) == 2
        assert not written[0][1].exists()
        assert player.source.toLocalFile() == str(written[1][1])
    finally:
        release_first.set()
        page.close()
        app.processEvents()


def test_playalong_frame_contains_rgb_pixels_and_video_export_is_synchronized(tmp_path):
    app = QApplication.instance() or QApplication([])
    source_path = tmp_path / "source.wav"
    sf.write(source_path, np.zeros(12_000, dtype=np.float32), 12_000)
    note = NoteEvent.create(69, 0.0, 0.5)
    sequence = NoteSequence(source_path, 12_000, 1.0, (note,))
    document = build_score_document(
        sequence,
        ScoreSettings(tempo_bpm=120, grid_beats=0.25),
        {note.note_id: ("A", 0)},
    )
    frame = render_playalong_frame(document, 0.1, width=320, height=240)
    padded_frame = render_playalong_frame(document, 0.1, width=321, height=240)

    assert len(frame) == 320 * 240 * 3
    assert len(padded_frame) == 321 * 240 * 3
    assert frame != bytes(len(frame))
    destination = export_playalong_video(
        document,
        tmp_path / "playalong.mp4",
        speed=0.5,
        width=320,
        height=240,
        fps=24,
    )
    assert destination.read_bytes()[4:8] == b"ftyp"
    app.processEvents()


@pytest.mark.skipif(not shutil.which("ffprobe"), reason="ffprobe unavailable")
def test_quarter_speed_video_reaches_last_note_beyond_audio(tmp_path):
    app = QApplication.instance() or QApplication([])
    source = tmp_path / "short.wav"
    sf.write(source, np.zeros(4000, dtype=np.float32), 16_000)
    sequence = NoteSequence(source, 16_000, 1.0, (NoteEvent.create(69, 0.0, 1.0),))
    document = build_score_document(sequence, ScoreSettings(), {sequence.events[0].note_id: ("A", 0)})
    destination = export_playalong_video(
        document, tmp_path / "quarter.mp4", speed=0.25, width=320, height=240, fps=24,
    )
    info = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "stream=codec_type,duration,nb_frames",
        "-of", "json", str(destination),
    ])
    streams = {stream["codec_type"]: stream for stream in json.loads(info)["streams"]}
    assert int(streams["video"]["nb_frames"]) == 96
    for kind in ("video", "audio"):
        assert float(streams[kind]["duration"]) == pytest.approx(4.0, abs=1 / 24)
    app.processEvents()
