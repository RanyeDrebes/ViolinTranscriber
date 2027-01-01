from __future__ import annotations

from itertools import product
import os
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.models.note_sequence import NoteEvent, NoteSequence
from app.core.tablature_library import TabTrack
from app.notation.midi_export import export_midi
from app.notation.musicxml_export import export_musicxml
from app.notation.score_model import ScoreDocument, ScoreNote, ScoreSettings, build_score_document
from app.tablature.events import (
    TablatureEvent, ViolinTuning, events_from_document, finger_symbol_for_grip,
    infer_finger_placement, position_for_offset,
)
from app.tablature.export import export_tablature_json, export_tablature_svg
from app.tablature.fingering import (
    FingeringProfile,
    fingering_candidates,
    manual_grip_pitch,
    optimize_tablature,
    placements_for_finger,
    simultaneous_warnings,
    transition_cost,
)
from app.tablature.importers import (
    ImportedNote,
    ImportedScore,
    import_score_file,
    read_musicxml,
    read_midi,
    read_tablature_json,
)
from app.tablature.timing import EventTimeline, note_geometry
from app.ui.animated_tab import AnimatedTabCanvas
from app.ui.tablature_page import TablaturePage, ViolinTabCanvas
from app.video.playalong import render_playalong_frame


def _event(
    event_id: str,
    pitch: int,
    start: float,
    end: float,
    string: str | None,
    position: str | None = "1",
    offset: int | None = 2,
    finger: int | None = None,
    hand_position: int = 1,
) -> TablatureEvent:
    names = ("C", "C♯", "D", "D♯", "E", "F", "F♯", "G", "G♯", "A", "A♯", "B")
    return TablatureEvent(
        event_id, pitch, f"{names[pitch % 12]}{pitch // 12 - 1}", pitch // 12 - 1,
        string, (1 if position != "0" else 0) if finger is None else finger, position, offset, hand_position,
        start, end, end - start, confidence=0.9, pitch_source="detected",
        fingering_source="manual", voice_id="melody", velocity=82,
    )


def _score(tmp_path: Path):
    source = tmp_path / "source.wav"
    source.write_bytes(b"not used as audio")
    events = (
        NoteEvent.create(73, 0.125, 0.5),
        NoteEvent.create(76, 0.75, 1.25),
    )
    sequence = NoteSequence(source, 44_100, 2.0, events)
    return build_score_document(
        sequence, ScoreSettings(tempo_bpm=90, grid_beats=0.125), {},
    )


def test_standard_tuning_and_tab_symbols_keep_finger_separate():
    tuning = ViolinTuning()
    assert tuning.open_midi == {"G": 55, "D": 62, "A": 69, "E": 76}
    assert tuning.open_frequencies["G"] == pytest.approx(196.0, abs=0.02)
    assert tuning.open_frequencies["D"] == pytest.approx(293.66, abs=0.02)
    assert tuning.open_frequencies["A"] == pytest.approx(440.0)
    assert tuning.open_frequencies["E"] == pytest.approx(659.25, abs=0.02)
    assert tuning.frequency_to_midi(440.0) == pytest.approx(69.0)
    assert [position_for_offset(i)[0] for i in range(13)] == [
        "0", "L1", "1", "L2", "2", "3", "H3", "4", "H4", "5", "6", "H6", "7",
    ]
    assert position_for_offset(9) == ("5", "standard")
    extended = ScoreDocument(
        "Extended position", Path("extended.wav"), ScoreSettings(),
        (ScoreNote("extended-note", 78, 0.0, 1.0, "A", 3, 1),), (),
    )
    event = events_from_document(extended)[0]
    assert (event.tab_position, event.physical_finger) == ("5", 3)


def test_tablature_display_uses_physical_finger_instead_of_position_marker(tmp_path):
    # An extended position such as 5 is not a fifth finger. Keep it as the
    # position metadata, while the visible mark uses the physical 0–4.
    event = _event("extended", 85, 0.0, 0.5, "E", position="5", offset=9, finger=4, hand_position=2)
    assert event.finger_symbol == "4"
    assert finger_symbol_for_grip(56, "G", 1, 1) == "L1"
    assert finger_symbol_for_grip(57, "G", 1, 1) == "1"
    assert finger_symbol_for_grip(63, "G", 4, 1) == "H4"
    assert infer_finger_placement(63, "G", 4, 1) == "high"

    svg_path = export_tablature_svg((event,), tmp_path / "finger-label.svg", title="Finger labels")
    texts = [node.text for node in ElementTree.parse(svg_path).iter()
             if node.tag.endswith("}text")]
    assert "4" in texts
    assert "C♯6" in texts
    assert "5" not in texts


def test_first_position_uses_only_valid_physical_finger_labels_and_migrates_old_grips(tmp_path):
    grips = [
        (1, "normal", 64, "1"), (1, "low", 63, "L1"),
        (2, "normal", 66, "2"), (2, "low", 65, "L2"),
        (3, "normal", 67, "3"), (3, "high", 68, "H3"),
        (4, "normal", 69, "4"), (4, "high", 70, "H4"),
    ]
    notes = []
    for i, (finger, placement, pitch, symbol) in enumerate(grips):
        assert placement in placements_for_finger(finger, include_extensions=True)
        assert manual_grip_pitch("D", finger, 1, placement) == pitch
        assert finger_symbol_for_grip(pitch, "D", finger, 1) == symbol
        notes.append(ScoreNote(symbol, pitch, i, i + 1, "D", finger, 1))
    with pytest.raises(ValueError):
        manual_grip_pitch("D", 1, 1, "high")
    with pytest.raises(ValueError):
        manual_grip_pitch("D", 2, 1, "high")
    with pytest.raises(ValueError):
        manual_grip_pitch("D", 3, 1, "low")
    with pytest.raises(ValueError):
        manual_grip_pitch("D", 4, 1, "low")

    document = ScoreDocument("Griffe", tmp_path / "test.mid", ScoreSettings(), tuple(notes), ())
    assert not TablaturePage._notes_with_unsupported_fingerings(document)
    events = events_from_document(document)
    assert [event.finger_symbol for event in events] == [grip[3] for grip in grips]
    svg = export_tablature_svg(events, tmp_path / "grips.svg", title="Griffe")
    labels = [node.text for node in ElementTree.parse(svg).iter() if node.tag.endswith("}text")]
    assert all(symbol in labels for *_, symbol in grips)

    legacy = ScoreDocument(
        "Alt", tmp_path / "legacy.mid", ScoreSettings(),
        (
            ScoreNote("old-h1", 65, 0, 1, "D", 1, 1),
            ScoreNote("old-h2", 67, 1, 2, "D", 2, 1),
            ScoreNote("old-l3", 66, 2, 3, "D", 3, 1),
            ScoreNote("old-l4", 68, 3, 4, "D", 4, 1),
        ), (),
    )
    migrated = events_from_document(legacy)
    assert [(event.midi_pitch, event.physical_finger, event.finger_symbol) for event in migrated] == [
        (65, 2, "L2"), (67, 3, "3"), (66, 2, "2"), (68, 3, "H3"),
    ]
    stored = TabTrack.create(legacy).document().notes
    assert [(note.midi_note, note.finger) for note in stored] == [
        (65, 2), (67, 3), (66, 2), (68, 3),
    ]


def test_candidates_include_each_valid_string_and_deterministic_hand_position():
    beginner = FingeringProfile.beginner()
    c_sharp = fingering_candidates(73, profile=beginner)
    assert any((item.string, item.physical_finger, item.tab_position, item.semitone_offset)
               == ("A", 2, "2", 4) for item in c_sharp)
    e5 = fingering_candidates(76, profile=beginner)
    assert {(item.string, item.physical_finger, item.tab_position) for item in e5} == {
        ("A", 4, "4"), ("E", 0, "0"),
    }
    high = fingering_candidates(85, profile=FingeringProfile.advanced())
    assert any(item.tab_position == "5" and item.hand_position > 1 for item in high)
    assert fingering_candidates(40, profile=beginner) == ()


def test_manual_finger_placement_deterministically_maps_to_pitch():
    assert manual_grip_pitch("G", 0, 1, "open") == 55
    assert manual_grip_pitch("G", 1, 1, "low") == 56
    assert manual_grip_pitch("G", 1, 1, "normal") == 57
    assert manual_grip_pitch("G", 2, 1, "low") == 58
    assert manual_grip_pitch("G", 2, 1, "normal") == 59
    assert manual_grip_pitch("G", 3, 1, "normal") == 60
    assert manual_grip_pitch("G", 3, 1, "high") == 61
    assert manual_grip_pitch("G", 4, 1, "normal") == 62
    assert manual_grip_pitch("G", 4, 1, "high") == 63
    assert manual_grip_pitch("G", 1, 2, "normal") == 59
    assert manual_grip_pitch("A", 1, 1, "normal") == 71
    assert placements_for_finger(1) == ("low", "normal")
    assert placements_for_finger(3) == ("normal", "high")
    assert any(
        (option.string, option.physical_finger, option.tab_position, option.placement)
        == ("G", 4, "H4", "high")
        for option in fingering_candidates(63, profile=FingeringProfile.beginner())
    )


def test_dynamic_program_is_deterministic_matches_bruteforce_and_keeps_unplayable():
    profile = FingeringProfile.beginner()
    notes = ((69, 0.0, 0.2), (71, 0.2, 0.4), (73, 0.5, 0.7), (76, 1.4, 1.6))
    result = optimize_tablature(notes, profile=profile)
    assert result == optimize_tablature(notes, profile=profile)
    choices = [fingering_candidates(pitch, profile=profile) for pitch, _s, _e in notes]
    paths = []
    for path in product(*choices):
        cost = sum(
            (-0.15 if item.physical_finger == 0 else
             (0.34 if item.physical_finger == 4 else 0.0) +
             (0.2 if item.placement in ("low", "high") else 0.0) +
             profile.weights.hand_position_preference * (item.hand_position - 1))
            for item in path
        ) + sum(
            transition_cost(path[index - 1], path[index],
                            gap_seconds=max(0.0, notes[index][1] - notes[index - 1][2]),
                            weights=profile.weights,
                            legato=-1e-8 <= notes[index][1] - notes[index - 1][2] <= 0.05)
            for index in range(1, len(path))
        )
        paths.append((cost, tuple(candidate.key for candidate in path)))
    assert result.total_cost == pytest.approx(min(cost for cost, _path in paths))

    mixed = optimize_tablature(((45, 0.0, 0.2), (69, 0.3, 0.5)), profile=profile)
    assert mixed.unplayable_indices == (0,)
    assert mixed.assignments[0] is None
    assert mixed.assignments[1] is not None
    with pytest.raises(ValueError, match="ordered"):
        optimize_tablature(((69, 1.0, 1.2), (71, 0.5, 0.7)), profile=profile)


def test_legato_transition_has_a_configurable_string_change_cost():
    previous = next(
        item for item in fingering_candidates(71, profile=FingeringProfile.beginner())
        if item.string == "A"
    )
    changed = next(
        item for item in fingering_candidates(71, profile=FingeringProfile.advanced())
        if item.string == "D"
    )
    weights = FingeringProfile.intermediate().weights
    detached = transition_cost(previous, changed, gap_seconds=0.0, weights=weights)
    legato = transition_cost(previous, changed, gap_seconds=0.0, weights=weights, legato=True)
    assert legato - detached == pytest.approx(weights.legato_string_change)


def test_timestamp_geometry_uses_half_open_note_ranges_and_exact_duration():
    item = _event("n1", 69, 2.0, 2.375, "A")
    before = note_geometry(item, 1.0, playback_line_y=260, pixels_per_second=80)
    assert before.leading_edge_y == pytest.approx(180)
    assert before.height == pytest.approx(30)
    assert before.trailing_edge_y == pytest.approx(150)
    assert not before.active
    assert note_geometry(item, 2.0, playback_line_y=260, pixels_per_second=80).active
    assert not note_geometry(item, 2.375, playback_line_y=260, pixels_per_second=80).active


def test_score_to_event_conversion_preserves_detection_and_manual_provenance(tmp_path):
    from dataclasses import replace

    document = _score(tmp_path)
    detected = events_from_document(document)
    assert detected[0].pitch_source == "detected"
    assert detected[0].timing_source == "detected"
    manual_note = replace(
        document.notes[0], pitch_source="manual", timing_source="manual", fingering_source="manual",
    )
    manual_document = replace(document, notes=(manual_note, *document.notes[1:]))
    manual = events_from_document(manual_document)[0]
    assert (manual.pitch_source, manual.timing_source, manual.fingering_source) == (
        "manual", "manual", "manual",
    )


def test_timeline_window_excludes_expired_notes_even_behind_long_note():
    items = [_event("long", 69, 0.0, 100.0, "A")]
    items.extend(_event(f"short-{index}", 69, index / 10, index / 10 + 0.05, "A")
                 for index in range(20))
    timeline = EventTimeline(items)
    visible = timeline.visible(5.0, look_ahead=0.2)
    assert [item.event_id for item in visible] == ["long"]
    assert timeline.active(100.0) == ()
    with pytest.raises(ValueError, match="unique"):
        EventTimeline((items[0], items[0]))


def test_musicxml_midi_and_tab_json_inputs_preserve_pitch_fingering_and_time(tmp_path):
    document = _score(tmp_path)
    midi_path = export_midi(document, tmp_path / "notes.mid")
    xml_path = export_musicxml(document, tmp_path / "notes.musicxml")
    midi_score = read_midi(midi_path)
    xml_score = read_musicxml(xml_path)
    assert [note.midi_pitch for note in midi_score.notes] == [73, 76]
    assert [note.midi_pitch for note in xml_score.notes] == [73, 76]
    assert midi_score.tempo_bpm == pytest.approx(90.0)
    assert [note.start_beats for note in xml_score.notes] == pytest.approx(
        [note.start_beat for note in document.notes]
    )
    assert import_score_file(midi_path).to_document().notes[1].midi_note == 76

    events = (
        _event("fixed-1", 73, 0.125, 0.5, "A", "2", 4, finger=2),
        _event("fixed-2", 76, 0.75, 1.25, "E", "0", 0),
    )
    json_path = export_tablature_json(events, tmp_path / "notes.json", tempo_bpm=90, title="Exercise")
    imported = read_tablature_json(json_path)
    tab_document = imported.to_document()
    assert [note.midi_note for note in tab_document.notes] == [73, 76]
    assert [(note.string, note.finger, note.position) for note in tab_document.notes] == [
        ("A", 2, 1), ("E", 0, 1),
    ]
    assert [note.start_beat * 60 / 90 for note in tab_document.notes] == pytest.approx([0.125, 0.75])
    assert read_tablature_json(json_path).notes == imported.notes


def test_imported_parts_and_voices_split_into_independent_tab_sources(tmp_path):
    source = tmp_path / "ensemble.mid"
    source.write_bytes(b"fixture")
    imported = ImportedScore("Ensemble", source, 120.0, (
        ImportedNote("v1-a", 69, 0.0, 0.5, "Violin · Kanal 1"),
        ImportedNote("v1-b", 71, 0.5, 1.0, "Violin · Kanal 1"),
        ImportedNote("v2-a", 62, 0.0, 1.0, "Cello · Kanal 2"),
    ))
    split = imported.split_voices()
    assert [score.title for score in split] == [
        "Ensemble · Cello · Kanal 2", "Ensemble · Violin · Kanal 1",
    ]
    assert [[note.event_id for note in score.notes] for score in split] == [["v2-a"], ["v1-a", "v1-b"]]
    assert len({note.event_id for score in split for note in score.notes}) == 3


def test_compressed_musicxml_is_read_without_extracting_archive(tmp_path):
    xml = b'''<?xml version="1.0"?><score-partwise version="4.0"><work><work-title>Test</work-title></work>
    <part-list><score-part id="P1"><part-name>Violin</part-name></score-part></part-list><part id="P1">
    <measure number="1"><attributes><divisions>1</divisions></attributes><note><pitch><step>A</step><octave>4</octave></pitch><duration>1</duration><voice>1</voice></note></measure>
    </part></score-partwise>'''
    path = tmp_path / "compressed.mxl"
    with ZipFile(path, "w") as archive:
        archive.writestr("META-INF/container.xml", '<container><rootfiles><rootfile full-path="score.xml"/></rootfiles></container>')
        archive.writestr("score.xml", xml)
    score = import_score_file(path)
    assert score.title == "Test"
    assert score.notes[0].midi_pitch == 69


def test_simultaneous_note_warning_is_half_open_and_checks_violin_double_stops():
    adjacent = (_event("a", 69, 0.0, 1.0, "A"), _event("d", 62, 0.0, 1.0, "D"))
    assert simultaneous_warnings(adjacent) == ()
    same_string = (_event("a1", 69, 0.0, 1.0, "A"), _event("a2", 71, 0.0, 1.0, "A"))
    assert len(simultaneous_warnings(same_string)) == 1
    shifted = (
        _event("a-shift", 69, 0.0, 1.0, "A", finger=4),
        _event("d-shift", 62, 0.0, 1.0, "D", finger=1),
    )
    assert len(simultaneous_warnings(shifted)) == 1
    non_adjacent = (_event("g", 55, 0.0, 1.0, "G"), _event("e", 76, 0.5, 1.5, "E"))
    warnings = simultaneous_warnings(non_adjacent)
    assert len(warnings) == 1
    assert (warnings[0].start_seconds, warnings[0].end_seconds) == (0.5, 1.0)
    assert simultaneous_warnings((_event("a", 69, 0, 0.5, "A"), _event("d", 62, 0.5, 1, "D"))) == ()


def test_scroll_canvas_click_seeks_from_authoritative_timestamp():
    app = QApplication.instance() or QApplication([])
    canvas = AnimatedTabCanvas()
    canvas.resize(640, 400)
    canvas.set_time(8.0)
    requested = []
    canvas.seek_requested.connect(requested.append)
    target_time = 9.5
    y = round(canvas.playback_line_y - (target_time - canvas.current_time) * canvas.pixels_per_second)
    QTest.mouseClick(canvas, Qt.MouseButton.LeftButton, pos=QPoint(320, y))
    assert requested == pytest.approx([target_time], abs=0.01)
    canvas.close()
    app.processEvents()


def test_tab_hit_testing_finds_a_long_note_under_shorter_notes_after_seek(tmp_path):
    app = QApplication.instance() or QApplication([])
    long = ScoreNote("long", 62, 0, 20, "D", 0, 1)
    short = ScoreNote("short", 69, 3, 4, "A", 0, 1)
    canvas = ViolinTabCanvas()
    canvas.set_document(ScoreDocument(
        "Übung", tmp_path / "test.mid", ScoreSettings(tempo_bpm=120), (short, long), (),
    ))
    x = canvas.LEFT + 8.5 * canvas.PIXELS_PER_SECOND
    assert canvas._note_at_position(x, canvas.TOP + 2 * canvas.ROW_GAP) == long
    assert canvas._note_at_position(x, canvas.TOP + canvas.ROW_GAP) is None
    canvas.set_document(None)
    assert canvas._notes_between(0, 20) == ()
    canvas.close()
    app.processEvents()


def test_active_audio_mode_click_seeks_audio_clock_with_offset_without_playing(tmp_path):
    app = QApplication.instance() or QApplication([])
    document = _score(tmp_path)
    page = TablaturePage(library_path=tmp_path / "tab-library.json")
    page.set_document(document)
    page.play_mode_select.setCurrentIndex(page.play_mode_select.findData("audio"))
    page._sync_offset_seconds = 0.2
    requested = []
    page.audio_seek_requested.connect(lambda path, seconds: requested.append((path, seconds)))
    page._seek_from_canvas(0.9)
    assert requested == [(str(document.source_path.resolve()), pytest.approx(0.7))]
    assert page._clock_mode == "audio"
    page.close()
    app.processEvents()


def test_video_frame_renders_indexed_vertical_tablature(tmp_path):
    app = QApplication.instance() or QApplication([])
    document = _score(tmp_path)
    frame = render_playalong_frame(document, 0.2, width=400, height=300)
    teal_frame = render_playalong_frame(
        document, 0.2, width=400, height=300, background_color="#123456",
    )
    assert len(frame) == 400 * 300 * 3
    assert frame != bytes(len(frame))
    assert teal_frame != frame
    app.processEvents()
