"""MusicXML 4.0 writer for the application's violin score model."""

from __future__ import annotations

from pathlib import Path
from xml.etree import ElementTree as ET

from app.notation.score_model import (
    MeasureEvent,
    ScoreDocument,
    decompose_duration,
    duration_type,
    key_alteration,
    spell_midi_note,
)


DIVISIONS_PER_QUARTER = 960
_STRING_NUMBER = {"E": 1, "A": 2, "D": 3, "G": 4}
_POSITION_NAMES = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")


def _element(parent: ET.Element, name: str, text: str | None = None, **attributes: str) -> ET.Element:
    child = ET.SubElement(parent, name, attributes)
    if text is not None:
        child.text = text
    return child


def _write_ties(note: ET.Element, event: MeasureEvent, component_index: int, component_count: int) -> None:
    tie_stop = event.tie_stop or component_index > 0
    tie_start = event.tie_start or component_index < component_count - 1
    if tie_stop:
        _element(note, "tie", type="stop")
    if tie_start:
        _element(note, "tie", type="start")


def _write_measure_event(
    measure: ET.Element,
    event: MeasureEvent,
    settings,
    accidental_state: dict[tuple[str, int], int],
) -> None:
    component_lengths = decompose_duration(event.duration_beats, settings.grid_beats)
    for component_index, duration_beats in enumerate(component_lengths):
        note = ET.SubElement(measure, "note")
        accidental_text: str | None = None
        if event.midi_note is None:
            _element(note, "rest")
        else:
            pitch = ET.SubElement(note, "pitch")
            step, alter, octave = spell_midi_note(event.midi_note, settings.key_fifths)
            _element(pitch, "step", step)
            if alter:
                _element(pitch, "alter", str(alter))
            _element(pitch, "octave", str(octave))
            if component_index == 0:
                pitch_key = (step, octave)
                key_default = key_alteration(step, settings.key_fifths)
                previous = accidental_state.get(pitch_key, key_default)
                if event.tie_stop:
                    accidental_state[pitch_key] = alter
                elif alter != previous:
                    accidental_text = "natural" if alter == 0 else "sharp" if alter > 0 else "flat"
                    accidental_state[pitch_key] = alter

        duration_units = max(1, round(duration_beats * DIVISIONS_PER_QUARTER))
        _element(note, "duration", str(duration_units))
        if event.midi_note is not None:
            _write_ties(note, event, component_index, len(component_lengths))
        _element(note, "voice", "1")
        note_type, dot_count = duration_type(duration_beats)
        _element(note, "type", note_type)
        for _ in range(dot_count):
            _element(note, "dot")
        if accidental_text is not None:
            _element(note, "accidental", accidental_text)

        if event.midi_note is None:
            continue
        if event.note_id is not None:
            notations = ET.SubElement(note, "notations")
            tie_stop = event.tie_stop or component_index > 0
            tie_start = event.tie_start or component_index < len(component_lengths) - 1
            if tie_stop:
                _element(notations, "tied", type="stop")
            if tie_start:
                _element(notations, "tied", type="start")
            if event.slur_stop and component_index == len(component_lengths) - 1:
                _element(notations, "slur", type="stop", number="1")
            if event.slur_start and component_index == 0:
                _element(notations, "slur", type="start", number="1")
            if component_index == 0 and not event.tie_stop and (
                event.finger in range(5) or event.string is not None or (event.position is not None and event.position > 1)
            ):
                technical = ET.SubElement(notations, "technical")
                if event.finger in range(5):
                    _element(technical, "fingering", str(event.finger))
                if event.string is not None:
                    number = _STRING_NUMBER.get(event.string)
                    if number is not None:
                        _element(technical, "string", str(number))
                if event.position is not None and event.position > 1:
                    label = _POSITION_NAMES[event.position - 1] if event.position <= len(_POSITION_NAMES) else str(event.position)
                    _element(technical, "other-technical", f"{label}. Lage")


def export_musicxml(document: ScoreDocument, destination: str | Path) -> Path:
    """Write a MuseScore-compatible MusicXML file and return its path."""
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("score-partwise", version="4.0")
    work = ET.SubElement(root, "work")
    _element(work, "work-title", document.title)
    identification = ET.SubElement(root, "identification")
    _element(identification, "creator", "ViolinTranscriber", type="software")
    encoding = ET.SubElement(identification, "encoding")
    _element(encoding, "software", "ViolinTranscriber local score exporter")

    part_list = ET.SubElement(root, "part-list")
    score_part = ET.SubElement(part_list, "score-part", id="P1")
    _element(score_part, "part-name", "Violine")
    _element(score_part, "part-abbreviation", "Vln.")
    score_instrument = ET.SubElement(score_part, "score-instrument", id="P1-I1")
    _element(score_instrument, "instrument-name", "Violine")
    midi_instrument = ET.SubElement(score_part, "midi-instrument", id="P1-I1")
    _element(midi_instrument, "midi-channel", "1")
    _element(midi_instrument, "midi-program", "41")

    part = ET.SubElement(root, "part", id="P1")
    for measure_index, score_measure in enumerate(document.measures):
        measure = ET.SubElement(part, "measure", number=str(score_measure.number))
        accidental_state: dict[tuple[str, int], int] = {}
        if measure_index == 0:
            attributes = ET.SubElement(measure, "attributes")
            _element(attributes, "divisions", str(DIVISIONS_PER_QUARTER))
            key = ET.SubElement(attributes, "key")
            _element(key, "fifths", str(document.settings.key_fifths))
            _element(key, "mode", document.settings.key_mode)
            time = ET.SubElement(attributes, "time")
            _element(time, "beats", str(document.settings.time_numerator))
            _element(time, "beat-type", str(document.settings.time_denominator))
            clef = ET.SubElement(attributes, "clef")
            _element(clef, "sign", "G")
            _element(clef, "line", "2")
            staff_details = ET.SubElement(attributes, "staff-details")
            _element(staff_details, "staff-lines", "5")

            direction = ET.SubElement(measure, "direction", placement="above")
            direction_type = ET.SubElement(direction, "direction-type")
            metronome = ET.SubElement(direction_type, "metronome")
            _element(metronome, "beat-unit", "quarter")
            _element(metronome, "per-minute", f"{document.settings.tempo_bpm:g}")
            _element(direction, "sound", tempo=f"{document.settings.tempo_bpm:g}")

        for event in score_measure.events:
            _write_measure_event(measure, event, document.settings, accidental_state)
        if measure_index == len(document.measures) - 1:
            barline = ET.SubElement(measure, "barline", location="right")
            _element(barline, "bar-style", "light-heavy")

    ET.indent(root, space="  ")
    tree = ET.ElementTree(root)
    tree.write(destination, encoding="utf-8", xml_declaration=True)
    return destination
