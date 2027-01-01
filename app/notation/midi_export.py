"""Standard MIDI File writer without external Python dependencies."""

from __future__ import annotations

from pathlib import Path
import struct

from app.notation.score_model import ScoreDocument


TICKS_PER_QUARTER = 960


def _variable_length(value: int) -> bytes:
    value = max(0, int(value))
    buffer = value & 0x7F
    result = bytearray()
    while value >> 7:
        value >>= 7
        buffer <<= 8
        buffer |= (value & 0x7F) | 0x80
    while True:
        result.append(buffer & 0xFF)
        if buffer & 0x80:
            buffer >>= 8
        else:
            break
    return bytes(result)


def _track_chunk(events: list[tuple[int, int, bytes]]) -> bytes:
    events.sort(key=lambda event: (event[0], event[1]))
    output = bytearray()
    previous_tick = 0
    for tick, _order, data in events:
        output.extend(_variable_length(tick - previous_tick))
        output.extend(data)
        previous_tick = tick
    output.extend(b"\x00\xff\x2f\x00")
    payload = bytes(output)
    return b"MTrk" + struct.pack(">I", len(payload)) + payload


def export_midi(document: ScoreDocument, destination: str | Path) -> Path:
    """Export tempo, meter, key signature and the violin melody to format-1 MIDI."""
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    microseconds_per_quarter = round(60_000_000 / document.settings.tempo_bpm)
    denominator_power = document.settings.time_denominator.bit_length() - 1
    conductor_name = b"ViolinTranscriber"
    melody_name = b"Violin Transcriber"

    conductor = [
        (0, 0, bytes((0xFF, 0x03, len(conductor_name))) + conductor_name),
        (0, 1, b"\xff\x51\x03" + microseconds_per_quarter.to_bytes(3, "big")),
        (
            0,
            2,
            bytes((0xFF, 0x58, 0x04, document.settings.time_numerator, denominator_power, 24, 8)),
        ),
        (
            0,
            3,
            bytes((0xFF, 0x59, 0x02, document.settings.key_fifths & 0xFF, int(document.settings.key_mode == "minor"))),
        ),
    ]
    melody = [
        (0, 0, bytes((0xFF, 0x03, len(melody_name))) + melody_name),
        (0, 1, b"\xff\x04\x06Violin"),
        (0, 2, bytes((0xC0, 40))),  # General MIDI Violin, channel 1.
    ]
    for note in document.notes:
        start_tick = max(0, round(note.start_beat * TICKS_PER_QUARTER))
        end_tick = max(start_tick + 1, round(note.end_beat * TICKS_PER_QUARTER))
        melody.append((start_tick, 3, bytes((0x90, note.midi_note, 82))))
        melody.append((end_tick, 2, bytes((0x80, note.midi_note, 0))))

    chunks = (_track_chunk(conductor), _track_chunk(melody))
    header = b"MThd" + struct.pack(">IHHH", 6, 1, len(chunks), TICKS_PER_QUARTER)
    destination.write_bytes(header + b"".join(chunks))
    return destination
