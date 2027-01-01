"""Qt score drawing shared by the Partitur preview and PDF export."""

from __future__ import annotations

from dataclasses import replace
from math import ceil

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen

from app.notation.score_model import (
    MeasureEvent,
    ScoreDocument,
    decompose_duration,
    duration_type,
    key_alteration,
    key_description,
    spell_midi_note,
)


PAGE_WIDTH = 794.0
PAGE_HEIGHT = 1123.0
MEASURES_PER_SYSTEM = 2
SYSTEMS_PER_PAGE = 4
MEASURES_PER_PAGE = MEASURES_PER_SYSTEM * SYSTEMS_PER_PAGE
_STEP_INDEX = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
_SHARP_ORDER = (("F", 5), ("C", 5), ("G", 5), ("D", 5), ("A", 4), ("E", 5), ("B", 4))
_FLAT_ORDER = (("B", 4), ("E", 5), ("A", 4), ("D", 5), ("G", 4), ("C", 5), ("F", 4))
_POSITION_NAMES = ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI")


def score_page_count(document: ScoreDocument) -> int:
    return max(1, ceil(len(document.measures) / MEASURES_PER_PAGE))


def _note_y(midi_note: int, key_fifths: int, staff_top: float) -> tuple[float, int, str]:
    step, alter, octave = spell_midi_note(midi_note, key_fifths)
    diatonic_index = octave * 7 + _STEP_INDEX[step]
    e4_index = 4 * 7 + _STEP_INDEX["E"]
    return staff_top + 40.0 - (diatonic_index - e4_index) * 5.0, alter, step


def _draw_treble_clef(painter: QPainter, x: float, staff_top: float) -> None:
    """Draw the G clef without requiring a music font on the local machine."""
    painter.save()
    painter.translate(x, staff_top)
    ink = QColor("#17191c")
    # The spiral surrounds the second line from the bottom (G4).
    spiral = QPainterPath()
    spiral.moveTo(15, 35)
    spiral.cubicTo(5, 28, 20, 13, 27, 24)
    spiral.cubicTo(36, 39, 9, 48, 5, 31)
    spiral.cubicTo(1, 16, 29, 8, 21, -16)
    spiral.cubicTo(14, -10, 15, 1, 16, 9)
    spiral.lineTo(24, 48)
    spiral.cubicTo(27, 61, 10, 61, 11, 51)
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(ink, 2.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
    painter.drawPath(spiral)
    sweep = QPainterPath()
    sweep.moveTo(5, 31)
    sweep.cubicTo(2, 13, 29, 7, 21, -16)
    sweep.cubicTo(33, 6, 8, 16, 5, 31)
    painter.fillPath(sweep, ink)
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(ink)
    painter.drawEllipse(QRectF(8, 47, 7, 7))
    painter.restore()


def _draw_key_signature(painter: QPainter, fifths: int, x: float, staff_top: float) -> float:
    count = abs(fifths)
    if not count:
        return x
    symbols = _SHARP_ORDER if fifths > 0 else _FLAT_ORDER
    painter.setFont(QFont("DejaVu Sans", 12, QFont.Weight.Bold))
    for step, octave in symbols[:count]:
        index = octave * 7 + _STEP_INDEX[step]
        e4_index = 4 * 7 + _STEP_INDEX["E"]
        y = staff_top + 40.0 - (index - e4_index) * 5.0
        painter.drawText(QRectF(x, y - 10, 12, 20), Qt.AlignmentFlag.AlignCenter, "#" if fifths > 0 else "♭")
        x += 10.0
    return x


def _draw_rest(painter: QPainter, x: float, staff_top: float, duration_beats: float) -> None:
    y = staff_top + 20.0
    try:
        kind, dot_count = duration_type(duration_beats)
    except StopIteration:
        kind, dot_count = "", 0
    if duration_beats >= 4.0 - 1e-8:
        painter.fillRect(QRectF(x - 7, staff_top + 8, 14, 6), QColor("#17191c"))
    elif duration_beats >= 2.0 - 1e-8:
        painter.fillRect(QRectF(x - 7, staff_top + 26, 14, 6), QColor("#17191c"))
    elif duration_beats >= 1.0 - 1e-8:
        path = QPainterPath()
        path.moveTo(x - 2, y - 13)
        path.lineTo(x + 3, y - 2)
        path.lineTo(x - 3, y + 3)
        path.lineTo(x + 3, y + 11)
        path.lineTo(x - 2, y + 15)
        painter.setPen(QPen(QColor("#17191c"), 2.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawPath(path)
    else:
        flags = {"16th": 2, "32nd": 3, "64th": 4}.get(kind, 1)
        painter.setPen(QPen(QColor("#17191c"), 1.8))
        painter.drawLine(round(x), round(y - 13), round(x), round(y + 14))
        for flag_index in range(flags):
            flag_y = y - 10 + flag_index * 7
            flag = QPainterPath()
            flag.moveTo(x, flag_y)
            flag.cubicTo(x + 10, flag_y + 2, x + 7, flag_y + 8, x + 2, flag_y + 10)
            painter.drawPath(flag)
    painter.setBrush(QColor("#17191c"))
    for dot_index in range(dot_count):
        painter.drawEllipse(QRectF(x + 10 + dot_index * 5, y - 1.5, 3, 3))


def _draw_note(
    painter: QPainter,
    event: MeasureEvent,
    x: float,
    staff_top: float,
    key_fifths: int,
    scale: float,
    accidental_state: dict[tuple[str, int], int],
    finger_y: float,
    string_y: float,
) -> None:
    if event.midi_note is None:
        _draw_rest(painter, x, staff_top, event.duration_beats)
        return

    y, alter, step = _note_y(event.midi_note, key_fifths, staff_top)
    octave = event.midi_note // 12 - 1
    painter.setPen(QPen(QColor("#17191c"), 1.3))
    painter.setBrush(QColor("white") if event.duration_beats >= 2.0 - 1e-8 else QColor("#17191c"))
    pitch_key = (step, octave)
    key_default = key_alteration(step, key_fifths)
    previous_alteration = accidental_state.get(pitch_key, key_default)
    if event.tie_stop:
        accidental_state[pitch_key] = alter
    elif alter != previous_alteration:
        painter.setFont(QFont("DejaVu Sans", max(9, round(12 * scale)), QFont.Weight.Normal))
        accidental = "♮" if alter == 0 else "♯" if alter > 0 else "♭"
        painter.drawText(QRectF(x - 20, y - 12, 13, 24), Qt.AlignmentFlag.AlignCenter, accidental)
        accidental_state[pitch_key] = alter

    notehead = QRectF(x - 7, y - 4.5, 14, 9)
    painter.save()
    painter.translate(notehead.center())
    painter.rotate(-18)
    painter.drawEllipse(QRectF(-7, -4.5, 14, 9))
    painter.restore()

    _note_type, dot_count = duration_type(event.duration_beats)
    if dot_count:
        painter.setBrush(QColor("#17191c"))
        for dot_index in range(dot_count):
            painter.drawEllipse(QRectF(x + 11 + dot_index * 5, y - 1.5, 3, 3))

    if y <= staff_top or y >= staff_top + 40:
        painter.setPen(QPen(QColor("#17191c"), 0.9))
        if y < staff_top:
            ledger_y = staff_top - 10.0
            while ledger_y >= y - 4.0:
                painter.drawLine(round(x - 11), round(ledger_y), round(x + 11), round(ledger_y))
                ledger_y -= 10.0
        else:
            ledger_y = staff_top + 50.0
            while ledger_y <= y + 4.0:
                painter.drawLine(round(x - 11), round(ledger_y), round(x + 11), round(ledger_y))
                ledger_y += 10.0

    has_stem = event.duration_beats < 4.0 - 1e-8
    stem_down = event.midi_note >= 71
    stem_x = x - 6 if stem_down else x + 6
    stem_end = y + 34 if stem_down else y - 34
    if has_stem:
        painter.drawLine(round(stem_x), round(y), round(stem_x), round(stem_end))
        if event.duration_beats < 1.0 - 1e-8:
            flag_count = 3 if event.duration_beats < 0.25 - 1e-8 else 2 if event.duration_beats < 0.5 - 1e-8 else 1
            for flag_index in range(flag_count):
                flag_y = stem_end + (flag_index * 6 if stem_down else -flag_index * 6)
                path = QPainterPath()
                path.moveTo(stem_x, flag_y)
                if stem_down:
                    path.cubicTo(stem_x - 8, flag_y + 3, stem_x - 6, flag_y + 9, stem_x - 1, flag_y + 11)
                else:
                    path.cubicTo(stem_x + 8, flag_y - 3, stem_x + 6, flag_y - 9, stem_x + 1, flag_y - 11)
                painter.drawPath(path)

    direction = -1 if stem_down else 1
    painter.setBrush(Qt.BrushStyle.NoBrush)
    if event.tie_stop:
        tie = QPainterPath()
        tie.moveTo(x - 13, y + direction * 7)
        tie.cubicTo(x - 10, y + direction * 13, x - 3, y + direction * 13, x, y + direction * 7)
        painter.drawPath(tie)
    if event.tie_start:
        tie = QPainterPath()
        tie.moveTo(x, y + direction * 7)
        tie.cubicTo(x + 3, y + direction * 13, x + 10, y + direction * 13, x + 13, y + direction * 7)
        painter.drawPath(tie)
    if event.slur_stop:
        slur = QPainterPath()
        slur.moveTo(x - 34, y - 40)
        slur.cubicTo(x - 26, y - 51, x - 12, y - 51, x - 4, y - 40)
        painter.drawPath(slur)
    if event.slur_start:
        slur = QPainterPath()
        slur.moveTo(x + 4, y - 40)
        slur.cubicTo(x + 12, y - 51, x + 26, y - 51, x + 34, y - 40)
        painter.drawPath(slur)

    if event.finger is not None or (event.position is not None and event.position > 1):
        painter.setFont(QFont("DejaVu Sans", max(8, round(9 * scale)), QFont.Weight.Bold))
        finger_label = (
            str(event.finger)
            if type(event.finger) is int and event.finger in range(5)
            else "?" if event.finger is not None else ""
        )
        if event.position is not None and event.position > 1:
            position = _POSITION_NAMES[event.position - 1] if event.position <= len(_POSITION_NAMES) else str(event.position)
            finger_label = f"{position}·{finger_label}" if finger_label else position
        painter.drawText(QRectF(x - 20, finger_y, 40, 17), Qt.AlignmentFlag.AlignCenter, finger_label)
    if event.string is not None:
        painter.setFont(QFont("DejaVu Sans", max(7, round(8 * scale))))
        painter.drawText(QRectF(x - 9, string_y, 18, 14), Qt.AlignmentFlag.AlignCenter, event.string)


def draw_score_page(painter: QPainter, document: ScoreDocument | None, page_index: int, width: float, height: float) -> None:
    """Paint one A4-like score page in the painter's current coordinate system."""
    painter.save()
    painter.scale(width / PAGE_WIDTH, height / PAGE_HEIGHT)
    painter.fillRect(QRectF(0, 0, PAGE_WIDTH, PAGE_HEIGHT), QColor("white"))
    painter.setPen(QColor("#17191c"))
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    if document is None:
        painter.setFont(QFont("DejaVu Sans", 15))
        painter.drawText(
            QRectF(55, 80, PAGE_WIDTH - 110, 60),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            "Lade zuerst ein Geigenarrangement.",
        )
        painter.restore()
        return

    total_pages = score_page_count(document)
    painter.setFont(QFont("DejaVu Serif", 21, QFont.Weight.Bold))
    title = document.title if page_index == 0 else f"{document.title} · Fortsetzung"
    painter.drawText(
        QRectF(54, 35, PAGE_WIDTH - 108, 34),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        title,
    )
    painter.setFont(QFont("DejaVu Sans", 9))
    painter.drawText(
        QRectF(55, 71, PAGE_WIDTH - 110, 20),
        Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
        f"Violine · {document.settings.tempo_bpm:g} BPM · {key_description(document.settings.key_fifths, document.settings.key_mode)}",
    )
    painter.drawText(
        QRectF(PAGE_WIDTH - 80, PAGE_HEIGHT - 32, 30, 18),
        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
        f"{page_index + 1}/{total_pages}",
    )

    page_first_measure = page_index * MEASURES_PER_PAGE
    content_left, content_right = 55.0, 740.0
    system_start_y = 120.0
    system_step_y = 236.0
    staff_spacing = 10.0
    beats_per_measure = document.settings.beats_per_measure
    for system_index in range(SYSTEMS_PER_PAGE):
        first_measure_index = page_first_measure + system_index * MEASURES_PER_SYSTEM
        if first_measure_index >= len(document.measures):
            break
        available = min(MEASURES_PER_SYSTEM, len(document.measures) - first_measure_index)
        # Reserve one row above and one below the complete system so
        # fingering and string labels never sit inside the staff.
        finger_y = system_start_y + system_index * system_step_y
        upper, lower = 15.0, 55.0
        for measure in document.measures[first_measure_index:first_measure_index + available]:
            for note in measure.events:
                if note.midi_note is None:
                    continue
                y, _, _ = _note_y(note.midi_note, document.settings.key_fifths, 0)
                above = 53 if note.slur_start or note.slur_stop else 38 if note.midi_note < 71 else 15
                upper = max(upper, above - y)
                lower = max(lower, y + (38 if note.midi_note >= 71 else 15))
        staff_top = finger_y + 20 + upper
        string_y = staff_top + lower
        staff_left = content_left
        painter.setPen(QPen(QColor("#292b2e"), 0.9))
        for line_index in range(5):
            y = staff_top + line_index * staff_spacing
            painter.drawLine(round(staff_left), round(y), round(content_right), round(y))
        _draw_treble_clef(painter, content_left, staff_top)
        key_end_x = _draw_key_signature(painter, document.settings.key_fifths, content_left + 37, staff_top)
        time_x = max(key_end_x + 2, content_left + 37)
        painter.setFont(QFont("DejaVu Sans", 13, QFont.Weight.Bold))
        painter.drawText(
            QRectF(time_x, staff_top + 3, 18, 16),
            Qt.AlignmentFlag.AlignCenter,
            str(document.settings.time_numerator),
        )
        painter.drawText(
            QRectF(time_x, staff_top + 20, 18, 16),
            Qt.AlignmentFlag.AlignCenter,
            str(document.settings.time_denominator),
        )
        first_bar_x = max(content_left + 96.0, time_x + 28.0)
        measure_width = (content_right - first_bar_x) / available

        for system_measure_offset in range(available):
            measure_index = first_measure_index + system_measure_offset
            measure = document.measures[measure_index]
            left = first_bar_x + system_measure_offset * measure_width
            right = first_bar_x + (system_measure_offset + 1) * measure_width
            painter.setFont(QFont("DejaVu Sans", 8))
            painter.drawText(
                QRectF(left - 30, staff_top - 17, 26, 13),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                str(measure.number),
            )
            painter.setPen(QPen(QColor("#292b2e"), 1.0))
            painter.drawLine(round(left), round(staff_top), round(left), round(staff_top + 40))
            if system_measure_offset == available - 1:
                painter.drawLine(round(right), round(staff_top), round(right), round(staff_top + 40))

            accidental_state: dict[tuple[str, int], int] = {}
            for score_event in measure.events:
                duration_parts = decompose_duration(score_event.duration_beats, document.settings.grid_beats)
                part_start = score_event.start_beat
                for part_index, part_duration in enumerate(duration_parts):
                    piece = replace(
                        score_event,
                        start_beat=part_start,
                        end_beat=part_start + part_duration,
                        tie_start=score_event.tie_start or part_index < len(duration_parts) - 1,
                        tie_stop=score_event.tie_stop or part_index > 0,
                        slur_start=score_event.slur_start and part_index == 0,
                        slur_stop=score_event.slur_stop and part_index == len(duration_parts) - 1,
                    )
                    fraction = max(0.0, min(1.0, piece.start_beat / beats_per_measure))
                    x = left + 21.0 + fraction * (measure_width - 29.0)
                    _draw_note(
                        painter,
                        piece,
                        x,
                        staff_top,
                        document.settings.key_fifths,
                        1.0,
                        accidental_state,
                        finger_y,
                        string_y,
                    )
                    part_start += part_duration
            # A tempo mark is repeated at the start of each system for readability.
            if measure_index == 0 or system_measure_offset == 0:
                painter.setFont(QFont("DejaVu Sans", 8))
                painter.drawText(
                    QRectF(content_left, staff_top - 34, 75, 12),
                    Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                    f"♩ = {document.settings.tempo_bpm:g}",
                )
        painter.setPen(QPen(QColor("#292b2e"), 0.9))

    painter.restore()
