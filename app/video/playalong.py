"""Offline renderer for a synchronized violin score and tablature video."""

from __future__ import annotations

import math
import shutil
import subprocess
from pathlib import Path
from typing import Callable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPolygonF

from app.notation.score_model import ScoreDocument
from app.tablature.events import TablatureEvent, events_from_document
from app.tablature.palette import TAB_COLORS
from app.tablature.timing import EventTimeline, note_geometry


_NATURAL_STEPS = ((0, "C"), (2, "D"), (4, "E"), (5, "F"), (7, "G"), (9, "A"), (11, "B"))


def _font(pixels: float, bold: bool = False) -> QFont:
    font = QFont("Segoe UI")
    font.setPixelSize(max(8, round(pixels)))
    font.setBold(bold)
    return font


def grip_color(item: TablatureEvent, color_scheme: str) -> QColor:
    colors = TAB_COLORS[color_scheme]
    return QColor(colors.get(item.finger_placement, colors["standard"]))


def draw_tab_lanes(
    painter: QPainter, area: QRectF, timeline: EventTimeline, position_seconds: float, *,
    line_y: float, scroll_speed: float, look_ahead: float, string_order: tuple[str, ...],
    color_scheme: str, show_note_names: bool, show_midi: bool, scale: float = 1.0,
) -> None:
    """Shared time-addressed lanes for interactive playback and video export."""
    painter.save()
    painter.setClipRect(area)
    left, right = area.left() + 46 * scale, area.right() - 12 * scale
    top, bottom = area.top() + 30 * scale, area.bottom()
    lane_width = max(1.0, right - left) / 4.0
    active_strings = {item.string for item in timeline.active(position_seconds)}
    lane_lefts = {}
    for lane_index, string in enumerate(string_order):
        x = left + lane_index * lane_width
        lane_lefts[string] = x + 7 * scale
        active = string in active_strings
        fill = QColor("#243630" if active else "#1c1d28")
        painter.fillRect(QRectF(x + 2 * scale, top, lane_width - 4 * scale, bottom - top), fill)
        painter.setPen(QColor("#62dfc0" if active else "#c4c4d6"))
        painter.setFont(_font(14 * scale, bold=True))
        painter.drawText(QRectF(x, area.top(), lane_width, 29 * scale), Qt.AlignmentFlag.AlignCenter, f"{string}-Saite")
    max_seconds = max(0.0, (line_y - top) / scroll_speed)
    for second in range(1, int(max_seconds) + 1):
        y = line_y - second * scroll_speed
        painter.setPen(QPen(QColor("#464757"), 1, Qt.PenStyle.DotLine))
        painter.drawLine(round(left), round(y), round(right), round(y))
        painter.setPen(QColor("#a5a6bb"))
        painter.setFont(_font(11 * scale))
        painter.drawText(round(area.left() + 8 * scale), round(y + 4), f"+{second}s")
    painter.setPen(QPen(QColor("#ffc278"), max(1.0, 2 * scale)))
    painter.drawLine(round(left), round(line_y), round(right), round(line_y))
    painter.setBrush(QColor("#ffc278"))
    for x, direction in ((left, 1), (right, -1)):
        edge = x + direction * 11 * scale
        painter.drawPolygon(QPolygonF((
            QPointF(edge, line_y - 6 * scale), QPointF(edge, line_y + 6 * scale), QPointF(x, line_y),
        )))
    note_area = QRectF(left, top, right - left, bottom - top)
    painter.save()
    painter.setClipRect(note_area)
    visible = timeline.visible(position_seconds, look_ahead=min(look_ahead, max_seconds))
    missing = 0
    small_labels = []
    badge_height = max(14.0, 15.0 * scale)
    badge_width = min(lane_width - 8 * scale, max(24.0, 28.0 * scale))
    badge_columns = max(1, int((lane_width - 14 * scale) / (badge_width + 3)))
    free_below = {string: [bottom] * badge_columns for string in string_order}
    for item in visible:
        if item.string not in lane_lefts or item.tab_position is None or item.physical_finger is None:
            missing += 1
        if item.string not in lane_lefts:
            continue
        geometry = note_geometry(
            item, position_seconds, playback_line_y=line_y, pixels_per_second=scroll_speed,
            left=lane_lefts[item.string], width=max(1.0, lane_width - 14 * scale),
        )
        color = grip_color(item, color_scheme)
        rectangle = QRectF(geometry.left, geometry.top, geometry.width, geometry.height)
        painter.setPen(QPen(color, scale * (1.8 if geometry.active else 1.0)))
        fill = QColor(color)
        if not geometry.active:
            fill.setAlpha(48)
        painter.setBrush(fill)
        painter.drawRoundedRect(rectangle, 5 * scale, 5 * scale)
        label = rectangle.intersected(note_area)
        if label.isEmpty():
            continue
        if label.height() < badge_height:
            # Keep the actual duration. Place the grip above the time line in a
            # separate pass so the next note cannot paint over a short label.
            limits = free_below[item.string]
            y = max(top + badge_height / 2, min(label.center().y(), bottom - badge_height / 2))
            column = next((i for i, limit in enumerate(limits) if y + badge_height / 2 <= limit),
                          max(range(badge_columns), key=limits.__getitem__))
            limits[column] = y - badge_height / 2 - 1
            x = geometry.left + column * (badge_width + 3)
            badge = QRectF(x, y - badge_height / 2, badge_width, badge_height)
            small_labels.append((badge, color, item.finger_symbol, geometry.active))
            continue
        details = []
        if show_note_names:
            details.append(item.note_name)
        if show_midi:
            details.append(f"MIDI {item.midi_pitch}")
        detail_text = " · ".join(details)
        painter.setPen(QColor("#151220") if geometry.active else color)
        if details and label.height() >= 44 * scale:
            painter.setFont(_font(11 * scale))
            painter.drawText(
                label.adjusted(0, 0, 0, -4 * scale),
                Qt.AlignmentFlag.AlignBottom | Qt.AlignmentFlag.AlignHCenter,
                painter.fontMetrics().elidedText(detail_text, Qt.TextElideMode.ElideRight, int(geometry.width)),
            )
            label = label.adjusted(0, 0, 0, -16 * scale)
        painter.setFont(_font(max(10, min(20 * scale, label.height() * 0.75)), bold=True))
        painter.drawText(label.adjusted(0, -6, 0, 6), Qt.AlignmentFlag.AlignCenter, item.finger_symbol)
    painter.restore()
    painter.setFont(_font(max(10, 11 * scale), bold=True))
    for badge, color, symbol, active in small_labels:
        painter.setBrush(color if active else QColor("#151620"))
        painter.setPen(color)
        painter.drawRoundedRect(badge, 4, 4)
        painter.setPen(QColor("#151220") if active else color)
        painter.drawText(badge, Qt.AlignmentFlag.AlignCenter, symbol)
    if missing:
        painter.setPen(QColor("#ff9a9a"))
        painter.setFont(_font(11 * scale))
        painter.drawText(round(area.left() + 5), round(bottom - 3), f"{missing} ohne Griff")
    painter.restore()


def _staff_step(midi_note: int) -> int:
    """Diatonic staff position relative to the bottom E4 line."""
    octave, pitch_class = divmod(midi_note, 12)
    natural = min(_NATURAL_STEPS, key=lambda item: abs(item[0] - pitch_class))
    letter_order = {"C": 0, "D": 1, "E": 2, "F": 3, "G": 4, "A": 5, "B": 6}
    return (octave - 5) * 7 + letter_order[natural[1]] - letter_order["E"]


def render_playalong_frame(
    document: ScoreDocument,
    position_seconds: float,
    *,
    width: int = 1280,
    height: int = 720,
    scroll_speed: float = 82.0,
    look_ahead: float = 5.2,
    string_order: tuple[str, ...] = ("G", "D", "A", "E"),
    color_scheme: str = "Blue",
    show_fingerboard: bool = False,
    show_note_names: bool = True,
    show_midi: bool = False,
    background_color: str = "#0b111b",
    timeline: EventTimeline | None = None,
) -> bytes:
    """Render one frame with a score strip and timestamp-driven vertical violin tab."""

    if width < 320 or height < 240:
        raise ValueError("Das Video muss mindestens 320 × 240 Pixel groß sein.")
    if (
        not math.isfinite(position_seconds)
        or not math.isfinite(scroll_speed) or scroll_speed <= 0
        or not math.isfinite(look_ahead) or look_ahead < 0
    ):
        raise ValueError("Scrollgeschwindigkeit und Vorschau müssen gültig sein.")
    if set(string_order) != {"G", "D", "A", "E"}:
        raise ValueError("Die Spurfolge muss G, D, A und E enthalten.")
    if color_scheme not in TAB_COLORS:
        raise ValueError("Unbekanntes Tab-Farbschema.")
    background = QColor(background_color)
    if not background.isValid():
        raise ValueError("Die Hintergrundfarbe ist ungültig.")
    if timeline is None:
        timeline = EventTimeline(events_from_document(document))
    events = timeline.events
    image = QImage(width, height, QImage.Format.Format_RGB888)
    image.fill(background)
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    scale = max(0.58, min(width / 960, height / 560))
    margin = round(width * 0.024)
    title_height = round(height * 0.1)
    total_seconds = max(0.1, timeline.duration_seconds)
    position_seconds = min(max(0.0, position_seconds), total_seconds)
    active = timeline.active(position_seconds)
    painter.fillRect(0, 0, width, title_height, QColor("#1a1b24"))
    painter.setPen(QColor("#f4f3fc"))
    painter.setFont(_font(21 * scale, bold=True))
    title = painter.fontMetrics().elidedText(document.title, Qt.TextElideMode.ElideMiddle, int(width * 0.54))
    painter.drawText(QRectF(margin, 0, width * 0.55, title_height), Qt.AlignmentFlag.AlignVCenter, title)
    summary = []
    for item in active:
        note = f"{item.string or '?'}  ·  {item.finger_symbol}"
        if show_note_names:
            note += f"  ·  {item.note_name}"
        summary.append(note)
    caption = "     /     ".join(summary) if summary else ("Pause" if events else "Keine Noten")
    painter.setPen(QColor("#62dfc0" if active else "#a5a6bb"))
    painter.setFont(_font(14 * scale, bold=True))
    caption = painter.fontMetrics().elidedText(caption, Qt.TextElideMode.ElideRight, int(width * 0.39))
    painter.drawText(QRectF(0, 0, width - margin, title_height),
                     Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, caption)

    # The moving staff is clipped separately from the note lanes.
    staff_gap = max(3.0, height * 0.014)
    staff_top = height * 0.17
    score_left, score_right = margin, width - margin
    painter.save()
    painter.setClipRect(QRectF(margin, title_height, width - margin * 2, height * 0.175))
    painter.setPen(QPen(QColor("#656578"), max(1.0, scale * 0.8)))
    for line_index in range(5):
        y = staff_top + line_index * staff_gap
        painter.drawLine(score_left, round(y), score_right, round(y))
    score_window = 9.0
    score_start = max(0.0, position_seconds - 0.75)
    score_scale = (score_right - score_left) / score_window
    playhead_x = score_left + (position_seconds - score_start) * score_scale
    painter.setPen(QPen(QColor("#ffc278"), max(1.0, scale)))
    painter.drawLine(round(playhead_x), round(staff_top - staff_gap),
                     round(playhead_x), round(staff_top + 5 * staff_gap))
    for note in timeline.overlapping(score_start, score_start + score_window):
        x = max(playhead_x if note.start_seconds < score_start else score_left,
                score_left + (note.start_seconds - score_start) * score_scale)
        step = _staff_step(note.midi_pitch)
        y = staff_top + 4 * staff_gap - step * staff_gap / 2.0
        is_active = note.start_seconds <= position_seconds < note.end_seconds
        ink = QColor("#62dfc0" if is_active else "#b8a1ff")
        painter.setPen(QPen(ink, max(1.0, scale)))
        for ledger in (range(10, step + 1, 2) if step > 8 else range(-2, step - 1, -2)):
            line = round(staff_top + 4 * staff_gap - ledger * staff_gap / 2.0)
            painter.drawLine(round(x - staff_gap), line, round(x + staff_gap), line)
        painter.setBrush(ink)
        painter.drawEllipse(QPointF(x, y), staff_gap * 0.62, staff_gap * 0.43)
    painter.restore()

    line_y = height * (0.735 if show_fingerboard else 0.815)
    bottom = height * (0.79 if show_fingerboard else 0.89)
    area = QRectF(0, height * 0.275, width, bottom - height * 0.275)
    painter.fillRect(area, QColor("#14151d"))
    draw_tab_lanes(
        painter, area, timeline, position_seconds, line_y=line_y, scroll_speed=scroll_speed,
        look_ahead=look_ahead, string_order=string_order, color_scheme=color_scheme,
        show_note_names=show_note_names, show_midi=show_midi, scale=scale,
    )
    if show_fingerboard:
        board_left, board_right = margin + 16 * scale, width - margin
        board_top = height * 0.81
        board_spacing = height * 0.033
        for index, string in enumerate(("G", "D", "A", "E")):
            y = board_top + index * board_spacing
            painter.setPen(QPen(QColor("#9897ab"), 1))
            painter.drawLine(round(board_left), round(y), round(board_right), round(y))
            painter.setPen(QColor("#c4c4d6"))
            painter.setFont(_font(10 * scale, bold=True))
            painter.drawText(margin, round(y + 3 * scale), string)
            for item in active:
                if item.string != string or item.semitone_offset is None or item.semitone_offset < 0:
                    continue
                ratio = 1.0 - 2.0 ** (-item.semitone_offset / 12.0)
                x = board_left + (board_right - board_left) * ratio
                painter.setBrush(grip_color(item, color_scheme))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawEllipse(QPointF(x, y), 5 * scale, 5 * scale)

    painter.setPen(QColor("#b9b8cb"))
    painter.setFont(_font(12 * scale))
    progress_y = height * 0.954
    painter.drawText(margin, round(progress_y + 4 * scale),
                     f"{position_seconds:0.1f}s / {total_seconds:0.1f}s")
    bar_left = margin + 138 * scale
    bar_width = width - margin - bar_left
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QColor("#373846"))
    painter.drawRoundedRect(QRectF(bar_left, progress_y - 2 * scale, bar_width, 4 * scale), 3, 3)
    painter.setBrush(QColor("#b8a1ff"))
    painter.drawRoundedRect(
        QRectF(bar_left, progress_y - 2 * scale, bar_width * position_seconds / total_seconds, 4 * scale),
        3, 3,
    )
    painter.end()
    raw = bytes(image.constBits())
    row_bytes = width * 3
    stride = image.bytesPerLine()
    if stride != row_bytes:
        return b"".join(raw[row * stride:row * stride + row_bytes] for row in range(height))
    return raw



def export_playalong_video(
    document: ScoreDocument,
    destination: str | Path,
    *,
    speed: float = 1.0,
    width: int = 1280,
    height: int = 720,
    fps: int = 30,
    scroll_speed: float = 82.0,
    look_ahead: float = 5.2,
    string_order: tuple[str, ...] = ("G", "D", "A", "E"),
    color_scheme: str = "Blue",
    show_fingerboard: bool = False,
    show_note_names: bool = True,
    show_midi: bool = False,
    background_color: str = "#0b111b",
    audio_source: str | Path | None = None,
    include_source_audio: bool | None = None,
    ffmpeg: str | None = None,
    progress: Callable[[int], None] | None = None,
    cancelled: Callable[[], bool] | None = None,
) -> Path:
    """Encode synchronized score/tab frames with the source audio using FFmpeg."""
    if speed not in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5):
        raise ValueError("Die Wiedergabegeschwindigkeit muss zwischen 25 % und 150 % liegen.")
    if fps not in (24, 30, 60):
        raise ValueError("Die Bildrate muss 24, 30 oder 60 FPS betragen.")
    if width < 320 or height < 240:
        raise ValueError("Die Videoauflösung ist zu klein.")
    source = Path(audio_source).expanduser().resolve() if audio_source is not None else document.source_path.expanduser().resolve()
    audio_extensions = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus"}
    if include_source_audio is None:
        include_source_audio = source.suffix.lower() in audio_extensions
    if include_source_audio and not source.is_file():
        raise FileNotFoundError(f"Die Audiodatei für den Play-Along-Export wurde nicht gefunden: {source}")
    if not math.isfinite(scroll_speed) or scroll_speed <= 0 or not math.isfinite(look_ahead) or look_ahead < 0:
        raise ValueError("Scrollgeschwindigkeit und Vorschau müssen gültig sein.")
    if set(string_order) != {"G", "D", "A", "E"}:
        raise ValueError("Die Spurfolge muss G, D, A und E enthalten.")
    if color_scheme not in TAB_COLORS or not QColor(background_color).isValid():
        raise ValueError("Farbschema oder Hintergrundfarbe ist ungültig.")
    ffmpeg_path = ffmpeg or shutil.which("ffmpeg")
    if not ffmpeg_path:
        raise RuntimeError("FFmpeg wurde nicht gefunden. Installiere FFmpeg und starte die Anwendung erneut.")
    destination = Path(destination).expanduser().resolve()
    if destination.suffix.lower() != ".mp4":
        destination = destination.with_suffix(".mp4")
    destination.parent.mkdir(parents=True, exist_ok=True)
    timeline = EventTimeline(events_from_document(document))
    frame_count = math.ceil(max(0.1, timeline.duration_seconds) / speed * fps)
    command = [
        str(ffmpeg_path), "-y", "-loglevel", "error",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{width}x{height}",
        "-framerate", str(fps), "-i", "pipe:0",
    ]
    if include_source_audio:
        tempo = "atempo=0.5,atempo=0.5" if speed == 0.25 else f"atempo={speed}"
        command.extend([
            "-i", str(source), "-map", "0:v:0", "-map", "1:a:0",
            "-af", f"{tempo},apad", "-t", f"{frame_count / fps:.9f}",
        ])
    else:
        command.extend(["-map", "0:v:0", "-an"])
    command.extend([
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-pix_fmt", "yuv420p",
        *(["-c:a", "aac", "-b:a", "192k"] if include_source_audio else []),
        "-movflags", "+faststart", str(destination),
    ])
    process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    try:
        assert process.stdin is not None
        for frame_index in range(frame_count):
            if cancelled is not None and cancelled():
                raise InterruptedError("Play-Along-Export abgebrochen.")
            video_seconds = frame_index / fps
            score_seconds = video_seconds * speed
            process.stdin.write(
                render_playalong_frame(
                    document, score_seconds, width=width, height=height,
                    scroll_speed=scroll_speed, look_ahead=look_ahead,
                    string_order=string_order, color_scheme=color_scheme,
                    show_fingerboard=show_fingerboard, show_note_names=show_note_names,
                    show_midi=show_midi, background_color=background_color, timeline=timeline,
                )
            )
            if progress is not None and (
                frame_index == frame_count - 1
                or frame_index == 0
                or round((frame_index + 1) * 100 / frame_count) != round(frame_index * 100 / frame_count)
            ):
                progress(round((frame_index + 1) * 100 / frame_count))
        process.stdin.close()
        return_code = process.wait()
        error = process.stderr.read().decode("utf-8", errors="replace") if process.stderr else ""
        if return_code != 0:
            raise RuntimeError(error.strip() or f"FFmpeg wurde mit Status {return_code} beendet.")
    except BaseException:
        if process.poll() is None:
            process.kill()
            process.wait()
        destination.unlink(missing_ok=True)
        raise
    finally:
        if process.stdin and not process.stdin.closed:
            process.stdin.close()
        if process.stderr:
            process.stderr.close()
    return destination
