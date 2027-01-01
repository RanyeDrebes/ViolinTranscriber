"""Portable JSON and static SVG export of the shared tablature event model."""

from __future__ import annotations

from html import escape
import json
from math import ceil, isfinite
from pathlib import Path

from app.tablature.events import TablatureEvent, ViolinTuning
from app.tablature.palette import TAB_COLORS


def export_tablature_json(
    events: tuple[TablatureEvent, ...],
    destination: str | Path,
    *,
    tempo_bpm: float,
    title: str,
    tuning: ViolinTuning | None = None,
) -> Path:
    if not isfinite(tempo_bpm) or not 30.0 <= tempo_bpm <= 300.0:
        raise ValueError("Tabulatur-Tempo muss zwischen 30 und 300 BPM liegen.")
    active_tuning = tuning or ViolinTuning()
    target = Path(destination).expanduser().resolve()
    if target.suffix.lower() != ".json":
        target = target.with_suffix(".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "format": "violin-tablature-events",
        "version": 1,
        "title": title,
        "tempo_bpm": tempo_bpm,
        "timing_unit": "seconds",
        "tuning": {**active_tuning.open_midi, "a4_hz": active_tuning.reference_a4_hz},
        "events": [event.to_record() for event in events],
    }
    target.write_text(
        json.dumps(record, ensure_ascii=False, allow_nan=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target


def export_tablature_svg(
    events: tuple[TablatureEvent, ...],
    destination: str | Path,
    *,
    title: str,
    seconds_per_pixel: float | None = None,
) -> Path:
    target = Path(destination).expanduser().resolve()
    if target.suffix.lower() != ".svg":
        target = target.with_suffix(".svg")
    if seconds_per_pixel is not None and (not isfinite(seconds_per_pixel) or seconds_per_pixel <= 0):
        raise ValueError("Timeline scale must be positive.")
    target.parent.mkdir(parents=True, exist_ok=True)
    left = 68
    duration = max((event.end_seconds for event in events), default=1.0)
    scale = 1.0 / seconds_per_pixel if seconds_per_pixel else max(96.0, (740 - left - 40) / duration)
    width = max(740, ceil(left + duration * scale + 40), len(title) * 15 + 48)
    colors = TAB_COLORS["Studio"]
    # Preserve the duration bars on the string. Stagger the labels separately
    # when adjacent grips are too close to fit on the same baseline.
    lane_ends = {string: [] for string in "EADG"}
    labels = []
    for event in sorted(events, key=lambda e: (e.start_seconds, e.end_seconds, e.event_id)):
        if event.string not in lane_ends:
            continue
        center = left + (event.start_seconds + event.end_seconds) * scale / 2
        ends = lane_ends[event.string]
        lane = next((i for i, end in enumerate(ends) if end <= center - 17), len(ends))
        if lane == len(ends):
            ends.append(0)
        ends[lane] = center + 17
        labels.append((event, center, lane))

    rows = {}
    height = 88
    for string, ends in lane_ends.items():
        rows[string] = height + 12
        height += 28 + max(1, len(ends)) * 40
    pieces = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}" font-family="sans-serif">',
        f'<rect width="{width}" height="{height}" fill="#111218"/>',
        f'<text x="24" y="32" fill="#f4f3fc" font-size="20" font-weight="700">{escape(title)}</text>',
        '<text x="24" y="53" fill="#c4c4d6" font-size="12">0  Leere Saite   ·   1–4  Finger   ·   L  Tief   ·   H  Hoch</text>',
    ]
    step = max(1, ceil(70 / scale), ceil(duration / 1000))
    for second in range(0, int(duration) + 1, step):
        x = left + second * scale
        pieces.extend((
            f'<path d="M{x:.2f} 84V{height - 10}" stroke="#292a36"/>',
            f'<text x="{x:.2f}" y="77" fill="#a5a6bb" font-size="10">{second // 60:02}:{second % 60:02}</text>',
        ))
    for string, y in rows.items():
        pieces.extend((
            f'<text x="24" y="{y + 5}" fill="#d6c6ff" font-size="15" font-weight="700">{string}</text>',
            f'<path d="M{left} {y}H{width - 24}" stroke="#56576a" stroke-width="1.5"/>',
        ))
    badges = []
    for event, center, lane in labels:
        x = left + event.start_seconds * scale
        y = rows[event.string]
        label_y = y + 22 + lane * 40
        color = colors.get(event.finger_placement, colors["standard"])
        pieces.extend((
            f'<rect x="{x:.2f}" y="{y - 5}" width="{event.duration_seconds * scale:.2f}" height="10" rx="3" fill="{color}" stroke="#111218"/>',
            f'<path d="M{center:.2f} {y}V{label_y}" stroke="{color}" stroke-opacity=".6"/>',
        ))
        badges.extend((
            f'<rect x="{center - 15:.2f}" y="{label_y + 10}" width="30" height="16" fill="#111218"/>',
            f'<rect x="{center - 14:.2f}" y="{label_y - 10}" width="28" height="20" rx="5" fill="#1a1b24" stroke="{color}"/>',
            f'<text x="{center:.2f}" y="{label_y + 4}" text-anchor="middle" fill="{color}" font-size="13" font-weight="700">{escape(event.finger_symbol)}</text>',
            f'<text x="{center:.2f}" y="{label_y + 23}" text-anchor="middle" fill="#c4c4d6" font-size="10">{escape(event.note_name)}</text>',
        ))
    pieces.extend(badges)
    pieces.append("</svg>")
    target.write_text("\n".join(pieces), encoding="utf-8")
    return target
