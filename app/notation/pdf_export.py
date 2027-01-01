"""Paginated PDF export using the same Qt score renderer as the preview."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QMarginsF
from PySide6.QtGui import QPageLayout, QPageSize, QPainter, QPdfWriter

from app.notation.score_model import ScoreDocument
from app.notation.score_renderer import draw_score_page, score_page_count


def export_pdf(document: ScoreDocument, destination: str | Path) -> Path:
    destination = Path(destination).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    writer = QPdfWriter(str(destination))
    writer.setResolution(96)
    writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
    writer.setPageMargins(QMarginsF(0, 0, 0, 0), QPageLayout.Unit.Millimeter)
    painter = QPainter()
    if not painter.begin(writer):
        raise OSError(f"Konnte PDF-Ausgabe nicht starten: {destination}")
    try:
        pages = score_page_count(document)
        for page_index in range(pages):
            if page_index and not writer.newPage():
                raise OSError(f"Konnte PDF-Seite {page_index + 1} nicht erzeugen.")
            draw_score_page(painter, document, page_index, float(writer.width()), float(writer.height()))
    finally:
        painter.end()
    return destination
