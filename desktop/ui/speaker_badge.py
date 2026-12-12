"""Round initial badge for the person who is talking (M5.6).

Repeats the shape of CASSANDRA's own "C" emblem so a person and the assistant read
as two sides of one conversation. The ring is dashed while nothing is stored.
"""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import QRectF, QSize, Qt
from PySide6.QtGui import QBrush, QColor, QPainter, QPen
from PySide6.QtWidgets import QWidget


class SpeakerBadge(QWidget):
    """Fixed-size circle with the first letter of a person's name."""

    def __init__(self, diameter: int = 34, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._initial = ""
        self._is_stored = True
        self.setFixedSize(QSize(diameter, diameter))
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

    def set_identity(self, name: str, *, is_stored: bool = True) -> None:
        """Show a person. An empty ``name`` shows a question mark."""
        self._initial = (name.strip()[:1] or "?").upper()
        self._is_stored = is_stored
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        circle = QRectF(self.rect()).adjusted(1.5, 1.5, -1.5, -1.5)

        ring = QPen(QColor("#38BDF8") if self._is_stored else QColor("#94A3B8"), 1.4)
        if not self._is_stored:
            ring.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(ring)
        painter.setBrush(QBrush(QColor("#16304D") if self._is_stored else QColor("#172033")))
        painter.drawEllipse(circle)

        font = painter.font()
        font.setPixelSize(int(self.height() * 0.44))
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#F0F9FF"))
        painter.drawText(circle, Qt.AlignmentFlag.AlignCenter, self._initial)
        painter.end()
