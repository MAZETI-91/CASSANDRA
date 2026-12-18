"""Polished animated startup screen for CASSANDRA (M5.2).

Displays a warm, minimal dark-mode loading interface while CASSANDRA preloads
Qwen3.5-4B Q4_K_M, verifies runtime readiness, executes silent warm-up, prepares
local personal memory, and crafts a dynamic session-opening greeting.

Visual & UX Principles:
- Matches CASSANDRA's deep slate + soft sky-blue floating card aesthetic.
- Uses smooth, lightweight ``QPainter`` orbital pulse + drifting ambient glow
  and an **indeterminate** shimmer bar (NEVER fabricates fake percentages).
- Shows real stage count (``Tahap X dari 8``) and real changing status messages.
- Provides clean failure recovery: friendly explanation, Retry button,
  expandable Diagnostics pane, and Close button — never stuck on loading.
- Stops animation timers automatically when hidden or ready.
"""

from __future__ import annotations

import math
from typing import Any, Optional

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QLinearGradient,
    QPainter,
    QPen,
    QRadialGradient,
)
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)


class _CassandraOrbCanvas(QWidget):
    """Smooth custom-painted breathing halo, rotating rings, and ambient particles."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedSize(136, 136)
        self._phase: float = 0.0
        self._mode: str = "loading"  # 'loading', 'ready', 'error'

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.update()

    def advance(self, delta: float = 0.08) -> None:
        self._phase = (self._phase + delta) % (math.tau * 100.0)
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w, h = float(self.width()), float(self.height())
        cx, cy = w / 2.0, h / 2.0

        pulse = 0.5 + 0.5 * math.sin(self._phase * 1.4)

        if self._mode == "error":
            accent = QColor("#F87171")
            glow_inner = QColor(248, 113, 113, int(65 + 25 * pulse))
            ring_color = QColor(248, 113, 113, 145)
        elif self._mode == "ready":
            accent = QColor("#34D399")
            glow_inner = QColor(52, 211, 153, int(75 + 25 * pulse))
            ring_color = QColor(52, 211, 153, 175)
        else:
            accent = QColor("#38BDF8")
            glow_inner = QColor(56, 189, 248, int(65 + 40 * pulse))
            ring_color = QColor(125, 211, 252, 165)

        # 1. Soft breathing radial ambient glow
        glow_radius = 52.0 + 9.0 * pulse
        radial = QRadialGradient(QPointF(cx, cy), glow_radius)
        radial.setColorAt(0.0, glow_inner)
        radial.setColorAt(0.65, QColor(accent.red(), accent.green(), accent.blue(), 22))
        radial.setColorAt(1.0, QColor(15, 23, 42, 0))
        painter.setBrush(QBrush(radial))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawEllipse(QPointF(cx, cy), glow_radius, glow_radius)

        # 2. Outer subtle dotted halo + rotating sweep arc
        outer_r = 49.0
        outer_rect = QRectF(cx - outer_r, cy - outer_r, outer_r * 2.0, outer_r * 2.0)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(148, 163, 184, 38), 1.2))
        painter.drawEllipse(outer_rect)

        if self._mode == "loading":
            arc_pen = QPen(ring_color, 2.2)
            arc_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(arc_pen)
            start_angle_deg = -(self._phase * 62.0) % 360.0
            painter.drawArc(outer_rect, int(start_angle_deg * 16), int(105 * 16))

            # Secondary counter-rotating subtle inner arc
            inner_r = 41.0
            inner_rect = QRectF(cx - inner_r, cy - inner_r, inner_r * 2.0, inner_r * 2.0)
            inner_pen = QPen(QColor(129, 140, 248, 110), 1.4)
            inner_pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(inner_pen)
            rev_deg = (self._phase * 44.0 + 180.0) % 360.0
            painter.drawArc(inner_rect, int(rev_deg * 16), int(72 * 16))

            # 3 subtle orbiting light particles
            for idx, (orbit_r, speed, offset, size) in enumerate(
                (
                    (55.0, 1.15, 0.0, 2.8),
                    (59.0, -0.82, 2.1, 2.2),
                    (52.0, 0.68, 4.3, 2.0),
                )
            ):
                ang = self._phase * speed + offset
                px = cx + orbit_r * math.cos(ang)
                py = cy + orbit_r * math.sin(ang)
                alpha = int(120 + 90 * (0.5 + 0.5 * math.sin(self._phase * 1.8 + idx)))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QBrush(QColor(186, 230, 253, alpha)))
                painter.drawEllipse(QPointF(px, py), size, size)

        # 3. Core calm indigo-slate emblem disk
        core_r = 32.0 + 1.4 * pulse
        core_rect = QRectF(cx - core_r, cy - core_r, core_r * 2.0, core_r * 2.0)
        core_grad = QLinearGradient(core_rect.topLeft(), core_rect.bottomRight())
        core_grad.setColorAt(0.0, QColor("#1E3A5F"))
        core_grad.setColorAt(1.0, QColor("#0F172A"))
        painter.setBrush(QBrush(core_grad))
        painter.setPen(QPen(ring_color, 1.8))
        painter.drawEllipse(core_rect)

        # Minimalist "C" monogram
        font = painter.font()
        font.setPointSize(21)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#F0F9FF"))
        painter.drawText(core_rect, Qt.AlignmentFlag.AlignCenter, "C")
        painter.end()


class _IndeterminateShimmerBar(QWidget):
    """Indeterminate animated progress shimmer (never fabricates fake percentages)."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setFixedHeight(5)
        self._pos: float = 0.0
        self._mode: str = "loading"

    def set_mode(self, mode: str) -> None:
        self._mode = mode
        self.update()

    def advance(self, step: float = 0.032) -> None:
        self._pos = (self._pos + step) % 1.45
        self.update()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        w, h = float(self.width()), float(self.height())
        track = QRectF(0.0, 0.0, w, h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(QColor(30, 41, 59, 210)))
        painter.drawRoundedRect(track, h / 2.0, h / 2.0)

        if self._mode == "error":
            painter.setBrush(QBrush(QColor("#F87171")))
            painter.drawRoundedRect(track, h / 2.0, h / 2.0)
            painter.end()
            return
        if self._mode == "ready":
            painter.setBrush(QBrush(QColor("#34D399")))
            painter.drawRoundedRect(track, h / 2.0, h / 2.0)
            painter.end()
            return

        seg_w = max(36.0, w * 0.36)
        x_start = (self._pos - 0.35) * w
        x_end = x_start + seg_w
        grad = QLinearGradient(x_start, 0.0, x_end, 0.0)
        grad.setColorAt(0.0, QColor(56, 189, 248, 0))
        grad.setColorAt(0.5, QColor(56, 189, 248, 235))
        grad.setColorAt(1.0, QColor(129, 140, 248, 0))
        painter.setBrush(QBrush(grad))
        painter.drawRoundedRect(track, h / 2.0, h / 2.0)
        painter.end()


class StartupScreen(QWidget):
    """Animated, responsive startup view shown while CASSANDRA preloads Qwen3.5-4B."""

    retry_requested = Signal()
    close_requested = Signal()

    def __init__(
        self,
        tagline: str = "Your Personal AI Wellness Companion.",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tagline = tagline
        self._current_stage_index: int = 1
        self._total_stages: int = 8
        self._current_stage_code: str = "APP_INIT"
        self._status_message: str = "Menyiapkan ruang percakapan..."
        self._has_error: bool = False
        self._diagnostics_text: str = ""
        self._animation_frames: int = 0

        self.setObjectName("startupScreen")
        self._build_ui()
        self._apply_styles()

        self._anim_timer = QTimer(self)
        self._anim_timer.setInterval(45)  # ~22 fps smooth lightweight animation
        self._anim_timer.timeout.connect(self._on_anim_tick)

    @property
    def is_animating(self) -> bool:
        return self._anim_timer.isActive()

    @property
    def animation_frames(self) -> int:
        return self._animation_frames

    @property
    def status_message(self) -> str:
        return self._status_message

    @property
    def current_stage_code(self) -> str:
        return self._current_stage_code

    @property
    def has_error(self) -> bool:
        return self._has_error

    @property
    def diagnostics_text(self) -> str:
        return self._diagnostics_text

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(22, 18, 22, 18)
        root.setSpacing(12)

        root.addStretch(1)

        # Animated orbital emblem
        orb_row = QHBoxLayout()
        orb_row.addStretch(1)
        self._orb = _CassandraOrbCanvas(self)
        orb_row.addWidget(self._orb)
        orb_row.addStretch(1)
        root.addLayout(orb_row)

        # Brand title & warm subtitle
        self._title_lbl = QLabel("CASSANDRA", self)
        self._title_lbl.setObjectName("startupTitle")
        self._title_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        root.addWidget(self._title_lbl)

        self._subtitle_lbl = QLabel(self._tagline, self)
        self._subtitle_lbl.setObjectName("startupSubtitle")
        self._subtitle_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._subtitle_lbl.setWordWrap(True)
        root.addWidget(self._subtitle_lbl)

        # Status card (stage pill + message + indeterminate shimmer bar)
        status_card = QFrame(self)
        status_card.setObjectName("startupCard")
        card_layout = QVBoxLayout(status_card)
        card_layout.setContentsMargins(14, 12, 14, 12)
        card_layout.setSpacing(8)

        self._stage_badge = QLabel("Tahap 1 dari 8", status_card)
        self._stage_badge.setObjectName("stageBadge")
        self._stage_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        card_layout.addWidget(self._stage_badge)

        self._status_lbl = QLabel(self._status_message, status_card)
        self._status_lbl.setObjectName("startupStatus")
        self._status_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._status_lbl.setWordWrap(True)
        card_layout.addWidget(self._status_lbl)

        self._shimmer_bar = _IndeterminateShimmerBar(status_card)
        card_layout.addWidget(self._shimmer_bar)

        self._hint_lbl = QLabel(
            "Menyiapkan model AI lokal di GPU agar percakapan langsung responsif.",
            status_card,
        )
        self._hint_lbl.setObjectName("startupHint")
        self._hint_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint_lbl.setWordWrap(True)
        card_layout.addWidget(self._hint_lbl)
        root.addWidget(status_card)

        # Failure recovery card (hidden while loading normally)
        self._error_card = QFrame(self)
        self._error_card.setObjectName("startupErrorCard")
        self._error_card.setVisible(False)
        err_layout = QVBoxLayout(self._error_card)
        err_layout.setContentsMargins(12, 10, 12, 10)
        err_layout.setSpacing(8)

        self._error_title_lbl = QLabel("Gagal Menyiapkan CASSANDRA", self._error_card)
        self._error_title_lbl.setObjectName("errorTitle")
        err_layout.addWidget(self._error_title_lbl)

        self._error_msg_lbl = QLabel("", self._error_card)
        self._error_msg_lbl.setObjectName("errorBody")
        self._error_msg_lbl.setWordWrap(True)
        err_layout.addWidget(self._error_msg_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(8)
        self._retry_btn = QPushButton("Coba Lagi", self._error_card)
        self._retry_btn.setObjectName("retryButton")
        self._retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._retry_btn.clicked.connect(self._on_retry_clicked)
        btn_row.addWidget(self._retry_btn)

        self._diag_toggle_btn = QPushButton("Lihat Diagnostik", self._error_card)
        self._diag_toggle_btn.setObjectName("secondaryButton")
        self._diag_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._diag_toggle_btn.clicked.connect(self._toggle_diagnostics)
        btn_row.addWidget(self._diag_toggle_btn)

        self._quit_btn = QPushButton("Tutup", self._error_card)
        self._quit_btn.setObjectName("secondaryButton")
        self._quit_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._quit_btn.clicked.connect(self.close_requested.emit)
        btn_row.addWidget(self._quit_btn)
        err_layout.addLayout(btn_row)

        self._diag_box = QPlainTextEdit(self._error_card)
        self._diag_box.setObjectName("diagnosticsText")
        self._diag_box.setReadOnly(True)
        self._diag_box.setMaximumHeight(110)
        self._diag_box.setVisible(False)
        err_layout.addWidget(self._diag_box)

        root.addWidget(self._error_card)
        root.addStretch(1)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            #startupScreen {
                background-color: transparent;
            }
            #startupTitle {
                color: #F8FAFC;
                font-size: 18px;
                font-weight: 700;
                letter-spacing: 2.2px;
            }
            #startupSubtitle {
                color: #94A3B8;
                font-size: 11.5px;
            }
            #startupCard {
                background-color: rgba(15, 23, 42, 0.84);
                border: 1px solid rgba(56, 189, 248, 0.24);
                border-radius: 14px;
            }
            #stageBadge {
                color: #7DD3FC;
                font-size: 10.5px;
                font-weight: 600;
                letter-spacing: 0.6px;
            }
            #startupStatus {
                color: #F1F5F9;
                font-size: 13px;
                font-weight: 600;
            }
            #startupHint {
                color: #94A3B8;
                font-size: 10.5px;
            }
            #startupErrorCard {
                background-color: rgba(127, 29, 29, 0.36);
                border: 1px solid rgba(248, 113, 113, 0.48);
                border-radius: 12px;
            }
            #errorTitle {
                color: #FCA5A5;
                font-size: 12.5px;
                font-weight: 700;
            }
            #errorBody {
                color: #FECACA;
                font-size: 11.5px;
            }
            #retryButton {
                background-color: rgba(14, 165, 233, 0.34);
                color: #E0F2FE;
                border: 1px solid rgba(56, 189, 248, 0.60);
                border-radius: 8px;
                padding: 5px 12px;
                font-size: 11.5px;
                font-weight: 600;
            }
            #retryButton:hover {
                background-color: rgba(14, 165, 233, 0.52);
            }
            #secondaryButton {
                background-color: rgba(30, 41, 59, 0.85);
                color: #E2E8F0;
                border: 1px solid rgba(100, 116, 139, 0.45);
                border-radius: 8px;
                padding: 5px 10px;
                font-size: 11px;
            }
            #secondaryButton:hover {
                background-color: rgba(51, 65, 85, 0.92);
            }
            #diagnosticsText {
                background-color: rgba(2, 6, 23, 0.86);
                color: #CBD5E1;
                border: 1px solid rgba(71, 85, 105, 0.45);
                border-radius: 8px;
                font-family: Consolas, monospace;
                font-size: 10px;
                padding: 6px;
            }
            """
        )

    def set_model_hint(self, model_display_name: str) -> None:
        """Show the actual startup model name instead of a hardcoded model string."""
        clean = (model_display_name or "").strip() or "model AI"
        self._hint_lbl.setText(
            f"Menyiapkan {clean} lokal di GPU agar percakapan langsung responsif."
        )

    def start_animation(self) -> None:
        self._has_error = False
        self._error_card.setVisible(False)
        self._diag_box.setVisible(False)
        self._diag_toggle_btn.setText("Lihat Diagnostik")
        self._orb.set_mode("loading")
        self._shimmer_bar.set_mode("loading")
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def stop_animation(self) -> None:
        if self._anim_timer.isActive():
            self._anim_timer.stop()

    def _on_anim_tick(self) -> None:
        self._animation_frames += 1
        self._orb.advance()
        self._shimmer_bar.advance()

    def set_stage(
        self,
        stage_index: int,
        total_stages: int,
        stage_code: str,
        status_message: str,
    ) -> None:
        """Update stage badge and changing status text from StartupManager signals."""
        self._current_stage_index = max(1, int(stage_index))
        self._total_stages = max(1, int(total_stages))
        self._current_stage_code = stage_code
        self._status_message = status_message
        self._has_error = False
        self._error_card.setVisible(False)
        self._orb.set_mode("loading")
        self._shimmer_bar.set_mode("loading")
        self._stage_badge.setText(f"Tahap {self._current_stage_index} dari {self._total_stages}")
        self._status_lbl.setText(status_message)
        if not self._anim_timer.isActive():
            self._anim_timer.start()

    def set_ready(self, message: str = "CASSANDRA siap menemanimu.") -> None:
        self._status_message = message
        self._has_error = False
        self._error_card.setVisible(False)
        self._stage_badge.setText(f"Tahap {self._total_stages} dari {self._total_stages} · Siap")
        self._status_lbl.setText(message)
        self._orb.set_mode("ready")
        self._shimmer_bar.set_mode("ready")
        self.stop_animation()

    def set_error(
        self,
        user_message: str,
        error_category: str = "",
        diagnostics_text: str = "",
    ) -> None:
        self._has_error = True
        self._diagnostics_text = diagnostics_text
        self._status_message = "Persiapan terhenti."
        self._orb.set_mode("error")
        self._shimmer_bar.set_mode("error")
        self.stop_animation()

        cat_suffix = f" ({error_category})" if error_category else ""
        self._stage_badge.setText(f"Terhenti pada tahap {self._current_stage_index} dari {self._total_stages}")
        self._status_lbl.setText("CASSANDRA belum dapat disiapkan.")
        self._error_title_lbl.setText(f"Startup Terhenti{cat_suffix}")
        self._error_msg_lbl.setText(user_message)
        self._diag_box.setPlainText(diagnostics_text or user_message)
        self._diag_box.setVisible(False)
        self._diag_toggle_btn.setText("Lihat Diagnostik")
        self._error_card.setVisible(True)

    def _toggle_diagnostics(self) -> None:
        visible = not self._diag_box.isVisible()
        self._diag_box.setVisible(visible)
        self._diag_toggle_btn.setText("Sembunyikan Diagnostik" if visible else "Lihat Diagnostik")

    def _on_retry_clicked(self) -> None:
        self.start_animation()
        self._status_lbl.setText("Mencoba ulang persiapan CASSANDRA...")
        self.retry_requested.emit()

    def showEvent(self, event: Any) -> None:
        super().showEvent(event)
        if not self._has_error and self._current_stage_code != "APP_READY":
            if not self._anim_timer.isActive():
                self._anim_timer.start()

    def hideEvent(self, event: Any) -> None:
        self.stop_animation()
        super().hideEvent(event)
