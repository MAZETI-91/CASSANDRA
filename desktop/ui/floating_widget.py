"""Frameless floating desktop window for CASSANDRA.

Implements the Milestone 1 desktop companion window with:
- Frameless, translucent dark-mode floating card aesthetic
- Draggable header bar (expanded) and draggable floating orb (compact)
- Toggleable Always-on-Top mode preserving window position and visibility
- Smooth switching between Compact Floating Bubble and Expanded Chat Panel
- Screen-bounds clamping so transitions never push the window off-screen
- Basic Minimize, Close, and optional Hide-to-Tray controls
- Window-scoped keyboard shortcuts (Esc, Ctrl+Shift+C, Ctrl+T, Ctrl+Q)
"""

from __future__ import annotations

import logging
from enum import Enum
from typing import Any, Optional

from PySide6.QtCore import QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import (
    QAction,
    QBrush,
    QCloseEvent,
    QColor,
    QIcon,
    QKeySequence,
    QLinearGradient,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QShortcut,
)
from PySide6.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from desktop.ui.chat_panel import ChatPanel
from desktop.ui.startup_screen import StartupScreen

logger = logging.getLogger(__name__)


class WindowMode(str, Enum):
    """Display state of the floating CASSANDRA window."""

    COMPACT = "compact"
    EXPANDED = "expanded"


def _render_control_icon(kind: str, color: str = "#CBD5E1", size: int = 16) -> QIcon:
    """Draw crisp geometric control icons via QPainter (no font glyph fallback risk)."""
    pixmap = QPixmap(size, size)
    pixmap.fill(Qt.GlobalColor.transparent)

    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    pen = QPen(QColor(color), 1.6)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
    painter.setPen(pen)

    if kind == "pin":
        # Minimalist pushpin glyph
        painter.drawEllipse(5, 3, 6, 5)
        painter.drawLine(4, 9, 12, 9)
        painter.drawLine(8, 9, 8, 14)
    elif kind == "compact":
        # Collapse-to-bubble glyph (small circle inside soft frame corner)
        painter.drawRoundedRect(3, 3, 10, 10, 3, 3)
        painter.setBrush(QBrush(QColor(color)))
        painter.drawEllipse(7, 7, 4, 4)
    elif kind == "minimize":
        painter.drawLine(4, 10, 12, 10)
    elif kind == "close":
        painter.drawLine(4, 4, 12, 12)
        painter.drawLine(12, 4, 4, 12)

    painter.end()
    return QIcon(pixmap)


class _DraggableHeader(QFrame):
    """Custom frameless title bar supporting smooth window dragging."""

    def __init__(self, target_window: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._target_window = target_window
        self._drag_origin: Optional[QPoint] = None
        self._window_origin: Optional[QPoint] = None
        self.setObjectName("expandedHeader")

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.globalPosition().toPoint()
            self._window_origin = self._target_window.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._drag_origin is not None
            and self._window_origin is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            delta = event.globalPosition().toPoint() - self._drag_origin
            self._target_window.move(self._window_origin + delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_origin is not None:
            self._drag_origin = None
            self._window_origin = None
            self.unsetCursor()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class _CompactBubble(QWidget):
    """Circular floating bubble that distinguishes click-to-expand from drag-to-move."""

    clicked = Signal()
    context_menu_requested = Signal(QPoint)

    def __init__(self, target_window: QWidget, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._target_window = target_window
        self._drag_origin: Optional[QPoint] = None
        self._window_origin: Optional[QPoint] = None
        self._dragging: bool = False
        self._hovered: bool = False

        self.setObjectName("compactBubble")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("CASSANDRA — Click to open · Drag to move · Right-click for menu")
        self.setMouseTracking(True)

    def enterEvent(self, event: Any) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: Any) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        rect = self.rect().adjusted(3, 3, -3, -3)

        # Deep slate-to-indigo calm gradient fill
        gradient = QLinearGradient(rect.topLeft(), rect.bottomRight())
        if self._hovered:
            gradient.setColorAt(0.0, QColor("#1E3A5F"))
            gradient.setColorAt(1.0, QColor("#0F172A"))
        else:
            gradient.setColorAt(0.0, QColor("#172554"))
            gradient.setColorAt(1.0, QColor("#0F172A"))

        border_color = QColor("#38BDF8") if self._hovered else QColor(125, 211, 252, 165)
        painter.setBrush(QBrush(gradient))
        painter.setPen(QPen(border_color, 1.8))
        painter.drawEllipse(rect)

        # Subtle inner halo ring
        inner_rect = rect.adjusted(5, 5, -5, -5)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(125, 211, 252, 55), 1.0))
        painter.drawEllipse(inner_rect)

        # Crisp minimalist "C" emblem
        font = painter.font()
        font.setPointSize(16)
        font.setBold(True)
        painter.setFont(font)
        painter.setPen(QColor("#E0F2FE"))
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, "C")

        painter.end()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._drag_origin = event.globalPosition().toPoint()
            self._window_origin = self._target_window.pos()
            self._dragging = False
            event.accept()
            return
        if event.button() == Qt.MouseButton.RightButton:
            self.context_menu_requested.emit(event.globalPosition().toPoint())
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if (
            self._drag_origin is not None
            and self._window_origin is not None
            and (event.buttons() & Qt.MouseButton.LeftButton)
        ):
            delta = event.globalPosition().toPoint() - self._drag_origin
            threshold = max(4, QApplication.startDragDistance())
            if not self._dragging and delta.manhattanLength() >= threshold:
                self._dragging = True
                self.setCursor(Qt.CursorShape.ClosedHandCursor)
            if self._dragging:
                self._target_window.move(self._window_origin + delta)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._drag_origin is not None:
            was_dragging = self._dragging
            self._drag_origin = None
            self._window_origin = None
            self._dragging = False
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            if not was_dragging:
                self.clicked.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)


class FloatingWidget(QWidget):
    """Main frameless floating desktop window for CASSANDRA.

    Supports compact floating bubble mode and expanded chat panel mode,
    always-on-top pinning, smooth dragging, minimize, hide-to-tray, and clean close.
    """

    mode_changed = Signal(str)
    always_on_top_changed = Signal(bool)
    minimize_requested = Signal()
    hide_to_tray_requested = Signal()
    close_requested = Signal()

    def __init__(
        self,
        config: Optional[dict[str, Any]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._config = config or {}
        window_cfg = self._config.get("window", {})

        compact_dims = window_cfg.get("compact_size", [64, 64])
        expanded_dims = window_cfg.get("expanded_size", [390, 560])

        self._compact_size = QSize(int(compact_dims[0]), int(compact_dims[1]))
        self._expanded_size = QSize(int(expanded_dims[0]), int(expanded_dims[1]))
        self._margin_px: int = int(window_cfg.get("margin_px", 24))
        self._always_on_top: bool = bool(window_cfg.get("always_on_top", True))

        initial_mode_str = str(window_cfg.get("initial_mode", "expanded")).lower()
        self._mode: WindowMode = (
            WindowMode.COMPACT
            if initial_mode_str == WindowMode.COMPACT.value
            else WindowMode.EXPANDED
        )

        self.setObjectName("cassandraFloatingWindow")
        self.setWindowTitle(str(self._config.get("app_name", "CASSANDRA")))
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setWindowOpacity(float(window_cfg.get("opacity", 0.98)))

        flags = Qt.WindowType.Window | Qt.WindowType.FramelessWindowHint
        if self._always_on_top:
            flags |= Qt.WindowType.WindowStaysOnTopHint
        self.setWindowFlags(flags)

        self._build_ui()
        self._apply_styles()
        self._register_shortcuts()

        # Apply initial mode and place cleanly near bottom-right of primary screen
        self._apply_mode_geometry(self._mode, anchor_to_current=False)
        self._position_initial_bottom_right()

    @property
    def mode(self) -> WindowMode:
        """Current window mode (COMPACT or EXPANDED)."""
        return self._mode

    @property
    def is_compact(self) -> bool:
        """Return True when in compact floating bubble mode."""
        return self._mode == WindowMode.COMPACT

    @property
    def is_expanded(self) -> bool:
        """Return True when in expanded chat panel mode."""
        return self._mode == WindowMode.EXPANDED

    @property
    def is_always_on_top(self) -> bool:
        """Return True when Always-on-Top window hint is enabled."""
        return self._always_on_top

    @property
    def chat_panel(self) -> ChatPanel:
        """Return the embedded ChatPanel instance."""
        return self._chat_panel

    @property
    def startup_screen(self) -> StartupScreen:
        """Return the embedded animated StartupScreen instance (M5.2)."""
        return self._startup_screen

    @property
    def is_showing_startup(self) -> bool:
        """Return True while the animated startup screen is active."""
        return self._expanded_body_stack.currentWidget() is self._startup_screen

    def show_startup_screen(self) -> None:
        """Display the animated startup view and disable chat input until ready."""
        self._chat_panel.set_startup_ready(False, "Menyiapkan CASSANDRA...")
        self._expanded_body_stack.setCurrentWidget(self._startup_screen)
        self._startup_screen.start_animation()

    def show_chat_panel(self) -> None:
        """Transition smoothly from startup view to interactive ChatPanel."""
        self._startup_screen.stop_animation()
        self._expanded_body_stack.setCurrentWidget(self._chat_panel)
        self._chat_panel.set_startup_ready(True)

    def _build_ui(self) -> None:
        outer_layout = QVBoxLayout(self)
        outer_layout.setContentsMargins(0, 0, 0, 0)
        outer_layout.setSpacing(0)

        self._stack = QStackedWidget(self)
        self._stack.setObjectName("modeStack")
        outer_layout.addWidget(self._stack)

        # Page 0: Compact floating bubble
        self._bubble = _CompactBubble(target_window=self, parent=self._stack)
        self._bubble.setFixedSize(self._compact_size)
        self._bubble.clicked.connect(self.expand)
        self._bubble.context_menu_requested.connect(self._show_bubble_context_menu)
        self._stack.addWidget(self._bubble)

        # Page 1: Expanded dark floating card
        self._expanded_card = QFrame(self._stack)
        self._expanded_card.setObjectName("expandedCard")
        card_layout = QVBoxLayout(self._expanded_card)
        card_layout.setContentsMargins(0, 0, 0, 0)
        card_layout.setSpacing(0)

        # Custom draggable header
        self._header = _DraggableHeader(target_window=self, parent=self._expanded_card)
        self._header.setFixedHeight(48)
        header_layout = QHBoxLayout(self._header)
        header_layout.setContentsMargins(14, 8, 10, 8)
        header_layout.setSpacing(6)

        brand_dot = QLabel(self._header)
        brand_dot.setObjectName("brandDot")
        brand_dot.setFixedSize(10, 10)
        header_layout.addWidget(brand_dot)

        title_label = QLabel(
            str(self._config.get("app_name", "CASSANDRA")), self._header
        )
        title_label.setObjectName("headerTitle")
        header_layout.addWidget(title_label)

        badge_label = QLabel("v0.2", self._header)
        badge_label.setObjectName("headerBadge")
        header_layout.addWidget(badge_label)

        header_layout.addStretch(1)

        # Header controls: Always-on-Top, Compact Bubble, Minimize, Close
        self._pin_button = QPushButton(self._header)
        self._pin_button.setObjectName("pinButton")
        self._pin_button.setCheckable(True)
        self._pin_button.setChecked(self._always_on_top)
        self._pin_button.setFixedSize(28, 28)
        self._pin_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._pin_button.clicked.connect(self.set_always_on_top)
        header_layout.addWidget(self._pin_button)

        self._compact_button = QPushButton(self._header)
        self._compact_button.setObjectName("headerControlButton")
        self._compact_button.setIcon(_render_control_icon("compact", "#CBD5E1"))
        self._compact_button.setIconSize(QSize(15, 15))
        self._compact_button.setFixedSize(28, 28)
        self._compact_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._compact_button.setToolTip("Collapse to floating bubble (Esc)")
        self._compact_button.clicked.connect(self.collapse)
        header_layout.addWidget(self._compact_button)

        self._minimize_button = QPushButton(self._header)
        self._minimize_button.setObjectName("headerControlButton")
        self._minimize_button.setIcon(_render_control_icon("minimize", "#CBD5E1"))
        self._minimize_button.setIconSize(QSize(15, 15))
        self._minimize_button.setFixedSize(28, 28)
        self._minimize_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._minimize_button.setToolTip("Minimize window")
        self._minimize_button.clicked.connect(self.minimize_window)
        header_layout.addWidget(self._minimize_button)

        self._close_button = QPushButton(self._header)
        self._close_button.setObjectName("closeControlButton")
        self._close_button.setIcon(_render_control_icon("close", "#CBD5E1"))
        self._close_button.setIconSize(QSize(15, 15))
        self._close_button.setFixedSize(28, 28)
        self._close_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_button.setToolTip("Close CASSANDRA (Ctrl+Q)")
        self._close_button.clicked.connect(self.close)
        header_layout.addWidget(self._close_button)

        card_layout.addWidget(self._header)

        # Divider
        divider = QFrame(self._expanded_card)
        divider.setObjectName("headerDivider")
        divider.setFixedHeight(1)
        card_layout.addWidget(divider)

        # Body stack: ChatPanel (default for direct instantiation) + StartupScreen (M5.2)
        self._expanded_body_stack = QStackedWidget(self._expanded_card)
        self._expanded_body_stack.setObjectName("expandedBodyStack")

        tagline_str = str(
            self._config.get("tagline", "Your Personal AI Wellness Companion.")
        )
        self._startup_screen = StartupScreen(
            tagline=tagline_str,
            parent=self._expanded_body_stack,
        )
        self._startup_screen.close_requested.connect(self.close)
        self._expanded_body_stack.addWidget(self._startup_screen)

        self._chat_panel = ChatPanel(
            tagline=tagline_str,
            non_clinical_notice=str(
                self._config.get(
                    "non_clinical_notice",
                    "Pendamping refleksi diri & kesejahteraan non-klinis — "
                    "bukan layanan diagnosis atau terapi medis.",
                )
            ),
            welcome_message=str(
                self._config.get(
                    "welcome_message",
                    "Halo, aku CASSANDRA. Kamu bisa menuliskan apa yang sedang "
                    "kamu pikirkan atau rasakan. Aku di sini untuk menemanimu "
                    "berefleksi.",
                )
            ),
            parent=self._expanded_body_stack,
        )
        self._expanded_body_stack.addWidget(self._chat_panel)
        self._expanded_body_stack.setCurrentWidget(self._chat_panel)
        card_layout.addWidget(self._expanded_body_stack, 1)

        # Shortcut hint strip
        shortcut_bar = QLabel(
            "Esc: bubble  ·  Ctrl+T: pin  ·  Ctrl+Q: quit",
            self._expanded_card,
        )
        shortcut_bar.setObjectName("shortcutBar")
        shortcut_bar.setAlignment(Qt.AlignmentFlag.AlignCenter)
        shortcut_bar.setFixedHeight(22)
        card_layout.addWidget(shortcut_bar)

        self._stack.addWidget(self._expanded_card)
        self._update_pin_button_state()

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QStackedWidget#modeStack {
                background: transparent;
            }
            QFrame#expandedCard {
                background-color: #0B1120;
                border: 1px solid rgba(125, 211, 252, 0.24);
                border-radius: 16px;
            }
            QFrame#expandedHeader {
                background-color: rgba(15, 23, 42, 0.92);
                border-top-left-radius: 15px;
                border-top-right-radius: 15px;
            }
            QFrame#headerDivider {
                background-color: rgba(148, 163, 184, 0.14);
            }
            QLabel#brandDot {
                background-color: #38BDF8;
                border-radius: 5px;
            }
            QLabel#headerTitle {
                color: #F8FAFC;
                font-size: 13px;
                font-weight: 700;
                letter-spacing: 0.8px;
            }
            QLabel#headerBadge {
                background-color: rgba(56, 189, 248, 0.15);
                color: #7DD3FC;
                border: 1px solid rgba(56, 189, 248, 0.28);
                border-radius: 6px;
                padding: 1px 6px;
                font-size: 10px;
                font-weight: 600;
            }
            QPushButton#headerControlButton, QPushButton#pinButton {
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 7px;
            }
            QPushButton#headerControlButton:hover, QPushButton#pinButton:hover {
                background-color: rgba(148, 163, 184, 0.16);
                border: 1px solid rgba(148, 163, 184, 0.22);
            }
            QPushButton#pinButton:checked {
                background-color: rgba(56, 189, 248, 0.20);
                border: 1px solid rgba(56, 189, 248, 0.45);
            }
            QPushButton#closeControlButton {
                background-color: transparent;
                border: 1px solid transparent;
                border-radius: 7px;
            }
            QPushButton#closeControlButton:hover {
                background-color: rgba(239, 68, 68, 0.30);
                border: 1px solid rgba(248, 113, 113, 0.50);
            }
            QLabel#shortcutBar {
                color: #475569;
                font-size: 10px;
                background-color: rgba(15, 23, 42, 0.55);
                border-bottom-left-radius: 15px;
                border-bottom-right-radius: 15px;
            }
            """
        )

    def _register_shortcuts(self) -> None:
        self._shortcut_collapse = QShortcut(QKeySequence(Qt.Key.Key_Escape), self)
        self._shortcut_collapse.activated.connect(self._on_escape_shortcut)

        self._shortcut_toggle_mode = QShortcut(QKeySequence("Ctrl+Shift+C"), self)
        self._shortcut_toggle_mode.activated.connect(self.toggle_mode)

        self._shortcut_toggle_pin = QShortcut(QKeySequence("Ctrl+T"), self)
        self._shortcut_toggle_pin.activated.connect(self.toggle_always_on_top)

        self._shortcut_quit = QShortcut(QKeySequence("Ctrl+Q"), self)
        self._shortcut_quit.activated.connect(self.close)

    def _on_escape_shortcut(self) -> None:
        if self._mode == WindowMode.EXPANDED:
            self.collapse()

    def _update_pin_button_state(self) -> None:
        self._pin_button.setChecked(self._always_on_top)
        icon_color = "#38BDF8" if self._always_on_top else "#94A3B8"
        self._pin_button.setIcon(_render_control_icon("pin", icon_color))
        self._pin_button.setIconSize(QSize(15, 15))
        state_label = "ON" if self._always_on_top else "OFF"
        self._pin_button.setToolTip(f"Always on Top: {state_label} (Ctrl+T)")

    def _available_screen_rect(self) -> QRect:
        screen = self.screen() or QApplication.primaryScreen()
        if screen is not None:
            return screen.availableGeometry()
        return QRect(0, 0, 1280, 720)

    def _clamp_position(self, top_left: QPoint, target_size: QSize) -> QPoint:
        bounds = self._available_screen_rect()
        max_x = max(bounds.left(), bounds.right() - target_size.width() + 1)
        max_y = max(bounds.top(), bounds.bottom() - target_size.height() + 1)
        clamped_x = min(max(top_left.x(), bounds.left()), max_x)
        clamped_y = min(max(top_left.y(), bounds.top()), max_y)
        return QPoint(clamped_x, clamped_y)

    def _position_initial_bottom_right(self) -> None:
        bounds = self._available_screen_rect()
        target_size = self.size()
        x = bounds.right() - target_size.width() - self._margin_px
        y = bounds.bottom() - target_size.height() - self._margin_px
        self.move(self._clamp_position(QPoint(x, y), target_size))

    def _apply_mode_geometry(self, target_mode: WindowMode, anchor_to_current: bool) -> None:
        current_rect = self.geometry()

        if target_mode == WindowMode.COMPACT:
            target_size = self._compact_size
            self._stack.setCurrentWidget(self._bubble)
            self.setFixedSize(target_size)
            if anchor_to_current:
                # Anchor compact bubble at the bottom-right of the expanded panel
                anchor_x = current_rect.right() - target_size.width() + 1
                anchor_y = current_rect.bottom() - target_size.height() + 1
                self.move(self._clamp_position(QPoint(anchor_x, anchor_y), target_size))
        else:
            target_size = self._expanded_size
            self._stack.setCurrentWidget(self._expanded_card)
            self.setFixedSize(target_size)
            if anchor_to_current:
                # Expand upward & leftward from the bubble's bottom-right corner
                anchor_x = current_rect.right() - target_size.width() + 1
                anchor_y = current_rect.bottom() - target_size.height() + 1
                self.move(self._clamp_position(QPoint(anchor_x, anchor_y), target_size))

    def set_mode(self, target_mode: WindowMode | str) -> None:
        """Switch between COMPACT floating bubble and EXPANDED chat panel."""
        resolved = (
            target_mode
            if isinstance(target_mode, WindowMode)
            else WindowMode(str(target_mode).lower())
        )
        if resolved == self._mode:
            return
        self._mode = resolved
        self._apply_mode_geometry(resolved, anchor_to_current=True)
        logger.info("FloatingWidget mode switched to %s", resolved.value)
        self.mode_changed.emit(resolved.value)

    def expand(self) -> None:
        """Expand the floating bubble into the full chat panel."""
        self.set_mode(WindowMode.EXPANDED)

    def collapse(self) -> None:
        """Collapse the expanded panel into the compact floating bubble."""
        self.set_mode(WindowMode.COMPACT)

    def toggle_mode(self) -> None:
        """Toggle between compact bubble and expanded panel modes."""
        if self._mode == WindowMode.COMPACT:
            self.expand()
        else:
            self.collapse()

    def set_always_on_top(self, enabled: bool) -> None:
        """Enable or disable Always-on-Top while keeping position and visibility."""
        enabled = bool(enabled)
        flag_active = bool(self.windowFlags() & Qt.WindowType.WindowStaysOnTopHint)
        if self._always_on_top == enabled and flag_active == enabled:
            self._update_pin_button_state()
            return

        self._always_on_top = enabled
        was_visible = self.isVisible()
        current_pos = self.pos()

        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, enabled)
        self.move(current_pos)
        if was_visible:
            self.show()
            self.raise_()

        self._update_pin_button_state()
        logger.info("FloatingWidget always_on_top set to %s", enabled)
        self.always_on_top_changed.emit(enabled)

    def toggle_always_on_top(self) -> None:
        """Invert the current Always-on-Top setting."""
        self.set_always_on_top(not self._always_on_top)

    def minimize_window(self) -> None:
        """Minimize the floating window cleanly."""
        logger.info("FloatingWidget minimizing window")
        self.minimize_requested.emit()
        self.showMinimized()

    def restore_and_focus(self) -> None:
        """Restore the window from minimized or hidden state and bring it to front."""
        self.showNormal()
        self.show()
        self.raise_()
        self.activateWindow()

    def _show_bubble_context_menu(self, global_pos: QPoint) -> None:
        menu = QMenu(self)
        menu.setStyleSheet(
            """
            QMenu {
                background-color: #0F172A;
                color: #E2E8F0;
                border: 1px solid rgba(148, 163, 184, 0.28);
                border-radius: 8px;
                padding: 4px;
            }
            QMenu::item {
                padding: 6px 18px;
                border-radius: 5px;
            }
            QMenu::item:selected {
                background-color: rgba(56, 189, 248, 0.22);
                color: #F8FAFC;
            }
            """
        )

        expand_action = QAction("Open Panel", menu)
        expand_action.triggered.connect(self.expand)
        menu.addAction(expand_action)

        pin_action = QAction("Always on Top", menu)
        pin_action.setCheckable(True)
        pin_action.setChecked(self._always_on_top)
        pin_action.triggered.connect(self.set_always_on_top)
        menu.addAction(pin_action)

        menu.addSeparator()

        minimize_action = QAction("Minimize", menu)
        minimize_action.triggered.connect(self.minimize_window)
        menu.addAction(minimize_action)

        hide_action = QAction("Hide to Tray", menu)
        hide_action.triggered.connect(self.hide_to_tray_requested.emit)
        menu.addAction(hide_action)

        menu.addSeparator()

        quit_action = QAction("Quit CASSANDRA", menu)
        quit_action.triggered.connect(self.close)
        menu.addAction(quit_action)

        menu.exec(global_pos)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Emit close notification and allow clean window shutdown."""
        logger.info("FloatingWidget closing")
        self.close_requested.emit()
        event.accept()
