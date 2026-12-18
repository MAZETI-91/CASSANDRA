"""Expanded Indonesian chat panel for CASSANDRA (Milestone 2).

Provides the minimalist dark-mode conversational interface with:
- Multiline composer (Enter to send, Shift+Enter for newline)
- Distinct user and assistant message bubbles with auto-scroll
- Non-blocking loading/status indicator and dismissible error banner
- Non-clinical boundary notice and Indonesian welcome message
- Full backwards compatibility with Milestone 1 state APIs
- Who CASSANDRA is talking to, with a separate on-screen conversation per person (M5.6)
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QKeyEvent
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from desktop.ui.speaker_badge import SpeakerBadge

logger = logging.getLogger(__name__)

DEFAULT_WELCOME_MESSAGE_ID = (
    "Halo, aku CASSANDRA. Kamu bisa menuliskan apa yang sedang kamu pikirkan "
    "atau rasakan. Aku di sini untuk menemanimu berefleksi."
)
OTHER_SPEAKER_WELCOME_ID = (
    "Halo, aku CASSANDRA. Ceritakan saja apa yang sedang kamu pikirkan. "
    "Obrolan dengan orang lain tidak ditampilkan di sini."
)
DEFAULT_NON_CLINICAL_NOTICE_ID = (
    "Pendamping refleksi diri & kesejahteraan non-klinis — "
    "bukan layanan diagnosis atau terapi medis."
)
DEFAULT_IDLE_STATUS_ID = "Siap · Model belum dimuat (lazy)"


LOCAL_REPLY_META_ID = "Dijawab langsung, tanpa model"


@dataclass(frozen=True)
class OutgoingMessage:
    """What becomes of a typed message once it is known who wrote it."""

    text: str  # what the model is asked and the history keeps
    local_reply: Optional[str] = None  # answered without the model
    waits: bool = False  # the typed message waits for the answer to ``local_reply``
    keeps_context: bool = False  # ``local_reply`` is part of the conversation the model sees


@dataclass(frozen=True)
class SpeakerView:
    """What the panel shows and offers for the person who is talking."""

    name: str  # empty for somebody who is not known
    note: str = ""
    is_stored: bool = True
    may_open_memory: bool = True
    may_administer: bool = True
    confirm_owner_label: str = ""  # empty hides the button


@dataclass
class _Thread:
    """The conversation with one person, in RAM only."""

    welcome: str
    history: list[dict[str, str]] = field(default_factory=list)
    rows: list[QWidget] = field(default_factory=list)
    turn_ids: list[str] = field(default_factory=list)
    last_exchange: list[QWidget] = field(default_factory=list)  # rows of the last model turn
    local_rows: list[QWidget] = field(default_factory=list)  # since the last model turn
    waiting_from: Optional[int] = None  # index in ``local_rows`` of a message that waits


class _ChatInput(QPlainTextEdit):
    """Multiline chat input supporting Enter-to-send and Shift+Enter newline."""

    submit_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setObjectName("composerInput")
        self.setPlaceholderText("Ceritakan apa yang sedang kamu pikirkan...")
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setMinimumHeight(36)
        self.setMaximumHeight(84)
        self.setFixedHeight(40)
        self.textChanged.connect(self._adjust_height)

    def _adjust_height(self) -> None:
        doc_height = int(self.document().size().height())
        # Approximate line height ~20px plus padding
        desired = max(40, min(84, doc_height * 20 + 16))
        self.setFixedHeight(desired)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            modifiers = event.modifiers()
            if modifiers & Qt.KeyboardModifier.ShiftModifier:
                super().keyPressEvent(event)
                return
            event.accept()
            self.submit_requested.emit()
            return
        super().keyPressEvent(event)


class ChatPanel(QWidget):
    """Dark-mode conversational chat panel for CASSANDRA."""

    message_submitted = Signal(str, list)
    helpful_feedback_requested = Signal(str, str, str)
    not_helpful_feedback_requested = Signal(str, str, str)
    correction_feedback_requested = Signal(str, str, str)
    save_learning_example_requested = Signal(str, str, str)
    review_feedback_requested = Signal()
    monitoring_requested = Signal()
    memory_requested = Signal()
    knowledge_requested = Signal()
    owner_confirm_requested = Signal()

    def __init__(
        self,
        tagline: str = "Your Personal AI Wellness Companion.",
        non_clinical_notice: str = DEFAULT_NON_CLINICAL_NOTICE_ID,
        welcome_message: str = DEFAULT_WELCOME_MESSAGE_ID,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._tagline = tagline
        self._non_clinical_notice = non_clinical_notice
        self._default_welcome_message = welcome_message
        # Decides who a typed message comes from. Without it every message goes to the model.
        self.before_send: Optional[Callable[[str], OutgoingMessage]] = None

        self._is_loading: bool = False
        self._startup_ready: bool = True
        self._keeps_records: bool = True
        self._model_loaded: bool = False
        self._error_message: Optional[str] = None
        self._memory_notice_text: str = ""
        self._idle_status_text: str = DEFAULT_IDLE_STATUS_ID
        self._status_text: str = DEFAULT_IDLE_STATUS_ID
        self._thread_key = ""
        self._thread = _Thread(welcome_message)
        self._threads: dict[str, _Thread] = {self._thread_key: self._thread}
        self._turn_feedback_badges: dict[str, QLabel] = {}
        self._turn_feedback_buttons: dict[str, dict[str, QPushButton]] = {}
        self._turn_metadata: dict[str, dict[str, Optional[str]]] = {}
        self._pending_image_paths: list[str] = []
        self._external_search_active: bool = False
        self._vision_available: bool = True
        self._active_profile_tier: str = "production"
        self._active_profile_display: str = "Qwen3.5-4B Q4_K_M"
        self._active_profile_modality: str = "vision"
        self._experimental_warning_text: str = ""
        self._runtime_warning_text: str = ""

        self.setObjectName("chatPanel")
        self._build_ui()
        self._apply_styles()

    @property
    def is_loading(self) -> bool:
        """Return whether the panel is currently displaying a loading/busy state."""
        return self._is_loading

    @property
    def startup_ready(self) -> bool:
        """Return True once startup preloading has completed and chat input is unlocked."""
        return self._startup_ready

    def set_startup_ready(
        self, ready: bool, status_text: Optional[str] = None
    ) -> None:
        """Gate chat composer/send controls until startup initialization is complete."""
        self._startup_ready = bool(ready)
        self._refresh_input_enabled()
        if not self._startup_ready:
            self.set_status(
                status_text or "Menyiapkan CASSANDRA...",
                level="loading",
            )
        elif not self._is_loading and not self._error_message:
            level = "ok" if self._model_loaded else "info"
            self.set_status(status_text or self._idle_status_text, level=level)
            self._input_field.setFocus()

    def _refresh_input_enabled(self) -> None:
        allow_input = self._startup_ready and not self._is_loading
        self._input_field.setEnabled(allow_input)
        self._send_button.setEnabled(allow_input)
        if hasattr(self, "_attach_image_button"):
            self._attach_image_button.setEnabled(allow_input and self._vision_available)

    def set_external_search_active(self, active: bool) -> None:
        """Show/hide visible indicator pill when opt-in Exa External Search is active."""
        self._external_search_active = bool(active)
        if hasattr(self, "_external_web_badge"):
            self._external_web_badge.setVisible(self._external_search_active)

    def set_runtime_profile_state(
        self,
        *,
        display_name: str,
        status_badge: str,
        loaded: bool,
        tier: str = "production",
        modality: str = "vision",
        vision_available: bool = True,
        experimental_warning: str = "",
        runtime_memory_warning: Optional[str] = None,
    ) -> None:
        """Update ChatPanel runtime badge, vision availability, footer, and warnings."""
        self._active_profile_display = (display_name or "Qwen3.5-4B Q4_K_M").strip()
        self._active_profile_tier = (tier or "production").strip().lower()
        self._active_profile_modality = (modality or "text").strip().lower()
        self._vision_available = bool(vision_available)
        self._experimental_warning_text = (experimental_warning or "").strip()
        self._runtime_warning_text = (runtime_memory_warning or "").strip()

        if not self._vision_available and self._pending_image_paths:
            self.clear_pending_images()

        if hasattr(self, "_vision_badge"):
            if self._vision_available:
                self._vision_badge.setText("Vision: ON")
                self._vision_badge.setObjectName("visionOnBadge")
                self._vision_badge.setToolTip(
                    f"Input gambar aktif pada {self._active_profile_display} (audio tidak diaktifkan)."
                )
            else:
                self._vision_badge.setText("Vision: OFF")
                self._vision_badge.setObjectName("visionOffBadge")
                self._vision_badge.setToolTip(
                    f"Profil {self._active_profile_display} berjalan dalam mode Text-Only. "
                    "Ganti ke Gemma Vision atau Qwen3.5-4B untuk mengirim gambar."
                )
            self._vision_badge.style().unpolish(self._vision_badge)
            self._vision_badge.style().polish(self._vision_badge)
            self._vision_badge.setVisible(True)

        if hasattr(self, "_attach_image_button"):
            if self._vision_available:
                self._attach_image_button.setToolTip(
                    f"Lampirkan gambar lokal untuk dianalisis {self._active_profile_display}"
                )
            else:
                self._attach_image_button.setToolTip(
                    "Vision tidak aktif pada profil Text-Only — ganti ke Gemma Vision atau Qwen3.5-4B"
                )
        self._refresh_input_enabled()

        if hasattr(self, "_runtime_notice_frame"):
            warn_parts = [p for p in (self._experimental_warning_text, self._runtime_warning_text) if p]
            if warn_parts:
                self._runtime_notice_label.setText(" · ".join(warn_parts))
                self._runtime_notice_frame.setVisible(True)
            else:
                self._runtime_notice_label.setText("")
                self._runtime_notice_frame.setVisible(False)

        self._model_loaded = bool(loaded)
        self._idle_status_text = status_badge
        tier_lbl = "Experimental" if self._active_profile_tier == "experimental" else "Production"
        mode_lbl = "Vision" if self._vision_available else "Text"
        state_lbl = "aktif" if loaded else "belum dimuat"
        self._footer_meta.setText(
            f"Lokal · {self._active_profile_display} ({tier_lbl} · {mode_lbl}, {state_lbl})"
        )
        if not self._is_loading and not self._error_message:
            self.set_status(self._idle_status_text, level="ok" if loaded else "info")

    def pending_image_paths(self) -> list[str]:
        return list(self._pending_image_paths)

    def attach_image_path(self, path: str) -> None:
        p = Path(path)
        if not p.is_file():
            return
        s = str(p)
        if s not in self._pending_image_paths:
            self._pending_image_paths = (self._pending_image_paths + [s])[-2:]
        self._refresh_attached_images_bar()

    def clear_pending_images(self) -> None:
        self._pending_image_paths.clear()
        self._refresh_attached_images_bar()

    def consume_pending_images(self) -> list[str]:
        imgs = list(self._pending_image_paths)
        self._pending_image_paths.clear()
        self._refresh_attached_images_bar()
        return imgs

    def _on_pick_image_clicked(self) -> None:
        if not self._vision_available:
            self.set_error(
                f"Mode Vision tidak aktif pada '{self._active_profile_display}' (Text-Only). "
                "Klik tombol Model untuk beralih ke Gemma Vision atau Qwen3.5-4B."
            )
            return
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            f"Lampirkan Gambar untuk {self._active_profile_display}",
            "",
            "Images (*.png *.jpg *.jpeg *.webp *.bmp)",
        )
        for p in paths[:2]:
            self.attach_image_path(p)

    def _refresh_attached_images_bar(self) -> None:
        if not hasattr(self, "_attached_images_frame"):
            return
        if not self._pending_image_paths:
            self._attached_images_frame.setVisible(False)
            self._attached_images_label.setText("")
            return
        names = ", ".join(Path(p).name for p in self._pending_image_paths)
        self._attached_images_label.setText(f"Lampiran Vision ({len(self._pending_image_paths)}): {names}")
        self._attached_images_frame.setVisible(True)

    @property
    def error_message(self) -> Optional[str]:
        """Return the active error banner text, or None if no error is shown."""
        return self._error_message

    @property
    def status_text(self) -> str:
        """Return the current status bar text."""
        return self._status_text

    @property
    def message_count(self) -> int:
        """Return the number of rendered conversation bubbles (excluding welcome card)."""
        return len(self._thread.rows)

    @property
    def input_enabled(self) -> bool:
        """Return True when the composer input and send button are active."""
        return self._input_field.isEnabled() and self._send_button.isEnabled()

    def get_history(self) -> list[dict[str, str]]:
        """Return a shallow copy of the in-memory history with the current speaker."""
        return [dict(item) for item in self._thread.history]

    def _build_ui(self) -> None:
        root_layout = QVBoxLayout(self)
        root_layout.setContentsMargins(14, 10, 14, 12)
        root_layout.setSpacing(9)

        # Who CASSANDRA is talking to. Hidden until a conversation has started.
        self._speaker_row = QWidget(self)
        speaker_layout = QHBoxLayout(self._speaker_row)
        speaker_layout.setContentsMargins(2, 0, 0, 0)
        speaker_layout.setSpacing(8)
        self._speaker_badge = SpeakerBadge(26, self._speaker_row)
        speaker_layout.addWidget(self._speaker_badge)
        self._speaker_name = QLabel("", self._speaker_row)
        self._speaker_name.setObjectName("speakerName")
        speaker_layout.addWidget(self._speaker_name)
        self._speaker_note = QLabel("", self._speaker_row)
        self._speaker_note.setObjectName("speakerNote")
        speaker_layout.addWidget(self._speaker_note, 1)
        self._confirm_owner_button = QPushButton("", self._speaker_row)
        self._confirm_owner_button.setObjectName("confirmOwnerButton")
        self._confirm_owner_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._confirm_owner_button.setToolTip(
            "Untuk pemilik perangkat: lanjutkan obrolanmu dan buka kembali semua menu"
        )
        self._confirm_owner_button.clicked.connect(self.owner_confirm_requested.emit)
        self._confirm_owner_button.setVisible(False)
        speaker_layout.addWidget(self._confirm_owner_button)
        self._speaker_row.setVisible(False)
        root_layout.addWidget(self._speaker_row)

        # Non-clinical boundary banner (kept separate from user preferences)
        notice_frame = QFrame(self)
        notice_frame.setObjectName("noticeBanner")
        notice_layout = QHBoxLayout(notice_frame)
        notice_layout.setContentsMargins(10, 6, 10, 6)
        notice_label = QLabel(self._non_clinical_notice, notice_frame)
        notice_label.setObjectName("noticeLabel")
        notice_label.setWordWrap(True)
        notice_layout.addWidget(notice_label)
        root_layout.addWidget(notice_frame)

        # Status & loading row
        status_row = QFrame(self)
        status_row.setObjectName("statusBar")
        status_layout = QVBoxLayout(status_row)
        status_layout.setContentsMargins(10, 6, 10, 6)
        status_layout.setSpacing(5)

        status_header = QHBoxLayout()
        status_header.setContentsMargins(0, 0, 0, 0)
        status_header.setSpacing(8)

        self._status_dot = QLabel(status_row)
        self._status_dot.setObjectName("statusDot")
        self._status_dot.setFixedSize(8, 8)
        status_header.addWidget(self._status_dot)

        self._status_label = QLabel(self._status_text, status_row)
        self._status_label.setObjectName("statusLabel")
        status_header.addWidget(self._status_label, 1)

        self._vision_badge = QLabel("Vision: ON", status_row)
        self._vision_badge.setObjectName("visionOnBadge")
        self._vision_badge.setToolTip("Status kemampuan Vision profil model aktif")
        self._vision_badge.setVisible(False)
        status_header.addWidget(self._vision_badge)

        self._external_web_badge = QLabel("Web Exa: AKTIF", status_row)
        self._external_web_badge.setObjectName("externalWebBadge")
        self._external_web_badge.setToolTip(
            "Pencarian Web Eksternal (Exa) aktif atas izin pemilik. Query disanitasi tanpa memori personal."
        )
        self._external_web_badge.setVisible(False)
        status_header.addWidget(self._external_web_badge)

        self._model_switch_btn = QPushButton("Model", status_row)
        self._model_switch_btn.setObjectName("footerActionButton")
        self._model_switch_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._model_switch_btn.setToolTip(
            "Buka pemilih model lokal (Qwen3.5-4B Production / Gemma 4 E4B Experimental) & status RAM/VRAM"
        )
        self._model_switch_btn.clicked.connect(self.monitoring_requested.emit)
        status_header.addWidget(self._model_switch_btn)

        status_layout.addLayout(status_header)

        self._loading_bar = QProgressBar(status_row)
        self._loading_bar.setObjectName("loadingBar")
        self._loading_bar.setRange(0, 0)  # indeterminate
        self._loading_bar.setTextVisible(False)
        self._loading_bar.setFixedHeight(3)
        self._loading_bar.setVisible(False)
        status_layout.addWidget(self._loading_bar)

        root_layout.addWidget(status_row)

        # Experimental / low-memory runtime warning banner (hidden until active)
        self._runtime_notice_frame = QFrame(self)
        self._runtime_notice_frame.setObjectName("runtimeWarningBanner")
        self._runtime_notice_frame.setVisible(False)
        rt_notice_layout = QHBoxLayout(self._runtime_notice_frame)
        rt_notice_layout.setContentsMargins(10, 6, 10, 6)
        self._runtime_notice_label = QLabel("", self._runtime_notice_frame)
        self._runtime_notice_label.setObjectName("runtimeWarningLabel")
        self._runtime_notice_label.setWordWrap(True)
        rt_notice_layout.addWidget(self._runtime_notice_label, 1)
        root_layout.addWidget(self._runtime_notice_frame)

        # Error banner (hidden by default)
        self._error_frame = QFrame(self)
        self._error_frame.setObjectName("errorBanner")
        self._error_frame.setVisible(False)
        error_layout = QHBoxLayout(self._error_frame)
        error_layout.setContentsMargins(10, 8, 8, 8)
        error_layout.setSpacing(8)

        self._error_label = QLabel("", self._error_frame)
        self._error_label.setObjectName("errorLabel")
        self._error_label.setWordWrap(True)
        error_layout.addWidget(self._error_label, 1)

        self._error_dismiss_btn = QPushButton("Tutup", self._error_frame)
        self._error_dismiss_btn.setObjectName("errorDismissButton")
        self._error_dismiss_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._error_dismiss_btn.clicked.connect(lambda: self.set_error(None))
        error_layout.addWidget(self._error_dismiss_btn)

        root_layout.addWidget(self._error_frame)

        # Scrollable conversation viewport
        self._scroll_area = QScrollArea(self)
        self._scroll_area.setObjectName("messageScrollArea")
        self._scroll_area.setWidgetResizable(True)
        self._scroll_area.setFrameShape(QFrame.Shape.NoFrame)
        self._scroll_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )

        self._messages_container = QWidget()
        self._messages_container.setObjectName("messagesContainer")
        self._messages_layout = QVBoxLayout(self._messages_container)
        self._messages_layout.setContentsMargins(2, 4, 2, 4)
        self._messages_layout.setSpacing(9)

        # Indonesian welcome card
        welcome_card = self._welcome_card = QFrame(self._messages_container)
        welcome_card.setObjectName("welcomeCard")
        welcome_layout = QVBoxLayout(welcome_card)
        welcome_layout.setContentsMargins(13, 12, 13, 12)
        welcome_layout.setSpacing(5)

        welcome_title = QLabel("CASSANDRA", welcome_card)
        welcome_title.setObjectName("welcomeTitle")
        welcome_layout.addWidget(welcome_title)

        welcome_tagline = QLabel(self._tagline, welcome_card)
        welcome_tagline.setObjectName("welcomeTagline")
        welcome_tagline.setWordWrap(True)
        welcome_layout.addWidget(welcome_tagline)

        self._welcome_body = QLabel(self._thread.welcome, welcome_card)
        self._welcome_body.setObjectName("welcomeBody")
        self._welcome_body.setWordWrap(True)
        welcome_layout.addWidget(self._welcome_body)

        self._messages_layout.addWidget(welcome_card)
        self._messages_layout.addStretch(1)

        self._scroll_area.setWidget(self._messages_container)
        root_layout.addWidget(self._scroll_area, 1)

        # Discreet memory-saved notice (hidden until automatic memory stores an item)
        self._memory_notice_frame = QFrame(self)
        self._memory_notice_frame.setObjectName("memoryNoticeBar")
        self._memory_notice_frame.setVisible(False)
        mem_notice_layout = QHBoxLayout(self._memory_notice_frame)
        mem_notice_layout.setContentsMargins(9, 4, 9, 4)
        mem_notice_layout.setSpacing(6)
        self._memory_notice_label = QLabel("", self._memory_notice_frame)
        self._memory_notice_label.setObjectName("memoryNoticeLabel")
        self._memory_notice_label.setWordWrap(True)
        mem_notice_layout.addWidget(self._memory_notice_label, 1)
        mem_manage_btn = QPushButton("Kelola", self._memory_notice_frame)
        mem_manage_btn.setObjectName("footerActionButton")
        mem_manage_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        mem_manage_btn.clicked.connect(self.memory_requested.emit)
        mem_notice_layout.addWidget(mem_manage_btn)
        root_layout.addWidget(self._memory_notice_frame)

        # Attached image preview bar (hidden until user attaches an image for Qwen3.5-4B Vision)
        self._attached_images_frame = QFrame(self)
        self._attached_images_frame.setObjectName("memoryNoticeBar")
        self._attached_images_frame.setVisible(False)
        att_layout = QHBoxLayout(self._attached_images_frame)
        att_layout.setContentsMargins(9, 4, 9, 4)
        att_layout.setSpacing(6)
        self._attached_images_label = QLabel("", self._attached_images_frame)
        self._attached_images_label.setObjectName("memoryNoticeLabel")
        self._attached_images_label.setWordWrap(True)
        att_layout.addWidget(self._attached_images_label, 1)
        clear_att_btn = QPushButton("Hapus", self._attached_images_frame)
        clear_att_btn.setObjectName("footerActionButton")
        clear_att_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        clear_att_btn.clicked.connect(self.clear_pending_images)
        att_layout.addWidget(clear_att_btn)
        root_layout.addWidget(self._attached_images_frame)

        # Active local chat composer (Enter = send, Shift+Enter = newline)
        composer_frame = QFrame(self)
        composer_frame.setObjectName("composerFrame")
        composer_layout = QHBoxLayout(composer_frame)
        composer_layout.setContentsMargins(8, 6, 8, 6)
        composer_layout.setSpacing(6)

        self._attach_image_button = QPushButton("+Img", composer_frame)
        self._attach_image_button.setObjectName("footerActionButton")
        self._attach_image_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._attach_image_button.setToolTip("Lampirkan gambar lokal untuk dianalisis Qwen3.5-4B Vision")
        self._attach_image_button.clicked.connect(self._on_pick_image_clicked)
        composer_layout.addWidget(
            self._attach_image_button, 0, Qt.AlignmentFlag.AlignBottom
        )

        self._input_field = _ChatInput(composer_frame)
        self._input_field.setToolTip("Enter untuk kirim · Shift+Enter untuk baris baru")
        self._input_field.submit_requested.connect(self.submit_current_input)
        composer_layout.addWidget(self._input_field, 1)

        self._send_button = QPushButton("Kirim", composer_frame)
        self._send_button.setObjectName("sendButton")
        self._send_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._send_button.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self._send_button.setToolTip("Kirim pesan (Enter)")
        self._send_button.clicked.connect(self.submit_current_input)
        composer_layout.addWidget(
            self._send_button, 0, Qt.AlignmentFlag.AlignBottom
        )

        root_layout.addWidget(composer_frame)

        # Minimal footer metadata & explicit feedback review trigger
        footer_row = QHBoxLayout()
        footer_row.setContentsMargins(2, 0, 2, 0)
        footer_row.setSpacing(6)
        self._footer_meta = QLabel(
            "Lokal · Qwen3.5-4B Q4_K_M (llama.cpp)",
            self,
        )
        self._footer_meta.setObjectName("footerMeta")
        footer_row.addWidget(self._footer_meta, 1)

        self._memory_button = QPushButton("Memori", self)
        self._memory_button.setObjectName("footerActionButton")
        self._memory_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._memory_button.setToolTip(
            "Kelola memori pribadi lokal, jeda/lanjutkan penyimpanan otomatis, dan ekspor"
        )
        self._memory_button.clicked.connect(self.memory_requested.emit)
        footer_row.addWidget(self._memory_button)

        self._knowledge_button = QPushButton("RAG", self)
        self._knowledge_button.setObjectName("footerActionButton")
        self._knowledge_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._knowledge_button.setToolTip(
            "Kelola basis pengetahuan lokal (PDF/DOCX/Gambar/Video) dan pencarian web Exa (opt-in)"
        )
        self._knowledge_button.clicked.connect(self.knowledge_requested.emit)
        footer_row.addWidget(self._knowledge_button)

        self._monitoring_button = QPushButton("Monitoring", self)
        self._monitoring_button.setObjectName("footerActionButton")
        self._monitoring_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._monitoring_button.setToolTip(
            "Buka Model Monitoring, status VRAM/RAM, ganti model, dan ekspor metadata"
        )
        self._monitoring_button.clicked.connect(self.monitoring_requested.emit)
        footer_row.addWidget(self._monitoring_button)

        self._review_feedback_button = QPushButton("Feedback & Ekspor", self)
        self._review_feedback_button.setObjectName("footerActionButton")
        self._review_feedback_button.setCursor(Qt.CursorShape.PointingHandCursor)
        self._review_feedback_button.setToolTip(
            "Tinjau feedback tersimpan, preferensi eksplisit, dan ekspor JSONL lokal"
        )
        self._review_feedback_button.clicked.connect(
            self.review_feedback_requested.emit
        )
        footer_row.addWidget(self._review_feedback_button)
        root_layout.addLayout(footer_row)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QWidget#chatPanel {
                background: transparent;
            }
            QLabel#speakerName {
                color: #F1F5F9;
                font-size: 13px;
                font-weight: 600;
            }
            QLabel#speakerNote {
                color: #94A3B8;
                font-size: 11px;
            }
            QPushButton#confirmOwnerButton {
                background-color: rgba(30, 41, 59, 0.72);
                color: #E2E8F0;
                border: 1px solid rgba(100, 116, 139, 0.45);
                border-radius: 8px;
                padding: 4px 10px;
                font-size: 11px;
                font-weight: 500;
            }
            QPushButton#confirmOwnerButton:hover {
                background-color: rgba(51, 65, 85, 0.90);
            }
            QPushButton#confirmOwnerButton:pressed {
                background-color: rgba(15, 23, 42, 0.95);
            }
            QPushButton#confirmOwnerButton:focus {
                border: 2px solid #7DD3FC;
            }
            QPushButton#footerActionButton:disabled {
                background-color: rgba(30, 41, 59, 0.40);
                color: #64748B;
                border: 1px solid rgba(71, 85, 105, 0.30);
            }
            QFrame#noticeBanner {
                background-color: rgba(30, 41, 59, 0.72);
                border: 1px solid rgba(100, 116, 139, 0.25);
                border-radius: 10px;
            }
            QLabel#noticeLabel {
                color: #94A3B8;
                font-size: 10.5px;
                line-height: 1.35;
            }
            QFrame#statusBar {
                background-color: rgba(15, 23, 42, 0.75);
                border: 1px solid rgba(71, 85, 105, 0.30);
                border-radius: 10px;
            }
            QLabel#statusDot {
                background-color: #38BDF8;
                border-radius: 4px;
            }
            QLabel#statusLabel {
                color: #CBD5E1;
                font-size: 11px;
                font-weight: 500;
            }
            QLabel#externalWebBadge {
                background-color: rgba(14, 165, 233, 0.22);
                color: #7DD3FC;
                border: 1px solid rgba(56, 189, 248, 0.45);
                border-radius: 6px;
                padding: 1px 6px;
                font-size: 9.5px;
                font-weight: 600;
            }
            QLabel#visionOnBadge {
                background-color: rgba(16, 185, 129, 0.18);
                color: #6EE7B7;
                border: 1px solid rgba(52, 211, 153, 0.40);
                border-radius: 6px;
                padding: 1px 6px;
                font-size: 9.5px;
                font-weight: 600;
            }
            QLabel#visionOffBadge {
                background-color: rgba(71, 85, 105, 0.35);
                color: #CBD5E1;
                border: 1px solid rgba(100, 116, 139, 0.42);
                border-radius: 6px;
                padding: 1px 6px;
                font-size: 9.5px;
                font-weight: 600;
            }
            QFrame#runtimeWarningBanner {
                background-color: rgba(120, 53, 15, 0.38);
                border: 1px solid rgba(251, 191, 36, 0.46);
                border-radius: 8px;
            }
            QLabel#runtimeWarningLabel {
                color: #FDE68A;
                font-size: 10px;
                line-height: 1.3;
            }
            QProgressBar#loadingBar {
                background-color: rgba(51, 65, 85, 0.7);
                border: none;
                border-radius: 1px;
            }
            QProgressBar#loadingBar::chunk {
                background-color: #38BDF8;
                border-radius: 1px;
            }
            QFrame#errorBanner {
                background-color: rgba(127, 29, 29, 0.45);
                border: 1px solid rgba(248, 113, 113, 0.45);
                border-radius: 10px;
            }
            QLabel#errorLabel {
                color: #FECACA;
                font-size: 11px;
            }
            QPushButton#errorDismissButton {
                background-color: rgba(248, 113, 113, 0.20);
                color: #FEE2E2;
                border: 1px solid rgba(248, 113, 113, 0.35);
                border-radius: 6px;
                padding: 3px 8px;
                font-size: 11px;
            }
            QPushButton#errorDismissButton:hover {
                background-color: rgba(248, 113, 113, 0.35);
            }
            QScrollArea#messageScrollArea, QWidget#messagesContainer {
                background: transparent;
            }
            QScrollBar:vertical {
                background: transparent;
                width: 6px;
                margin: 2px 0px;
            }
            QScrollBar::handle:vertical {
                background: rgba(148, 163, 184, 0.28);
                border-radius: 3px;
                min-height: 24px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
                height: 0px;
            }
            QFrame#welcomeCard {
                background-color: rgba(30, 41, 59, 0.58);
                border: 1px solid rgba(125, 211, 252, 0.16);
                border-radius: 14px;
            }
            QLabel#welcomeTitle {
                color: #F1F5F9;
                font-size: 13px;
                font-weight: 600;
            }
            QLabel#welcomeTagline {
                color: #7DD3FC;
                font-size: 11px;
                font-weight: 500;
            }
            QLabel#welcomeBody {
                color: #CBD5E1;
                font-size: 12px;
                line-height: 1.45;
            }
            QFrame#assistantBubble {
                background-color: rgba(30, 41, 59, 0.78);
                border: 1px solid rgba(148, 163, 184, 0.20);
                border-radius: 12px;
            }
            QFrame#userBubble {
                background-color: rgba(14, 116, 144, 0.32);
                border: 1px solid rgba(56, 189, 248, 0.35);
                border-radius: 12px;
            }
            QLabel#assistantSender {
                color: #7DD3FC;
                font-size: 10.5px;
                font-weight: 600;
            }
            QLabel#userSender {
                color: #BAE6FD;
                font-size: 10.5px;
                font-weight: 600;
            }
            QLabel#messageBody {
                color: #E2E8F0;
                font-size: 12px;
                line-height: 1.42;
            }
            QLabel#messageMeta {
                color: #64748B;
                font-size: 9.5px;
            }
            QFrame#composerFrame {
                background-color: rgba(15, 23, 42, 0.90);
                border: 1px solid rgba(71, 85, 105, 0.45);
                border-radius: 12px;
            }
            QPlainTextEdit#composerInput {
                background: transparent;
                border: none;
                color: #F1F5F9;
                font-size: 12px;
                padding: 4px 2px;
                selection-background-color: rgba(56, 189, 248, 0.35);
            }
            QPlainTextEdit#composerInput:disabled {
                color: #64748B;
            }
            QPushButton#sendButton {
                background-color: rgba(14, 165, 233, 0.26);
                color: #E0F2FE;
                border: 1px solid rgba(56, 189, 248, 0.48);
                border-radius: 8px;
                padding: 6px 13px;
                font-size: 12px;
                font-weight: 600;
            }
            QPushButton#sendButton:hover {
                background-color: rgba(14, 165, 233, 0.42);
            }
            QPushButton#sendButton:disabled {
                background-color: rgba(51, 65, 85, 0.50);
                color: #64748B;
                border: 1px solid rgba(71, 85, 105, 0.30);
            }
            QLabel#footerMeta {
                color: #64748B;
                font-size: 10px;
            }
            QPushButton#footerActionButton {
                background-color: rgba(30, 41, 59, 0.72);
                color: #7DD3FC;
                border: 1px solid rgba(56, 189, 248, 0.30);
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 10px;
                font-weight: 500;
            }
            QPushButton#footerActionButton:hover {
                background-color: rgba(14, 165, 233, 0.25);
            }
            QPushButton#feedbackActionButton {
                background-color: rgba(15, 23, 42, 0.65);
                color: #94A3B8;
                border: 1px solid rgba(71, 85, 105, 0.42);
                border-radius: 6px;
                padding: 2px 7px;
                font-size: 10px;
            }
            QPushButton#feedbackActionButton:hover {
                background-color: rgba(56, 189, 248, 0.18);
                color: #E0F2FE;
                border: 1px solid rgba(56, 189, 248, 0.42);
            }
            QLabel#feedbackBadge {
                color: #34D399;
                font-size: 10px;
                font-weight: 500;
            }
            QFrame#memoryNoticeBar {
                background-color: rgba(15, 23, 42, 0.78);
                border: 1px solid rgba(52, 211, 153, 0.30);
                border-radius: 8px;
            }
            QLabel#memoryNoticeLabel {
                color: #A7F3D0;
                font-size: 10.5px;
            }
            """
        )

    def set_status(self, text: str, level: str = "info") -> None:
        """Update status text and indicator dot color."""
        color_map = {
            "info": "#38BDF8",
            "loading": "#FBBF24",
            "ok": "#34D399",
            "error": "#F87171",
        }
        dot_color = color_map.get(level, "#38BDF8")
        self._status_text = text
        self._status_label.setText(text)
        self._status_dot.setStyleSheet(
            f"background-color: {dot_color}; border-radius: 4px;"
        )

    def set_model_loaded(self, loaded: bool, detail: Optional[str] = None) -> None:
        """Update idle status and footer when local model is loaded or unloaded."""
        self._model_loaded = bool(loaded)
        if loaded:
            self._idle_status_text = detail or "Siap · Qwen3.5-4B Q4_K_M aktif (llama.cpp CUDA)"
            self._footer_meta.setText(
                "Lokal · Qwen3.5-4B Q4_K_M aktif (llama.cpp) · Enter kirim, Shift+Enter baris baru"
            )
            if not self._is_loading and not self._error_message:
                self.set_status(self._idle_status_text, level="ok")
        else:
            self._idle_status_text = detail or DEFAULT_IDLE_STATUS_ID
            self._footer_meta.setText(
                "Lokal · Qwen3.5-4B Q4_K_M belum dimuat · Enter kirim, Shift+Enter baris baru"
            )
            if not self._is_loading and not self._error_message:
                self.set_status(self._idle_status_text, level="info")

    def set_loading(
        self, is_loading: bool, message: str = "CASSANDRA sedang berpikir..."
    ) -> None:
        """Toggle the non-blocking loading indicator and gate input controls."""
        self._is_loading = bool(is_loading)
        self._loading_bar.setVisible(self._is_loading)
        self._refresh_input_enabled()

        if self._is_loading:
            self.set_status(message, level="loading")
        else:
            level = "ok" if self._model_loaded else "info"
            self.set_status(self._idle_status_text, level=level)
            if self._startup_ready:
                self._input_field.setFocus()
        logger.debug("ChatPanel loading state changed: %s", self._is_loading)

    def set_error(self, message: Optional[str]) -> None:
        """Display or clear a user-visible error banner."""
        cleaned = message.strip() if message else None
        self._error_message = cleaned
        if cleaned:
            self._error_label.setText(cleaned)
            self._error_frame.setVisible(True)
            self.set_status("Terjadi kendala", level="error")
            logger.warning("ChatPanel error banner displayed.")
        else:
            self._error_label.setText("")
            self._error_frame.setVisible(False)
            if not self._is_loading:
                level = "ok" if self._model_loaded else "info"
                self.set_status(self._idle_status_text, level=level)

    def _scroll_to_bottom(self) -> None:
        # Wrapped labels make the container taller than its content, so its maximum would
        # scroll past the newest message. Align with that message instead, after pending
        # layout requests have given it its final height.
        QApplication.sendPostedEvents(None, QEvent.Type.LayoutRequest)
        # Rows of other conversations stay in the layout, hidden
        newest = self._thread.rows[-1] if self._thread.rows else self._welcome_card
        bottom = newest.geometry().bottom() + self._messages_layout.contentsMargins().bottom()
        scrollbar = self._scroll_area.verticalScrollBar()
        scrollbar.setValue(min(scrollbar.maximum(), bottom - self._scroll_area.viewport().height() + 1))

    @property
    def assistant_turn_ids(self) -> list[str]:
        """Return ordered turn IDs of rendered assistant bubbles with feedback controls."""
        return list(self._thread.turn_ids)

    def get_turn_feedback_buttons(self, turn_id: str) -> dict[str, QPushButton]:
        """Return the feedback buttons bound to a specific assistant bubble."""
        return dict(self._turn_feedback_buttons.get(turn_id, {}))

    def get_turn_feedback_badge_text(self, turn_id: str) -> str:
        """Return the feedback badge text shown on a specific assistant bubble."""
        lbl = self._turn_feedback_badges.get(turn_id)
        return lbl.text() if lbl is not None else ""

    def get_turn_metadata(self, turn_id: str) -> dict[str, Optional[str]]:
        """Return request_id, model_id, and rendered text associated with an assistant turn."""
        return dict(
            self._turn_metadata.get(
                turn_id,
                {
                    "request_id": None,
                    "model_id": None,
                    "user_message": None,
                    "assistant_response": None,
                },
            )
        )

    def get_turn_by_request_id(self, request_id: str) -> Optional[dict[str, Optional[str]]]:
        """Look up rendered assistant turn metadata by exact request_id."""
        target = (request_id or "").strip()
        if not target:
            return None
        for turn_id, meta in self._turn_metadata.items():
            if meta.get("request_id") == target:
                return {"turn_id": turn_id, **meta}
        return None

    def set_turn_feedback_badge(self, turn_id: str, text: str) -> None:
        """Display an inline feedback status note on a specific assistant bubble."""
        lbl = self._turn_feedback_badges.get(turn_id)
        if lbl is not None:
            lbl.setText(text)
            lbl.setVisible(bool(text.strip()))

    def _latest_user_message(self) -> str:
        for entry in reversed(self._thread.history):
            if entry.get("role") == "user":
                return str(entry.get("content", "")).strip()
        return ""

    def _append_bubble(
        self,
        sender: str,
        text: str,
        is_user: bool,
        meta_text: Optional[str] = None,
        *,
        paired_user_message: Optional[str] = None,
        show_feedback_controls: bool = False,
    ) -> Optional[str]:
        row_widget = QWidget(self._messages_container)
        row_layout = QHBoxLayout(row_widget)
        row_layout.setContentsMargins(0, 0, 0, 0)
        row_layout.setSpacing(0)

        card = QFrame(row_widget)
        card.setObjectName("userBubble" if is_user else "assistantBubble")
        card.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Minimum
        )

        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(11, 9, 11, 9)
        card_layout.setSpacing(4)

        sender_label = QLabel(sender, card)
        sender_label.setObjectName("userSender" if is_user else "assistantSender")
        card_layout.addWidget(sender_label)

        body_label = QLabel(text, card)
        body_label.setObjectName("messageBody")
        body_label.setTextFormat(Qt.TextFormat.PlainText)
        body_label.setWordWrap(True)
        body_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        card_layout.addWidget(body_label)

        if meta_text:
            meta_label = QLabel(meta_text, card)
            meta_label.setObjectName("messageMeta")
            card_layout.addWidget(meta_label)

        turn_id: Optional[str] = None
        if not is_user and show_feedback_controls:
            turn_id = str(uuid.uuid4())
            bound_user_msg = (
                paired_user_message.strip()
                if paired_user_message is not None and paired_user_message.strip()
                else self._latest_user_message()
            )
            bound_asst_msg = text

            fb_row_1 = QHBoxLayout()
            fb_row_1.setContentsMargins(0, 4, 0, 0)
            fb_row_1.setSpacing(4)

            btn_helpful = QPushButton("Membantu", card)
            btn_helpful.setObjectName("feedbackActionButton")
            btn_helpful.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_helpful.setToolTip(
                "Simpan penilaian positif secara lokal (tidak langsung diekspor)"
            )
            btn_helpful.clicked.connect(
                lambda _checked=False, tid=turn_id, u=bound_user_msg, a=bound_asst_msg: (
                    self.helpful_feedback_requested.emit(tid, u, a)
                )
            )
            fb_row_1.addWidget(btn_helpful)

            btn_not_helpful = QPushButton("Kurang membantu", card)
            btn_not_helpful.setObjectName("feedbackActionButton")
            btn_not_helpful.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_not_helpful.setToolTip(
                "Catat penilaian negatif lokal (tidak menjadi target SFT otomatis)"
            )
            btn_not_helpful.clicked.connect(
                lambda _checked=False, tid=turn_id, u=bound_user_msg, a=bound_asst_msg: (
                    self.not_helpful_feedback_requested.emit(tid, u, a)
                )
            )
            fb_row_1.addWidget(btn_not_helpful)
            fb_row_1.addStretch(1)
            card_layout.addLayout(fb_row_1)

            fb_row_2 = QHBoxLayout()
            fb_row_2.setContentsMargins(0, 0, 0, 0)
            fb_row_2.setSpacing(4)

            btn_correct = QPushButton("Koreksi", card)
            btn_correct.setObjectName("feedbackActionButton")
            btn_correct.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_correct.setToolTip(
                "Tulis jawaban pengganti yang kamu harapkan (tersimpan lokal)"
            )
            btn_correct.clicked.connect(
                lambda _checked=False, tid=turn_id, u=bound_user_msg, a=bound_asst_msg: (
                    self.correction_feedback_requested.emit(tid, u, a)
                )
            )
            fb_row_2.addWidget(btn_correct)

            btn_save = QPushButton("Simpan contoh belajar", card)
            btn_save.setObjectName("feedbackActionButton")
            btn_save.setCursor(Qt.CursorShape.PointingHandCursor)
            btn_save.setToolTip(
                "Tandai interaksi ini sebagai kandidat contoh pelatihan (wajib tinjau & izin)"
            )
            btn_save.clicked.connect(
                lambda _checked=False, tid=turn_id, u=bound_user_msg, a=bound_asst_msg: (
                    self.save_learning_example_requested.emit(tid, u, a)
                )
            )
            fb_row_2.addWidget(btn_save)
            fb_row_2.addStretch(1)
            card_layout.addLayout(fb_row_2)

            badge = QLabel("", card)
            badge.setObjectName("feedbackBadge")
            badge.setWordWrap(True)
            badge.setVisible(False)
            card_layout.addWidget(badge)

            self._thread.turn_ids.append(turn_id)
            self._turn_feedback_badges[turn_id] = badge
            self._turn_feedback_buttons[turn_id] = {
                "helpful": btn_helpful,
                "not_helpful": btn_not_helpful,
                "correct": btn_correct,
                "save_learning_example": btn_save,
            }

        if is_user:
            row_layout.addSpacing(34)
            row_layout.addWidget(card, 1)
        else:
            row_layout.addWidget(card, 1)
            row_layout.addSpacing(22)

        insert_index = max(0, self._messages_layout.count() - 1)
        self._messages_layout.insertWidget(insert_index, row_widget)
        self._thread.rows.append(row_widget)

        # Scroll smoothly after layout geometry updates
        QTimer.singleShot(0, self._scroll_to_bottom)
        return turn_id

    def add_message(self, sender: str, text: str) -> None:
        """Append a styled message bubble (preserves Milestone 1 public API)."""
        is_user = sender.strip().lower() in ("kamu", "user", "pengguna")
        self._append_bubble(sender=sender, text=text, is_user=is_user)

    def add_user_message(self, text: str) -> None:
        """Append a user bubble to the viewport."""
        self._append_bubble(sender="Kamu", text=text, is_user=True)

    def add_assistant_message(
        self,
        text: str,
        meta_text: Optional[str] = None,
        *,
        user_message: Optional[str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> Optional[str]:
        """Append an assistant bubble with explicit feedback controls and provenance."""
        paired_user = (
            user_message.strip()
            if user_message is not None and user_message.strip()
            else self._latest_user_message()
        )
        self._thread.history.append({"role": "assistant", "content": text})
        turn_id = self._append_bubble(
            sender="CASSANDRA",
            text=text,
            is_user=False,
            meta_text=meta_text,
            paired_user_message=paired_user,
            show_feedback_controls=self._keeps_records,
        )
        self._thread.last_exchange.append(self._thread.rows[-1])
        if turn_id is not None:
            self._turn_metadata[turn_id] = {
                "request_id": (request_id or "").strip() or None,
                "model_id": (model_id or "").strip() or None,
                "user_message": paired_user or None,
                "assistant_response": text,
            }
        return turn_id

    def rollback_last_unanswered_user_turn(self) -> None:
        """Remove the last user entry from context history if generation failed."""
        history = self._thread.history
        if history and history[-1].get("role") == "user":
            history.pop()

    # ------------------------------------------------------------------
    # One conversation per person (M5.6)
    # ------------------------------------------------------------------

    @property
    def speaker_text(self) -> str:
        """Name and note currently shown, or an empty string before a conversation starts."""
        if self._speaker_row.isHidden():
            return ""
        return " · ".join(
            part for part in (self._speaker_name.text(), self._speaker_note.text()) if part
        )

    @property
    def confirm_owner_button(self) -> QPushButton:
        return self._confirm_owner_button

    def show_speaker(self, view: SpeakerView) -> None:
        """Show who is talking and offer only what this person may use."""
        self._speaker_badge.set_identity(view.name, is_stored=view.is_stored)
        self._speaker_name.setText(view.name or "Belum dikenal")
        self._speaker_note.setText(view.note)
        self._confirm_owner_button.setText(view.confirm_owner_label)
        self._confirm_owner_button.setVisible(bool(view.confirm_owner_label))
        self._speaker_row.setVisible(True)
        self._keeps_records = view.is_stored
        self._memory_button.setEnabled(view.may_open_memory)
        self._review_feedback_button.setEnabled(view.may_open_memory)
        self._monitoring_button.setEnabled(view.may_administer)
        if hasattr(self, "_model_switch_btn"):
            self._model_switch_btn.setEnabled(view.may_administer)
        if hasattr(self, "_knowledge_button"):
            self._knowledge_button.setEnabled(view.may_administer)

    def switch_thread(
        self,
        key: str,
        *,
        is_owner: bool = False,
        carry_waiting: bool = False,
        merge: bool = False,
        forget: bool = False,
    ) -> None:
        """Show the conversation with another person and take the current one off screen.

        ``carry_waiting`` brings along the message that waited until its author was known.
        ``merge`` brings everything, for somebody who was already talking under another key.
        ``forget`` drops the current conversation instead of keeping it for later.
        """
        previous = self._thread
        if key == self._thread_key:
            return
        target = self._threads.get(key)
        if target is None:
            target = _Thread(self._default_welcome_message if is_owner else OTHER_SPEAKER_WELCOME_ID)
            self._threads[key] = target

        moved: list[QWidget] = []
        if merge:
            moved = list(previous.rows)
            target.history += previous.history
            target.turn_ids += previous.turn_ids
            target.local_rows = previous.local_rows
            previous.turn_ids = []
        elif carry_waiting and previous.waiting_from is not None:
            moved = previous.local_rows[previous.waiting_from :]
            target.local_rows = list(moved)
        for row in previous.rows:
            row.setVisible(False)
        previous.rows = [row for row in previous.rows if row not in moved]
        previous.local_rows, previous.waiting_from = [], None
        for row in moved:  # to the end, after what this person said earlier
            self._messages_layout.removeWidget(row)
            self._messages_layout.insertWidget(self._messages_layout.count() - 1, row)
        target.rows += moved

        previous_key, self._thread_key, self._thread = self._thread_key, key, target
        for row in target.rows:
            row.setVisible(True)
        if merge or forget:
            self._drop_thread(previous_key)
        self._welcome_body.setText(target.welcome)
        self.show_memory_saved_notice(0)
        self.set_error(None)
        QTimer.singleShot(0, self._scroll_to_bottom)

    def keep_threads(self, keys: set[str]) -> None:
        """Forget conversations of everybody else, for example after somebody was removed."""
        for key in set(self._threads) - keys - {self._thread_key}:
            self._drop_thread(key)

    def restart_thread(self) -> None:
        """Forget the current conversation and continue with an empty one."""
        key, welcome = self._thread_key, self._thread.welcome
        self._drop_thread(key)
        self._thread = self._threads[key] = _Thread(welcome)
        self.show_memory_saved_notice(0)
        self.set_error(None)

    def _drop_thread(self, key: str) -> None:
        thread = self._threads.pop(key)
        for row in thread.rows:
            self._messages_layout.removeWidget(row)
            row.hide()
            row.deleteLater()
        for turn_id in thread.turn_ids:
            for by_turn in (
                self._turn_feedback_badges, self._turn_feedback_buttons, self._turn_metadata,
            ):
                by_turn.pop(turn_id, None)

    def take_last_exchange(self, key: str) -> Optional[tuple[str, str]]:
        """Move the last question and answer from another conversation into this one.

        Used when somebody says that the message before their correction was theirs too.
        """
        source = self._threads.get(key)
        if source is None or source is self._thread or len(source.history) < 2:
            return None
        pair, source.history = source.history[-2:], source.history[:-2]
        rows, source.last_exchange = source.last_exchange, []
        source.rows = [row for row in source.rows if row not in rows]
        self._thread.history += pair
        at = len(self._thread.rows) - len(self._thread.local_rows)
        first_local = self._thread.local_rows[0] if self._thread.local_rows else None
        for offset, row in enumerate(rows):
            self._messages_layout.removeWidget(row)
            index = (
                self._messages_layout.indexOf(first_local)
                if first_local is not None
                else self._messages_layout.count() - 1
            )
            self._messages_layout.insertWidget(index, row)
            self._thread.rows.insert(at + offset, row)
            row.setVisible(True)
        if source.turn_ids:
            self._thread.turn_ids.append(source.turn_ids.pop())
        return str(pair[0]["content"]), str(pair[1]["content"])

    def add_local_reply(self, text: str) -> None:
        """Show something CASSANDRA says without the model. It never enters the history."""
        self._append_bubble(
            sender="CASSANDRA", text=text, is_user=False, meta_text=LOCAL_REPLY_META_ID
        )
        self._thread.local_rows.append(self._thread.rows[-1])

    def submit_text(self, text: str) -> bool:
        """Programmatically submit a user message through the standard UI flow."""
        if not self._startup_ready or self._is_loading:
            return False
        cleaned = (text or "").strip()
        if not cleaned:
            return False

        self.set_error(None)
        # May change whose conversation is on screen, so it runs before anything is added
        outgoing = self.before_send(cleaned) if self.before_send else OutgoingMessage(cleaned)
        if outgoing.local_reply is not None:
            thread = self._thread
            if not outgoing.waits:
                thread.waiting_from = None
            elif thread.waiting_from is None:
                thread.waiting_from = len(thread.local_rows)
            self.add_user_message(cleaned)
            thread.local_rows.append(thread.rows[-1])
            self.add_local_reply(outgoing.local_reply)
            if outgoing.keeps_context:
                thread.history += [
                    {"role": "user", "content": outgoing.text},
                    {"role": "assistant", "content": outgoing.local_reply},
                ]
                thread.last_exchange, thread.local_rows = thread.rows[-2:], []
            return True

        prior_history = self.get_history()
        self._thread.history.append({"role": "user", "content": outgoing.text})
        self._thread.local_rows, self._thread.waiting_from = [], None
        self.add_user_message(cleaned)
        self._thread.last_exchange = [self._thread.rows[-1]]
        self.set_loading(True, "Menyiapkan respons lokal...")
        self.message_submitted.emit(outgoing.text, prior_history)
        return True

    def submit_current_input(self) -> bool:
        """Read text from the composer, clear it, and emit message_submitted."""
        if not self._startup_ready or self._is_loading:
            return False
        raw_text = self._input_field.toPlainText()
        cleaned = raw_text.strip()
        if not cleaned:
            return False
        self._input_field.clear()
        return self.submit_text(cleaned)

    def set_input_text(self, text: str) -> None:
        """Set text in the composer input (helper for UI tests and shortcuts)."""
        self._input_field.setPlainText(text)

    @property
    def welcome_text(self) -> str:
        """Return currently displayed session opening / adaptive greeting text."""
        return self._welcome_body.text()

    def set_adaptive_greeting(self, message: str) -> None:
        """Update the opening greeting card cleanly at session start."""
        cleaned = (message or "").strip()
        if cleaned:
            self._thread.welcome = cleaned
            self._welcome_body.setText(cleaned)

    @property
    def memory_notice_text(self) -> str:
        """Return discreet memory-saved indicator text if active."""
        return self._memory_notice_text

    def show_memory_saved_notice(
        self,
        saved_count: int,
        categories: tuple[str, ...] = (),
        *,
        failed_count: int = 0,
    ) -> None:
        """Display a discreet, honest notice when personal memory is saved or partially fails."""
        if saved_count <= 0 and failed_count <= 0:
            self._memory_notice_text = ""
            self._memory_notice_label.setText("")
            self._memory_notice_frame.setVisible(False)
            return
        cat_str = f" ({', '.join(categories[:4])})" if categories else ""
        if failed_count > 0 and saved_count > 0:
            text = (
                f"Penyimpanan memori parsial: {saved_count} item disimpan{cat_str}, "
                f"{failed_count} item gagal/ditolak."
            )
        elif failed_count > 0:
            text = f"Penyimpanan memori belum berhasil ({failed_count} item gagal/ditolak)."
        else:
            text = f"Memori pribadi lokal disimpan ({saved_count} item{cat_str})."
        self._memory_notice_text = text
        self._memory_notice_label.setText(text)
        self._memory_notice_frame.setVisible(True)
