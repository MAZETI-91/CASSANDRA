"""Dark-mode Six-Category Personal & Longitudinal Memory Management UI for CASSANDRA (M5.2).

Gives the user complete transparency and control over local personal memories
across 6 organized categories:
1. Profil Saya (My Profile & structured memory items with provenance & audit history)
2. Orang yang Kusebut (Who people are and what they are called, facts about them, and the
   stories that mention them, each with its source; disambiguators, merge duplicates)
3. Cerita Penting (Episodic memory summaries, resolve, edit, archive, delete)
4. Topik Berjalan (Ongoing & historical threads, resolve, archive, delete)
5. Preferensi Pribadi (Pronoun/register style, preferred addressing name, communication preferences)
6. Informasi Sensitif (DPAPI-encrypted records, masked by default, on-demand reveal, separate deletion)

PRIVACY:
- Rejected sensitive candidates (passwords, PINs, API keys, clinical diagnoses)
  are NEVER stored or displayed.
- Sensitive records stay encrypted at rest (Windows DPAPI) and are NEVER exported
  in plaintext JSON.
- Everything listed, edited, exported, or deleted here belongs to the person who is
  talking, who is named at the top of the window.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from continual_learning.memory.longitudinal_memory import (
    EpisodeRecord,
    PersonRecord,
    RELATIONSHIP_DISPLAY_ID,
    SensitiveRecordMeta,
    ThreadRecord,
)
from continual_learning.memory.memory_manager import (
    MemoryCandidate,
    MemoryItem,
    MemoryManager,
    MemoryPolicyRejectedError,
    MemoryStoreError,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from continual_learning.memory.name_provenance import InfoSource
from continual_learning.memory.sensitive_crypto import SensitiveCryptoUnavailableError
from continual_learning.person_registry import PersonAttributes, PersonRegistry
from continual_learning.social_memory import RelationshipRecord, RelationshipStatus, SocialMemory
from continual_learning.user_profiles import ProfileError
from core.identity import sensitive_data_reply
from desktop.ui.speaker_badge import SpeakerBadge

logger = logging.getLogger(__name__)

_MEMORY_QSS = """
QDialog {
    background-color: #0B1120;
    color: #E2E8F0;
}
QLabel {
    color: #E2E8F0;
    font-size: 12px;
}
QLabel#titleLabel {
    color: #F8FAFC;
    font-size: 15px;
    font-weight: 700;
}
QLabel#sectionTitle {
    color: #7DD3FC;
    font-size: 12px;
    font-weight: 600;
}
QLabel#mutedHint {
    color: #94A3B8;
    font-size: 11px;
}
QLabel#statusFeedback {
    color: #34D399;
    font-size: 11px;
    font-weight: 500;
}
QLabel#privacyBadge {
    color: #FDE68A;
    font-size: 11px;
    font-weight: 500;
}
QFrame#card {
    background-color: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(71, 85, 105, 0.42);
    border-radius: 10px;
}
QTabWidget::pane {
    border: 1px solid rgba(71, 85, 105, 0.42);
    border-radius: 10px;
    background-color: rgba(15, 23, 42, 0.65);
    top: -1px;
}
QTabBar::tab {
    background-color: #0F172A;
    color: #94A3B8;
    border: 1px solid rgba(71, 85, 105, 0.35);
    border-bottom: none;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
    padding: 6px 9px;
    margin-right: 2px;
    font-size: 11px;
    font-weight: 500;
}
QTabBar::tab:selected {
    background-color: rgba(14, 165, 233, 0.22);
    color: #F8FAFC;
    border-color: rgba(56, 189, 248, 0.55);
    font-weight: 600;
}
QTabBar::tab:hover:!selected {
    background-color: rgba(30, 41, 59, 0.85);
    color: #E2E8F0;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QTableWidget, QPlainTextEdit {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid rgba(71, 85, 105, 0.50);
    border-radius: 7px;
    padding: 4px 6px;
    font-size: 11.5px;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    border: none;
    padding: 5px 6px;
    font-size: 11px;
    font-weight: 600;
}
QCheckBox {
    color: #E2E8F0;
    font-size: 11.5px;
    spacing: 6px;
}
QPushButton {
    background-color: rgba(30, 41, 59, 0.85);
    color: #E2E8F0;
    border: 1px solid rgba(100, 116, 139, 0.45);
    border-radius: 8px;
    padding: 5px 10px;
    font-size: 11.5px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: rgba(51, 65, 85, 0.90);
}
QPushButton#primaryButton {
    background-color: rgba(14, 165, 233, 0.28);
    color: #E0F2FE;
    border: 1px solid rgba(56, 189, 248, 0.50);
    font-weight: 600;
}
QPushButton#dangerButton {
    background-color: rgba(153, 27, 27, 0.45);
    color: #FECACA;
    border: 1px solid rgba(248, 113, 113, 0.48);
}
QPushButton#dangerButton:hover {
    background-color: rgba(185, 28, 28, 0.65);
}
QLineEdit:focus, QComboBox:focus, QTableWidget:focus, QPlainTextEdit:focus {
    border: 2px solid #7DD3FC;
    padding: 3px 5px;
}
QPushButton:focus {
    border: 2px solid #7DD3FC;
    padding: 4px 9px;
}
"""

_CATEGORY_DISPLAY: dict[str, str] = {
    "all": "Semua Kategori",
    MemoryCategory.PROFILE.value: "Profil",
    MemoryCategory.EDUCATION.value: "Pendidikan",
    MemoryCategory.EXPERIENCE.value: "Pengalaman",
    MemoryCategory.WORK.value: "Pekerjaan",
    MemoryCategory.PROJECT.value: "Proyek",
    MemoryCategory.GOAL.value: "Target / Tujuan",
    MemoryCategory.PREFERENCE.value: "Preferensi",
    MemoryCategory.ROUTINE.value: "Rutinitas",
    MemoryCategory.TEMPORARY_CONTEXT.value: "Konteks Sementara",
}

_PRONOUN_STYLE_CHOICES: tuple[tuple[str, str], ...] = (
    ("auto_mirror", "Adaptif Otomatis (mengikuti gaya pengguna)"),
    ("aku-kamu", "Hangat Santai (aku / kamu)"),
    ("gue-lo", "Santai Akrab (gue / lo)"),
    ("saya-Anda", "Sopan Formal (saya / Anda)"),
    ("name_based", "Berbasis Nama Panggilan"),
    ("neutral", "Netral"),
)

_SENSITIVE_TYPE_DISPLAY: dict[str, str] = {
    "home_address": "Alamat Rumah",
    "precise_location": "Lokasi Spesifik",
    "phone_number": "Nomor Telepon",
    "personal_note": "Catatan Sensitif",
}

_RELATIONSHIP_VERIFICATION_DISPLAY: dict[RelationshipStatus, str] = {
    RelationshipStatus.OWNER_CONFIRMED: "Terkonfirmasi Pemilik (OWNER_CONFIRMED)",
    RelationshipStatus.OWNER_CORRECTED: "Diperbarui Pemilik (OWNER_CORRECTED)",
    RelationshipStatus.SELF_CLAIMED: "Klaim Pihak Lain (SELF_CLAIMED)",
    RelationshipStatus.DISPUTED: "Berbeda dengan Catatan (DISPUTED)",
    RelationshipStatus.OUTDATED: "Riwayat Lama (OUTDATED)",
    RelationshipStatus.UNKNOWN: "Belum Dikonfirmasi",
}

_RELATIONSHIP_STATE_DISPLAY: dict[str, str] = {
    "active": "Aktif",
    "ended": "Berakhir",
}

_SOURCE_DISPLAY: dict[InfoSource, str] = {
    InfoSource.OWNER_STATEMENT: "dari ucapanmu",
    InfoSource.OWNER_EDIT: "kamu tulis di jendela ini",
    InfoSource.SELF_INTRODUCTION: "dari perkenalan dia sendiri",
    InfoSource.SPEAKER_STATEMENT: "dari obrolan yang belum pasti siapa pembicaranya",
    InfoSource.MERGED_PROFILE: "dari catatan yang digabungkan",
    InfoSource.RECONCILED_MEMORY: "hasil rekonsiliasi histori",
    InfoSource.UNKNOWN: "sumbernya tidak tercatat",
}


def _local_time(iso_utc: Optional[str]) -> str:
    return f"{datetime.fromisoformat(iso_utc).astimezone():%d/%m/%Y %H.%M}" if iso_utc else "-"


class MemoryEditDialog(QDialog):
    """Modal editor for a single persisted personal memory item."""

    def __init__(
        self,
        item: MemoryItem,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit Memori Pribadi")
        self.setMinimumWidth(420)
        self.setStyleSheet(_MEMORY_QSS)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        form = QFormLayout()
        self._category_combo = QComboBox(self)
        for cat in MemoryCategory:
            self._category_combo.addItem(_CATEGORY_DISPLAY[cat.value], cat.value)
        idx = self._category_combo.findData(item.category)
        if idx >= 0:
            self._category_combo.setCurrentIndex(idx)
        form.addRow("Kategori:", self._category_combo)

        self._value_edit = QLineEdit(item.memory_value, self)
        self._value_edit.setMaxLength(240)
        form.addRow("Isi Memori:", self._value_edit)

        self._detail_edit = QLineEdit(item.detail or "", self)
        self._detail_edit.setMaxLength(240)
        self._detail_edit.setPlaceholderText("Detail tambahan (opsional, misal: Magang internal kampus)")
        form.addRow("Detail:", self._detail_edit)

        self._importance_spin = QDoubleSpinBox(self)
        self._importance_spin.setRange(0.1, 1.0)
        self._importance_spin.setSingleStep(0.05)
        self._importance_spin.setValue(item.importance)
        form.addRow("Kepentingan (0.1-1.0):", self._importance_spin)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Batal", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Simpan Perubahan", self)
        save_btn.setObjectName("primaryButton")
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(save_btn)
        layout.addLayout(btn_row)

    @property
    def edited_category(self) -> str:
        return str(self._category_combo.currentData())

    @property
    def edited_value(self) -> str:
        return self._value_edit.text().strip()

    @property
    def edited_detail(self) -> str:
        return self._detail_edit.text().strip()

    @property
    def edited_importance(self) -> float:
        return float(self._importance_spin.value())


class PersonEditDialog(QDialog):
    """Modal editor for updating a person's name, aliases, relationship, or disambiguator."""

    def __init__(self, person: PersonRecord, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(f"Edit Orang: {person.canonical_name}")
        self.setMinimumWidth(480)
        self.setStyleSheet(_MEMORY_QSS)

        layout = QVBoxLayout(self)
        layout.setSpacing(10)

        form = QFormLayout()
        self._name_edit = QLineEdit(person.canonical_name, self)
        form.addRow("Nama Utama:", self._name_edit)

        self._pref_ref_edit = QLineEdit(person.preferred_reference or "", self)
        self._pref_ref_edit.setPlaceholderText("Caramu memanggil dia, dipakai CASSANDRA juga (opsional)")
        form.addRow("Panggilan Pilihan:", self._pref_ref_edit)

        self._aliases_edit = QLineEdit(", ".join(person.common_aliases), self)
        self._aliases_edit.setPlaceholderText("Nama yang dipakai orang lain, pisahkan dengan koma")
        form.addRow("Alias:", self._aliases_edit)

        self._rel_combo = QComboBox(self)
        for rel_key, rel_label in RELATIONSHIP_DISPLAY_ID.items():
            self._rel_combo.addItem(rel_label, rel_key)
        idx = self._rel_combo.findData(person.relationship_to_user)
        if idx >= 0:
            self._rel_combo.setCurrentIndex(idx)
        form.addRow("Hubungan:", self._rel_combo)

        self._status_edit = QLineEdit(person.relationship_status, self)
        self._status_edit.setPlaceholderText("active / ended / estranged")
        form.addRow("Status Hubungan:", self._status_edit)

        self._disamb_edit = QLineEdit(person.disambiguator or "", self)
        self._disamb_edit.setPlaceholderText("Misal: teman kampus, rekan kerja")
        form.addRow("Pembeda (opsional):", self._disamb_edit)

        self._facts_edit = QPlainTextEdit("\n".join(person.relevant_context), self)
        self._facts_edit.setPlaceholderText("Satu fakta per baris, misalnya: suka kopi susu")
        self._facts_edit.setTabChangesFocus(True)
        self._facts_edit.setMaximumHeight(96)
        form.addRow("Fakta:", self._facts_edit)

        layout.addLayout(form)

        btn_row = QHBoxLayout()
        btn_row.addStretch(1)
        cancel_btn = QPushButton("Batal", self)
        cancel_btn.clicked.connect(self.reject)
        btn_row.addWidget(cancel_btn)

        save_btn = QPushButton("Simpan Perubahan", self)
        save_btn.setObjectName("primaryButton")
        save_btn.clicked.connect(self.accept)
        btn_row.addWidget(save_btn)
        for button in (cancel_btn, save_btn):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addLayout(btn_row)

    @property
    def edited_name(self) -> str:
        return self._name_edit.text().strip()

    @property
    def edited_preferred_reference(self) -> Optional[str]:
        val = self._pref_ref_edit.text().strip()
        return val if val else None

    @property
    def edited_aliases(self) -> list[str]:
        return [x.strip() for x in self._aliases_edit.text().split(",") if x.strip()]

    @property
    def edited_relationship(self) -> str:
        return str(self._rel_combo.currentData())

    @property
    def edited_relationship_status(self) -> str:
        return self._status_edit.text().strip() or "active"

    @property
    def edited_disambiguator(self) -> str:
        return self._disamb_edit.text().strip()

    @property
    def edited_facts(self) -> list[str]:
        return [line.strip() for line in self._facts_edit.toPlainText().splitlines() if line.strip()]


class MemoryManagementDialog(QDialog):
    """Six-category Personal & Longitudinal Memory management page with full user control."""

    people_requested = Signal()
    own_data_erased = Signal()

    def __init__(
        self,
        memory_manager: MemoryManager,
        export_dir: Optional[Path] = None,
        parent: Optional[QWidget] = None,
        memory_retriever: Optional[Any] = None,
    ) -> None:
        super().__init__(parent)
        self._manager = memory_manager
        self._retriever = memory_retriever
        self._registry = PersonRegistry(memory_manager)
        self._export_dir = export_dir or (memory_manager.db_path.parent / "memory")

        self._displayed_items: list[MemoryItem] = []
        self._displayed_people: list[PersonRecord] = []
        self._displayed_episodes: list[EpisodeRecord] = []
        self._displayed_threads: list[ThreadRecord] = []
        self._displayed_rules: list[Any] = []
        self._displayed_prefs: list[MemoryItem] = []
        self._displayed_sensitive: list[SensitiveRecordMeta] = []
        self._revealed_sensitive_ids: dict[str, str] = {}

        self.setWindowTitle("CASSANDRA — Memori Pribadi Lokal")
        self.setMinimumWidth(960)
        self.resize(1020, 720)
        self.setStyleSheet(_MEMORY_QSS)

        self._build_ui()
        self.refresh_memories()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        header.setSpacing(12)
        self._speaker_badge = SpeakerBadge(42, self)
        header.addWidget(self._speaker_badge, 0, Qt.AlignmentFlag.AlignTop)
        title_box = QVBoxLayout()
        self._title_lbl = QLabel("", self)
        self._title_lbl.setObjectName("titleLabel")
        self._profile_summary_lbl = QLabel("", self)
        self._profile_summary_lbl.setObjectName("sectionTitle")
        subtitle = QLabel(
            "Semua memori pribadi disimpan lokal di perangkat ini saja — tidak pernah "
            "dikirim ke pencarian web atau cloud. Kamu memegang kendali penuh atas setiap kategori.",
            self,
        )
        subtitle.setObjectName("mutedHint")
        subtitle.setWordWrap(True)
        title_box.addWidget(self._title_lbl)
        title_box.addWidget(self._profile_summary_lbl)
        title_box.addWidget(subtitle)
        header.addLayout(title_box, 1)
        self._people_btn = QPushButton("Orang yang dikenal", self)
        self._people_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._people_btn.clicked.connect(self.people_requested.emit)
        header.addWidget(self._people_btn, 0, Qt.AlignmentFlag.AlignTop)
        root.addLayout(header)

        # Global control card: visible automatic-memory pause/resume, greeting toggle, temp expiry
        controls_card = QFrame(self)
        controls_card.setObjectName("card")
        controls_layout = QVBoxLayout(controls_card)
        controls_layout.setContentsMargins(12, 9, 12, 9)
        controls_layout.setSpacing(6)

        row1 = QHBoxLayout()
        self._auto_memory_status_lbl = QLabel("", controls_card)
        self._auto_memory_status_lbl.setObjectName("sectionTitle")
        row1.addWidget(self._auto_memory_status_lbl, 1)

        self._pause_resume_btn = QPushButton("Jeda Memori Otomatis", controls_card)
        self._pause_resume_btn.setObjectName("primaryButton")
        self._pause_resume_btn.clicked.connect(self._toggle_auto_memory)
        row1.addWidget(self._pause_resume_btn)
        controls_layout.addLayout(row1)

        row2 = QHBoxLayout()
        self._adaptive_greeting_cb = QCheckBox(
            "Aktifkan sapaan adaptif di awal sesi baru", controls_card
        )
        self._adaptive_greeting_cb.toggled.connect(self._on_greeting_toggled)
        row2.addWidget(self._adaptive_greeting_cb)

        row2.addStretch(1)
        row2.addWidget(QLabel("Kedaluwarsa konteks sementara (hari):", controls_card))
        self._temp_expiry_spin = QSpinBox(controls_card)
        self._temp_expiry_spin.setRange(1, 365)
        self._temp_expiry_spin.valueChanged.connect(self._on_temp_expiry_changed)
        row2.addWidget(self._temp_expiry_spin)
        controls_layout.addLayout(row2)
        root.addWidget(controls_card)

        # Seven organized memory category tabs (M5.2 + M5.3.4 + M5.3.5)
        self._tabs = QTabWidget(self)
        self._tabs.setUsesScrollButtons(False)
        self._tabs.addTab(self._build_profile_tab(), "1. Profil")
        self._tabs.addTab(self._build_people_tab(), "2. Orang")
        self._tabs.addTab(self._build_episodes_tab(), "3. Cerita Penting")
        self._tabs.addTab(self._build_threads_tab(), "4. Topik Berjalan")
        self._tabs.addTab(self._build_preferences_tab(), "5. Preferensi")
        self._tabs.addTab(self._build_sensitive_tab(), "6. Info Sensitif")
        self._tabs.addTab(self._build_rules_tab(), "7. Aturan Interaksi")
        root.addWidget(self._tabs, 1)

        # Global bottom action bar
        bottom_row = QHBoxLayout()
        self._export_btn = QPushButton("Ekspor Lokal (JSON)", self)
        self._export_btn.clicked.connect(self._export_local)
        bottom_row.addWidget(self._export_btn)

        self._clear_all_btn = QPushButton("Hapus Semua Memori", self)
        self._clear_all_btn.setObjectName("dangerButton")
        self._clear_all_btn.clicked.connect(self._clear_all_memories)
        bottom_row.addWidget(self._clear_all_btn)

        self._erase_own_data_btn = QPushButton("Hapus Seluruh Dataku", self)
        self._erase_own_data_btn.setObjectName("dangerButton")
        self._erase_own_data_btn.clicked.connect(self._erase_own_data)
        bottom_row.addWidget(self._erase_own_data_btn)

        bottom_row.addStretch(1)

        self._retrieval_diag_btn = QPushButton("Diagnostik Retrieval", self)
        self._retrieval_diag_btn.clicked.connect(self.open_retrieval_diagnostics)
        bottom_row.addWidget(self._retrieval_diag_btn)

        refresh_all_btn = QPushButton("Muat Ulang Semua", self)
        refresh_all_btn.clicked.connect(self.refresh_memories)
        bottom_row.addWidget(refresh_all_btn)

        close_btn = QPushButton("Tutup", self)
        close_btn.clicked.connect(self.accept)
        bottom_row.addWidget(close_btn)
        root.addLayout(bottom_row)

        self._status_feedback = QLabel("", self)
        self._status_feedback.setObjectName("statusFeedback")
        root.addWidget(self._status_feedback)

    # ------------------------------------------------------------------
    # Tab 1: My Profile & Structured Memory Items (preserves M4.2 API)
    # ------------------------------------------------------------------

    def _build_profile_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self._identity_summary_lbl = QLabel("", page)
        self._identity_summary_lbl.setObjectName("mutedHint")
        layout.addWidget(self._identity_summary_lbl)

        filter_row = QHBoxLayout()
        self._search_input = QLineEdit(page)
        self._search_input.setPlaceholderText("Cari memori berdasarkan kata kunci...")
        self._search_input.textChanged.connect(lambda _t: self.refresh_memories())
        filter_row.addWidget(self._search_input, 2)

        self._category_filter = QComboBox(page)
        for key, label in _CATEGORY_DISPLAY.items():
            self._category_filter.addItem(label, key)
        self._category_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        filter_row.addWidget(self._category_filter, 1)

        self._status_filter = QComboBox(page)
        self._status_filter.addItem("Aktif", MemoryStatus.ACTIVE.value)
        self._status_filter.addItem("Diarsipkan", MemoryStatus.ARCHIVED.value)
        self._status_filter.addItem("Kedaluwarsa", MemoryStatus.EXPIRED.value)
        self._status_filter.addItem("Semua (Non-Terhapus)", "all")
        self._status_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        filter_row.addWidget(self._status_filter, 1)
        layout.addLayout(filter_row)

        self._table = QTableWidget(0, 6, page)
        self._table.setHorizontalHeaderLabels(
            ["Kategori", "Kunci", "Isi Memori", "Status", "Keyakinan", "Diperbarui"]
        )
        self._table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._table.verticalHeader().setVisible(False)
        hdr = self._table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        layout.addWidget(self._table, 1)

        inspector_card = QFrame(page)
        inspector_card.setObjectName("card")
        insp_layout = QVBoxLayout(inspector_card)
        insp_layout.setContentsMargins(8, 6, 8, 6)
        insp_layout.setSpacing(4)
        insp_title = QLabel("Inspeksi Sumber & Riwayat Memori Terpilih", inspector_card)
        insp_title.setObjectName("sectionTitle")
        insp_layout.addWidget(insp_title)

        self._inspector_text = QPlainTextEdit(inspector_card)
        self._inspector_text.setReadOnly(True)
        self._inspector_text.setMaximumHeight(124)
        self._inspector_text.setPlaceholderText(
            "Pilih salah satu memori di tabel untuk melihat sumber request, "
            "waktu pembaruan terakhir, masa berlaku, dan riwayat perubahannya."
        )
        insp_layout.addWidget(self._inspector_text)
        layout.addWidget(inspector_card)

        action_row = QHBoxLayout()
        self._edit_btn = QPushButton("Edit", page)
        self._edit_btn.clicked.connect(self._edit_selected)
        action_row.addWidget(self._edit_btn)

        self._archive_btn = QPushButton("Arsipkan", page)
        self._archive_btn.clicked.connect(self._archive_or_restore_selected)
        action_row.addWidget(self._archive_btn)

        self._delete_btn = QPushButton("Hapus", page)
        self._delete_btn.setObjectName("dangerButton")
        self._delete_btn.clicked.connect(self._delete_selected)
        action_row.addWidget(self._delete_btn)
        action_row.addStretch(1)
        layout.addLayout(action_row)
        return page

    # ------------------------------------------------------------------
    # Tab 2: People I Mention
    # ------------------------------------------------------------------

    def _build_people_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hint = QLabel(
            "Orang yang kamu ceritakan. Panggilan Pilihan adalah caramu memanggil mereka, "
            "Alias adalah nama yang dipakai orang lain.",
            page,
        )
        hint.setObjectName("mutedHint")
        hint.setWordWrap(True)
        layout.addWidget(hint)

        self._people_table = QTableWidget(0, 7, page)
        self._people_table.setHorizontalHeaderLabels(
            [
                "Nama Utama",
                "Panggilan Pilihan",
                "Alias",
                "Hubungan",
                "Status Hubungan",
                "Cerita Terkait",
                "Terakhir Disebut",
            ]
        )
        self._people_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._people_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._people_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._people_table.verticalHeader().setVisible(False)
        hdr = self._people_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self._people_table.itemSelectionChanged.connect(self._on_person_selected)
        layout.addWidget(self._people_table, 2)

        self._people_inspector = QPlainTextEdit(page)
        self._people_inspector.setReadOnly(True)
        self._people_inspector.setTabChangesFocus(True)
        self._people_inspector.setPlaceholderText(
            "Pilih orang di tabel untuk melihat nama, hubungan, fakta, dan ceritanya beserta sumbernya."
        )
        layout.addWidget(self._people_inspector, 3)

        btn_row = QHBoxLayout()
        self._add_alias_btn = QPushButton("Tambah Alias", page)
        self._add_alias_btn.setObjectName("primaryButton")
        self._add_alias_btn.clicked.connect(self._add_alias_to_selected_person)
        btn_row.addWidget(self._add_alias_btn)

        self._set_pref_ref_btn = QPushButton("Ubah Panggilan", page)
        self._set_pref_ref_btn.clicked.connect(self._change_preferred_ref_selected_person)
        btn_row.addWidget(self._set_pref_ref_btn)

        self._edit_person_btn = QPushButton("Edit Info / Hubungan", page)
        self._edit_person_btn.clicked.connect(self._edit_selected_person)
        btn_row.addWidget(self._edit_person_btn)

        self._merge_person_btn = QPushButton("Gabungkan Duplikat", page)
        self._merge_person_btn.clicked.connect(self._merge_selected_person)
        btn_row.addWidget(self._merge_person_btn)

        self._unmerge_person_btn = QPushButton("Pisahkan Gabungan", page)
        self._unmerge_person_btn.clicked.connect(self._unmerge_person_dialog)
        btn_row.addWidget(self._unmerge_person_btn)

        self._archive_person_btn = QPushButton("Arsipkan", page)
        self._archive_person_btn.clicked.connect(self._archive_selected_person)
        btn_row.addWidget(self._archive_person_btn)

        self._delete_person_btn = QPushButton("Hapus", page)
        self._delete_person_btn.setObjectName("dangerButton")
        self._delete_person_btn.clicked.connect(self._delete_selected_person)
        btn_row.addWidget(self._delete_person_btn)
        btn_row.addStretch(1)
        for button in page.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 3: Important Stories (Episodic Memory)
    # ------------------------------------------------------------------

    def _build_episodes_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hint = QLabel(
            "Ringkasan cerita penting yang kamu bagikan. Perasaan yang tercatat hanya terkait kejadian tersebut, bukan label kepribadian.",
            page,
        )
        hint.setObjectName("mutedHint")
        layout.addWidget(hint)

        ep_filter_row = QHBoxLayout()
        self._episodes_search = QLineEdit(page)
        self._episodes_search.setPlaceholderText("Cari topik, ringkasan cerita, atau orang terkait...")
        self._episodes_search.textChanged.connect(lambda _t: self.refresh_memories())
        ep_filter_row.addWidget(self._episodes_search, 1)

        self._episodes_status_filter = QComboBox(page)
        self._episodes_status_filter.addItem("Semua Status", "non_deleted")
        self._episodes_status_filter.addItem("Aktif / Belum Selesai", "active")
        self._episodes_status_filter.addItem("Selesai", "resolved")
        self._episodes_status_filter.addItem("Diarsipkan", "archived")
        self._episodes_status_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        ep_filter_row.addWidget(self._episodes_status_filter)
        layout.addLayout(ep_filter_row)

        self._episodes_table = QTableWidget(0, 7, page)
        self._episodes_table.setHorizontalHeaderLabels(
            ["Tanggal", "Topik", "Ringkasan Cerita", "Orang Terkait", "Thread Terkait", "Status", "Persistensi"]
        )
        self._episodes_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._episodes_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._episodes_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._episodes_table.verticalHeader().setVisible(False)
        hdr = self._episodes_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        self._episodes_table.itemSelectionChanged.connect(self._on_episode_selected)
        layout.addWidget(self._episodes_table, 2)

        self._episodes_inspector = QPlainTextEdit(page)
        self._episodes_inspector.setReadOnly(True)
        self._episodes_inspector.setMaximumHeight(130)
        self._episodes_inspector.setPlaceholderText(
            "Pilih cerita untuk melihat fakta utama, kronologi, perkembangan terbaru, konteks belum selesai, dan riwayat revisi."
        )
        layout.addWidget(self._episodes_inspector)

        audit_lbl = QLabel("Verifikasi Persistensi Terakhir (Committed / Rejected / Failed):", page)
        audit_lbl.setObjectName("mutedHint")
        layout.addWidget(audit_lbl)

        self._write_events_table = QTableWidget(0, 5, page)
        self._write_events_table.setHorizontalHeaderLabels(
            ["Waktu", "Intent", "Topik", "Status Write", "Keterangan"]
        )
        self._write_events_table.setMaximumHeight(110)
        self._write_events_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._write_events_table.verticalHeader().setVisible(False)
        whdr = self._write_events_table.horizontalHeader()
        whdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        whdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self._write_events_table)

        btn_row = QHBoxLayout()
        self._edit_ep_btn = QPushButton("Edit Ringkasan", page)
        self._edit_ep_btn.clicked.connect(self._edit_selected_episode)
        btn_row.addWidget(self._edit_ep_btn)

        self._resolve_ep_btn = QPushButton("Tandai Selesai", page)
        self._resolve_ep_btn.setObjectName("primaryButton")
        self._resolve_ep_btn.clicked.connect(self._resolve_selected_episode)
        btn_row.addWidget(self._resolve_ep_btn)

        self._archive_ep_btn = QPushButton("Arsipkan", page)
        self._archive_ep_btn.clicked.connect(self._archive_selected_episode)
        btn_row.addWidget(self._archive_ep_btn)

        self._delete_ep_btn = QPushButton("Hapus", page)
        self._delete_ep_btn.setObjectName("dangerButton")
        self._delete_ep_btn.clicked.connect(self._delete_selected_episode)
        btn_row.addWidget(self._delete_ep_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 4: Ongoing Topics (Threads)
    # ------------------------------------------------------------------

    def _build_threads_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        hint = QLabel(
            "Topik percakapan lintas sesi. Topik sensitif (konflik hubungan, mantan pasangan, kesehatan) otomatis disembunyikan dari sapaan pembuka.",
            page,
        )
        hint.setObjectName("mutedHint")
        layout.addWidget(hint)

        self._threads_table = QTableWidget(0, 6, page)
        self._threads_table.setHorizontalHeaderLabels(
            ["Judul Topik", "Kategori", "Konteks Terakhir", "Status", "Aman Sapaan", "Terakhir Dibahas"]
        )
        self._threads_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._threads_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._threads_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._threads_table.verticalHeader().setVisible(False)
        hdr = self._threads_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._threads_table.itemSelectionChanged.connect(self._on_thread_selected)
        layout.addWidget(self._threads_table, 1)

        self._threads_inspector = QPlainTextEdit(page)
        self._threads_inspector.setReadOnly(True)
        self._threads_inspector.setMaximumHeight(78)
        self._threads_inspector.setPlaceholderText(
            "Pilih topik untuk melihat detail yang sudah kamu jelaskan agar CASSANDRA tidak bertanya berulang."
        )
        layout.addWidget(self._threads_inspector)

        btn_row = QHBoxLayout()
        self._resolve_th_btn = QPushButton("Tandai Selesai", page)
        self._resolve_th_btn.setObjectName("primaryButton")
        self._resolve_th_btn.clicked.connect(self._resolve_selected_thread)
        btn_row.addWidget(self._resolve_th_btn)

        self._archive_th_btn = QPushButton("Arsipkan", page)
        self._archive_th_btn.clicked.connect(self._archive_selected_thread)
        btn_row.addWidget(self._archive_th_btn)

        self._delete_th_btn = QPushButton("Hapus", page)
        self._delete_th_btn.setObjectName("dangerButton")
        self._delete_th_btn.clicked.connect(self._delete_selected_thread)
        btn_row.addWidget(self._delete_th_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 5: Personal Preferences (Addressing & Style)
    # ------------------------------------------------------------------

    def _build_preferences_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        quick_card = QFrame(page)
        quick_card.setObjectName("card")
        q_form = QFormLayout(quick_card)
        q_form.setContentsMargins(10, 8, 10, 8)
        q_form.setSpacing(6)

        self._pref_name_input = QLineEdit(quick_card)
        self._pref_name_input.setPlaceholderText("Contoh: Aris, Bang Aris")
        q_form.addRow("Nama Panggilan Utama:", self._pref_name_input)

        self._pronoun_combo = QComboBox(quick_card)
        for val, lbl in _PRONOUN_STYLE_CHOICES:
            self._pronoun_combo.addItem(lbl, val)
        q_form.addRow("Gaya Sapaan / Kata Ganti:", self._pronoun_combo)

        save_pref_btn = QPushButton("Simpan Preferensi Sapaan", quick_card)
        save_pref_btn.setObjectName("primaryButton")
        save_pref_btn.clicked.connect(self._save_quick_addressing_preferences)
        q_form.addRow("", save_pref_btn)
        layout.addWidget(quick_card)

        self._prefs_table = QTableWidget(0, 4, page)
        self._prefs_table.setHorizontalHeaderLabels(
            ["Kunci Preferensi", "Nilai", "Keyakinan", "Diperbarui"]
        )
        self._prefs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._prefs_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._prefs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._prefs_table.verticalHeader().setVisible(False)
        hdr = self._prefs_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._prefs_table, 1)

        btn_row = QHBoxLayout()
        del_pref_btn = QPushButton("Hapus Preferensi Terpilih", page)
        del_pref_btn.setObjectName("dangerButton")
        del_pref_btn.clicked.connect(self._delete_selected_preference)
        btn_row.addWidget(del_pref_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Tab 6: Sensitive Information (DPAPI Encrypted at Rest)
    # ------------------------------------------------------------------

    def _build_sensitive_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        notice = QLabel(
            "Informasi sensitif (seperti alamat rumah yang kamu minta secara eksplisit untuk diingat) "
            "dienkripsi secara lokal menggunakan Windows DPAPI, disembunyikan dari sapaan pembuka, "
            "tidak pernah dikirim ke pencarian eksternal, dan tidak diekspor dalam bentuk teks biasa.",
            page,
        )
        notice.setObjectName("privacyBadge")
        notice.setWordWrap(True)
        layout.addWidget(notice)

        self._sensitive_table = QTableWidget(0, 5, page)
        self._sensitive_table.setHorizontalHeaderLabels(
            ["Jenis", "Label", "Nilai (Terenkripsi)", "Skema Enkripsi", "Diperbarui"]
        )
        self._sensitive_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._sensitive_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._sensitive_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._sensitive_table.verticalHeader().setVisible(False)
        hdr = self._sensitive_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._sensitive_table, 1)

        btn_row = QHBoxLayout()
        self._reveal_sens_btn = QPushButton("Tampilkan / Sembunyikan Nilai", page)
        self._reveal_sens_btn.setObjectName("primaryButton")
        self._reveal_sens_btn.clicked.connect(self._toggle_reveal_sensitive)
        btn_row.addWidget(self._reveal_sens_btn)

        self._edit_sens_btn = QPushButton("Edit Nilai", page)
        self._edit_sens_btn.clicked.connect(self._edit_selected_sensitive)
        btn_row.addWidget(self._edit_sens_btn)

        self._delete_sens_btn = QPushButton("Hapus Item Sensitif", page)
        self._delete_sens_btn.setObjectName("dangerButton")
        self._delete_sens_btn.clicked.connect(self._delete_selected_sensitive)
        btn_row.addWidget(self._delete_sens_btn)

        btn_row.addStretch(1)

        self._delete_all_sens_btn = QPushButton("Hapus Semua Info Sensitif", page)
        self._delete_all_sens_btn.setObjectName("dangerButton")
        self._delete_all_sens_btn.clicked.connect(self._delete_all_sensitive)
        btn_row.addWidget(self._delete_all_sens_btn)
        layout.addLayout(btn_row)
        return page

    # ------------------------------------------------------------------
    # Global Controls & Refresh
    # ------------------------------------------------------------------

    def _refresh_profile_header(self) -> None:
        """Name the person whose memory is on screen and apply the owner's permissions."""
        profile = self._manager.active_profile
        stats = self._manager.profiles.memory_stats(profile.profile_id)
        self._speaker_badge.set_identity(profile.display_name)
        self._title_lbl.setText(f"Memori {profile.display_name}")
        self._profile_summary_lbl.setText(
            f"{profile.type_label}  ·  {stats.memories} memori  ·  {stats.episodes} cerita  ·  "
            f"{stats.ongoing_threads} topik berjalan  ·  {stats.interaction_rules} aturan interaksi"
        )
        self._people_btn.setVisible(self._manager.active_speaker.permissions.administer)
        may_delete = profile.may_delete_own_data
        self._erase_own_data_btn.setVisible(not profile.is_owner)
        for button in (self._clear_all_btn, self._erase_own_data_btn):
            button.setEnabled(may_delete)
            button.setToolTip("" if may_delete else "Pemilik belum mengizinkan penghapusan massal.")

    def _erase_own_data(self, *, skip_confirmation: bool = False) -> None:
        profile = self._manager.active_profile
        if not skip_confirmation:
            reply = QMessageBox.question(
                self,
                "Hapus Seluruh Dataku",
                f"Semua memori, aturan, preferensi, dan feedback milik {profile.display_name} akan "
                "dihapus permanen, lalu percakapan dimulai dari awal. Lanjutkan?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        try:
            self._manager.profiles.delete_profile_data(profile.profile_id, actor=profile)
        except ProfileError as exc:
            self._set_feedback(str(exc))
            return
        self.refresh_memories()
        self._set_feedback(f"Seluruh data {profile.display_name} sudah dihapus.")
        self.own_data_erased.emit()

    def _sync_controls_from_store(self) -> None:
        auto_on = self._manager.is_auto_memory_enabled()
        permitted = self._manager.persistence_allowed()
        self._pause_resume_btn.setEnabled(permitted)
        if not permitted:
            self._auto_memory_status_lbl.setText(
                "Penyimpanan Memori Otomatis: TIDAK DIIZINKAN oleh pemilik perangkat"
            )
            self._pause_resume_btn.setText("Lanjutkan Memori Otomatis")
        elif auto_on:
            self._auto_memory_status_lbl.setText(
                "Penyimpanan Memori Otomatis: AKTIF (dengan gerbang privasi ketat)"
            )
            self._pause_resume_btn.setText("Jeda Memori Otomatis")
        else:
            self._auto_memory_status_lbl.setText(
                "Penyimpanan Memori Otomatis: DIJEDA (tidak menyimpan memori baru)"
            )
            self._pause_resume_btn.setText("Lanjutkan Memori Otomatis")

        self._adaptive_greeting_cb.blockSignals(True)
        self._adaptive_greeting_cb.setChecked(self._manager.is_adaptive_greeting_enabled())
        self._adaptive_greeting_cb.blockSignals(False)

        self._temp_expiry_spin.blockSignals(True)
        self._temp_expiry_spin.setValue(self._manager.get_temp_expiry_days())
        self._temp_expiry_spin.blockSignals(False)

    def _toggle_auto_memory(self) -> None:
        if self._manager.is_auto_memory_enabled():
            self._manager.pause_auto_memory()
            self._set_feedback("Penyimpanan memori otomatis dijeda.")
        else:
            self._manager.resume_auto_memory()
            self._set_feedback("Penyimpanan memori otomatis dilanjutkan.")
        self._sync_controls_from_store()

    def _on_greeting_toggled(self, checked: bool) -> None:
        self._manager.set_adaptive_greeting_enabled(checked)
        state = "diaktifkan" if checked else "dinonaktifkan"
        self._set_feedback(f"Sapaan adaptif {state}.")

    def _on_temp_expiry_changed(self, days: int) -> None:
        saved = self._manager.set_temp_expiry_days(days)
        self._set_feedback(f"Masa berlaku konteks sementara diatur ke {saved} hari.")

    def _set_feedback(self, msg: str) -> None:
        self._status_feedback.setText(msg)

    def open_retrieval_diagnostics(self) -> None:
        """Open the local-only M5.7 Retrieval Precision & Context Filtering inspector."""
        from desktop.ui.retrieval_diagnostics_dialog import RetrievalDiagnosticsDialog

        dlg = RetrievalDiagnosticsDialog(memory_retriever=self._retriever, parent=self)
        dlg.exec()

    def refresh_memories(self) -> None:
        """Refresh every category for the person who is talking."""
        self._refresh_profile_header()
        self._sync_controls_from_store()
        # Tab 1: Profile & structured memory items
        cat = str(self._category_filter.currentData() or "all")
        status = str(self._status_filter.currentData() or MemoryStatus.ACTIVE.value)
        query = self._search_input.text().strip() or None

        self._displayed_items = self._manager.list_memories(
            category=cat,
            status=status,
            search_query=query,
            limit=300,
        )
        self._table.setRowCount(len(self._displayed_items))
        for row_idx, item in enumerate(self._displayed_items):
            cat_lbl = _CATEGORY_DISPLAY.get(item.category, item.category)
            self._table.setItem(row_idx, 0, QTableWidgetItem(cat_lbl))
            self._table.setItem(row_idx, 1, QTableWidgetItem(item.memory_key))
            self._table.setItem(row_idx, 2, QTableWidgetItem(item.memory_value))
            self._table.setItem(row_idx, 3, QTableWidgetItem(item.status))
            self._table.setItem(row_idx, 4, QTableWidgetItem(f"{item.confidence:.2f}"))
            self._table.setItem(row_idx, 5, QTableWidgetItem(item.updated_at[:19]))

        self._inspector_text.clear()
        self._update_action_buttons()

        store = self._manager.longitudinal
        pref_name = store.get_preferred_addressing_name() or "(belum diatur)"
        full_name = store.get_full_name() or "(belum diatur)"
        pronoun_style = store.get_pronoun_style()
        self._identity_summary_lbl.setText(
            f"Panggilan Utama: {pref_name}  •  Nama Lengkap: {full_name}  •  Gaya Sapaan: {pronoun_style}"
        )

        # Tab 2: People
        selected = self._selected_person()
        self._displayed_people = store.list_people(status="active", limit=200)
        self._people_table.setRowCount(len(self._displayed_people))
        for row_idx, person in enumerate(self._displayed_people):
            rel_lbl = RELATIONSHIP_DISPLAY_ID.get(
                person.relationship_to_user, person.relationship_to_user
            )
            linked_eps = store.list_episodes(
                status="non_deleted", person_id=person.person_id, limit=20
            )
            status_disp, _rec, _hist = self._person_relationship_status_summary(person)
            self._people_table.setItem(row_idx, 0, QTableWidgetItem(person.canonical_name))
            # A missing name shows as missing; the main name in its place would hide the gap
            self._people_table.setItem(row_idx, 1, QTableWidgetItem(person.preferred_reference or "-"))
            self._people_table.setItem(
                row_idx, 2, QTableWidgetItem(", ".join(person.common_aliases) or "-")
            )
            self._people_table.setItem(row_idx, 3, QTableWidgetItem(rel_lbl))
            self._people_table.setItem(row_idx, 4, QTableWidgetItem(status_disp))
            self._people_table.setItem(row_idx, 5, QTableWidgetItem(f"{len(linked_eps)} cerita"))
            self._people_table.setItem(
                row_idx, 6, QTableWidgetItem(_local_time(person.last_mentioned_at))
            )
        self._select_person(selected.person_id if selected else None)

        # Tab 4: Ongoing Threads (load first so Tab 3 can display linked thread titles)
        self._displayed_threads = store.list_threads(status="all", limit=100)
        thread_title_map = {th.thread_id: th.title for th in self._displayed_threads}

        # Tab 3: Important Stories (Episodes) with search, status filter, linked thread & persistence status
        ep_status = str(self._episodes_status_filter.currentData() or "non_deleted")
        ep_query = self._episodes_search.text().strip() or None
        self._displayed_episodes = store.list_episodes(
            status=ep_status,
            search_query=ep_query,
            limit=200,
        )
        self._episodes_table.setRowCount(len(self._displayed_episodes))
        for row_idx, ep in enumerate(self._displayed_episodes):
            linked_th_lbl = thread_title_map.get(ep.linked_thread_id or "", "-")
            status_disp = (
                f"{ep.status} ({ep.resolution_state})"
                if ep.resolution_state and ep.resolution_state != ep.status
                else ep.status
            )
            self._episodes_table.setItem(row_idx, 0, QTableWidgetItem(ep.occurred_date))
            self._episodes_table.setItem(row_idx, 1, QTableWidgetItem(ep.topic))
            self._episodes_table.setItem(row_idx, 2, QTableWidgetItem(ep.summary))
            self._episodes_table.setItem(row_idx, 3, QTableWidgetItem(", ".join(ep.people_names) or "-"))
            self._episodes_table.setItem(row_idx, 4, QTableWidgetItem(linked_th_lbl))
            self._episodes_table.setItem(row_idx, 5, QTableWidgetItem(status_disp))
            self._episodes_table.setItem(row_idx, 6, QTableWidgetItem(ep.persistence_status))
        self._episodes_inspector.clear()

        # Recent Write-State Audit Events (verifiable persistence status)
        write_events = self._manager.list_write_events(limit=15)
        self._write_events_table.setRowCount(len(write_events))
        for row_idx, ev in enumerate(write_events):
            self._write_events_table.setItem(row_idx, 0, QTableWidgetItem(str(ev.get("updated_at", ""))[:19]))
            self._write_events_table.setItem(row_idx, 1, QTableWidgetItem(str(ev.get("intent_type", ""))))
            self._write_events_table.setItem(row_idx, 2, QTableWidgetItem(str(ev.get("topic") or "-")))
            self._write_events_table.setItem(row_idx, 3, QTableWidgetItem(str(ev.get("state", ""))))
            self._write_events_table.setItem(
                row_idx,
                4,
                QTableWidgetItem(str(ev.get("reason_detail") or ev.get("reason_code") or "-")),
            )

        self._threads_table.setRowCount(len(self._displayed_threads))
        for row_idx, th in enumerate(self._displayed_threads):
            safe_lbl = "Tidak (Sensitif)" if th.sensitive_for_greeting else "Ya"
            self._threads_table.setItem(row_idx, 0, QTableWidgetItem(th.title))
            self._threads_table.setItem(row_idx, 1, QTableWidgetItem(th.topic))
            self._threads_table.setItem(row_idx, 2, QTableWidgetItem(th.last_known_context))
            self._threads_table.setItem(row_idx, 3, QTableWidgetItem(th.status))
            self._threads_table.setItem(row_idx, 4, QTableWidgetItem(safe_lbl))
            self._threads_table.setItem(row_idx, 5, QTableWidgetItem(th.last_discussed_at[:19]))
        self._threads_inspector.clear()

        # Tab 5: Personal Preferences
        self._pref_name_input.setText(store.get_preferred_addressing_name() or "")
        p_idx = self._pronoun_combo.findData(pronoun_style)
        if p_idx >= 0:
            self._pronoun_combo.setCurrentIndex(p_idx)
        self._displayed_prefs = self._manager.list_memories(
            category=MemoryCategory.PREFERENCE.value,
            status=MemoryStatus.ACTIVE.value,
            limit=100,
        )
        self._prefs_table.setRowCount(len(self._displayed_prefs))
        for row_idx, item in enumerate(self._displayed_prefs):
            self._prefs_table.setItem(row_idx, 0, QTableWidgetItem(item.memory_key))
            self._prefs_table.setItem(row_idx, 1, QTableWidgetItem(item.memory_value))
            self._prefs_table.setItem(row_idx, 2, QTableWidgetItem(f"{item.confidence:.2f}"))
            self._prefs_table.setItem(row_idx, 3, QTableWidgetItem(item.updated_at[:19]))

        # Tab 6: Sensitive Records (masked by default on every refresh!)
        self._revealed_sensitive_ids.clear()
        self._displayed_sensitive = store.list_sensitive_records(include_deleted=False)
        self._render_sensitive_table()

        # Tab 7: Persistent Interaction Rules (M5.3.4 + M5.3.5)
        rule_engine = self._manager.interaction_rule_engine
        diag = rule_engine.get_diagnostics()
        rule_q = self._rules_search.text().strip() or None
        rule_status_filter = str(self._rules_status_filter.currentData() or "all")
        all_rules = self._manager.interaction_rules.list_rules(search_query=rule_q)
        if rule_status_filter == "active":
            self._displayed_rules = [r for r in all_rules if r.enabled]
        elif rule_status_filter == "disabled":
            self._displayed_rules = [r for r in all_rules if not r.enabled]
        else:
            self._displayed_rules = all_rules

        err_count = len(diag.get("persistence_errors", []))
        last_ref = (diag.get("last_successful_refresh") or "-")[:19]
        self._rules_diag_label.setText(
            f"Aturan Aktif: {diag['total_active_rules']} · Nonaktif: {diag['total_disabled_rules']} · "
            f"Refresh: {last_ref} · Error: {err_count} · DB: {diag['resolved_db_path']}"
        )
        self._rules_table.setRowCount(len(self._displayed_rules))
        for row_idx, rule in enumerate(self._displayed_rules):
            status_lbl = "Aktif" if rule.enabled else "Nonaktif"
            self._rules_table.setItem(row_idx, 0, QTableWidgetItem(rule.rule_type))
            self._rules_table.setItem(row_idx, 1, QTableWidgetItem(rule.trigger_text))
            self._rules_table.setItem(row_idx, 2, QTableWidgetItem(rule.response_text))
            self._rules_table.setItem(row_idx, 3, QTableWidgetItem(status_lbl))
            self._rules_table.setItem(row_idx, 4, QTableWidgetItem(rule.created_at[:19]))
            self._rules_table.setItem(
                row_idx, 5, QTableWidgetItem((rule.last_triggered_at or "-")[:19])
            )
            self._rules_table.setItem(row_idx, 6, QTableWidgetItem(str(rule.trigger_count)))
            self._rules_table.setItem(row_idx, 7, QTableWidgetItem(rule.persistence_status))
        self._rules_inspector.clear()
        self._update_rule_action_buttons()

    def _render_sensitive_table(self) -> None:
        self._sensitive_table.setRowCount(len(self._displayed_sensitive))
        for row_idx, meta in enumerate(self._displayed_sensitive):
            type_lbl = _SENSITIVE_TYPE_DISPLAY.get(meta.record_type, meta.record_type)
            display_val = self._revealed_sensitive_ids.get(meta.record_id, meta.masked_preview)
            self._sensitive_table.setItem(row_idx, 0, QTableWidgetItem(type_lbl))
            self._sensitive_table.setItem(row_idx, 1, QTableWidgetItem(meta.label))
            self._sensitive_table.setItem(row_idx, 2, QTableWidgetItem(display_val))
            self._sensitive_table.setItem(row_idx, 3, QTableWidgetItem(meta.encryption_scheme))
            self._sensitive_table.setItem(row_idx, 4, QTableWidgetItem(meta.updated_at[:19]))

    # ------------------------------------------------------------------
    # Tab 1 Actions (100% compatible with M4.2 tests)
    # ------------------------------------------------------------------

    def _selected_item(self) -> Optional[MemoryItem]:
        rows = self._table.selectionModel().selectedRows() if self._table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_items):
            return self._displayed_items[idx]
        return None

    def _update_action_buttons(self) -> None:
        item = self._selected_item()
        has_sel = item is not None
        self._edit_btn.setEnabled(has_sel)
        self._archive_btn.setEnabled(has_sel)
        self._delete_btn.setEnabled(has_sel)
        if item is not None and item.status == MemoryStatus.ARCHIVED.value:
            self._archive_btn.setText("Aktifkan Kembali")
        else:
            self._archive_btn.setText("Arsipkan")

    def _on_selection_changed(self) -> None:
        self._update_action_buttons()
        item = self._selected_item()
        if item is None:
            self._inspector_text.clear()
            return

        history = self._manager.get_memory_history(item.memory_id, limit=5)
        cat_lbl = _CATEGORY_DISPLAY.get(item.category, item.category)
        val_line = f"Nilai: {item.memory_value}"
        if item.detail:
            val_line += f" | Detail: {item.detail}"
        lines = [
            f"Kategori: {cat_lbl} ({item.category}) | Kunci: {item.memory_key}",
            val_line,
            f"ID: {item.memory_id} | Metode: {item.extraction_method} | Privasi: {item.privacy_class}",
            f"Sumber Request: {item.source_request_id or '-'} | Kepentingan: {item.importance:.2f} | Keyakinan: {item.confidence:.2f}",
            f"Dibuat: {item.created_at[:19]} | Diperbarui: {item.updated_at[:19]} | Diakses: {(item.last_accessed_at or '-')[:19]} | Kedaluwarsa: {(item.expires_at or 'Tidak ada')[:19]}",
        ]
        if history:
            lines.append("Riwayat terbaru:")
            for h in history[:4]:
                if h.old_value is not None and h.new_value is not None and h.old_value != h.new_value:
                    change_part = f" ({h.old_value} -> {h.new_value})"
                else:
                    change_part = ""
                lines.append(f"  - [{h.timestamp[:19]}] {h.action}{change_part}: {h.reason}")
        self._inspector_text.setPlainText("\n".join(lines))

    def _edit_selected(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        dlg = MemoryEditDialog(item, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        try:
            self._manager.update_memory(
                item.memory_id,
                memory_value=dlg.edited_value,
                category=dlg.edited_category,
                importance=dlg.edited_importance,
                detail=dlg.edited_detail,
            )
            self.refresh_memories()
            self._set_feedback("Memori berhasil diperbarui.")
        except (MemoryPolicyRejectedError, MemoryStoreError) as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _archive_or_restore_selected(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        if item.status == MemoryStatus.ARCHIVED.value:
            self._manager.restore_memory(item.memory_id)
            self._set_feedback("Memori diaktifkan kembali.")
        else:
            self._manager.archive_memory(item.memory_id)
            self._set_feedback("Memori diarsipkan (tidak lagi diambil ke prompt).")
        self.refresh_memories()

    def _delete_selected(self) -> None:
        item = self._selected_item()
        if item is None:
            return
        self._manager.delete_memory(item.memory_id)
        self.refresh_memories()
        self._set_feedback("Memori dihapus permanen dan tidak akan diambil kembali.")

    # ------------------------------------------------------------------
    # Tab 2 Actions: People
    # ------------------------------------------------------------------

    def _selected_person(self) -> Optional[PersonRecord]:
        rows = self._people_table.selectionModel().selectedRows() if self._people_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_people):
            return self._displayed_people[idx]
        return None

    def _select_person(self, person_id: Optional[str]) -> None:
        """Keep showing the same person after a reload, wherever their row is now."""
        row = next((i for i, p in enumerate(self._displayed_people) if p.person_id == person_id), None)
        if row is None:
            self._people_table.clearSelection()
        else:
            self._people_table.selectRow(row)
        self._on_person_selected()

    def _person_relationship_status_summary(
        self, person: PersonRecord
    ) -> tuple[str, Optional[RelationshipRecord], list[RelationshipRecord]]:
        """Format relationship state + owner verification provenance for Tab 2."""
        base_state = _RELATIONSHIP_STATE_DISPLAY.get(
            person.relationship_status, person.relationship_status
        )
        records: list[RelationshipRecord] = []
        if self._manager.active_profile.is_owner:
            records = SocialMemory(self._manager).history(contact_id=person.person_id)
        status = self._registry.attributes(person).verification_status
        if status is RelationshipStatus.UNKNOWN:
            return base_state, None, records
        current = next((r for r in records if r.is_current and r.status is status), None)
        return f"{base_state} · {_RELATIONSHIP_VERIFICATION_DISPLAY[status]}", current, records

    def _source_note(self, source: Optional[InfoSource], told_at: Optional[str] = None) -> str:
        own_space = not self._manager.active_profile.is_owner
        if source is InfoSource.SPEAKER_STATEMENT and own_space:
            source = InfoSource.OWNER_STATEMENT  # the one whose memory this is
        when = f", {_local_time(told_at)}" if told_at else ""
        return f"({_SOURCE_DISPLAY[source or InfoSource.UNKNOWN]}{when})"

    def _on_person_selected(self) -> None:
        person = self._selected_person()
        if person is None:
            self._people_inspector.clear()
            return
        sections = (
            self._describe_identity(person),
            self._describe_facts(person),
            self._describe_stories(person),
            self._describe_relationship_history(person),
            self._describe_record(person),
        )
        self._people_inspector.setPlainText("\n\n".join("\n".join(s) for s in sections if s))

    def _describe_identity(self, person: PersonRecord) -> list[str]:
        about: PersonAttributes = self._registry.attributes(person)
        aliases = ", ".join(
            f"{alias} {self._source_note(source)}"
            for alias, source in zip(about.aliases, about.alias_sources)
        )
        nickname = (
            f"{about.owner_given_nickname} {self._source_note(about.nickname_source)}"
            if about.owner_given_nickname
            else "belum ada"
        )
        lines = [
            "SIAPA DIA",
            f"Nama utama: {about.canonical_name} {self._source_note(about.name_source)}",
            f"Alias: {aliases or 'belum ada'}",
            f"Panggilan darimu: {nickname}",
        ]
        if about.name_chosen_by_themself:
            lines.append(f"Nama yang dia pilih sendiri: {about.name_chosen_by_themself}")
        relation = RELATIONSHIP_DISPLAY_ID.get(person.relationship_to_user, person.relationship_to_user)
        status, record, _history = self._person_relationship_status_summary(person)
        line = f"Hubungan denganmu: {relation} | Status: {status}" if about.relationship_type else "Hubungan denganmu: belum disebut"
        if record is not None:
            line += f" | Sumber: {record.source} | Waktu: {_local_time(record.verified_at or record.valid_from)}"
        return [*lines, line]

    def _describe_facts(self, person: PersonRecord) -> list[str]:
        from core.person_facts import PERSON_FACT_LABELS_ID

        if not person.facts:
            return [
                "DETAIL FAKTA (0)",
                f'Belum ada. Yang dicatat di sini misalnya "{person.effective_reference} suka kopi" atau info kuliah/prodi.',
            ]
        lines = [f"DETAIL FAKTA ({len(person.facts)})"]
        for fact in person.facts:
            label = PERSON_FACT_LABELS_ID.get(fact.fact_key)
            if label and fact.fact_value:
                lines.append(
                    f"- {label}: {fact.fact_value} [{fact.fact_key}] {self._source_note(fact.source, fact.told_at)}"
                )
            else:
                lines.append(f"- {fact.text} {self._source_note(fact.source, fact.told_at)}")
            if fact.history:
                prev_parts = [
                    f"{h.get('fact_value') or h.get('text')} ({_local_time(h.get('told_at'))})"
                    for h in fact.history[-3:]
                ]
                lines.append(f"  Riwayat sebelumnya: {', '.join(prev_parts)}")
        return lines

    def _describe_stories(self, person: PersonRecord) -> list[str]:
        stories = self._manager.longitudinal.list_episodes(
            status="non_deleted", person_id=person.person_id, limit=20
        )
        if not stories:
            return ["CERITA (0)", "Belum ada. Nama, panggilan, hubungan, dan fakta tidak dihitung sebagai cerita."]
        lines = [f"- [{story.occurred_date}] {story.topic}: {story.summary[:160]}" for story in stories[:3]]
        if len(stories) > 3:
            lines.append(f"dan {len(stories) - 3} lagi di tab Cerita Penting")
        return [f"CERITA ({len(stories)})", *lines]

    def _describe_relationship_history(self, person: PersonRecord) -> list[str]:
        _status, _record, records = self._person_relationship_status_summary(person)
        lines = [
            f"- [{_local_time(r.valid_from)}] {RELATIONSHIP_DISPLAY_ID.get(r.relationship, r.relationship)} "
            f"({r.status.value}, sumber: {r.source})"
            for r in records[:4]
        ]
        if not records:
            for change in person.relationship_history[-3:]:
                before, after = (
                    RELATIONSHIP_DISPLAY_ID.get(str(change.get(key)), str(change.get(key)))
                    for key in ("from_relationship", "to_relationship")
                )
                lines.append(f"- [{_local_time(change.get('changed_at'))}] {before} menjadi {after}")
        return ["RIWAYAT HUBUNGAN", *lines] if lines else []

    def _describe_record(self, person: PersonRecord) -> list[str]:
        lines = [
            "CATATAN",
            f"Pertama disebut: {_local_time(person.first_mentioned_at)} | "
            f"Terakhir disebut: {_local_time(person.last_mentioned_at)}",
            f"Pembeda: {person.disambiguator or '-'} | ID: {person.person_id}",
        ]
        merged = self._manager.longitudinal.list_merged_people(primary_id=person.person_id)
        if merged:
            lines.append(f"Catatan tergabung ({len(merged)}): {', '.join(m.canonical_name for m in merged)}")
        return lines

    def _add_alias_to_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        alias, ok = QInputDialog.getText(
            self,
            "Tambah Alias",
            f"Masukkan nama panggilan / alias baru untuk '{person.canonical_name}':",
        )
        if not ok or not alias.strip():
            return
        try:
            self._manager.longitudinal.add_person_alias(
                person.person_id,
                alias.strip(),
                set_as_preferred=False,
                source="user_manual_ui",
            )
            self.refresh_memories()
            self._set_feedback(f"Alias '{alias.strip()}' ditambahkan untuk '{person.canonical_name}'.")
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Alias Ditolak", str(exc))

    def _change_preferred_ref_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        new_pref, ok = QInputDialog.getText(
            self,
            "Ubah Panggilan Pilihan",
            f"Kamu memanggil '{person.canonical_name}' dengan nama apa? Kosongkan untuk memakai nama utama:",
            text=person.preferred_reference or "",
        )
        if not ok:
            return
        try:
            clean = new_pref.strip() or None
            self._manager.longitudinal.set_preferred_reference(
                person.person_id, clean, source="user_manual_ui"
            )
            self.refresh_memories()
            self._set_feedback(
                f"Panggilan pilihan untuk '{person.canonical_name}' diubah ke '{clean}'."
                if clean
                else f"Panggilan pilihan untuk '{person.canonical_name}' dihapus, nama utamanya yang dipakai."
            )
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _edit_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        dlg = PersonEditDialog(person, parent=self)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        store = self._manager.longitudinal
        refused = [fact for fact in dlg.edited_facts if not store.may_keep_fact(fact)]
        try:
            store.update_person(
                person.person_id,
                canonical_name=dlg.edited_name,
                preferred_reference=dlg.edited_preferred_reference,
                clear_preferred_reference=(dlg.edited_preferred_reference is None),
                aliases=dlg.edited_aliases,
                relationship_to_user=dlg.edited_relationship,
                relationship_status=dlg.edited_relationship_status,
                disambiguator=dlg.edited_disambiguator,
                facts=dlg.edited_facts,
            )
            self.refresh_memories()
            self._set_feedback(
                f"Informasi '{dlg.edited_name}' berhasil diperbarui."
                + (f" Tidak disimpan karena sensitif: {'; '.join(refused)}" if refused else "")
            )
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _merge_selected_person(self) -> None:
        duplicate = self._selected_person()
        if duplicate is None:
            return
        others = [p for p in self._displayed_people if p.person_id != duplicate.person_id]
        if not others:
            QMessageBox.information(
                self, "Gabungkan Orang", "Perlu minimal 2 orang aktif untuk digabungkan."
            )
            return
        labels = [p.display_label for p in others]
        choice, ok = QInputDialog.getItem(
            self,
            "Gabungkan Duplikat Orang",
            f"Gabungkan '{duplicate.display_label}' ke dalam catatan utama:",
            labels,
            0,
            False,
        )
        if not ok or not choice:
            return
        target_idx = labels.index(choice)
        primary = others[target_idx]
        self._manager.longitudinal.merge_people(primary.person_id, duplicate.person_id)
        self.refresh_memories()
        self._set_feedback(f"'{duplicate.canonical_name}' berhasil digabungkan ke '{primary.canonical_name}'.")

    def _unmerge_person_dialog(self) -> None:
        selected = self._selected_person()
        store = self._manager.longitudinal
        merged = (
            store.list_merged_people(primary_id=selected.person_id)
            if selected is not None
            else []
        )
        if not merged:
            merged = store.list_merged_people()
        if not merged:
            QMessageBox.information(
                self, "Pisahkan Gabungan", "Tidak ada catatan orang tergabung yang dapat dipisahkan."
            )
            return
        labels = [f"{m.canonical_name} (ID: {m.person_id[:8]})" for m in merged]
        choice, ok = QInputDialog.getItem(
            self,
            "Pisahkan Gabungan Orang",
            "Pilih catatan yang ingin dipisahkan kembali menjadi orang tersendiri:",
            labels,
            0,
            False,
        )
        if not ok or not choice:
            return
        target = merged[labels.index(choice)]
        restored, _primary = store.unmerge_person(target.person_id)
        self.refresh_memories()
        self._set_feedback(f"Catatan '{restored.canonical_name}' berhasil dipisahkan kembali menjadi aktif.")

    def _archive_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        self._manager.longitudinal.archive_person(person.person_id)
        self.refresh_memories()
        self._set_feedback(f"Catatan '{person.canonical_name}' diarsipkan.")

    def _delete_selected_person(self) -> None:
        person = self._selected_person()
        if person is None:
            return
        self._manager.longitudinal.delete_person(person.person_id)
        self.refresh_memories()
        self._set_feedback(
            f"Catatan '{person.canonical_name}' dihapus (cerita episodik terkait tetap dipertahankan)."
        )

    # ------------------------------------------------------------------
    # Tab 3 Actions: Important Stories (Episodes)
    # ------------------------------------------------------------------

    def _selected_episode(self) -> Optional[EpisodeRecord]:
        rows = self._episodes_table.selectionModel().selectedRows() if self._episodes_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_episodes):
            return self._displayed_episodes[idx]
        return None

    def _on_episode_selected(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            self._episodes_inspector.clear()
            return
        store = self._manager.longitudinal
        thread_map = {th.thread_id: th.title for th in self._displayed_threads}
        linked_title = thread_map.get(ep.linked_thread_id or "", "-")
        facts_str = "; ".join(ep.key_facts) if ep.key_facts else "-"
        chrono_str = (
            " -> ".join(f"[{c.get('date', '')}] {c.get('event', '')}" for c in ep.chronology)
            if ep.chronology
            else "-"
        )
        revisions = store.list_episode_revisions(ep.episode_id, limit=5)
        rev_str = (
            " | ".join(
                f"v{r.version_number} ({r.change_type}, {r.created_at[:10]})"
                for r in revisions
            )
            if revisions
            else "-"
        )
        lines = [
            f"ID: {ep.episode_id} | Tanggal: {ep.occurred_date} | Status: {ep.status} ({ep.resolution_state}) | Sumber: {ep.extraction_provenance}",
            f"Thread Terkait: {linked_title} | Orang Terkait: {', '.join(ep.people_names) or '-'}",
            f"Fakta Utama: {facts_str}",
            f"Kronologi: {chrono_str}",
            f"Perspektif / Perasaan: {ep.user_perspective or '-'} | Perasaan: {ep.user_stated_feelings or '-'}",
            f"Perkembangan Terbaru: {ep.latest_development or '-'}",
            f"Konteks Belum Selesai: {ep.unresolved_context or '-'}",
            f"Riwayat Revisi: {rev_str}",
        ]
        self._episodes_inspector.setPlainText("\n".join(lines))

    def _edit_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        new_summary, ok = QInputDialog.getText(
            self, "Edit Ringkasan Cerita", "Ringkasan cerita:", text=ep.summary
        )
        if not ok or not new_summary.strip():
            return
        try:
            self._manager.longitudinal.update_episode(ep.episode_id, summary=new_summary.strip())
            self.refresh_memories()
            self._set_feedback("Ringkasan cerita berhasil diperbarui.")
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _resolve_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        self._manager.longitudinal.mark_episode_resolved(ep.episode_id, "Ditandai selesai oleh pengguna")
        self.refresh_memories()
        self._set_feedback("Cerita ditandai selesai.")

    def _archive_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        self._manager.longitudinal.archive_episode(ep.episode_id)
        self.refresh_memories()
        self._set_feedback("Cerita diarsipkan.")

    def _delete_selected_episode(self) -> None:
        ep = self._selected_episode()
        if ep is None:
            return
        self._manager.longitudinal.delete_episode(ep.episode_id)
        self.refresh_memories()
        self._set_feedback("Cerita dihapus.")

    # ------------------------------------------------------------------
    # Tab 4 Actions: Ongoing Threads
    # ------------------------------------------------------------------

    def _selected_thread(self) -> Optional[ThreadRecord]:
        rows = self._threads_table.selectionModel().selectedRows() if self._threads_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_threads):
            return self._displayed_threads[idx]
        return None

    def _on_thread_selected(self) -> None:
        th = self._selected_thread()
        if th is None:
            self._threads_inspector.clear()
            return
        explained = "; ".join(th.already_explained) if th.already_explained else "-"
        lines = [
            f"ID: {th.thread_id} | Mode: {th.user_preference_mode} | Pertama: {th.first_discussed_at[:19]}",
            f"Sudah dijelaskan pengguna: {explained}",
        ]
        self._threads_inspector.setPlainText("\n".join(lines))

    def _resolve_selected_thread(self) -> None:
        th = self._selected_thread()
        if th is None:
            return
        self._manager.longitudinal.mark_thread_resolved(th.thread_id, resolution_note="Ditandai selesai oleh pengguna")
        self.refresh_memories()
        self._set_feedback("Topik ditandai selesai.")

    def _archive_selected_thread(self) -> None:
        th = self._selected_thread()
        if th is None:
            return
        self._manager.longitudinal.archive_thread(th.thread_id)
        self.refresh_memories()
        self._set_feedback("Topik diarsipkan.")

    def _delete_selected_thread(self) -> None:
        th = self._selected_thread()
        if th is None:
            return
        self._manager.longitudinal.delete_thread(th.thread_id)
        self.refresh_memories()
        self._set_feedback("Topik dihapus.")

    # ------------------------------------------------------------------
    # Tab 5 Actions: Personal Preferences
    # ------------------------------------------------------------------

    def _save_quick_addressing_preferences(self) -> None:
        if not self._manager.persistence_allowed():
            self._set_feedback("Tidak disimpan: pemilik perangkat mematikan memori untukmu.")
            return
        pref_name = self._pref_name_input.text().strip()
        pronoun_style = str(self._pronoun_combo.currentData() or "auto_mirror")
        if pref_name:
            self._manager.longitudinal.set_preferred_name(
                pref_name, allow_user_manual_edit=True
            )
        self._manager.save_candidate(
            MemoryCandidate(
                category=MemoryCategory.PREFERENCE.value,
                memory_key="preference.pronoun_style",
                memory_value=pronoun_style,
                confidence=0.98,
                importance=0.90,
                extraction_method="user_manual",
            ),
            allow_user_manual_edit=True,
        )
        self.refresh_memories()
        self._set_feedback("Preferensi nama panggilan & gaya sapaan tersimpan.")

    def _delete_selected_preference(self) -> None:
        rows = self._prefs_table.selectionModel().selectedRows() if self._prefs_table.selectionModel() else []
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_prefs):
            item = self._displayed_prefs[idx]
            self._manager.delete_memory(item.memory_id)
            self.refresh_memories()
            self._set_feedback("Preferensi dihapus.")

    # ------------------------------------------------------------------
    # Tab 6 Actions: Sensitive Information (DPAPI Encrypted)
    # ------------------------------------------------------------------

    def _selected_sensitive(self) -> Optional[SensitiveRecordMeta]:
        rows = self._sensitive_table.selectionModel().selectedRows() if self._sensitive_table.selectionModel() else []
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_sensitive):
            return self._displayed_sensitive[idx]
        return None

    def _toggle_reveal_sensitive(self) -> None:
        meta = self._selected_sensitive()
        if meta is None:
            return
        if meta.record_id in self._revealed_sensitive_ids:
            self._revealed_sensitive_ids.pop(meta.record_id, None)
            self._render_sensitive_table()
            self._set_feedback("Nilai sensitif disembunyikan kembali.")
            return
        if not self._may_read_sensitive():
            return
        try:
            plaintext = self._manager.longitudinal.reveal_sensitive_record(meta.record_id)
            if plaintext is not None:
                self._revealed_sensitive_ids[meta.record_id] = plaintext
                self._render_sensitive_table()
                self._set_feedback("Nilai sensitif didekripsi sementara untuk ditinjau.")
        except SensitiveCryptoUnavailableError as exc:
            QMessageBox.warning(self, "Dekripsi Tidak Tersedia", str(exc))

    def _may_read_sensitive(self) -> bool:
        speaker = self._manager.active_speaker
        if speaker.permissions.sensitive_records:
            return True
        self._set_feedback(sensitive_data_reply(speaker))
        return False

    def _edit_selected_sensitive(self) -> None:
        meta = self._selected_sensitive()
        if meta is None or not self._may_read_sensitive():
            return
        current_val = ""
        try:
            current_val = self._manager.longitudinal.reveal_sensitive_record(meta.record_id) or ""
        except SensitiveCryptoUnavailableError:
            pass
        new_val, ok = QInputDialog.getText(
            self, f"Edit {meta.label}", "Nilai baru (akan dienkripsi DPAPI):", text=current_val
        )
        if not ok or not new_val.strip():
            return
        try:
            self._manager.longitudinal.update_sensitive_record(
                meta.record_id, plaintext_value=new_val.strip()
            )
            self.refresh_memories()
            self._set_feedback(f"'{meta.label}' berhasil diperbarui dan dienkripsi ulang.")
        except (MemoryPolicyRejectedError, SensitiveCryptoUnavailableError) as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _delete_selected_sensitive(self) -> None:
        meta = self._selected_sensitive()
        if meta is None:
            return
        self._manager.longitudinal.delete_sensitive_record(meta.record_id)
        self.refresh_memories()
        self._set_feedback(f"Informasi sensitif '{meta.label}' telah dihapus permanen.")

    def _delete_all_sensitive(self, *, skip_confirmation: bool = False) -> int:
        if not skip_confirmation:
            reply = QMessageBox.question(
                self,
                "Hapus Semua Informasi Sensitif",
                "Hapus permanen seluruh informasi sensitif terenkripsi? Memori profil dan cerita biasa tidak ikut terhapus.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return 0
        removed = self._manager.longitudinal.delete_all_sensitive_records()
        self.refresh_memories()
        self._set_feedback(f"{removed} catatan informasi sensitif telah dihapus permanen.")
        return removed

    # ------------------------------------------------------------------
    # Global Clear All & Local JSON Export
    # ------------------------------------------------------------------

    def _clear_all_memories(self, *, skip_confirmation: bool = False) -> None:
        if not skip_confirmation:
            reply = QMessageBox.question(
                self,
                "Konfirmasi Hapus Semua Memori",
                "Hapus permanen seluruh memori pribadi (termasuk orang, cerita, topik, dan info sensitif) "
                "yang tersimpan secara lokal? Tindakan ini tidak dapat dibatalkan.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if reply != QMessageBox.StandardButton.Yes:
                return
        count = self._manager.clear_all_memories()
        self.refresh_memories()
        self._set_feedback(f"Seluruh memori ({count} item) telah dihapus secara permanen.")

    def _export_local(self) -> Path:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        profile_dir = self._export_dir / self._manager.active_profile.profile_id
        out_path = profile_dir / f"cassandra_memories_{stamp}.json"
        written = self._manager.export_memories_local(out_path)
        self._set_feedback(f"Diekspor lokal ke: {written}")
        return written

    # ------------------------------------------------------------------
    # Tab 7: Persistent Interaction Rules (M5.3.4 + M5.3.5)
    # ------------------------------------------------------------------

    def _build_rules_tab(self) -> QWidget:
        page = QWidget(self)
        layout = QVBoxLayout(page)
        layout.setContentsMargins(10, 10, 10, 10)
        layout.setSpacing(8)

        self._rules_diag_label = QLabel("InteractionRuleEngine: Memuat...", page)
        self._rules_diag_label.setObjectName("mutedHint")
        self._rules_diag_label.setWordWrap(True)
        layout.addWidget(self._rules_diag_label)

        search_row = QHBoxLayout()
        self._rules_search = QLineEdit(page)
        self._rules_search.setPlaceholderText("Cari berdasarkan trigger, respons, atau tipe aturan...")
        self._rules_search.textChanged.connect(lambda _t: self.refresh_memories())
        search_row.addWidget(self._rules_search, 1)

        self._rules_status_filter = QComboBox(page)
        self._rules_status_filter.addItem("Semua Status", "all")
        self._rules_status_filter.addItem("Aktif Saja", "active")
        self._rules_status_filter.addItem("Nonaktif Saja", "disabled")
        self._rules_status_filter.currentIndexChanged.connect(lambda _i: self.refresh_memories())
        search_row.addWidget(self._rules_status_filter)
        layout.addLayout(search_row)

        self._rules_table = QTableWidget(0, 8, page)
        self._rules_table.setHorizontalHeaderLabels(
            [
                "Tipe",
                "Trigger",
                "Respons / Perilaku",
                "Status",
                "Dibuat",
                "Terakhir Aktif",
                "Jumlah Aktif",
                "Persistensi",
            ]
        )
        self._rules_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._rules_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._rules_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._rules_table.verticalHeader().setVisible(False)
        self._rules_table.itemSelectionChanged.connect(self._on_rule_selected)
        rhdr = self._rules_table.horizontalHeader()
        rhdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        rhdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(6, QHeaderView.ResizeMode.ResizeToContents)
        rhdr.setSectionResizeMode(7, QHeaderView.ResizeMode.ResizeToContents)
        layout.addWidget(self._rules_table, 1)

        self._rules_inspector = QPlainTextEdit(page)
        self._rules_inspector.setReadOnly(True)
        self._rules_inspector.setMaximumHeight(92)
        self._rules_inspector.setPlaceholderText(
            "Pilih salah satu aturan interaksi untuk melihat detail lengkap, sumber, dan status persistensi..."
        )
        layout.addWidget(self._rules_inspector)

        btn_row = QHBoxLayout()
        self._add_rule_btn = QPushButton("Tambah Aturan", page)
        self._add_rule_btn.setObjectName("primaryButton")
        self._add_rule_btn.clicked.connect(self._add_interaction_rule)
        btn_row.addWidget(self._add_rule_btn)

        self._edit_rule_btn = QPushButton("Edit", page)
        self._edit_rule_btn.clicked.connect(self._edit_selected_rule)
        btn_row.addWidget(self._edit_rule_btn)

        self._enable_rule_btn = QPushButton("Aktifkan", page)
        self._enable_rule_btn.clicked.connect(self._enable_selected_rule)
        btn_row.addWidget(self._enable_rule_btn)

        self._disable_rule_btn = QPushButton("Nonaktifkan", page)
        self._disable_rule_btn.clicked.connect(self._disable_selected_rule)
        btn_row.addWidget(self._disable_rule_btn)

        self._delete_rule_btn = QPushButton("Hapus", page)
        self._delete_rule_btn.setObjectName("dangerButton")
        self._delete_rule_btn.clicked.connect(self._delete_selected_rule)
        btn_row.addWidget(self._delete_rule_btn)
        btn_row.addStretch(1)
        layout.addLayout(btn_row)
        return page

    def _selected_rule(self) -> Optional[Any]:
        rows = (
            self._rules_table.selectionModel().selectedRows()
            if self._rules_table.selectionModel()
            else []
        )
        if not rows:
            return None
        idx = rows[0].row()
        if 0 <= idx < len(self._displayed_rules):
            return self._displayed_rules[idx]
        return None

    def _update_rule_action_buttons(self) -> None:
        rule = self._selected_rule()
        has_sel = rule is not None
        self._edit_rule_btn.setEnabled(has_sel)
        self._delete_rule_btn.setEnabled(has_sel)
        self._enable_rule_btn.setEnabled(has_sel and not rule.enabled)
        self._disable_rule_btn.setEnabled(has_sel and rule.enabled)

    def _on_rule_selected(self) -> None:
        self._update_rule_action_buttons()
        rule = self._selected_rule()
        if rule is None:
            self._rules_inspector.clear()
            return
        lines = [
            f"ID: {rule.rule_id} | Tipe: {rule.rule_type} | Aksi: {rule.action_type} | Status: {'Aktif' if rule.enabled else 'Nonaktif'} | Persistensi: {rule.persistence_status}",
            f"Trigger: {rule.trigger_text} (normalisasi: {rule.normalized_trigger} | mode: {rule.match_mode})",
            f"Respons: {rule.response_text}",
            f"Sumber: {rule.source_provenance} | Dibuat: {rule.created_at[:19]} | Diperbarui: {rule.updated_at[:19]} | Terakhir aktif: {(rule.last_triggered_at or '-')[:19]} ({rule.trigger_count}x)",
        ]
        self._rules_inspector.setPlainText("\n".join(lines))

    def _add_interaction_rule(self) -> None:
        trig, ok1 = QInputDialog.getText(
            self, "Tambah Aturan Interaksi", "Frasa pemicu (trigger):"
        )
        if not ok1 or not trig.strip():
            return
        resp, ok2 = QInputDialog.getText(
            self, "Tambah Aturan Interaksi", "Respons persis yang diinginkan:"
        )
        if not ok2 or not resp.strip():
            return
        try:
            self._manager.interaction_rules.save_rule(
                trigger_text=trig.strip(),
                response_text=resp.strip(),
                source_provenance="manual_ui",
            )
            self._manager.interaction_rule_engine.ensure_consistent()
            self.refresh_memories()
            self._set_feedback("Aturan interaksi berhasil ditambahkan dan dimuat ke runtime.")
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Aturan Ditolak", str(exc))

    def _edit_selected_rule(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            return
        new_resp, ok = QInputDialog.getText(
            self,
            "Edit Respons Aturan",
            f"Respons baru untuk trigger '{rule.trigger_text}':",
            text=rule.response_text,
        )
        if not ok or not new_resp.strip():
            return
        try:
            self._manager.interaction_rules.update_rule(
                rule.rule_id, response_text=new_resp.strip()
            )
            self._manager.interaction_rule_engine.ensure_consistent()
            self.refresh_memories()
            self._set_feedback("Aturan interaksi berhasil diperbarui.")
        except MemoryPolicyRejectedError as exc:
            QMessageBox.warning(self, "Pembaruan Ditolak", str(exc))

    def _enable_selected_rule(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            return
        self._manager.interaction_rules.set_rule_enabled(rule.rule_id, True)
        self._manager.interaction_rule_engine.ensure_consistent()
        self.refresh_memories()
        self._set_feedback(f"Aturan '{rule.trigger_text}' diaktifkan.")

    def _disable_selected_rule(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            return
        self._manager.interaction_rules.set_rule_enabled(rule.rule_id, False)
        self._manager.interaction_rule_engine.ensure_consistent()
        self.refresh_memories()
        self._set_feedback(f"Aturan '{rule.trigger_text}' dinonaktifkan.")

    def _toggle_selected_rule(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            return
        if rule.enabled:
            self._disable_selected_rule()
        else:
            self._enable_selected_rule()

    def _delete_selected_rule(self) -> None:
        rule = self._selected_rule()
        if rule is None:
            return
        deleted = self._manager.interaction_rules.delete_rule(rule.rule_id)
        self._manager.interaction_rule_engine.ensure_consistent()
        self.refresh_memories()
        if deleted:
            self._set_feedback(f"Aturan '{rule.trigger_text}' telah dihapus permanen dari SQLite & runtime.")
