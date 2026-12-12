"""People CASSANDRA knows, for the device owner (M5.6, M5.6.2).

The list is the person registry: everybody who talked to CASSANDRA and gave a name, and
people the owner only told stories about. It is not a list of accounts, so nobody is
added or selected here. Every action passes the active speaker's profile to the store,
which refuses anyone but the owner.
"""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from continual_learning.memory.longitudinal_memory import RELATIONSHIP_DISPLAY_ID
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.person_registry import Person, PersonRegistry
from continual_learning.social_memory import RelationshipRecord, RelationshipStatus, SocialMemory
from continual_learning.user_profiles import (
    GUEST_PROFILE_ID,
    ConsentState,
    LinkEvidence,
    OwnershipReview,
    ProfileError,
    UserProfile,
    Visit,
)
from desktop.ui.memory_dialog import _MEMORY_QSS

logger = logging.getLogger(__name__)

_MONTHS_ID = (
    "Jan", "Feb", "Mar", "Apr", "Mei", "Jun", "Jul", "Agu", "Sep", "Okt", "Nov", "Des",
)
_COLUMNS = ("Nama", "Hubungan", "Obrolan", "Memori", "Cerita", "Terakhir ngobrol", "Status")

_RELATIONSHIP_STATUS_ID = {
    RelationshipStatus.SELF_CLAIMED: "belum kamu pastikan",
    RelationshipStatus.OWNER_CONFIRMED: "kamu pastikan",
    RelationshipStatus.OWNER_CORRECTED: "kamu perbaiki",
    RelationshipStatus.DISPUTED: "tidak cocok dengan catatanmu",
    RelationshipStatus.OUTDATED: "sudah tidak berlaku",
}
_CONSENT_STATUS_ID = {
    ConsentState.NOT_ASKED.value: "Belum memberi izin",
    ConsentState.DECLINED.value: "Tidak mau diingat",
}

_REVIEW_REASONS_ID = {
    "introduced_as_other_person": "Penulisnya memperkenalkan diri dengan nama orang lain",
    "shared_usage_mentioned": "Menyebut orang lain pernah memakai aplikasi ini",
    "speaker_corrected": "Cerita ini sempat ditambah oleh orang yang salah dikenali",
}

_DIALOG_QSS = _MEMORY_QSS + """
QPushButton:focus, QLineEdit:focus, QComboBox:focus, QTableWidget:focus, QListWidget:focus {
    border: 2px solid #7DD3FC;
}
QPushButton:disabled {
    color: #64748B;
}
QTableWidget::item:selected, QListWidget::item:selected {
    background-color: #164E6E;
    color: #F8FAFC;
}
QListWidget {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid rgba(71, 85, 105, 0.50);
    border-radius: 7px;
    font-size: 11.5px;
}
"""


def format_last_active(iso_utc: Optional[str], *, now: Optional[datetime] = None) -> str:
    """Local, readable form of the last conversation start."""
    if not iso_utc:
        return "belum pernah"
    moment = datetime.fromisoformat(iso_utc).astimezone()
    today = (now or datetime.now()).astimezone().date()
    days = (today - moment.date()).days
    if days == 0:
        return f"hari ini {moment:%H.%M}"
    if days == 1:
        return f"kemarin {moment:%H.%M}"
    return f"{moment.day} {_MONTHS_ID[moment.month - 1]} {moment.year}"


def _relationship_label(relationship: str) -> str:
    return RELATIONSHIP_DISPLAY_ID.get(relationship, relationship)


def _describe_visit(visit: Visit) -> str:
    parts = [f"{visit.turn_count} pesan."]
    if visit.topics:
        parts.append(f"Topik: {', '.join(visit.topics)}.")
    if visit.highlights:
        quotes = ", ".join('"' + str(h["text"]) + '"' for h in visit.highlights)
        parts.append(f"Katanya: {quotes}")
    return " ".join(parts)


def _describe_record(record: RelationshipRecord) -> str:
    told = "dari kamu" if record.source == "owner" else "pengakuan sendiri"
    text = f"{_relationship_label(record.relationship)}, {told}, {_RELATIONSHIP_STATUS_ID[record.status]}"
    if record.valid_until:
        text += f" sejak {format_last_active(record.valid_until)}"
    return f"{text}." + (f' "{record.statement}"' if record.statement else "")


def _make_table(columns: tuple[str, ...], stretch: int, parent: QWidget) -> QTableWidget:
    table = QTableWidget(0, len(columns), parent)
    table.setHorizontalHeaderLabels(list(columns))
    table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
    table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
    table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setTabKeyNavigation(False)
    table.verticalHeader().setVisible(False)
    header = table.horizontalHeader()
    header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(stretch, QHeaderView.ResizeMode.Stretch)
    header.sectionResized.connect(lambda *_: table.resizeRowsToContents())
    return table


def _confirm(parent: QWidget, title: str, text: str) -> bool:
    return (
        QMessageBox.question(
            parent,
            title,
            text,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        == QMessageBox.StandardButton.Yes
    )


class StoredDataDialog(QDialog):
    """What CASSANDRA stored from conversations with one person. Vault values stay hidden.

    ``person`` is None for conversations with people who gave no name of their own.
    """

    def __init__(
        self, memory_manager: MemoryManager, person: Optional[Person], parent: QWidget
    ) -> None:
        super().__init__(parent)
        self._manager = memory_manager
        self._profile = person.profile if person else memory_manager.profiles.get_guest()
        assert self._profile is not None
        self._profile_id = self._profile.profile_id
        self._social = SocialMemory(memory_manager)
        self._deleters: list[Callable[[], object]] = []
        heading = f"Yang tersimpan dari {person.name}" if person else "Obrolan tanpa nama"
        self.setWindowTitle(f"CASSANDRA: {heading}")
        self.setMinimumSize(640, 420)
        self.setStyleSheet(_DIALOG_QSS)

        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(10)
        title = QLabel(heading, self)
        title.setObjectName("titleLabel")
        root.addWidget(title)
        hint = QLabel(
            f"{person.name} tahu bahwa kamu bisa melihat catatan ini. "
            "Nilai yang terenkripsi tidak ditampilkan."
            if person and self._profile.has_memory_space
            else "Isi obrolannya tidak disimpan. Yang ada hanya waktu, topik umum, dan pengakuan "
            "tentang hubungannya denganmu.",
            self,
        )
        hint.setWordWrap(True)
        hint.setObjectName("mutedHint")
        root.addWidget(hint)
        self._empty = QLabel("Belum ada yang tersimpan.", self)
        root.addWidget(self._empty)
        self._table = _make_table(("Jenis", "Isi", "Waktu"), 1, self)
        self._table.setWordWrap(True)
        root.addWidget(self._table, 1)

        bottom = QHBoxLayout()
        self._delete_button = QPushButton("Hapus yang dipilih", self)
        self._delete_button.setObjectName("dangerButton")
        self._delete_button.clicked.connect(self._delete_selected)
        bottom.addWidget(self._delete_button)
        bottom.addStretch(1)
        close_button = QPushButton("Tutup", self)
        close_button.clicked.connect(self.accept)
        bottom.addWidget(close_button)
        root.addLayout(bottom)
        for button in (self._delete_button, close_button):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setAutoDefault(False)
        self.refresh()

    def refresh(self) -> None:
        manager, store = self._manager, self._manager.longitudinal
        rows: list[tuple[str, str, str, Callable[[], object]]] = []
        actor = manager.active_profile
        for visit in manager.profiles.list_visits(actor=actor, profile_id=self._profile_id):
            name = f"{visit.name}. " if self._profile.is_guest and visit.name else ""
            rows.append(
                ("Kunjungan", name + _describe_visit(visit), visit.started_at,
                 lambda i=visit.session_id: manager.profiles.delete_visit(i, actor=actor))
            )
        for record in [] if self._profile.is_guest else self._social.history(profile=self._profile):
            rows.append(
                ("Hubungan", _describe_record(record), record.valid_from,
                 lambda i=record.record_id: self._social.delete_record(i, actor=actor))
            )
        with manager.profile_context.bound(self._profile_id):
            for item in manager.list_memories(limit=300):
                rows.append(
                    ("Memori", item.memory_value, item.updated_at,
                     lambda i=item.memory_id: manager.delete_memory(i))
                )
            for episode in store.list_episodes(status="non_deleted", limit=200):
                rows.append(
                    ("Cerita", episode.summary, episode.updated_at,
                     lambda i=episode.episode_id: store.delete_episode(i))
                )
            for thread in store.list_threads(status="all", limit=200):
                rows.append(
                    ("Topik", thread.title, thread.updated_at,
                     lambda i=thread.thread_id: store.delete_thread(i))
                )
            for contact in store.list_people(status="active", limit=200):
                relation = RELATIONSHIP_DISPLAY_ID.get(
                    contact.relationship_to_user, contact.relationship_to_user
                )
                rows.append(
                    ("Orang", f"{contact.canonical_name} ({relation})", contact.updated_at,
                     lambda i=contact.person_id: store.delete_person(i))
                )
            for rule in manager.interaction_rules.list_rules():
                rows.append(
                    ("Aturan", f"{rule.trigger_text}: {rule.response_text}", rule.updated_at,
                     lambda i=rule.rule_id: manager.interaction_rules.delete_rule(i))
                )
            for record in store.list_sensitive_records():
                rows.append(
                    ("Sensitif", f"{record.label} (terenkripsi)", record.updated_at,
                     lambda i=record.record_id: store.delete_sensitive_record(i))
                )
        self._table.setRowCount(len(rows))
        for index, (kind, text, updated, _delete) in enumerate(rows):
            for column, value in enumerate((kind, text, format_last_active(updated))):
                self._table.setItem(index, column, QTableWidgetItem(value))
        self._table.resizeRowsToContents()
        self._deleters = [row[3] for row in rows]
        self._empty.setVisible(not rows)
        self._table.setVisible(bool(rows))
        self._delete_button.setEnabled(bool(rows))
        if rows:
            self._table.selectRow(0)

    def _delete_selected(self) -> None:
        row = self._table.currentRow()
        if not 0 <= row < len(self._deleters) or not _confirm(
            self, "Hapus catatan", "Catatan ini akan dihapus permanen. Lanjutkan?"
        ):
            return
        with self._manager.profile_context.bound(self._profile_id):
            self._deleters[row]()
        self._profile = self._manager.profiles.get(self._profile_id)
        self.refresh()


class PeopleDialog(QDialog):
    """Names, permissions, and stored data of the people CASSANDRA knows."""

    def __init__(self, memory_manager: MemoryManager, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._manager = memory_manager
        self._registry = PersonRegistry(memory_manager)
        self._social = SocialMemory(memory_manager)
        self._people: list[Person] = []
        self._reviews: list[OwnershipReview] = []
        self.setWindowTitle("CASSANDRA: Orang yang dikenal")
        self.setMinimumWidth(820)
        self.setStyleSheet(_DIALOG_QSS)
        self._build_ui()
        self.refresh()

    # ------------------------------------------------------------------
    # Layout
    # ------------------------------------------------------------------

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(18, 16, 18, 16)
        root.setSpacing(12)

        title = QLabel("Orang yang dikenal", self)
        title.setObjectName("titleLabel")
        root.addWidget(title)
        hint = QLabel(
            "CASSANDRA mengenali orang hanya dari isi pesan. Mikrofon dan kamera tidak dipakai. "
            "Nama, waktu, dan topik umum obrolan selalu dicatat. Isinya baru disimpan setelah "
            "orangnya setuju.",
            self,
        )
        hint.setObjectName("mutedHint")
        hint.setWordWrap(True)
        root.addWidget(hint)

        self._table = _make_table(_COLUMNS, 0, self)
        self._table.setMinimumHeight(150)
        self._table.itemSelectionChanged.connect(self._on_selection_changed)
        root.addWidget(self._table, 1)

        self._empty_hint = QLabel(
            "Belum ada orang lain. Kalau seseorang ngobrol di sini dan menyebutkan namanya, "
            "dia muncul di daftar ini.",
            self,
        )
        self._empty_hint.setWordWrap(True)
        root.addWidget(self._empty_hint)

        self._mentioned_hint = QLabel("", self)
        self._mentioned_hint.setWordWrap(True)
        root.addWidget(self._mentioned_hint)

        self._detail = QFrame(self)
        self._detail.setObjectName("card")
        detail = QVBoxLayout(self._detail)
        detail.setContentsMargins(14, 12, 14, 12)
        detail.setSpacing(9)
        name_row = QHBoxLayout()
        name_label = QLabel("Nama panggilan", self._detail)
        self._name_input = QLineEdit(self._detail)
        self._name_input.setMaxLength(40)
        self._name_input.returnPressed.connect(self._rename)
        name_label.setBuddy(self._name_input)
        name_row.addWidget(name_label)
        name_row.addWidget(self._name_input, 1)
        self._rename_button = QPushButton("Simpan nama", self._detail)
        self._rename_button.clicked.connect(self._rename)
        name_row.addWidget(self._rename_button)
        detail.addLayout(name_row)

        relation_row = QHBoxLayout()
        self._relation_label = QLabel("Hubungan denganmu", self._detail)
        self._relation_combo = QComboBox(self._detail)
        self._relation_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        for value, label in RELATIONSHIP_DISPLAY_ID.items():
            self._relation_combo.addItem(label, value)
        self._relation_label.setBuddy(self._relation_combo)
        relation_row.addWidget(self._relation_label)
        relation_row.addWidget(self._relation_combo, 1)
        self._relation_button = QPushButton("Pastikan hubungan", self._detail)
        self._relation_button.clicked.connect(self._confirm_relationship)
        relation_row.addWidget(self._relation_button)
        self._separate_button = QPushButton("Bukan orang yang kukenal", self._detail)
        self._separate_button.clicked.connect(self._separate_person)
        relation_row.addWidget(self._separate_button)
        detail.addLayout(relation_row)
        self._relation_note = QLabel("", self._detail)
        self._relation_note.setWordWrap(True)
        detail.addWidget(self._relation_note)

        self._memory_checkbox = QCheckBox("CASSANDRA boleh mengingat obrolannya", self._detail)
        self._self_delete_checkbox = QCheckBox(
            "Boleh menghapus seluruh datanya sendiri", self._detail
        )
        self._active_checkbox = QCheckBox(
            "Pakai ingatan ini saat orangnya dikenali lagi", self._detail
        )
        self._permission_boxes = (
            self._memory_checkbox, self._self_delete_checkbox, self._active_checkbox
        )
        for box in self._permission_boxes:
            box.setCursor(Qt.CursorShape.PointingHandCursor)
            box.clicked.connect(self._save_permissions)
            detail.addWidget(box)

        data_row = QHBoxLayout()
        self._view_button = QPushButton("Lihat yang tersimpan", self._detail)
        self._view_button.clicked.connect(self._view_data)
        data_row.addWidget(self._view_button)
        data_row.addStretch(1)
        self._erase_button = QPushButton("Hapus semua datanya", self._detail)
        self._erase_button.setObjectName("dangerButton")
        self._erase_button.clicked.connect(self._erase_data)
        data_row.addWidget(self._erase_button)
        self._forget_button = QPushButton("Lupakan orang ini", self._detail)
        self._forget_button.setObjectName("dangerButton")
        self._forget_button.clicked.connect(self._forget_person)
        data_row.addWidget(self._forget_button)
        detail.addLayout(data_row)
        root.addWidget(self._detail)

        self._review_card = QFrame(self)
        self._review_card.setObjectName("card")
        review = QVBoxLayout(self._review_card)
        review.setContentsMargins(14, 12, 14, 12)
        review.setSpacing(8)
        self._review_title = QLabel("", self._review_card)
        self._review_title.setObjectName("sectionTitle")
        review.addWidget(self._review_title)
        review_hint = QLabel(
            "Isinya membuat CASSANDRA ragu siapa yang menulisnya.", self._review_card
        )
        review_hint.setObjectName("mutedHint")
        review.addWidget(review_hint)
        self._review_list = QListWidget(self._review_card)
        self._review_list.setWordWrap(True)
        self._review_list.setMaximumHeight(120)
        self._review_list.currentRowChanged.connect(self._on_review_selected)
        review.addWidget(self._review_list)
        assign_row = QHBoxLayout()
        assign_label = QLabel("Milik", self._review_card)
        self._assign_combo = QComboBox(self._review_card)
        self._assign_combo.setCursor(Qt.CursorShape.PointingHandCursor)
        assign_label.setBuddy(self._assign_combo)
        assign_row.addWidget(assign_label)
        assign_row.addWidget(self._assign_combo, 1)
        self._assign_button = QPushButton("Tetapkan pemilik", self._review_card)
        self._assign_button.setObjectName("primaryButton")
        self._assign_button.clicked.connect(self._assign_review)
        assign_row.addWidget(self._assign_button)
        self._discard_button = QPushButton("Hapus data ini", self._review_card)
        self._discard_button.setObjectName("dangerButton")
        self._discard_button.clicked.connect(self._discard_review)
        assign_row.addWidget(self._discard_button)
        review.addLayout(assign_row)
        root.addWidget(self._review_card)

        bottom = QHBoxLayout()
        self._feedback = QLabel("", self)
        self._feedback.setObjectName("statusFeedback")
        self._feedback.setWordWrap(True)
        bottom.addWidget(self._feedback, 1)
        self._unnamed_button = QPushButton("Lihat obrolan tanpa nama", self)
        self._unnamed_button.clicked.connect(self._view_unnamed)
        bottom.addWidget(self._unnamed_button)
        close_button = QPushButton("Tutup", self)
        close_button.clicked.connect(self.accept)
        bottom.addWidget(close_button)
        root.addLayout(bottom)

        for button in self.findChildren(QPushButton):
            button.setCursor(Qt.CursorShape.PointingHandCursor)
            button.setAutoDefault(False)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------

    def refresh(self) -> None:
        selected = self.selected_person.key if self.selected_person else None
        self._people = self._registry.people()
        self._table.blockSignals(True)
        self._table.setRowCount(len(self._people))
        for row, person in enumerate(self._people):
            for column, value in enumerate(self._cells(person)):
                self._table.setItem(row, column, QTableWidgetItem(value))
        self._table.blockSignals(False)
        self._empty_hint.setVisible(len(self._people) == 1)
        self._unnamed_button.setVisible(
            bool(
                self._manager.profiles.list_visits(
                    actor=self._manager.active_profile, profile_id=GUEST_PROFILE_ID, limit=1
                )
            )
        )
        self._table.selectRow(
            next((i for i, p in enumerate(self._people) if p.key == selected), 0)
        )
        self._on_selection_changed()
        self._refresh_reviews()

    def _cells(self, person: Person) -> tuple[str, ...]:
        if person.is_owner:
            relation = "Pemilik perangkat"
        elif person.profile is not None:
            state = self._social.state(person.profile)
            relation = "Belum dipastikan"
            if state.relationship:
                relation = _relationship_label(state.relationship)
                if not state.verified:
                    relation += " (belum dipastikan)"
        else:
            relation = _relationship_label(person.relationship or "acquaintance")
        profile = person.profile
        if profile is None:
            return (person.name, relation, "", "", "", "belum pernah", "Hanya dari ceritamu")
        store = self._manager.profiles
        stats = store.memory_stats(profile.profile_id)
        conversations, _messages = store.interaction_counts(profile.profile_id)
        if not profile.is_active:
            status = "Ingatan dimatikan"
        elif not profile.memory_enabled:
            status = "Tanpa memori baru"
        elif person.is_owner:
            status = ""
        else:
            status = _CONSENT_STATUS_ID.get(profile.consent_state, "Diingat dengan izin")
        return (
            person.name, relation, str(conversations), str(stats.memories), str(stats.episodes),
            format_last_active(profile.last_active_at), status,
        )

    @property
    def selected_person(self) -> Optional[Person]:
        row = self._table.currentRow()
        return self._people[row] if 0 <= row < len(self._people) else None

    def _on_selection_changed(self) -> None:
        person = self.selected_person
        profile = person.profile if person else None
        self._detail.setVisible(profile is not None)
        self._mentioned_hint.setVisible(person is not None and profile is None)
        if person is None:
            return
        if profile is None:
            self._mentioned_hint.setText(
                f"{person.name} belum pernah disimpan sebagai lawan bicara. Catatan tentang "
                f"{person.name} berasal dari ceritamu dan bisa diubah di menu Memori, bagian Orang."
            )
            return
        self._name_input.setText(profile.display_name)
        self._memory_checkbox.setChecked(profile.memory_enabled)
        self._self_delete_checkbox.setChecked(profile.may_delete_own_data)
        self._active_checkbox.setChecked(profile.is_active)
        for widget in (
            self._relation_label, self._relation_combo, self._relation_button, self._relation_note,
            self._view_button, self._forget_button,
        ):
            widget.setVisible(not profile.is_owner)
        for widget in (*self._permission_boxes, self._erase_button):
            widget.setVisible(not profile.is_owner and profile.has_memory_space)
        self._separate_button.setVisible(not profile.is_owner and profile.link_evidence is not None)
        if not profile.is_owner:
            self._show_relationship(person, profile)

    def _show_relationship(self, person: Person, profile: UserProfile) -> None:
        state = self._social.state(profile)
        shown = state.relationship or state.contact_relationship or "acquaintance"
        self._relation_combo.setCurrentIndex(max(0, self._relation_combo.findData(shown)))
        notes = []
        if profile.link_evidence == LinkEvidence.SELF.value:
            known = f" ({_relationship_label(state.contact_relationship)})" if state.contact_relationship else ""
            notes.append(f"Mengaku sebagai {person.name} yang pernah kamu ceritakan{known}.")
        if state.claim is not None:
            notes.append(
                f"Pengakuannya: {_relationship_label(state.claim.relationship)}, "
                f"{_RELATIONSHIP_STATUS_ID[state.claim.status]}."
            )
        if state.verified:
            notes.append(f"Catatanmu: {_relationship_label(state.verified)}.")
        notes.append("Dikenali hanya dari nama yang diketik.")
        self._relation_note.setText(" ".join(notes))

    def _refresh_reviews(self) -> None:
        actor = self._manager.active_profile
        self._reviews = self._manager.profiles.list_ownership_reviews(actor=actor)
        self._review_card.setVisible(bool(self._reviews))
        self._review_title.setText(f"{len(self._reviews)} data perlu dipastikan pemiliknya")
        self._review_list.clear()
        for review in self._reviews:
            preview = self._manager.profiles.preview_ownership_review(review, actor=actor)
            reason = _REVIEW_REASONS_ID.get(review.reason_code, review.reason_code)
            self._review_list.addItem(QListWidgetItem(f"{reason}:\n{preview[:240]}"))
        if self._reviews:
            self._review_list.setCurrentRow(0)

    def _on_review_selected(self, row: int) -> None:
        if not 0 <= row < len(self._reviews):
            return
        review = self._reviews[row]
        self._assign_combo.clear()
        for person in self._people:
            # A record that already belongs to somebody may be confirmed, not moved
            if person.profile is not None and person.profile.has_memory_space and (
                review.is_quarantined
                or person.profile.profile_id == review.provisional_profile_id
            ):
                self._assign_combo.addItem(person.name, person.profile.profile_id)

    # ------------------------------------------------------------------
    # Actions
    # ------------------------------------------------------------------

    def _run(self, action: Callable[[UserProfile], object], done: str) -> None:
        """Perform ``action`` as the active speaker and report the outcome in the dialog."""
        try:
            action(self._manager.active_profile)
        except ProfileError as exc:
            self._feedback.setStyleSheet("color: #FCA5A5;")
            self._feedback.setText(str(exc))
            return
        self.refresh()
        self._feedback.setStyleSheet("")
        self._feedback.setText(done)

    def _selected_profile(self, *, allow_owner: bool = False) -> Optional[UserProfile]:
        profile = self.selected_person.profile if self.selected_person else None
        if profile is None or (profile.is_owner and not allow_owner):
            return None
        return profile

    def _rename(self) -> None:
        profile = self._selected_profile(allow_owner=True)
        if profile is None:
            return
        name = self._name_input.text()
        self._run(
            lambda actor: self._manager.rename_profile(profile.profile_id, name, actor=actor),
            f"Nama disimpan sebagai {name.strip()}.",
        )

    def _confirm_relationship(self) -> None:
        profile = self._selected_profile()
        if profile is None:
            return
        relationship = str(self._relation_combo.currentData())
        self._run(
            lambda actor: self._social.owner_states(profile, relationship, actor=actor),
            f"Hubungan dengan {profile.display_name} dipastikan: {_relationship_label(relationship)}.",
        )

    def _separate_person(self) -> None:
        profile = self._selected_profile()
        if profile is None or not _confirm(
            self,
            f"Pisahkan {profile.display_name}",
            f"{profile.display_name} yang ngobrol di sini akan dicatat sebagai orang yang berbeda "
            "dari orang yang kamu ceritakan. Lanjutkan?",
        ):
            return
        self._run(
            lambda actor: self._social.owner_separates(profile, actor=actor),
            f"{profile.display_name} dicatat sebagai orang yang berbeda.",
        )

    def _view_unnamed(self) -> None:
        StoredDataDialog(self._manager, None, self).exec()
        self.refresh()

    def _save_permissions(self) -> None:
        profile = self._selected_profile()
        if profile is None:
            return
        self._run(
            lambda actor: self._manager.profiles.set_permissions(
                profile.profile_id,
                actor=actor,
                memory_enabled=self._memory_checkbox.isChecked(),
                allow_self_delete=self._self_delete_checkbox.isChecked(),
                is_active=self._active_checkbox.isChecked(),
            ),
            f"Izin {profile.display_name} disimpan.",
        )

    def _view_data(self) -> None:
        person = self.selected_person
        if person is None or self._selected_profile() is None:
            return
        StoredDataDialog(self._manager, person, self).exec()
        self.refresh()

    def _erase_data(self) -> None:
        profile = self._selected_profile()
        if profile is None or not _confirm(
            self,
            f"Hapus data {profile.display_name}",
            f"Semua memori, cerita, aturan, feedback, dan riwayat kunjungan {profile.display_name} "
            "akan dihapus permanen. Namanya tetap dikenal. Lanjutkan?",
        ):
            return
        self._run(
            lambda actor: self._manager.profiles.delete_profile_data(
                profile.profile_id, actor=actor
            ),
            f"Data {profile.display_name} sudah dihapus.",
        )

    def _forget_person(self) -> None:
        profile = self._selected_profile()
        if profile is None or not _confirm(
            self,
            f"Lupakan {profile.display_name}",
            f"Semua data dan riwayat kunjungan {profile.display_name} dihapus permanen. Kalau "
            f"datang lagi, {profile.display_name} dianggap orang baru. Ceritamu sendiri tentang "
            f"{profile.display_name} tidak berubah. Lanjutkan?",
        ):
            return
        self._run(
            lambda actor: self._manager.profiles.delete_secondary(profile.profile_id, actor=actor),
            f"{profile.display_name} sudah dilupakan.",
        )

    def _assign_review(self) -> None:
        row = self._review_list.currentRow()
        if not 0 <= row < len(self._reviews):
            return
        target = str(self._assign_combo.currentData())
        self._run(
            lambda actor: self._manager.profiles.resolve_ownership_review(
                self._reviews[row], actor=actor, assign_to=target
            ),
            f"Pemilik ditetapkan: {self._assign_combo.currentText()}.",
        )

    def _discard_review(self) -> None:
        row = self._review_list.currentRow()
        if not 0 <= row < len(self._reviews) or not _confirm(
            self,
            "Hapus data",
            "Data ini akan dihapus permanen dan tidak bisa dikembalikan. Lanjutkan?",
        ):
            return
        self._run(
            lambda actor: self._manager.profiles.resolve_ownership_review(
                self._reviews[row], actor=actor, assign_to=None
            ),
            "Data sudah dihapus.",
        )
