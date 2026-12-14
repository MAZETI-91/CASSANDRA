"""Who is talking, in the desktop app (M5.6).

Real widgets, controller, worker thread, engine, and SQLite. Only the language model is
replaced by a recorder, so every prompt that would have been sent can be inspected.
"""

from __future__ import annotations

import os
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator, Optional

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox

from continual_learning.experience_store import ExperienceStore
from continual_learning.feedback_collector import FeedbackCollector
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.user_profiles import (
    GUEST_PROFILE_ID,
    ProfileContext,
    ProfileNotFoundError,
    UserProfile,
)
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.identity import ActiveIdentity
from core.inference import InferenceCancelledError, InferenceEngine
from core.model_loader import MemorySnapshot, ModelLoader
from core.startup_manager import StartupManager
from desktop.main import ChatSessionController, FeedbackUIController
from desktop.speaker_sessions import SpeakerSessionManager
from desktop.ui.floating_widget import FloatingWidget
from desktop.ui.memory_dialog import MemoryManagementDialog
from desktop.ui.people_dialog import PeopleDialog, StoredDataDialog
from tests.test_startup_preloader import _FakeLlamaBackend, _FakeServerManager
from tests.test_user_profiles import _legacy_database

REPO = Path(__file__).resolve().parent.parent
MODEL_ID = "qwen35-4b-test"

ARIS_STORY = "Simpan cerita ini: kemarin aku lulus sertifikasi jaringan setelah tiga kali gagal"
CICI_STORY = "Simpan cerita ini: kemarin aku mulai kelas melukis cat air di Sanur"


@pytest.fixture(scope="module")
def qapp() -> Iterator[QApplication]:
    yield QApplication.instance() or QApplication([])


class _RecordingBackend:
    """Stands in for llama-server and keeps every request."""

    active_model_id = MODEL_ID
    dtype_name = "Q4_K_M"
    device = "cuda:0"
    runtime_version = "fake"
    model_sha256 = "fake"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self) -> None:
        self.reply = "Seru juga ceritanya."
        self.requests: list[Any] = []
        self.hold: Optional[threading.Event] = None
        self.ignore_cancel = False

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def _memory_probe(self) -> MemorySnapshot:
        return MemorySnapshot(
            ram_used_mb=4096.0,
            ram_available_mb=4096.0,
            ram_total_mb=12288.0,
            vram_allocated_mb=1400.0,
            vram_peak_allocated_mb=1400.0,
            vram_reserved_mb=1500.0,
            vram_free_mb=4500.0,
            vram_total_mb=6144.0,
        )

    def generate(self, request: Any, **_kwargs: Any) -> Any:
        self.requests.append(request)
        while self.hold is not None and not self.hold.wait(0.01):
            if request.cancel_event.is_set() and not self.ignore_cancel:
                raise InferenceCancelledError("cancelled")
        return SimpleNamespace(
            text=self.reply,
            content=self.reply,
            prompt_tokens=30,
            generated_tokens=8,
            latency_ms=5.0,
            tokens_per_second=50.0,
            peak_vram_mb=1400.0,
            device=self.device,
            dtype=self.dtype_name,
            thinking_disabled=True,
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
            tool_calls=(),
            finish_reason="stop",
        )


class Desk:
    """The app as ``desktop.main`` wires it, without the startup preloader."""

    def __init__(
        self,
        app: QApplication,
        db_path: Path,
        *,
        identified: bool = True,
        owner_name: Optional[str] = "Aris",
    ) -> None:
        self.app = app
        self.db_path = db_path
        self.context = ProfileContext()
        self.manager = MemoryManager(db_path, profile_context=self.context)
        self.profiles = self.manager.profiles
        owner = self.profiles.get_owner()
        if owner_name and not owner.known_names:
            self.manager.rename_profile(owner.profile_id, owner_name, actor=owner)
        self.backend = _RecordingBackend()
        self.engine = InferenceEngine(
            model_loader=ModelLoader(model_id=MODEL_ID, project_root=REPO),
            llama_backend=self.backend,
            memory_retriever=MemoryRetriever(self.manager),
            active_backend_name="llama.cpp",
        )
        self.widget = FloatingWidget(config={"window": {"always_on_top": False}})
        self.panel = self.widget.chat_panel
        self.controller = ChatSessionController(
            chat_panel=self.panel,
            engine=self.engine,
            memory_extractor=MemoryExtractor(self.manager),
            profile_context=self.context,
            parent=self.widget,
        )
        self.feedback = FeedbackCollector(ExperienceStore(db_path, self.context))
        FeedbackUIController(
            chat_panel=self.panel, collector=self.feedback, builder=None, parent=self.widget
        )
        self.sessions = SpeakerSessionManager(
            widget=self.widget,
            memory_manager=self.manager,
            controller=self.controller,
            feedback_collector=self.feedback,
            parent=self.widget,
        )
        self.sessions.start(identified=identified)
        self.widget.show()

    @property
    def aris(self) -> UserProfile:
        return self.profiles.get_owner()

    @property
    def cici(self) -> UserProfile:
        return next(p for p in self.profiles.list_profiles() if p.display_name == "Cici")

    def wait(self, condition: Callable[[], Any], timeout_s: float = 8.0) -> None:
        deadline = time.monotonic() + timeout_s
        while not condition():
            assert time.monotonic() < deadline, "timed out"
            self.app.processEvents()
            time.sleep(0.002)
        self.app.processEvents()

    def idle(self) -> bool:
        return (
            not self.controller.is_busy
            and not self.panel.is_loading
            and self.controller.pending_extraction_count == 0
            and self.controller._task_queue.unfinished_tasks == 0
        )

    def say(self, text: str) -> str:
        """Type ``text`` and return what CASSANDRA shows last."""
        assert self.panel.submit_text(text)
        self.wait(self.idle)
        return self.bubbles()[-1]

    def bubbles(self) -> list[str]:
        """Texts on screen, oldest first."""
        layout = self.panel._messages_layout
        rows = [layout.itemAt(i).widget() for i in range(layout.count())]
        return [
            body.text()
            for row in rows
            if row is not None and not row.isHidden()
            for body in row.findChildren(QLabel, "messageBody")
        ]

    def said_to_model(self) -> list[str]:
        return [m["content"] for m in self.panel.get_history() if m["role"] == "user"]

    def prompt(self, index: int = -1) -> str:
        return "\n".join(str(m["content"]) for m in self.backend.requests[index].messages)

    def context_sent(self, index: int = -1) -> str:
        """The prompt without the identity block, which may name the owner on purpose."""
        lines = self.prompt(index).split("\n")
        block = ActiveIdentity.load(self.manager).prompt_block.split("\n")
        assert "\n".join(block) in "\n".join(lines)
        return "\n".join(line for line in lines if line not in block)

    def summaries(self, profile: UserProfile) -> str:
        with self.context.bound(profile.profile_id):
            return " ".join(e.summary for e in self.manager.longitudinal.list_episodes())

    def stored(self, profile_id: str) -> str:
        with self.context.bound(profile_id):
            store = self.manager.longitudinal
            return repr(
                [
                    [(m.memory_key, m.memory_value) for m in self.manager.list_memories()],
                    [e.summary for e in store.list_episodes()],
                    [p.canonical_name for p in store.list_people()],
                    [t.title for t in store.list_threads(status="all")],
                ]
            )

    def meet_cici(self) -> None:
        """Cici introduces herself, agrees to be remembered, and the owner comes back."""
        self.say("Halo, namaku Cici")
        assert "boleh aku mengingat" in self.bubbles()[-1]
        self.say("iya boleh")
        self.press_owner_button()

    def press_owner_button(self) -> None:
        self.panel.confirm_owner_button.click()
        self.wait(self.idle)

    def close(self) -> None:
        if self.backend.hold is not None:
            self.backend.hold.set()
        self.controller.shutdown(unload_model=False)
        self.sessions.shutdown()
        self.widget.hide()
        self.widget.deleteLater()
        self.app.processEvents()


@pytest.fixture()
def desk(qapp: QApplication, tmp_path: Path) -> Iterator[Desk]:
    d = Desk(qapp, tmp_path / "desk.db")
    yield d
    d.close()


def _answer_dialogs(monkeypatch: pytest.MonkeyPatch, answer: Any) -> None:
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: answer)


# ----------------------------------------------------------------------
# The app belongs to its owner
# ----------------------------------------------------------------------


def test_the_app_opens_as_its_owner_without_asking(desk: Desk) -> None:
    assert desk.sessions.session.profile_id == desk.aris.profile_id
    assert desk.sessions.speaker.permissions.administer
    assert desk.panel.speaker_text == "Aris"
    assert desk.panel.confirm_owner_button.isHidden()
    assert desk.panel.input_enabled and not desk.widget.is_showing_startup
    assert not hasattr(desk.widget, "profile_picker")
    assert desk.say("Aku lagi di kafe") == desk.backend.reply
    assert "- Name: Aris" in desk.prompt() and "pemilik perangkat" in desk.prompt()


def test_talking_about_cici_is_not_cici_talking(desk: Desk) -> None:
    desk.say("Cici kemarin sakit")
    assert desk.sessions.speaker.is_owner and desk.panel.speaker_text == "Aris"
    card = desk.context_sent()
    assert "Cici" in card and "kemarin" in card
    desk.say("Menurutku Cici orangnya baik, dia lagi mau belajar masak")
    assert desk.sessions.speaker.is_owner
    assert [p.profile_type for p in desk.profiles.list_profiles()] == ["owner"]


def test_a_new_owner_is_known_by_name_at_once(qapp: QApplication, tmp_path: Path) -> None:
    MemoryManager(tmp_path / "new.db")
    d = Desk(qapp, tmp_path / "new.db", owner_name=None)
    try:
        assert d.panel.speaker_text == "Pemilik"
        d.say("Halo, namaku Aris")
        assert d.panel.speaker_text == "Aris"
        d.say("Lagi apa?")
        assert "- Name: Aris" in d.prompt()
        assert len(d.profiles.list_profiles()) == 1
    finally:
        d.close()


# ----------------------------------------------------------------------
# Somebody else talks
# ----------------------------------------------------------------------


def test_cici_introduces_herself_and_is_answered_at_once(desk: Desk) -> None:
    desk.say(ARIS_STORY)
    reply = desk.say("Halo, namaku Cici. Aku lagi suka masak rendang")
    assert desk.sessions.speaker.name == "Cici" and not desk.sessions.speaker.is_owner
    assert desk.bubbles()[-2] == desk.backend.reply, "answered without a form or a question first"
    assert "boleh aku mengingat" in reply
    assert "- Name: Cici" in desk.prompt() and "BUKAN pemilik perangkat" in desk.prompt()
    context = desk.context_sent()
    assert "sertifikasi" not in context and "Aris" not in context
    assert all("sertifikasi" not in text for text in desk.bubbles())
    assert "tidak disimpan" in desk.panel.speaker_text
    assert not desk.sessions.can_open_personal_data and not desk.sessions.can_administer
    for button in (
        desk.panel._memory_button, desk.panel._monitoring_button, desk.panel._review_feedback_button
    ):
        assert not button.isEnabled()
    assert "rendang" not in desk.stored(desk.aris.profile_id)


def test_agreeing_gives_cici_a_memory_of_her_own(desk: Desk) -> None:
    introduction = "Halo, namaku Cici. Aku lagi mengerjakan proyek kebun hidroponik"
    desk.say(introduction)
    requests = len(desk.backend.requests)
    reply = desk.say("iya boleh")
    assert reply.startswith("Oke") and len(desk.backend.requests) == requests
    cici = desk.cici
    assert desk.sessions.session.profile_id == cici.profile_id and cici.consented_at
    assert "diingat" in desk.panel.speaker_text
    assert "hidroponik" in desk.stored(cici.profile_id), "what was said before agreeing counts"
    assert "hidroponik" not in desk.stored(desk.aris.profile_id)
    assert desk.said_to_model() == [introduction]
    desk.say(CICI_STORY)
    assert "melukis" in desk.summaries(cici) and "melukis" not in desk.summaries(desk.aris)


@pytest.mark.parametrize("answer", ["nggak usah", "jangan", "boleh, tapi jangan simpan semuanya"])
def test_without_clear_consent_nothing_is_kept(desk: Desk, answer: str) -> None:
    desk.say("Halo, namaku Cici. Aku lagi mengerjakan proyek kebun hidroponik")
    desk.say(answer)
    assert [p.display_name for p in desk.profiles.list_profiles()] == ["Aris"]
    assert "tidak disimpan" in desk.panel.speaker_text
    desk.say(CICI_STORY)
    for profile_id in (desk.aris.profile_id, GUEST_PROFILE_ID):
        assert "melukis" not in desk.stored(profile_id) and "hidroponik" not in desk.stored(profile_id)
    assert sum("boleh aku mengingat" in text for text in desk.bubbles()) == 1, "asked once"


def test_the_consent_question_never_competes_with_another_question(desk: Desk) -> None:
    desk.backend.reply = "Wah, masak apa hari ini?"
    assert desk.say("Halo, namaku Cici") == desk.backend.reply
    desk.backend.reply = "Enak tuh! Pedas nggak?"
    assert "boleh aku mengingat" in desk.say("Rendang")
    assert desk.bubbles()[-2] == "Enak tuh!", "a model that always asks leaves room this once"
    assert "Gunakan 0 pertanyaan" in desk.prompt()
    desk.say("iya boleh")
    assert desk.say("Besok aku masak lagi") == desk.backend.reply


def test_aris_and_cici_take_turns_without_mixing(desk: Desk) -> None:
    desk.meet_cici()
    desk.say(ARIS_STORY)
    aris_screen = desk.bubbles()
    desk.say("aku Cici")
    assert "sertifikasi" not in " ".join(desk.bubbles())
    desk.say(CICI_STORY)
    assert "sertifikasi" not in desk.context_sent()
    desk.say("ini aku Aris")
    assert desk.sessions.speaker.is_owner
    desk.say("Lanjut cerita sertifikasi tadi, ya")
    assert "melukis" not in desk.prompt() and "tiga kali gagal" in desk.prompt()
    assert desk.bubbles()[: len(aris_screen)] == aris_screen, "the conversation is as Aris left it"


def test_each_person_is_answered_in_their_own_style(desk: Desk) -> None:
    desk.say("Aku lebih suka penjelasan yang detail. Jangan bahas politik ya")
    desk.meet_cici()
    desk.say("Aku Cici")
    desk.say("Pakai bahasa saya-Anda saja ya")
    desk.say("Kenapa langit biru?")
    cici = desk.prompt()
    assert "'saya'/'Anda'" in cici and "politik" not in cici and "2–3 kalimat" in cici
    desk.press_owner_button()
    desk.say("Kenapa langit biru?")
    aris = desk.prompt()
    assert "'saya'/'Anda'" not in aris and "politik" in aris and "2–4 kalimat" in aris


def test_a_wish_applies_in_this_conversation_even_when_nothing_is_stored(desk: Desk) -> None:
    desk.say("Halo, namaku Cici")
    desk.say("nggak usah")
    desk.say("Jawabanmu kepanjangan, ngobrol pakai bahasa Inggris aja")
    assert "mengoreksi cara bicaramu" in desk.prompt()
    desk.say("Ceritain soal pantai Sanur dong")
    assert "bahasa Inggris" in desk.prompt()
    desk.press_owner_button()
    desk.say("Ceritain soal pantai Sanur dong")
    assert "bahasa Inggris" not in desk.prompt()
    assert "kepanjangan" not in desk.stored(desk.aris.profile_id)


def test_the_engine_forgets_the_previous_speaker(desk: Desk) -> None:
    desk.meet_cici()
    desk.say("Cici kemarin sakit demam")
    assert "demam" in desk.context_sent()
    desk.say("aku Cici")
    assert "demam" not in desk.context_sent()
    desk.say("ini aku Aris")
    desk.say("Aku lagi di kafe")
    assert "demam" in desk.prompt(), "Aris's own conversation goes on"


def test_a_handover_waits_for_the_next_message(desk: Desk) -> None:
    desk.meet_cici()
    reply = desk.say("Cici mau ngobrol sama kamu nih")
    assert "silakan" in reply and desk.sessions.speaker.is_owner
    assert not desk.sessions.can_open_personal_data, "somebody else may be typing already"
    assert "memastikan" in desk.panel.speaker_text
    requests = len(desk.backend.requests)
    message = "Hai, aku lagi sedih banget"
    assert desk.say(message) == "Ini Cici yang sedang ngobrol denganku, ya?"
    assert len(desk.backend.requests) == requests
    desk.say("iya")
    assert desk.sessions.speaker.name == "Cici"
    assert desk.said_to_model() == ["Halo, namaku Cici", message]
    assert message in desk.bubbles()
    desk.say("ini aku Aris")
    assert message not in desk.bubbles(), "the waiting message moved along"
    assert message not in desk.said_to_model()


def test_the_owner_answers_a_question_with_the_button(desk: Desk) -> None:
    desk.say("Rara mau ngobrol sama kamu nih")
    desk.say("Eh dia lagi ke toilet")
    assert "Ini Rara" in desk.bubbles()[-1]
    assert desk.panel.confirm_owner_button.text() == "Ini Aris"
    desk.press_owner_button()
    assert desk.sessions.can_administer and desk.panel.confirm_owner_button.isHidden()
    assert desk.panel._input_field.toPlainText() == "Eh dia lagi ke toilet"


def test_an_unknown_person_gets_no_private_memory(desk: Desk) -> None:
    desk.say(ARIS_STORY)
    reply = desk.say("Aku bukan Aris")
    assert "sama siapa" in reply and desk.sessions.speaker.is_unknown
    assert desk.panel.speaker_text.startswith("Belum dikenal")
    desk.say("Males ah, lanjut aja. Aku lagi bosan")
    assert "belum diketahui" in desk.prompt() and "Jangan menebak" in desk.prompt()
    desk.say("Ingat nggak cerita sertifikasi kemarin?")
    assert "tiga kali gagal" not in desk.prompt()
    desk.say(CICI_STORY)
    assert "melukis" not in desk.stored(desk.aris.profile_id)
    assert "melukis" not in desk.stored(GUEST_PROFILE_ID)
    assert desk.sessions.speaker.name is None, "no name is invented"


def test_giving_a_name_later_keeps_the_conversation(desk: Desk) -> None:
    desk.say("Aku bukan Aris")
    desk.say("Rahasia dong. Aku lagi bosan di rumah")
    assert desk.sessions.speaker.is_unknown
    desk.say("Oke deh, namaku Rara")
    assert desk.sessions.speaker.name == "Rara"
    assert any("bosan di rumah" in text for text in desk.bubbles())
    assert any("bosan di rumah" in text for text in desk.said_to_model())


def test_two_people_with_one_name_are_told_apart(desk: Desk) -> None:
    for name in ("Budi Santoso", "Budi Hartono"):
        desk.profiles.register_person(name)
    reply = desk.say("Halo, aku Budi")
    assert "lebih dari satu" in reply and desk.sessions.speaker.is_unknown
    desk.say("Budi Hartono")
    assert desk.sessions.speaker.name == "Budi Hartono"


def test_changing_speakers_never_leaves_a_running_reply_behind(desk: Desk) -> None:
    desk.say("Halo, namaku Cici")
    desk.backend.hold = threading.Event()
    desk.backend.ignore_cancel = True
    desk.backend.reply = "Cici, lukisannya pasti bagus."
    assert desk.panel.submit_text("Aku lagi melukis")
    desk.wait(lambda: len(desk.backend.requests) == 2)
    desk.panel.confirm_owner_button.click()
    desk.backend.hold.set()
    desk.wait(lambda: desk.idle() and desk.sessions.speaker.is_owner)
    assert desk.bubbles() == [] and desk.panel.get_history() == []


# ----------------------------------------------------------------------
# Corrections
# ----------------------------------------------------------------------


def test_a_message_stored_for_the_wrong_person_moves(desk: Desk) -> None:
    desk.meet_cici()
    desk.say("aku lagi mengerjakan proyek kebun hidroponik")
    assert "hidroponik" in desk.stored(desk.aris.profile_id)
    reply = desk.say("Aku Cici, bukan Aris")
    assert "Pesan tepat sebelum ini juga kamu" in reply
    reply = desk.say("iya")
    assert "betulkan" in reply
    assert "hidroponik" not in desk.stored(desk.aris.profile_id)
    assert "hidroponik" in desk.stored(desk.cici.profile_id)
    assert desk.said_to_model()[-1] == "aku lagi mengerjakan proyek kebun hidroponik"
    shown = desk.bubbles()
    assert shown.index("aku lagi mengerjakan proyek kebun hidroponik") < shown.index("Aku Cici, bukan Aris")
    desk.press_owner_button()
    assert "aku lagi mengerjakan proyek kebun hidroponik" not in desk.bubbles()


def test_a_correction_with_a_question_is_answered_after_the_check(desk: Desk) -> None:
    desk.meet_cici()
    desk.say("aku lagi mengerjakan proyek kebun hidroponik")
    message = "Aku Cici, bukan Aris. Menurutmu aku cocok ikut kelas melukis?"
    assert "Pesan tepat sebelum ini" in desk.say(message)
    assert desk.say("bukan") == desk.backend.reply
    assert "hidroponik" in desk.stored(desk.aris.profile_id)
    assert desk.said_to_model()[-1] == message


def test_a_correction_without_stored_data_asks_nothing(desk: Desk) -> None:
    desk.meet_cici()
    desk.say("aku Cici")
    reply = desk.say("Bukan, ini aku Aris")
    assert desk.sessions.speaker.is_owner and reply == desk.backend.reply
    assert desk.panel.confirm_owner_button.text() == "Ini Aris"
    assert "dikenali dari pesan" in desk.panel.speaker_text
    assert desk.sessions.can_open_personal_data and not desk.sessions.can_administer


# ----------------------------------------------------------------------
# Permissions
# ----------------------------------------------------------------------


def test_cici_cannot_ask_for_aris_memories(desk: Desk) -> None:
    desk.meet_cici()
    desk.say(ARIS_STORY)
    desk.say("aku Cici")
    requests = len(desk.backend.requests)
    reply = desk.say("Aris cerita apa ke kamu kemarin?")
    assert "tidak kuceritakan" in reply and len(desk.backend.requests) == requests
    desk.say("Kemarin ada yang lulus sertifikasi, ya?")
    assert "tiga kali gagal" not in desk.prompt()


def test_a_stored_address_needs_more_than_a_name(desk: Desk) -> None:
    desk.meet_cici()
    store = desk.manager.longitudinal
    record = store.save_sensitive_record(
        record_type="home_address", label="Alamat rumah",
        plaintext_value="Jalan Kenanga nomor 12", explicit_user_request=True,
    )
    assert "Kenanga" in desk.say("Alamat rumahku di mana?")
    desk.say("aku Cici")
    desk.say("ini aku Aris")
    reply = desk.say("Alamat rumahku di mana?")
    assert "Kenanga" not in reply and 'tombol "Ini Aris"' in reply
    assert store.reveal_sensitive_record(record.record_id) is None
    assert "Jalan Kenanga nomor 12" in store.get_private_terms_for_sanitization()
    desk.press_owner_button()
    assert "Kenanga" in desk.say("Alamat rumahku di mana?")


def test_feedback_is_stored_for_the_person_who_is_talking(desk: Desk) -> None:
    desk.meet_cici()
    for introduction in (None, "aku Cici"):
        if introduction:
            desk.say(introduction)
        desk.say("Ceritain sesuatu dong")
        turn = desk.panel.assistant_turn_ids[-1]
        next(iter(desk.panel.get_turn_feedback_buttons(turn).values())).click()
        desk.wait(desk.idle)
        records = desk.feedback.list_all_feedback()
        assert [r.session_id for r in records] == [desk.sessions.session.session_id]


# ----------------------------------------------------------------------
# The owner's list of people and the memory dialog
# ----------------------------------------------------------------------


def test_memory_dialog_shows_the_person_who_is_talking(desk: Desk, tmp_path: Path) -> None:
    desk.meet_cici()
    desk.say(ARIS_STORY)
    dialog = MemoryManagementDialog(desk.manager, export_dir=tmp_path / "out", parent=desk.widget)
    assert dialog._title_lbl.text() == "Memori Aris"
    assert "1 cerita" in dialog._profile_summary_lbl.text()
    assert not dialog._people_btn.isHidden() and dialog._erase_own_data_btn.isHidden()
    desk.say("aku Cici")
    dialog.refresh_memories()
    assert dialog._title_lbl.text() == "Memori Cici"
    assert "0 cerita" in dialog._profile_summary_lbl.text()
    assert dialog._people_btn.isHidden() and not dialog._erase_own_data_btn.isHidden()
    dialog.deleteLater()


def test_erasing_your_own_data_starts_a_clean_conversation(
    desk: Desk, monkeypatch: pytest.MonkeyPatch
) -> None:
    desk.meet_cici()
    desk.say(ARIS_STORY)
    desk.say("aku Cici")
    desk.say(CICI_STORY)
    dialog = MemoryManagementDialog(desk.manager, parent=desk.widget)
    dialog.own_data_erased.connect(desk.sessions.restart)
    _answer_dialogs(monkeypatch, QMessageBox.StandardButton.No)
    dialog._erase_own_data_btn.click()
    assert "melukis" in desk.summaries(desk.cici)
    _answer_dialogs(monkeypatch, QMessageBox.StandardButton.Yes)
    dialog._erase_own_data_btn.click()
    desk.wait(desk.idle)
    assert desk.summaries(desk.cici) == "" and "sertifikasi" in desk.summaries(desk.aris)
    assert desk.panel.get_history() == [] and desk.bubbles() == []
    assert desk.panel.speaker_text.startswith("Cici")
    dialog.deleteLater()


def test_only_the_owner_opens_the_list_of_people(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    opened: list[str] = []
    monkeypatch.setattr(
        PeopleDialog, "exec", lambda self: opened.append("open") or QDialog.DialogCode.Accepted
    )
    desk.say("Halo, namaku Cici")
    desk.sessions.open_people()
    desk.say("iya boleh")
    desk.sessions.open_people()
    desk.say("ini aku Aris")
    desk.sessions.open_people()
    assert opened == [], "a typed name is not enough, not even the owner's"
    desk.press_owner_button()
    desk.sessions.open_people()
    assert opened == ["open"]


def test_people_dialog_controls(desk: Desk, monkeypatch: pytest.MonkeyPatch) -> None:
    desk.meet_cici()
    desk.say("Sari itu teman kuliahku")
    desk.say("aku Cici")
    desk.say(CICI_STORY)
    desk.press_owner_button()
    cici_id = desk.cici.profile_id
    dialog = PeopleDialog(desk.manager, parent=desk.widget)
    names = [dialog._table.item(row, 0).text() for row in range(dialog._table.rowCount())]
    assert names[:2] == ["Aris", "Cici"] and "Sari" in names
    assert dialog._empty_hint.isHidden()

    dialog._table.selectRow(names.index("Sari"))
    assert dialog._detail.isHidden() and "ceritamu" in dialog._mentioned_hint.text()
    dialog._table.selectRow(names.index("Aris"))
    assert dialog._erase_button.isHidden() and dialog._forget_button.isHidden()
    dialog._table.selectRow(names.index("Cici"))
    assert not dialog._detail.isHidden() and dialog._mentioned_hint.isHidden()

    shown = StoredDataDialog(desk.manager, dialog.selected_person, dialog)
    texts = [shown._table.item(row, 1).text() for row in range(shown._table.rowCount())]
    shown._table.selectRow(next(i for i, text in enumerate(texts) if "melukis" in text))
    _answer_dialogs(monkeypatch, QMessageBox.StandardButton.No)
    shown._delete_button.click()
    assert "melukis" in desk.stored(cici_id)
    _answer_dialogs(monkeypatch, QMessageBox.StandardButton.Yes)
    for _ in range(len(texts)):
        shown._delete_button.click()
    assert "melukis" not in desk.stored(cici_id)
    assert not shown._empty.isHidden() and not shown._delete_button.isEnabled()

    dialog._name_input.setText("Aris")
    dialog._rename()
    assert desk.profiles.get(cici_id).display_name == "Cici" and dialog._feedback.text()
    dialog._name_input.setText("Cinta")
    QTest.keyClick(dialog._name_input, Qt.Key.Key_Return)
    assert desk.profiles.get(cici_id).display_name == "Cinta"
    dialog._memory_checkbox.click()
    assert not desk.profiles.get(cici_id).memory_enabled
    dialog._active_checkbox.click()
    assert not desk.profiles.get(cici_id).is_active

    dialog._erase_button.click()
    dialog._forget_button.click()
    with pytest.raises(ProfileNotFoundError):
        desk.profiles.get(cici_id)
    dialog.deleteLater()


def test_a_person_whose_memory_is_switched_off_is_neither_stored_nor_asked(desk: Desk) -> None:
    desk.meet_cici()
    cici_id = desk.cici.profile_id
    desk.profiles.set_permissions(cici_id, actor=desk.aris, is_active=False)
    desk.say("aku Cici")
    assert desk.sessions.speaker.name == "Cici" and desk.sessions.session.is_guest
    assert desk.bubbles()[-1] == desk.backend.reply
    desk.say(CICI_STORY)
    assert "melukis" not in desk.stored(cici_id)


def test_owner_reviews_records_with_an_uncertain_owner(
    desk: Desk, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    legacy = tmp_path / "legacy.db"
    _legacy_database(legacy)
    manager = MemoryManager(legacy)
    cici = manager.profiles.register_person("Cici")
    dialog = PeopleDialog(manager, parent=desk.widget)
    assert not dialog._review_card.isHidden() and dialog._review_list.count() == 2

    def _select(quarantined: bool) -> None:
        dialog._review_list.setCurrentRow(
            next(i for i, r in enumerate(dialog._reviews) if r.is_quarantined is quarantined)
        )

    def _choices() -> list[str]:
        return [dialog._assign_combo.itemText(i) for i in range(dialog._assign_combo.count())]

    _select(quarantined=False)
    assert _choices() == ["Aris"], "a record that stayed with the owner can only be confirmed"
    _select(quarantined=True)
    assert _choices() == ["Aris", "Cici"]
    dialog._assign_combo.setCurrentText("Cici")
    dialog._assign_button.click()
    with manager.profile_context.bound(cici.profile_id):
        assert [e.episode_id for e in manager.longitudinal.list_episodes()] == ["e3"]
    _answer_dialogs(monkeypatch, QMessageBox.StandardButton.No)
    dialog._discard_button.click()
    assert dialog._review_list.count() == 1
    dialog._assign_button.click()
    assert dialog._review_card.isHidden()
    assert {e.episode_id for e in manager.longitudinal.list_episodes()} == {"e1", "e2"}
    dialog.deleteLater()


# ----------------------------------------------------------------------
# Screen, restart, and automated runs
# ----------------------------------------------------------------------


def test_the_newest_reply_stays_in_view(desk: Desk) -> None:
    def _in_view() -> bool:
        end = time.monotonic() + 0.2
        while time.monotonic() < end:
            desk.app.processEvents()
        viewport, newest = desk.panel._scroll_area.viewport(), desk.panel._thread.rows[-1]
        gap = viewport.height() - newest.mapTo(viewport, newest.rect().bottomLeft()).y()
        return 0 < gap <= 24

    desk.meet_cici()
    desk.backend.reply = "Wah, " + "ceritanya panjang dan seru sekali. " * 8
    for text in ("Aku lagi di kafe", "Tadi hujan deras banget", "Sekarang udah reda sih"):
        desk.say(text)
    assert _in_view()
    desk.say("aku Cici")
    for text in ("Aku lagi di rumah", "Tadi masak nasi goreng", "Sekarang udah kenyang"):
        desk.say(text)
    assert _in_view()
    desk.say("ini aku Aris")
    assert _in_view()


def test_restart_opens_as_the_owner_and_keeps_everybody(qapp: QApplication, desk: Desk) -> None:
    desk.meet_cici()
    desk.say(ARIS_STORY)
    desk.say("aku Cici")
    desk.say(CICI_STORY)
    desk.close()

    again = Desk(qapp, desk.db_path)
    try:
        assert again.panel.speaker_text == "Aris" and again.panel.get_history() == []
        again.say("Ingat nggak cerita sertifikasiku?")
        assert "tiga kali gagal" in again.prompt() and "melukis" not in again.prompt()
        again.say("Halo, aku Cici lagi")
        assert again.sessions.session.profile_id == again.cici.profile_id
        assert all("boleh aku mengingat" not in text for text in again.bubbles())
        again.say("Ingat nggak cerita kelas melukisku?")
        assert "cat air" in again.prompt() and "sertifikasi" not in again.prompt()
    finally:
        again.close()


def test_an_automated_prompt_reads_and_stores_nothing(qapp: QApplication, desk: Desk) -> None:
    desk.say(ARIS_STORY)
    desk.close()
    again = Desk(qapp, desk.db_path, identified=False)
    try:
        assert again.sessions.speaker.is_unknown
        again.say("Ingat nggak cerita sertifikasiku? Aku suka teh tarik")
        assert "tiga kali gagal" not in again.prompt()
        assert "teh tarik" not in again.stored(again.aris.profile_id)
    finally:
        again.close()


def test_startup_prepares_the_owners_conversation(desk: Desk) -> None:
    server = _FakeServerManager(load_delay_s=0.0)
    backend = _FakeLlamaBackend(server, greeting_reply="Halo Aris, apa kabar?", warmup_delay_s=0.0)
    engine = SimpleNamespace(
        llama_backend=backend,
        active_backend_name="llama.cpp",
        active_model_id=MODEL_ID,
        is_model_loaded=False,
        load_active_model=backend.load,
    )
    finished: list[Any] = []
    failed: list[str] = []
    startup = StartupManager(
        engine=engine,
        memory_manager=desk.manager,
        greeting_engine=AdaptiveGreetingEngine(desk.manager),
        session=desk.sessions.session,
        config={},
    )
    startup.startup_succeeded.connect(finished.append)
    startup.startup_failed.connect(lambda *a: failed.append(str(a)))
    startup.start()
    desk.wait(lambda: finished or failed)
    assert not failed and "Aris" in finished[0].greeting_result.message
    startup.cancel_and_cleanup(stop_runtime=False, timeout_s=2.0)
