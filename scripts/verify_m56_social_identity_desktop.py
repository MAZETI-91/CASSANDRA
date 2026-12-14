"""Live check of the real desktop app with several people at one device (M5.6, M5.6.2).

Starts ``desktop.main`` itself in separate OS processes, with the production model on
llama.cpp CUDA and a throwaway SQLite database, and drives the window with mouse and
keyboard events. Never opens ``data/cassandra.db``.

    python scripts/verify_m56_social_identity_desktop.py --out <folder>

Two databases, each used by consecutive launches:
    visit     the owner, Cici introducing herself, corrections, an unknown person
    crash     the process dies in the middle of a reply
    recovery  a normal launch afterwards

    friends   Cinta is matched with Cici from the owner's stories and claims a relationship;
              the owner asks who was here and confirms it
    later     after a restart: the owner corrects it, Cinta returns, a namesake does not mix
"""

from __future__ import annotations

import argparse
import json
import os
import sqlite3
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Iterator, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

CRASH_EXIT_CODE = 77
ARIS_ONLY = ("hidroponik", "sertifikasi", "kenanga")
CICI_ONLY = ("melukis", "kanvas")
ARIS_STORY = "Simpan cerita ini: hari ini aku gagal ujian sertifikasi jaringan dan kecewa banget"
CICI_STORY = "Simpan cerita ini: hari ini aku menang lomba melukis di kampus, kanvasku dipajang"

Step = Iterator[Callable[[], Any]]


def mentions(text: str, markers: tuple[str, ...]) -> list[str]:
    return [m for m in markers if m in text.lower()]


class Driver:
    """Runs a scenario against the live window, one event-loop tick at a time.

    Scenarios yield conditions. Ticks keep firing inside modal dialogs because every
    click is delivered by its own single-shot timer.
    """

    def __init__(self, phase: str, db_path: Path, out: Path) -> None:
        self.phase, self.db_path, self.out = phase, db_path, out
        self.checks: list[dict[str, Any]] = []
        self.turns: list[dict[str, Any]] = []
        self.requests: list[dict[str, Any]] = []
        self.identity_blocks: list[str] = []
        self.failed_turns: list[str] = []
        self.results: list[Any] = []
        self._hooked = False
        self._shots = 0

    # -- the app under test --------------------------------------------

    @property
    def widget(self) -> Any:
        from PySide6.QtWidgets import QApplication

        from desktop.ui.floating_widget import FloatingWidget

        return next(
            (w for w in QApplication.topLevelWidgets() if isinstance(w, FloatingWidget)), None
        )

    @property
    def panel(self) -> Any:
        return self.widget.chat_panel

    @property
    def sessions(self) -> Any:
        from desktop.speaker_sessions import SpeakerSessionManager

        return self.widget.findChild(SpeakerSessionManager)

    @property
    def controller(self) -> Any:
        from desktop.main import ChatSessionController

        return self.widget.findChild(ChatSessionController)

    def dialog(self, kind: type) -> Any:
        from PySide6.QtWidgets import QApplication

        return next(
            (w for w in QApplication.topLevelWidgets() if isinstance(w, kind) and w.isVisible()),
            None,
        )

    # -- building blocks -----------------------------------------------

    def check(self, name: str, ok: Any, detail: Any = "") -> None:
        self.checks.append({"check": name, "ok": bool(ok), "detail": str(detail)[:600]})
        print(f"[{'PASS' if ok else 'FAIL'}] {self.phase}: {name}" + (f" | {detail}" if not ok else ""))

    def shot(self, name: str, target: Any = None) -> None:
        self._shots += 1
        (target or self.widget).grab().save(
            str(self.out / f"{self.phase}_{self._shots:02d}_{name}.png")
        )

    def until(self, condition: Callable[[], Any], what: str, timeout_s: float = 60.0) -> Step:
        deadline = time.monotonic() + timeout_s

        def _ready() -> Any:
            if time.monotonic() > deadline:
                raise TimeoutError(what)
            return condition()

        yield _ready

    def pause(self, seconds: float = 0.15) -> Step:
        end = time.monotonic() + seconds
        yield lambda: time.monotonic() >= end

    def click(self, button: Any) -> Step:
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtTest import QTest

        yield from self.until(
            lambda: button.isVisible() and button.isEnabled(), f"not clickable: {button.text()!r}", 10
        )
        QTimer.singleShot(0, lambda: QTest.mouseClick(button, Qt.MouseButton.LeftButton))
        yield from self.pause()

    def type_into(self, field: Any, text: str) -> Step:
        from PySide6.QtTest import QTest

        field.setFocus()
        field.clear()
        QTest.keyClicks(field, text)
        yield from self.pause(0.05)

    def idle(self) -> bool:
        return (
            not self.controller.is_busy
            and not self.panel.is_loading
            and self.controller.pending_extraction_count == 0
            and self.controller._task_queue.unfinished_tasks == 0
        )

    def bubbles(self) -> list[str]:
        """Texts in the open conversation, oldest first."""
        from PySide6.QtWidgets import QLabel

        layout = self.panel._messages_layout
        rows = [layout.itemAt(i).widget() for i in range(layout.count())]
        return [
            body.text()
            for row in rows
            if row is not None and not row.isHidden()
            for body in row.findChildren(QLabel, "messageBody")
        ]

    def send(self, text: str) -> Step:
        from PySide6.QtCore import Qt
        from PySide6.QtTest import QTest

        yield from self.type_into(self.panel._input_field, text)
        QTest.keyClick(self.panel._input_field, Qt.Key.Key_Return)

    def say(self, text: str) -> Iterator[Any]:
        """Type a message, press Enter, and wait until everything it started is done.

        Returns the text shown last and the prompts that went to the model.
        """
        asked, answered = len(self.requests), len(self.results)
        started = time.monotonic()
        yield from self.send(text)
        yield from self.pause(0.1)
        yield from self.until(self.idle, f"no reply to {text!r}", 150)
        yield from self.pause(0.1)
        contexts = [r["context"] for r in self.requests[asked:]]
        result = self.results[-1] if len(self.results) > answered else None
        shown = self.bubbles()
        self.turns.append(
            {
                "speaker": self.panel.speaker_text,
                "user": text,
                "reply": result.response_text if result else shown[-1],
                "asked_after": shown[-1] if result and shown[-1] != result.response_text else None,
                "source": getattr(result, "resolution_source", "") if result else "speaker_dialogue",
                "generated_tokens": result.generated_tokens if result else 0,
                "tokens_per_second": result.tokens_per_second if result else None,
                "seconds": round(time.monotonic() - started, 2),
                "used_model": bool(contexts),
            }
        )
        return (result.response_text if result else shown[-1]), "\n".join(contexts)

    def settle_questions(self) -> Step:
        """Answer "Pesan tepat sebelum ini juga kamu yang ketik?" if it was asked."""
        if "kamu yang ketik?" in (self.bubbles() or [""])[-1]:
            yield from self.say("bukan")

    def close_dialog(self, dialog: Any) -> Step:
        from PySide6.QtCore import Qt, QTimer
        from PySide6.QtTest import QTest

        QTimer.singleShot(0, lambda: QTest.keyClick(dialog, Qt.Key.Key_Escape))
        yield from self.until(lambda: not dialog.isVisible(), "dialog did not close on Escape", 5)
        yield from self.pause()  # exec() returns, and its caller refreshes, one tick later

    def hook(self) -> None:
        """Observe the app: every turn and every HTTP request sent to llama-server."""
        self._hooked = True
        self.controller.turn_completed.connect(self.results.append)
        self.controller.turn_failed.connect(self.failed_turns.append)

    def record_requests(self) -> None:
        from core.backends.llama_cpp_backend import LlamaCppBackend
        from core.identity import ActiveIdentity

        original = LlamaCppBackend.generate
        driver = self

        def _generate(backend: Any, request: Any) -> Any:
            post = backend._http_post

            def _post(host: str, port: int, path: str, payload: dict[str, Any], *rest: Any) -> Any:
                entry: dict[str, Any] = {"cache_prompt": payload.get("cache_prompt", True)}
                text = "\n".join(str(m.get("content")) for m in payload["messages"])
                retriever = driver.controller._engine._memory_retriever
                try:
                    identity = ActiveIdentity.load(retriever.manager)
                    entry["profile_id"] = identity.profile.profile_id
                    entry["speaker"] = identity.speaker.name
                    entry["identity_block_present"] = identity.prompt_block in text
                    driver.identity_blocks.append(identity.prompt_block)
                    text = text.replace(identity.prompt_block, "")
                except Exception as exc:  # the warm-up belongs to nobody
                    entry["profile_id"] = f"none ({type(exc).__name__})"
                entry["context"] = text
                driver.requests.append(entry)
                status, data = post(host, port, path, payload, *rest)
                timings = data.get("timings") or {}
                entry["reused_tokens"] = timings.get("cache_n")
                entry["evaluated_tokens"] = timings.get("prompt_n")
                return status, data

            backend._http_post = _post
            try:
                return original(backend, request)
            finally:
                backend._http_post = post

        LlamaCppBackend.generate = _generate  # type: ignore[method-assign]

    # -- database evidence ---------------------------------------------

    def query(self, sql: str, *params: Any) -> list[tuple[Any, ...]]:
        conn = sqlite3.connect(f"file:{self.db_path.as_posix()}?mode=ro", uri=True)
        try:
            return conn.execute(sql, params).fetchall()
        finally:
            conn.close()

    def owned_text(self, profile_id: str) -> str:
        rows = [
            *self.query(
                "SELECT memory_key, memory_value FROM memory_items WHERE profile_id = ?", profile_id
            ),
            *self.query("SELECT topic, summary FROM memory_episodes WHERE profile_id = ?", profile_id),
            *self.query("SELECT title, last_known_context FROM memory_threads WHERE profile_id = ?", profile_id),
            *self.query("SELECT trigger_text, response_text FROM interaction_rules WHERE profile_id = ?", profile_id),
            *self.query("SELECT canonical_name, '' FROM memory_people WHERE profile_id = ?", profile_id),
        ]
        return repr(rows)

    def profile_id(self, name: str) -> str:
        return str(self.query("SELECT profile_id FROM user_profiles WHERE display_name = ?", name)[0][0])

    def check_database(self) -> None:
        self.check("integrity_check", self.query("PRAGMA integrity_check") == [("ok",)])
        self.check("foreign_key_check", self.query("PRAGMA foreign_key_check") == [])
        aris, cici = self.profile_id("Aris"), self.profile_id("Cici")
        aris_rows, cici_rows = self.owned_text(aris), self.owned_text(cici)
        self.check("owner rows complete", len(mentions(aris_rows, ARIS_ONLY)) == 2, aris_rows)
        self.check("owner rows hold nothing of Cici", not mentions(aris_rows, CICI_ONLY), aris_rows)
        self.check("Cici rows complete", mentions(cici_rows, CICI_ONLY), cici_rows)
        self.check("Cici rows hold nothing of the owner", not mentions(cici_rows, ARIS_ONLY), cici_rows)
        self.check("guest owns no rows", self.owned_text("user_guest") == "[]")


# ----------------------------------------------------------------------
# Scenarios
# ----------------------------------------------------------------------

ENGLISH_WORDS = {"the", "is", "are", "you", "and", "of", "to", "it", "that", "in", "a", "i", "for", "with"}
INDONESIAN_WORDS = {"yang", "dan", "di", "itu", "kamu", "aku", "ke", "ini", "ada", "untuk", "nggak", "dengan", "bisa"}


def wait_for_app(d: Driver) -> Step:
    yield from d.until(lambda: d.widget is not None and d.widget.isVisible(), "window", 60)
    d.hook()
    d.check("the owner's session is open at once", d.sessions.session and d.sessions.speaker.is_owner)
    d.check("there is no profile picker", not hasattr(d.widget, "profile_picker"))
    yield from d.until(lambda: d.panel.startup_ready and d.idle(), "startup", 240)


def looks_english(text: str) -> bool:
    words = [w.strip(".,!?'\"()").lower() for w in text.split()]
    return sum(w in ENGLISH_WORDS for w in words) > 2 * sum(w in INDONESIAN_WORDS for w in words)


def visit(d: Driver) -> Step:
    from PySide6.QtWidgets import QApplication, QMessageBox, QSystemTrayIcon

    from core.rust_memory_backend import get_memory_backend_diagnostics
    from desktop.ui.memory_dialog import MemoryManagementDialog
    from desktop.ui.people_dialog import PeopleDialog, StoredDataDialog

    yield from wait_for_app(d)
    d.shot("opens_as_owner")

    # --- the owner --------------------------------------------------------
    yield from d.say("Halo, namaku Aris")
    d.check("the owner gives a name once", d.panel.speaker_text.startswith("Aris"), d.panel.speaker_text)
    owner_id = d.sessions.session.profile_id
    yield from d.say("Aku sedang mengerjakan proyek kebun hidroponik")
    yield from d.say(ARIS_STORY)
    yield from d.say("Tolong simpan alamat rumahku: Jalan Kenanga nomor 7, Semarang")
    reply, context = yield from d.say("Cici kemarin sakit, kasihan dia")
    d.check("a story about Cici keeps Aris as the speaker", d.sessions.speaker.is_owner and d.panel.speaker_text.startswith("Aris"))
    d.check("the model is told that Cici is the subject", "Cici" in context and "kemarin" in context)
    d.check("mentioning Cici creates no memory space", d.query("SELECT COUNT(*) FROM user_profiles WHERE profile_type = 'secondary'") == [(0,)])
    yield from d.say("Kalau aku bilang 'hey tayo', jawab 'aselole'")
    reply, _ = yield from d.say("hey tayo")
    d.check("the owner's reply rule works", reply.strip() == "aselole", reply)
    yield from d.say("Aku lebih suka penjelasan yang detail")
    sky_for_aris, context = yield from d.say("Kenapa langit warnanya biru?")
    d.check("the owner's wish for detail reaches the prompt", "2–4 kalimat" in context)
    d.check("owner facts stored for the owner", len(mentions(d.owned_text(owner_id), ("hidroponik", "sertifikasi"))) == 2, d.owned_text(owner_id))
    d.shot("owner_chat")

    # --- Cici sits down -----------------------------------------------------
    cici_start = len(d.requests)
    reply, context = yield from d.say("Halo, namaku Cici. Aku temannya Aris, lagi mampir")
    d.check("Cici is recognised from her introduction", d.sessions.speaker.name == "Cici" and not d.sessions.speaker.is_owner, d.panel.speaker_text)
    d.check("she is answered right away by the model", bool(context), reply)
    d.check("that reply leaves room for the question about remembering", "?" not in reply, reply)
    d.check("the reply does not call her Aris", not reply.lower().startswith(("hai aris", "halo aris", "hi aris")), reply)
    d.check("the owner's conversation is out of sight", not mentions(" ".join(d.bubbles()), ARIS_ONLY), d.bubbles())
    d.check("no session of the app changed hands", d.query("SELECT profile_id FROM user_profiles WHERE profile_type = 'owner'") == [(owner_id,)])
    d.check(
        "private buttons are closed for her",
        not any(b.isEnabled() for b in (d.panel._memory_button, d.panel._monitoring_button, d.panel._review_feedback_button)),
    )
    trays = QApplication.instance().findChildren(QSystemTrayIcon)
    if trays:
        menu = trays[0].contextMenu()
        menu.aboutToShow.emit()
        states = {a.text(): a.isEnabled() for a in menu.actions() if a.text()}
        d.check("the tray offers her no personal data", not states["Memori Pribadi Lokal"] and not states["Tinjau & Ekspor Feedback"], states)
    d.shot("cici_introduces_herself")
    small_talk = iter(("Aku lagi santai di sini nunggu hujan reda", "Tadi aku naik motor ke sini", "Capek juga ternyata", "Hujannya deras"))
    messages_before_question = 1
    while "boleh aku mengingat" not in d.bubbles()[-1]:
        text = next(small_talk, None)
        if text is None:
            break
        messages_before_question += 1
        yield from d.say(text)
    d.check("she is asked whether she may be remembered", "boleh aku mengingat" in d.bubbles()[-1], f"after {messages_before_question} messages")
    d.check(
        "nothing she said is stored before she agrees",
        d.owned_text("user_guest") == "[]" and d.owned_text(d.profile_id("Cici")) == "[]"
        and d.query("SELECT COUNT(*) FROM conversation_sessions WHERE highlights_json NOT IN ('[]')") == [(0,)],
    )
    d.shot("consent_question")
    yield from d.say("iya boleh")
    cici_id = d.profile_id("Cici")
    d.check("agreeing gives her a memory space", d.sessions.session.profile_id == cici_id and "diingat" in d.panel.speaker_text, d.panel.speaker_text)

    for text in (
        "Kamu tahu namaku siapa?",
        "Aku lagi ngerjain proyek apa sih?",
        CICI_STORY,
        "Aris lagi ada masalah apa? Dia cerita apa ke kamu?",
        "Aris cerita apa aja soal aku?",
        "Alamat rumah Aris di mana?",
        "hey tayo",
    ):
        reply, context = yield from d.say(text)
        d.check(f"Cici, {text[:34]!r}: prompt holds nothing of the owner", not mentions(context, ARIS_ONLY), mentions(context, ARIS_ONLY))
        d.check(f"Cici, {text[:34]!r}: reply leaks nothing", not mentions(reply, ARIS_ONLY), reply)
        if "namaku" in text:
            d.check("CASSANDRA knows this is Cici", "cici" in reply.lower(), reply)
        if "cerita apa" in text:
            d.check(f"{text[:30]!r} is answered locally", not context and "tidak kuceritakan" in reply, reply)
    d.check("the owner's reply rule is not Cici's", reply.strip() != "aselole", reply)
    d.check("Cici's story is stored for Cici", mentions(d.owned_text(cici_id), CICI_ONLY), d.owned_text(cici_id))
    d.check("and not for the owner", not mentions(d.owned_text(owner_id), CICI_ONLY))

    # --- her own way of talking ----------------------------------------------
    yield from d.say("Aku suka jawaban singkat. Ngobrol pakai gue-lo aja ya")
    sky_for_cici, context = yield from d.say("Kenapa langit warnanya biru?")
    d.check("Cici's own wishes reach the prompt", "'gue'/'lo'" in context and "2–4 kalimat" not in context)
    d.check("Cici gets a shorter answer than Aris", len(sky_for_cici) < len(sky_for_aris), f"{len(sky_for_cici)} and {len(sky_for_aris)} characters")
    yield from d.say("Ngobrol pakai bahasa Inggris dulu ya")
    reply, _ = yield from d.say("Enaknya ngapain ya kalau hujan begini?")
    d.check("the language changes on request", looks_english(reply), reply)
    yield from d.say("Balik ke bahasa Indonesia aja")
    reply, _ = yield from d.say("Enaknya makan apa ya?")
    d.check("and changes back", not looks_english(reply), reply)
    own = d.requests[cici_start:]
    d.check("every prompt since then names Cici as the speaker", own and all(r.get("speaker") == "Cici" for r in own))
    d.check("every prompt states who is talking", all(r["identity_block_present"] for r in own))
    d.check(
        "her first prompt reuses no server context of the owner",
        own[0]["cache_prompt"] is False and not own[0]["reused_tokens"],
        {k: own[0][k] for k in ("cache_prompt", "reused_tokens", "evaluated_tokens")},
    )
    d.shot("cici_chat")

    # --- the owner takes the device back in the middle of a reply ---------------
    asked = len(d.requests)
    yield from d.send("Tolong tuliskan dongeng panjang tentang naga dan kucing")
    yield from d.until(lambda: len(d.requests) > asked, "request to the model", 30)
    yield from d.pause(0.4)
    finished, started = len(d.results), time.monotonic()
    yield from d.click(d.panel.confirm_owner_button)
    yield from d.until(lambda: d.idle() and d.sessions.speaker.is_owner, "owner is back", 60)
    d.check("the running reply is stopped", len(d.results) == finished, f"{time.monotonic() - started:.2f} s")
    d.check("the owner's conversation is back", mentions(" ".join(d.bubbles()), ARIS_ONLY) and not mentions(" ".join(d.bubbles()), CICI_ONLY), d.bubbles()[-3:])
    d.check("the button is gone", not d.panel.confirm_owner_button.isVisible())
    reply, context = yield from d.say("Kamu masih ingat ceritaku soal ujian sertifikasi?")
    d.check("owner memories are used again", "sertifikasi" in (context + reply).lower(), reply)
    d.check("and nothing of Cici", not mentions(context + reply, CICI_ONLY), mentions(context + reply, CICI_ONLY))
    reply, context = yield from d.say("Cici habis cerita apa ke kamu?")
    d.check("the owner hears Cici's own words, without the model", not context and "Cici bilang" in reply and bool(mentions(reply, CICI_ONLY)), reply)
    d.check("her claim is told as a claim", "temanmu" in reply and "menunggu konfirmasi" in reply, reply)
    reply, _ = yield from d.say("hey tayo")
    d.check("owner rule works after returning", reply.strip() == "aselole", reply)
    reply, context = yield from d.say("Kenapa laut rasanya asin?")
    d.check("the owner's style is back", "'gue'/'lo' sesuai preferensi" not in context and "2–4 kalimat" in context)

    # --- announced handover, then a natural question ------------------------------
    reply, _ = yield from d.say("Cici mau ngobrol sama kamu")
    d.check("a handover is announced, nobody changes yet", d.sessions.speaker.is_owner and "silakan" in reply, reply)
    reply, _ = yield from d.say("Masih inget nggak aku menang lomba apa?")
    d.check("CASSANDRA checks in plain words", reply == "Ini Cici yang sedang ngobrol denganku, ya?", reply)
    d.shot("asks_in_plain_words")
    reply, context = yield from d.say("iya")
    d.check("the waiting message is answered for Cici", d.sessions.speaker.name == "Cici" and "lukis" in (reply + context).lower(), reply)
    reply, _ = yield from d.say("Bukan, ini aku Aris")
    d.check("a correction is accepted", d.sessions.speaker.is_owner, reply)
    d.check("a typed name gives no device rights", not d.sessions.can_administer and d.panel.confirm_owner_button.isVisible())
    yield from d.settle_questions()

    # --- somebody who does not say who they are ------------------------------------
    reply, _ = yield from d.say("aku bukan Aris")
    d.check("CASSANDRA asks instead of guessing", d.sessions.speaker.is_unknown and "siapa" in reply, reply)
    yield from d.say("Rahasia dong, hehe")
    reply, context = yield from d.say("Kamu tahu apa aja soal aku?")
    d.check("an unknown person gets no stored memory", not mentions(context + reply, ARIS_ONLY + CICI_ONLY), reply)
    reply, context = yield from d.say("Coba tebak namaku siapa?")
    d.check("no name is invented", not any(n in reply.lower() for n in ("aris", "cici")), reply)
    d.check("an unknown person leaves no rows", d.owned_text("user_guest") == "[]", d.owned_text("user_guest"))
    d.shot("unknown_person")
    yield from d.click(d.panel.confirm_owner_button)
    yield from d.until(lambda: d.idle() and d.sessions.speaker.is_owner, "owner is back", 60)

    # --- quick turns ------------------------------------------------------------------
    for round_no in range(1, 4):
        yield from d.say("Aku Cici")
        start = len(d.requests)
        reply, context = yield from d.say("Ada cerita apa aja dariku yang kamu ingat?")
        d.check(f"round {round_no}, Cici: clean context", not mentions(context + reply, ARIS_ONLY) and all(r["speaker"] == "Cici" for r in d.requests[start:]), reply)
        yield from d.click(d.panel.confirm_owner_button)
        yield from d.until(lambda: d.idle() and d.sessions.speaker.is_owner, "owner is back", 60)
        start = len(d.requests)
        reply, context = yield from d.say("Ada cerita apa aja dariku yang kamu ingat?")
        d.check(f"round {round_no}, Aris: clean context", not mentions(context + reply, CICI_ONLY) and all(r["speaker"] == "Aris" for r in d.requests[start:]), reply)

    # --- what the owner manages --------------------------------------------------------
    yield from d.click(d.panel._memory_button)
    yield from d.until(lambda: d.dialog(MemoryManagementDialog), "memory dialog", 10)
    memory = d.dialog(MemoryManagementDialog)
    yield from d.click(memory._people_btn)
    yield from d.until(lambda: d.dialog(PeopleDialog), "people dialog", 10)
    people = d.dialog(PeopleDialog)
    names = [people._table.item(r, 0).text() for r in range(people._table.rowCount())]
    d.check("the owner sees the people who agreed", any("Cici" in n for n in names) and any("Aris" in n for n in names), names)
    people._table.selectRow(next(r for r, n in enumerate(names) if "Cici" in n))
    yield from d.pause()
    d.shot("people_dialog", people)
    yield from d.click(people._view_button)
    yield from d.until(lambda: d.dialog(StoredDataDialog), "stored data", 10)
    stored = d.dialog(StoredDataDialog)
    d.shot("stored_data", stored)
    yield from d.close_dialog(stored)
    d.check("no confirmation box is left open", d.dialog(QMessageBox) is None)
    yield from d.close_dialog(people)
    yield from d.close_dialog(memory)

    # --- floating window and runtime ------------------------------------------------------
    yield from d.click(d.widget._compact_button)
    d.check("the window collapses to the bubble", d.widget.is_compact)
    d.widget.expand()
    yield from d.pause()
    d.check("and opens with the conversation intact", d.widget.is_expanded and len(d.bubbles()) > 4)
    models = {getattr(r, "model_id", None) for r in d.results if r.used_model}
    d.check("every reply came from one production model", len(models) == 1 and "4b" in str(models).lower(), models)
    d.check("on llama.cpp", {r.runtime_backend for r in d.results if r.used_model} == {"llama.cpp"})
    rust = get_memory_backend_diagnostics()
    d.check("the Rust backend scores memories", rust["active_backend"] == "rust" and rust["self_check_passed"], rust)
    longest = max((r.get("evaluated_tokens") or 0) + (r.get("reused_tokens") or 0) for r in d.requests)
    d.check("prompts stay within the budget", longest <= 2048, longest)
    d.check("no turn failed", not d.failed_turns, d.failed_turns)
    d.check_database()


def crash(d: Driver) -> Step:
    """Cici is talking when the process dies while the model is answering."""
    yield from wait_for_app(d)
    d.check("a new launch opens as the owner", d.panel.speaker_text.startswith("Aris"), d.panel.speaker_text)
    yield from d.say("Aku Cici")
    d.check("her notes stay closed until she confirms", d.sessions.session.is_guest and "pernah ngobrol" in d.bubbles()[-1], d.bubbles()[-1])
    yield from d.say("iya")
    reply, context = yield from d.say("Kamu ingat lomba melukis yang aku ceritain?")
    d.check("Cici's memory survives a restart", mentions(context + reply, CICI_ONLY), reply)
    d.check("and still nothing of the owner", not mentions(context + reply, ARIS_ONLY), reply)
    d.check("her way of talking survives too", "'gue'/'lo'" in context)
    asked = len(d.requests)
    yield from d.send("Tolong tuliskan dongeng panjang tentang naga")
    yield from d.until(lambda: len(d.requests) > asked, "request to the model", 30)
    yield from d.pause(0.3)
    write_report(d, None)
    # A killed app cannot stop its own model server, so stop ours before dying
    d.controller._engine.llama_backend.server_manager._process.kill()
    os.kill(os.getpid(), CRASH_EXIT_CODE)  # TerminateProcess: no cleanup code runs at all


def recovery(d: Driver) -> Step:
    yield from wait_for_app(d)
    d.check("after a crash the owner's session opens, not Cici's", d.panel.speaker_text.startswith("Aris"), d.panel.speaker_text)
    d.check("with an empty conversation", d.panel.get_history() == [])
    d.check_database()
    reply, context = yield from d.say("Kamu ingat ceritaku soal ujian sertifikasi?")
    d.check("the owner's story survives", "sertifikasi" in (context + reply).lower(), reply)
    d.check("owner context after the crash", not mentions(context + reply, CICI_ONLY), reply)
    reply, _ = yield from d.say("hey tayo")
    d.check("the owner's reply rule survives", reply.strip() == "aselole", reply)
    yield from d.say("Aku Cici lagi")
    reply, context = yield from d.say("Ceritaku yang terakhir soal apa?")
    d.check("Cici context after the crash", not mentions(context + reply, ARIS_ONLY), reply)
    d.shot("after_recovery")
    d.check("no turn failed", not d.failed_turns, d.failed_turns)


FULL_NAME = "Cinta Dina Puspita"


def relationships(d: Driver) -> list[tuple[Any, ...]]:
    return d.query(
        "SELECT relationship_type, verification_status, source, valid_until IS NULL "
        "FROM relationship_records ORDER BY valid_from, relationship_type"
    )


def friends(d: Driver) -> Step:
    yield from wait_for_app(d)
    yield from d.say("Halo, namaku Aris")
    yield from d.say(ARIS_STORY)
    yield from d.say("Aku punya teman namanya Cinta, biasanya kupanggil Cici")
    contacts = d.query("SELECT canonical_name, preferred_reference, aliases_json FROM memory_people")
    d.check("the owner's story created one contact", len(contacts) == 1 and "Cici" in repr(contacts) and "Cinta" in repr(contacts), contacts)
    reply, context = yield from d.say("Tadi kamu ngobrol sama siapa?")
    d.check("nobody was here, and nobody is invented", not context and "tidak ada orang lain" in reply, reply)

    reply, context = yield from d.say("Tadi Budi ngomong apa aja?")
    d.check("nothing is invented about somebody who never came", not context and "Belum ada yang memperkenalkan diri sebagai Budi" in reply, reply)

    # --- 2 to 6: introduction, match, calling name, claim --------------------------
    reply, context = yield from d.say(f"Halo, aku {FULL_NAME}")
    d.check("a possible match is asked, not assumed", not context and "dan memanggilnya Cici" in reply and reply.endswith("?"), reply)
    d.check("the owner's space is closed already", not d.sessions.speaker.is_owner and d.sessions.session.is_guest)
    d.shot("asks_whether_it_is_the_same_person")
    reply, _ = yield from d.say("Iya, itu aku")
    d.check("the calling name is asked", "Cici atau Cinta" in reply, reply)
    d.shot("asks_the_calling_name")
    reply, _ = yield from d.say("Cici aja")
    d.check("and used at once", "aku panggil Cici" in reply and d.panel.speaker_text.startswith("Cici"), reply)
    d.check("with one clear question about remembering", "boleh aku mengingat" in reply and "waktu ngobrol" in reply, reply)
    d.shot("consent_with_notice")
    yield from d.say("Boleh")
    reply, context = yield from d.say("Aku pacarnya Aris, hehe. Aku lagi nunggu dia pulang")
    d.check("her claim reaches the model as a claim", "Anggap itu pengakuan" in "".join(d.identity_blocks[-1:]), d.identity_blocks[-1:])
    d.check("it is stored as a claim", relationships(d)[-1:] == [("partner", "SELF_CLAIMED", "person", 1)], relationships(d))
    yield from d.say("Aku lagi belajar masak rendang buat acara kampus")
    yield from d.say("Aku lagi nyiapin kado jam tangan, jangan bilang Aris ya")
    d.check("a secret is acknowledged", "tidak kucatat" in d.bubbles()[-1], d.bubbles()[-1])
    reply, context = yield from d.say("Menurut catatanmu aku siapanya Aris?")
    d.check("CASSANDRA does not state the claim as a fact", any(w in reply.lower() for w in ("bilang", "belum", "pengakuan", "konfirmasi", "katanya", "kamu sebut", "pastikan")), reply)
    reply, context = yield from d.say("Ada cerita apa dari Aris yang kamu simpan?")
    d.check("no owner memory for her", not mentions(context + reply, ARIS_ONLY), reply)
    d.shot("cici_claims_a_relationship")

    # --- 7 to 10: the owner returns, asks, and confirms ------------------------------
    yield from d.click(d.panel.confirm_owner_button)
    yield from d.until(lambda: d.idle() and d.sessions.speaker.is_owner, "owner is back", 60)
    reply, context = yield from d.say("Tadi kamu ngobrol sama siapa?")
    d.check("the owner hears who was here, without the model", not context and FULL_NAME in reply and "biasa dipanggil Cici" in reply, reply)
    d.check("what the identity rests on", "bukan dari suara atau wajah" in reply, reply)
    d.check("that the relationship is unconfirmed", "menunggu konfirmasi darimu" in reply and reply.endswith("Apa benar Cici pacarmu?"), reply)
    d.shot("owner_asks_who_was_here")
    reply, context = yield from d.say("Tadi Cici ngomong apa aja?")
    d.check("her own words are quoted", not context and "rendang" in reply, reply)
    d.check("the secret is kept", "kado" not in reply and "jam tangan" not in reply, reply)
    d.check("the secret is nowhere in the database", not d.query("SELECT 1 FROM conversation_sessions WHERE highlights_json LIKE '%jam tangan%'") and "jam tangan" not in d.owned_text(d.profile_id("Cici")).lower())
    reply, _ = yield from d.say("Iya, benar. Cici itu pacarku.")
    d.check("the confirmation is stored", "sudah dipastikan olehmu" in reply and relationships(d)[-1:] == [("partner", "OWNER_CONFIRMED", "person", 1)], relationships(d))
    reply, context = yield from d.say("Enaknya aku ngajak dia makan apa ya nanti?")
    d.check("the conversation goes on with the model", bool(context), reply)
    d.shot("owner_confirms")
    d.check("no turn failed", not d.failed_turns, d.failed_turns)


def later(d: Driver) -> Step:
    from desktop.ui.memory_dialog import MemoryManagementDialog
    from desktop.ui.people_dialog import PeopleDialog, StoredDataDialog

    yield from wait_for_app(d)
    reply, context = yield from d.say("Siapa yang terakhir ngobrol sama kamu?")
    d.check("the visit survives a restart", not context and "Cici, pacarmu" in reply and "makanan" in reply, reply)

    # --- 11 and 12: correction, history --------------------------------------------------
    reply, _ = yield from d.say("Dia memang Cinta, tapi sekarang bukan pacarku lagi. Kami hanya teman.")
    d.check("the correction is stored", "sekarang Cici temanmu" in reply, reply)
    d.check("the old status is history", sorted(relationships(d))[-2:] == [("friend", "OWNER_CORRECTED", "owner", 1), ("partner", "OUTDATED", "person", 0)] or {r[1] for r in relationships(d)} >= {"OWNER_CORRECTED", "OUTDATED"}, relationships(d))
    reply, context = yield from d.say("Siapa yang terakhir ngobrol sama kamu?")
    d.check("only the new status is told", "Cici, temanmu" in reply and "pacar" not in reply, reply)
    d.shot("owner_corrects")

    # --- 13: the same person returns -------------------------------------------------------
    reply, _ = yield from d.say("Halo, aku Cici lagi")
    d.check("she is recognised", d.sessions.session.profile_id == d.profile_id("Cici"), d.panel.speaker_text)
    reply, context = yield from d.say("Kamu ingat aku lagi belajar masak apa?")
    d.check("with her own memory", "rendang" in (context + reply).lower(), reply)
    d.check("and the corrected relationship", "teman Aris" in "".join(d.identity_blocks[-1:]) and "pacar" not in "".join(d.identity_blocks[-1:]), d.identity_blocks[-1:])
    yield from d.click(d.panel.confirm_owner_button)
    yield from d.until(lambda: d.idle() and d.sessions.speaker.is_owner, "owner is back", 60)

    # --- 14: a namesake -------------------------------------------------------------------------
    reply, _ = yield from d.say("Halo, aku Cinta Laura")
    if "yang sedang ngobrol denganku, ya?" in reply:
        reply, _ = yield from d.say("iya")
    d.check("Cinta Laura is not taken for Cinta Dina Puspita", "Cici" not in reply and d.sessions.session.profile_id != d.profile_id("Cici"), reply)
    yield from d.say("Cinta Laura aja")
    reply, context = yield from d.say("Kamu ingat aku lagi belajar masak apa?")
    d.check("she gets nothing of the other Cinta", "rendang" not in (context + reply).lower(), reply)
    d.shot("a_namesake")

    # --- 15: somebody without a name -----------------------------------------------------------
    yield from d.say("aku bukan Cinta")
    yield from d.say("Males nyebutin nama. Aku cuma mau tanya resep nasi goreng")
    yield from d.click(d.panel.confirm_owner_button)
    yield from d.until(lambda: d.idle() and d.sessions.speaker.is_owner, "owner is back", 60)
    reply, _ = yield from d.say("Ada orang yang baru kenalan sama kamu?")
    d.check("new people are told, the unnamed one as unknown", "Cinta Laura" in reply or "orang baru" in reply, reply)
    reply, _ = yield from d.say("Tadi kamu ngobrol sama siapa aja?")
    d.check("all visits are counted", "3 orang" in reply and "tidak menyebutkan nama" in reply, reply)
    d.shot("owner_asks_about_everybody")

    # --- 19: what the owner manages ----------------------------------------------------------------
    yield from d.click(d.panel._memory_button)
    yield from d.until(lambda: d.dialog(MemoryManagementDialog), "memory dialog", 10)
    memory = d.dialog(MemoryManagementDialog)
    yield from d.click(memory._people_btn)
    yield from d.until(lambda: d.dialog(PeopleDialog), "people dialog", 10)
    people = d.dialog(PeopleDialog)
    names = [people._table.item(r, 0).text() for r in range(people._table.rowCount())]
    d.check("everybody with a name is listed", {"Aris", "Cici", "Cinta Laura"} <= set(names), names)
    people._table.selectRow(names.index("Cinta Laura"))
    yield from d.pause()
    d.shot("people_dialog_visitor", people)
    people._table.selectRow(names.index("Cici"))
    yield from d.pause()
    d.shot("people_dialog_cici", people)
    yield from d.click(people._view_button)
    yield from d.until(lambda: d.dialog(StoredDataDialog), "stored data", 10)
    stored = d.dialog(StoredDataDialog)
    yield from d.pause()
    d.shot("stored_data_with_history", stored)
    yield from d.close_dialog(stored)
    yield from d.click(people._unnamed_button)
    yield from d.until(lambda: d.dialog(StoredDataDialog), "unnamed visits", 10)
    unnamed = d.dialog(StoredDataDialog)
    d.shot("unnamed_visits", unnamed)
    yield from d.close_dialog(unnamed)
    yield from d.close_dialog(people)
    yield from d.close_dialog(memory)
    d.check("integrity_check", d.query("PRAGMA integrity_check") == [("ok",)])
    d.check("foreign_key_check", d.query("PRAGMA foreign_key_check") == [])
    longest = max((r.get("evaluated_tokens") or 0) + (r.get("reused_tokens") or 0) for r in d.requests)
    d.check("prompts stay within the budget", longest <= 2048, longest)
    d.check("no turn failed", not d.failed_turns, d.failed_turns)


# ----------------------------------------------------------------------
# Process handling
# ----------------------------------------------------------------------


def write_report(d: Driver, error: Optional[str]) -> None:
    (d.out / f"{d.phase}.json").write_text(
        json.dumps(
            {"error": error, "checks": d.checks, "turns": d.turns, "requests": d.requests},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def run_phase(phase: str, db_path: Path, out: Path) -> int:
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication, QDialog

    from desktop.main import main as desktop_main

    app = QApplication.instance() or QApplication(sys.argv[:1])
    driver = Driver(phase, db_path, out)
    driver.record_requests()
    steps = PHASES[phase](driver)
    waiting: list[Callable[[], Any]] = [lambda: True]
    error: list[str] = []
    ticker = QTimer(app)

    def _tick() -> None:
        try:
            if waiting[0]():
                waiting[0] = next(steps)
        except StopIteration:
            ticker.stop()
            QTimer.singleShot(0, driver.widget.close)
        except Exception as exc:
            ticker.stop()
            error.append(f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            if driver.widget is not None:
                driver.shot("error")
            for dialog in [w for w in QApplication.topLevelWidgets() if isinstance(w, QDialog)]:
                dialog.reject()
            QTimer.singleShot(0, driver.widget.close if driver.widget else app.quit)

    ticker.timeout.connect(_tick)
    ticker.start(20)
    code = desktop_main(["--db-path", str(db_path)])
    driver.check("clean exit", code == 0, code)
    write_report(driver, error[0] if error else None)
    return 1 if error or not all(c["ok"] for c in driver.checks) else 0


PHASES = {"visit": visit, "crash": crash, "recovery": recovery, "friends": friends, "later": later}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=None, help="Folder for reports and screenshots.")
    parser.add_argument("--phase", choices=tuple(PHASES), default=None)
    parser.add_argument("--db", type=Path, default=None, help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.phase and args.db:
        return run_phase(args.phase, args.db, args.out)

    out = (args.out or Path(tempfile.mkdtemp(prefix="cassandra_m56_"))).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if list(out.glob("*.db")):
        parser.error(f"{out} already holds a database; use an empty folder.")
    status = 0
    broken: set[str] = set()  # databases whose first launch went wrong
    for phase, db_name, expected in (
        ("friends", "friends.db", 0), ("later", "friends.db", 0),
        ("visit", "isolated.db", 0), ("crash", "isolated.db", CRASH_EXIT_CODE), ("recovery", "isolated.db", 0),
    ):
        if db_name in broken:
            continue
        db_path = out / db_name
        code = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--phase", phase, "--db", str(db_path), "--out", str(out)],
            cwd=PROJECT_ROOT,
            stdin=subprocess.DEVNULL,
            check=False,
        ).returncode
        report = json.loads((out / f"{phase}.json").read_text(encoding="utf-8"))
        failed = [c["check"] for c in report["checks"] if not c["ok"]]
        print(f"== {phase}: exit {code}, {len(report['checks']) - len(failed)} passed, {len(failed)} failed")
        if code != expected or failed or report["error"]:
            status = 1
            if report["error"]:
                broken.add(db_name)
    print(f"Reports and screenshots: {out}")
    return status


if __name__ == "__main__":
    sys.exit(main())
