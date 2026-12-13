"""Keeps the desktop app in step with who is talking (M5.6, M5.6.2).

The app opens as the device owner and asks nothing. Every typed message passes through
``ActiveSpeakerContext`` before it reaches the model; when somebody else turns out to be
typing, this module moves the conversation to that person's own memory space, on screen
and in the engine, and moves it back when the owner returns.

A change of speaker is not a login. It decides whose memories are read and written, and
it never adds rights: see ``SpeakerPermissions``.

Conversations with others are logged for the owner: who, when, and general topics. What
was said word for word is added only for people who agreed to be remembered.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Optional, Sequence

from PySide6.QtCore import QObject, Signal, Slot
from PySide6.QtWidgets import QApplication, QWidget

from continual_learning.feedback_collector import FeedbackCollector
from continual_learning.memory.memory_extractor import ExtractionBatchResult
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.person_registry import PersonRegistry
from continual_learning.social_memory import SocialMemory
from continual_learning.user_profiles import ActiveSpeaker, ConversationSession, ProfileError
from core.identity_signals import IdentityEvidence
from core.relationships import read_claim
from core.social_recall import (
    SocialRecall,
    asks_to_keep_quiet,
    is_about_earlier_message,
    read_visit_notes,
)
from core.speaker_identity import ActiveSpeakerContext, SpeakerDecision
from desktop.ui.chat_panel import OutgoingMessage, SpeakerView
from desktop.ui.floating_widget import FloatingWidget
from desktop.ui.people_dialog import PeopleDialog

if TYPE_CHECKING:
    from desktop.main import ChatSessionController

logger = logging.getLogger(__name__)

# "Bukan, ini aku Aris" has nothing else in it that needs an answer
_BARE_CORRECTION_WORDS = 7


@dataclass(frozen=True)
class _Turn:
    request_id: str
    session: ConversationSession
    sent_at: str
    text: str = ""


def _thread_key(speaker: ActiveSpeaker) -> str:
    if speaker.has_record:
        return speaker.profile_id
    return f"name:{speaker.name.lower()}" if speaker.name else "unknown"


class SpeakerSessionManager(QObject):
    """Binds every message to the person who wrote it."""

    session_started = Signal(object)  # ConversationSession

    def __init__(
        self,
        *,
        widget: FloatingWidget,
        memory_manager: MemoryManager,
        controller: "ChatSessionController",
        feedback_collector: FeedbackCollector,
        parent: Optional[QObject] = None,
    ) -> None:
        super().__init__(parent)
        self._widget = widget
        self._panel = widget.chat_panel
        self._manager = memory_manager
        self._profiles = memory_manager.profiles
        self._controller = controller
        self._feedback_collector = feedback_collector
        self._speakers = ActiveSpeakerContext(PersonRegistry(memory_manager))
        self._social = SocialMemory(memory_manager)
        self._recall = SocialRecall(memory_manager)
        self._is_automated = False
        self._session: Optional[ConversationSession] = None
        self._sent_at = ""
        self._sent_text = ""
        self._quiet_messages: set[str] = set()
        self._after_reply: Optional[str] = None  # shown below the model's answer
        self._last_turn: Optional[_Turn] = None
        self._last_stored_request: Optional[str] = None
        # The last turn before a correction, when it stored something for the wrong person
        self._disputed: Optional[_Turn] = None
        self._asked_about: Optional[_Turn] = None
        self._after_close: Optional[ActiveSpeaker] = None
        self._erased = False

        self._panel.before_send = self._before_send
        self._panel.owner_confirm_requested.connect(self.confirm_owner)
        controller.session_closed.connect(self._on_session_closed)
        controller.turn_completed.connect(self._on_turn_completed)
        controller.memory_updated.connect(self._on_memory_updated)

    # ------------------------------------------------------------------
    # Session of the active speaker
    # ------------------------------------------------------------------

    @property
    def session(self) -> Optional[ConversationSession]:
        return self._session

    @property
    def speaker(self) -> ActiveSpeaker:
        return self._speakers.speaker

    @property
    def can_open_personal_data(self) -> bool:
        """False while it is unclear who is typing, and for people who are not remembered."""
        return (
            self._session is not None
            and self._after_close is None
            and self.speaker.permissions.own_memory
            and not self._speakers.is_uncertain
        )

    @property
    def can_administer(self) -> bool:
        return self.can_open_personal_data and self.speaker.permissions.administer

    def start(self, *, identified: bool = True) -> ConversationSession:
        """Open the app for its owner. ``identified=False`` is for automated prompts."""
        self._is_automated = not identified
        if identified:
            self._profiles.prune_visits()
        speaker = self.speaker if identified else self._speakers.start_unidentified()
        session = self._switch_to(speaker)
        if identified:
            self._controller.connect_stories()
        return session

    def _switch_to(
        self,
        speaker: ActiveSpeaker,
        *,
        carry_waiting: bool = False,
        merge: bool = False,
    ) -> ConversationSession:
        """Continue with ``speaker``. ``merge`` when the same human goes on, better known."""
        earlier = self._session
        previous = earlier.speaker if earlier else None
        session = self._profiles.start_session(
            speaker.profile_id, speaker, is_visit=not self._is_automated
        )
        if merge and earlier is not None:
            self._profiles.continue_visit(earlier, session)
        else:
            self._quiet_messages.clear()
        self._end_session("speaker_changed")
        self._session = session
        if not speaker.is_owner:
            self._recall.forget_context()
        self._manager.profile_context.activate(speaker.profile_id, speaker)
        self._controller.begin_session(session)
        self._controller.request_context_reset()
        self._feedback_collector.begin_session(session.session_id)
        self._panel.switch_thread(
            _thread_key(speaker),
            is_owner=speaker.is_owner,
            carry_waiting=carry_waiting,
            merge=merge,
            forget=previous is None or not previous.has_record,
        )
        self._refresh_speaker()
        logger.info(
            "Conversation session started (speaker: %s, evidence: %s).",
            speaker.role.value, speaker.evidence.value,
        )
        self.session_started.emit(session)
        return session

    def _end_session(self, reason: str) -> None:
        if self._session is not None:
            self._profiles.end_session(self._session, reason)
            self._session = None

    def shutdown(self) -> None:
        self._end_session("app_closed")

    def _refresh_speaker(self) -> None:
        speaker, unsure = self.speaker, self._speakers.is_uncertain
        owner = self._profiles.get_owner().display_name
        trusted_owner = speaker.permissions.administer
        if unsure:
            note = "memastikan siapa yang mengetik"
        elif not speaker.is_remembered:
            note = "isi obrolan tidak disimpan"
        elif speaker.is_owner:
            note = "" if trusted_owner else "dikenali dari pesan"
        else:
            note = "obrolan diingat"
        self._panel.show_speaker(
            SpeakerView(
                name=owner if speaker.is_owner else speaker.name or "",
                note=note,
                is_stored=speaker.is_remembered,
                may_open_memory=self.can_open_personal_data,
                may_administer=self.can_administer,
                confirm_owner_label="" if trusted_owner and not unsure else f"Ini {owner}",
            )
        )

    # ------------------------------------------------------------------
    # Every typed message
    # ------------------------------------------------------------------

    def _before_send(self, text: str) -> OutgoingMessage:
        """Settle whose message this is before anything is retrieved, shown, or stored."""
        if self._session is None:
            self.start()
        before = self.speaker
        decision = self._speakers.handle(text)
        if decision.corrects and self._stored_last_turn():
            self._disputed = self._last_turn

        speaker = self.speaker
        if speaker != before:
            self._switch_to(
                speaker,
                carry_waiting=decision.takes_held_message,
                merge=decision.same_person,
            )
        asked_about, self._asked_about = self._asked_about, None
        if decision.previous_message_is_theirs and asked_about is not None:
            self._take_turn(asked_about)
        reply, waits = decision.reply, self._speakers.held_message is not None
        if decision.consent:
            reply = self._remember_speaker() or reply
        elif reply is None:
            reply = self._ask_about_disputed_turn(decision)
        keeps_context = False
        if not speaker.is_owner:
            reply = self._log_message(text, decision, reply)
        elif reply is None:
            reply = self._answer_owner(decision.message)
            keeps_context = reply is not None
        if reply is None and not speaker.is_owner:
            reply = self._recall.refuse(decision.message)
        self._refresh_speaker()
        # Two open questions at once would make a short "iya" ambiguous, so the model leaves
        # this reply without one when the question about remembering comes right after it
        self._controller.next_reply_may_ask = not self._speakers.should_ask_consent
        self._sent_at = datetime.now(timezone.utc).isoformat()
        self._sent_text = decision.message
        if reply is not None and not speaker.is_owner:
            self._profiles.record_turn(self._session)
        return OutgoingMessage(
            text=decision.message, local_reply=reply, waits=waits, keeps_context=keeps_context
        )

    @Slot(object)
    def _on_turn_completed(self, result: Any) -> None:
        if self._session is None:
            return
        self._profiles.record_turn(self._session)
        self._last_turn = _Turn(result.request_id, self._session, self._sent_at, self._sent_text)
        if self._controller.keeps_next_turn:
            self._note_visit(self._sent_text, result.request_id)
        self._controller.keeps_next_turn = True
        note, self._after_reply = self._after_reply, None
        if note is not None:
            self._panel.add_local_reply(note)
        elif result.used_model and "?" not in result.response_text:
            question = self._speakers.consent_question()
            if question is not None:
                self._panel.add_local_reply(question)

    @Slot(object)
    def _on_memory_updated(self, update: Any) -> None:
        if isinstance(update, ExtractionBatchResult):
            if update.total_persisted > 0:
                self._last_stored_request = update.source_request_id
        elif isinstance(update, dict) and update.get("source") in (
            "interaction_rule_saved", "people_learned",
        ):
            self._last_stored_request = update.get("request_id")
        self._refresh_speaker()  # the owner may just have given their name

    # ------------------------------------------------------------------
    # Visits: what the owner may hear about later, and what stays between two people
    # ------------------------------------------------------------------

    def _note_visit(self, text: str, request_id: str) -> None:
        """General topics, and for people who agreed also what they told."""
        session = self._session
        if session is None or self._is_automated or (session.speaker and session.speaker.is_owner):
            return
        notes = read_visit_notes(
            text,
            owner_names=self._profiles.get_owner().known_names,
            speaker_names=[session.speaker.name or ""] if session.speaker else [],
        )
        now = datetime.now(timezone.utc).isoformat()
        self._profiles.note_visit(
            session,
            topics=notes.topics,
            highlights=[{"text": h, "request_id": request_id, "at": now} for h in notes.highlights],
        )

    def _log_message(self, text: str, decision: SpeakerDecision, reply: Optional[str]) -> Optional[str]:
        """Note a claim about the owner, and respect a wish to keep something out of the log."""
        session = self._session
        assert session is not None
        owner = self._profiles.get_owner()
        if self._is_automated:
            return reply
        if asks_to_keep_quiet(text):
            stored = self.speaker.is_remembered
            if is_about_earlier_message(text) and reply is None:
                if self._last_turn is not None and self._last_turn.session == session:
                    if self._last_turn.text:
                        self._quiet_messages.add(self._last_turn.text)
                    self._profiles.forget_highlights(session, self._last_turn.request_id)
                    if stored:
                        self._controller.retract_turn(
                            self._last_turn.request_id, since=self._last_turn.sent_at, session=session
                        )
                return (
                    f"Oke, yang itu tidak kusimpan dan tidak kuceritakan ke {owner.display_name}. Dia "
                    "tetap bisa melihat bahwa kita ngobrol dan topik umumnya."
                )
            self._controller.keeps_next_turn = False
            if reply is None:
                self._after_reply = (
                    f"Yang barusan tidak kucatat, jadi tidak akan kuceritakan ke {owner.display_name}."
                )
            return reply
        claim = read_claim(text, owner_names=owner.known_names)
        if claim is not None and claim.denied:
            if self.speaker.has_record:
                self._social.withdraw(claim.relationship, profile_id=self.speaker.profile_id)
        elif claim is not None:
            self._social.claim(
                claim.relationship,
                profile=self._profiles.get(self.speaker.profile_id) if self.speaker.has_record else None,
                name=self.speaker.name,
                session_id=session.session_id,
                statement=claim.statement,
            )
        return reply

    def _answer_owner(self, message: str) -> Optional[str]:
        """Tell the owner about visits, or take their word about a relationship."""
        session = self._session
        assert session is not None
        if not self.speaker.permissions.administer:
            return self._recall.refuse(message)
        reply = self._recall.answer(
            message,
            session_id=session.session_id,
            told_by_owner=[m["content"] for m in self._panel.get_history() if m["role"] == "user"],
        )
        if reply is not None:
            self._last_turn = None  # a correction after this is not about an older message
            self._controller.learn_people(message)
        return reply

    # ------------------------------------------------------------------
    # Agreement to be remembered
    # ------------------------------------------------------------------

    def _remember_speaker(self) -> Optional[str]:
        """Give the speaker a memory space. Returns an explanation when that fails."""
        try:
            speaker = self._speakers.remember_speaker()
        except ProfileError as exc:
            return f"Maaf, obrolan ini belum bisa kusimpan. {exc}"
        self._switch_to(speaker, merge=True)
        history = self._panel.get_history()
        self._controller.extract_earlier_turns(self._without_secrets(history, self._quiet_messages))
        for message in history:
            content = str(message["content"])
            if (
                message["role"] == "user"
                and not asks_to_keep_quiet(content)
                and content not in self._quiet_messages
            ):
                self._note_visit(content, "")
        return None

    @staticmethod
    def _without_secrets(
        history: Sequence[dict[str, str]],
        quiet_messages: frozenset[str] | set[str] = frozenset(),
    ) -> list[dict[str, str]]:
        kept: list[dict[str, str]] = []
        for message, reply in zip(history[::2], history[1::2]):
            content = str(message["content"])
            if not asks_to_keep_quiet(content) and content not in quiet_messages:
                kept += [message, reply]
        return kept

    # ------------------------------------------------------------------
    # A message that was stored for the wrong person
    # ------------------------------------------------------------------

    def _stored_last_turn(self) -> bool:
        turn = self._last_turn
        return (
            turn is not None
            and not turn.session.is_guest
            and turn.request_id == self._last_stored_request
        )

    def _ask_about_disputed_turn(self, decision: SpeakerDecision) -> Optional[str]:
        disputed, self._disputed = self._disputed, None
        if (
            disputed is None
            or self.speaker.is_unknown
            or disputed.session.profile_id == self.speaker.profile_id
        ):
            return None
        self._asked_about = disputed
        is_bare = (
            not decision.takes_held_message
            and "?" not in decision.message
            and len(decision.message.split()) <= _BARE_CORRECTION_WORDS
        )
        return self._speakers.ask_about_last_message(None if is_bare else decision.message)

    def _take_turn(self, turn: _Turn) -> None:
        self._controller.retract_turn(turn.request_id, since=turn.sent_at, session=turn.session)
        self._profiles.forget_highlights(turn.session, turn.request_id)
        speaker = turn.session.speaker
        exchange = self._panel.take_last_exchange(_thread_key(speaker)) if speaker else None
        if exchange is not None:
            self._controller.extract_earlier_turns(
                [
                    {"role": "user", "content": exchange[0]},
                    {"role": "assistant", "content": exchange[1]},
                ]
            )

    # ------------------------------------------------------------------
    # Actions on the device
    # ------------------------------------------------------------------

    @Slot()
    def confirm_owner(self) -> None:
        """The owner pressed their button. Stops a reply that is meant for somebody else."""
        if self._after_close is None:
            self._after_close = self._speakers.owner_speaker(IdentityEvidence.DEVICE_CONFIRMATION)
            self._controller.close_session()

    def restart(self) -> None:
        """Start over with the same person after their data was erased."""
        if self._after_close is None:
            self._after_close, self._erased = self.speaker, True
            self._controller.close_session()

    @Slot()
    def _on_session_closed(self) -> None:
        speaker, self._after_close = self._after_close, None
        if speaker is None:
            return
        unanswered = None
        if self._erased:
            self._erased = False
            self._panel.restart_thread()
            self._last_turn = self._disputed = self._asked_about = None
        else:
            # "Ini Cici, ya?" answered with the button: the waiting message is the owner's
            unanswered = self._speakers.held_message if self.speaker.is_owner else None
            speaker = self._speakers.confirm_owner()
        self._switch_to(speaker)
        if unanswered:
            self._panel.set_input_text(unanswered)

    @Slot()
    def open_people(self) -> None:
        """List of known people, for the owner only."""
        if not self.can_administer:
            return
        parent: QWidget = QApplication.activeModalWidget() or self._widget
        PeopleDialog(self._manager, parent=parent).exec()
        # A person may have been renamed, switched off, or forgotten
        self._recall.forget_context()
        self._panel.keep_threads(
            {p.profile_id for p in (*self._profiles.list_profiles(), *self._profiles.list_visitors())}
        )
        self._refresh_speaker()
