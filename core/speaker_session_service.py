"""Framework-agnostic Speaker Identity & Session Isolation Service for CASSANDRA (Tauri 2 IPC).

Reuses 100% of CASSANDRA's proven M5.6 / M5.6.2 identity and social memory modules:
- ``ActiveSpeakerContext`` (core/speaker_identity.py)
- ``PersonRegistry`` (continual_learning/person_registry.py)
- ``SocialMemory`` (continual_learning/social_memory.py)
- ``SocialRecall``, ``asks_to_keep_quiet``, ``is_about_earlier_message``, ``read_visit_notes`` (core/social_recall.py)
- ``read_claim`` (core/relationships.py)
- ``ProfileContext`` & ``UserProfileStore`` (continual_learning/user_profiles.py)

Zero Qt/PySide6 dependencies so the Tauri 2 local core API server gets identical
speaker recognition, identity verification status separation, disputed-turn retraction,
consent management, privacy opt-out ("jangan bilang Aris"), and strict memory isolation.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from continual_learning.memory.memory_extractor import ExtractionBatchResult, MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.person_registry import PersonRegistry
from continual_learning.social_memory import SocialMemory
from continual_learning.user_profiles import (
    ActiveSpeaker,
    ConversationSession,
    ProfileError,
    SpeakerRole,
)
from core.identity_signals import IdentityEvidence, IdentityState
from core.relationships import read_claim
from core.social_recall import (
    SocialRecall,
    asks_to_keep_quiet,
    is_about_earlier_message,
    read_visit_notes,
)
from core.speaker_identity import ActiveSpeakerContext, SpeakerDecision

logger = logging.getLogger(__name__)

_BARE_CORRECTION_WORDS = 7


def speaker_thread_key(speaker: ActiveSpeaker) -> str:
    if speaker.has_record:
        return speaker.profile_id
    return f"name:{speaker.name.lower()}" if speaker.name else "unknown"


@dataclass(frozen=True)
class _RecordedTurn:
    request_id: str
    session: ConversationSession
    sent_at: str
    user_text: str
    assistant_text: str = ""


@dataclass(frozen=True)
class PreSendDecision:
    """Outcome of running speaker resolution before LLM retrieval/generation."""

    text: str
    session: ConversationSession
    speaker: ActiveSpeaker
    speaker_key: str
    local_reply: Optional[str] = None
    speaker_changed: bool = False
    same_person: bool = False
    waits: bool = False
    keeps_context: bool = False
    may_ask: bool = True
    keep_message: bool = True
    retracted_turn_request_id: Optional[str] = None


class SpeakerSessionService:
    """Thread-safe headless coordinator equivalent to ``desktop.speaker_sessions.SpeakerSessionManager``."""

    def __init__(
        self,
        *,
        memory_manager: MemoryManager,
        memory_extractor: MemoryExtractor,
        on_context_reset: Optional[Callable[[], None]] = None,
    ) -> None:
        self._lock = threading.RLock()
        self._manager = memory_manager
        self._extractor = memory_extractor
        self._profiles = memory_manager.profiles
        self._registry = PersonRegistry(memory_manager)
        self._speakers = ActiveSpeakerContext(self._registry)
        self._social = SocialMemory(memory_manager)
        self._recall = SocialRecall(memory_manager)
        self._on_context_reset = on_context_reset

        self._session: Optional[ConversationSession] = None
        self._sent_at: str = ""
        self._sent_text: str = ""
        self._keeps_next_turn: bool = True
        self._quiet_messages: set[str] = set()
        self._after_reply: Optional[str] = None
        self._last_turn: Optional[_RecordedTurn] = None
        self._last_stored_request: Optional[str] = None
        self._disputed: Optional[_RecordedTurn] = None
        self._asked_about: Optional[_RecordedTurn] = None
        # Per-speaker isolated turn buffers inside the single companion session
        self._speaker_histories: dict[str, list[dict[str, str]]] = {}

    @property
    def registry(self) -> PersonRegistry:
        return self._registry

    @property
    def social(self) -> SocialMemory:
        return self._social

    @property
    def recall(self) -> SocialRecall:
        return self._recall

    @property
    def speaker(self) -> ActiveSpeaker:
        with self._lock:
            return self._speakers.speaker

    @property
    def session(self) -> Optional[ConversationSession]:
        with self._lock:
            return self._session

    @property
    def is_uncertain(self) -> bool:
        with self._lock:
            return self._speakers.is_uncertain

    @property
    def can_open_personal_data(self) -> bool:
        with self._lock:
            return (
                self._session is not None
                and self._speakers.speaker.permissions.own_memory
                and not self._speakers.is_uncertain
            )

    @property
    def can_administer(self) -> bool:
        with self._lock:
            return self.can_open_personal_data and self._speakers.speaker.permissions.administer

    def start(self, *, identified: bool = True) -> ConversationSession:
        with self._lock:
            if identified:
                try:
                    self._profiles.prune_visits()
                except Exception:
                    pass
            speaker = (
                self._speakers.speaker if identified else self._speakers.start_unidentified()
            )
            return self._switch_to_locked(speaker)

    def shutdown(self) -> None:
        with self._lock:
            self._end_session_locked("app_closed")

    def reset_for_new_session(self) -> ConversationSession:
        """Reset speaker session state cleanly back to Device Owner on explicit session reset."""
        with self._lock:
            self._speaker_histories.clear()
            self._quiet_messages.clear()
            self._after_reply = None
            self._last_turn = None
            self._last_stored_request = None
            self._disputed = None
            self._asked_about = None
            self._keeps_next_turn = True
            self._recall.forget_context()
            speaker = self._speakers.confirm_owner()
            return self._switch_to_locked(speaker)

    def confirm_owner(self) -> dict[str, Any]:
        """Explicit device-level owner confirmation button (cannot be spoofed by typed text)."""
        with self._lock:
            speaker = self._speakers.confirm_owner()
            self._switch_to_locked(speaker)
            return self.speaker_view()

    def get_isolated_history(self, speaker: Optional[ActiveSpeaker] = None, limit: int = 16) -> list[dict[str, str]]:
        """Return ONLY the recent chat turns belonging to ``speaker`` to prevent cross-speaker prompt leakage."""
        with self._lock:
            sp = speaker or self._speakers.speaker
            key = speaker_thread_key(sp)
            return list(self._speaker_histories.get(key, [])[-limit:])

    def record_exchange_in_history(self, speaker: ActiveSpeaker, user_text: str, assistant_text: str) -> None:
        with self._lock:
            key = speaker_thread_key(speaker)
            buf = self._speaker_histories.setdefault(key, [])
            buf.append({"role": "user", "content": user_text})
            buf.append({"role": "assistant", "content": assistant_text})
            if len(buf) > 40:
                del buf[: len(buf) - 40]

    def speaker_view(self) -> dict[str, Any]:
        """Structured speaker identity metadata for UI SpeakerBadge & authorization checks."""
        with self._lock:
            sp = self._speakers.speaker
            unsure = self._speakers.is_uncertain
            owner_prof = self._profiles.get_owner()
            owner_name = owner_prof.preferred_name or owner_prof.display_name or "Pemilik"
            trusted_owner = sp.permissions.administer

            if unsure:
                note = "memastikan siapa yang mengetik"
                status_label = "Memastikan Identitas"
            elif sp.is_owner:
                note = "" if trusted_owner else "dikenali dari pesan"
                status_label = "Pemilik Perangkat" if trusted_owner else "Pemilik (Klaim Teks)"
            elif sp.is_unknown:
                note = "identitas belum diketahui · isi obrolan tidak disimpan"
                status_label = "Belum Dikenal"
            elif sp.state is IdentityState.CONFLICTING:
                note = "nama perlu diperjelas · isi obrolan tidak disimpan"
                status_label = "Perlu Klarifikasi"
            elif not sp.is_remembered:
                note = "isi obrolan tidak disimpan"
                status_label = "Klaim Teks (Belum Diingat)"
            else:
                note = "obrolan diingat (dikenali dari teks)"
                status_label = "Diingat (Klaim Teks)"

            # Check if this speaker has a verified or claimed relationship to owner
            relationship_label: Optional[str] = None
            relationship_status: Optional[str] = None
            if not sp.is_owner and sp.has_record:
                try:
                    prof = self._profiles.get(sp.profile_id)
                    rstate = self._social.state(prof)
                    relationship_label = rstate.relationship or rstate.contact_relationship
                    relationship_status = rstate.status.value
                except Exception:
                    pass

            display_name = owner_name if sp.is_owner else (sp.name or "Belum Dikenal")
            return {
                "owner_name": owner_name,
                "owner_profile_id": owner_prof.profile_id,
                "active_profile_id": sp.profile_id,
                "name": display_name,
                "raw_name": sp.name,
                "role": sp.role.value,
                "is_owner": sp.is_owner,
                "is_unknown": sp.is_unknown,
                "has_record": sp.has_record,
                "is_remembered": sp.is_remembered,
                "identity_state": sp.state.value,
                "evidence": sp.evidence.value,
                "confidence": round(float(sp.confidence), 2),
                "known_person_id": sp.known_person_id,
                "is_uncertain": unsure,
                "status_label": status_label,
                "note": note,
                "relationship": relationship_label,
                "relationship_status": relationship_status,
                "can_open_memory": self.can_open_personal_data,
                "can_administer": self.can_administer,
                "confirm_owner_label": "" if (trusted_owner and not unsure) else f"Ini {owner_name}",
            }

    # ------------------------------------------------------------------
    # Message Lifecycle (mirrors desktop/speaker_sessions.py)
    # ------------------------------------------------------------------

    def before_send(self, text: str) -> PreSendDecision:
        """Resolve who is speaking BEFORE anything is retrieved, generated, or stored."""
        with self._lock:
            if self._session is None:
                self.start()
            before = self._speakers.speaker
            decision = self._speakers.handle(text)
            if decision.corrects and self._stored_last_turn_locked():
                self._disputed = self._last_turn

            speaker = self._speakers.speaker
            speaker_changed = speaker != before
            if speaker_changed:
                self._switch_to_locked(speaker, merge=decision.same_person)

            retracted_id: Optional[str] = None
            asked_about, self._asked_about = self._asked_about, None
            if decision.previous_message_is_theirs and asked_about is not None:
                retracted_id = self._take_turn_locked(asked_about)

            reply, waits = decision.reply, self._speakers.held_message is not None
            if decision.consent:
                reply = self._remember_speaker_locked() or reply
                speaker = self._speakers.speaker
            elif reply is None:
                reply = self._ask_about_disputed_turn_locked(decision)

            keeps_context = False
            self._keeps_next_turn = True
            if not speaker.is_owner:
                reply = self._log_message_locked(text, decision, reply)
            elif reply is None:
                reply = self._answer_owner_locked(decision.message)
                keeps_context = reply is not None
            if reply is None and not speaker.is_owner:
                reply = self._recall.refuse(decision.message)

            may_ask = not self._speakers.should_ask_consent
            keep_message = self._keeps_next_turn
            self._sent_at = datetime.now(timezone.utc).isoformat()
            self._sent_text = decision.message

            assert self._session is not None
            if reply is not None:
                if not speaker.is_owner:
                    try:
                        self._profiles.record_turn(self._session)
                    except Exception:
                        pass
                if keeps_context or decision.consent:
                    self.record_exchange_in_history(speaker, text, reply)

            return PreSendDecision(
                text=decision.message,
                session=self._session,
                speaker=speaker,
                speaker_key=speaker_thread_key(speaker),
                local_reply=reply,
                speaker_changed=speaker_changed,
                same_person=decision.same_person,
                waits=waits,
                keeps_context=keeps_context,
                may_ask=may_ask,
                keep_message=keep_message,
                retracted_turn_request_id=retracted_id,
            )

    def after_turn(
        self,
        *,
        session: ConversationSession,
        speaker: ActiveSpeaker,
        request_id: str,
        user_text: str,
        assistant_text: str,
        used_model: bool,
        keep_message: bool,
        memory_batch: Optional[ExtractionBatchResult] = None,
        persisted_count: int = 0,
    ) -> Optional[str]:
        """Finalize turn tracking, visit logging, and optional post-reply consent/privacy note."""
        with self._lock:
            try:
                self._profiles.record_turn(session)
            except Exception:
                pass
            self._last_turn = _RecordedTurn(
                request_id=request_id,
                session=session,
                sent_at=self._sent_at or datetime.now(timezone.utc).isoformat(),
                user_text=user_text,
                assistant_text=assistant_text,
            )
            total_persisted = persisted_count
            if memory_batch is not None:
                total_persisted = max(total_persisted, int(getattr(memory_batch, "total_persisted", 0) or 0))
            if total_persisted > 0:
                self._last_stored_request = request_id

            self.record_exchange_in_history(speaker, user_text, assistant_text)

            if keep_message:
                self._note_visit_locked(session, user_text, request_id)
            self._keeps_next_turn = True

            note, self._after_reply = self._after_reply, None
            if note is not None:
                return note
            if used_model and "?" not in (assistant_text or ""):
                question = self._speakers.consent_question()
                if question is not None:
                    return question
            return None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _switch_to_locked(
        self,
        speaker: ActiveSpeaker,
        *,
        merge: bool = False,
    ) -> ConversationSession:
        earlier = self._session
        prev_key = speaker_thread_key(earlier.speaker) if (earlier and earlier.speaker) else None
        new_key = speaker_thread_key(speaker)

        session = self._profiles.start_session(speaker.profile_id, speaker, is_visit=True)
        if merge and earlier is not None:
            try:
                self._profiles.continue_visit(earlier, session)
            except Exception:
                pass
            if prev_key and prev_key != new_key and prev_key in self._speaker_histories:
                self._speaker_histories[new_key] = self._speaker_histories.pop(prev_key)
        else:
            self._quiet_messages.clear()
            if earlier is not None and earlier.speaker is not None and not earlier.speaker.has_record:
                if prev_key:
                    self._speaker_histories.pop(prev_key, None)

        self._end_session_locked("speaker_changed")
        self._session = session
        if not speaker.is_owner:
            self._recall.forget_context()
        self._manager.profile_context.activate(speaker.profile_id, speaker)
        if callable(self._on_context_reset):
            try:
                self._on_context_reset()
            except Exception:
                pass
        logger.info(
            "Speaker session active (profile=%s, role=%s, evidence=%s, state=%s).",
            speaker.profile_id,
            speaker.role.value,
            speaker.evidence.value,
            speaker.state.value,
        )
        return session

    def _end_session_locked(self, reason: str) -> None:
        if self._session is not None:
            try:
                self._profiles.end_session(self._session, reason)
            except Exception:
                pass
            self._session = None

    def _note_visit_locked(self, session: ConversationSession, text: str, request_id: str) -> None:
        if session.speaker and session.speaker.is_owner:
            return
        notes = read_visit_notes(
            text,
            owner_names=self._profiles.get_owner().known_names,
            speaker_names=[session.speaker.name or ""] if session.speaker else [],
        )
        now = datetime.now(timezone.utc).isoformat()
        try:
            self._profiles.note_visit(
                session,
                topics=notes.topics,
                highlights=[{"text": h, "request_id": request_id, "at": now} for h in notes.highlights],
            )
        except Exception as exc:
            logger.debug("Visit note skipped safely: %s", exc)

    def _log_message_locked(
        self, text: str, decision: SpeakerDecision, reply: Optional[str]
    ) -> Optional[str]:
        session = self._session
        assert session is not None
        owner = self._profiles.get_owner()
        speaker = self._speakers.speaker

        if asks_to_keep_quiet(text):
            stored = speaker.is_remembered
            if is_about_earlier_message(text) and reply is None:
                if self._last_turn is not None and self._last_turn.session == session:
                    if self._last_turn.user_text:
                        self._quiet_messages.add(self._last_turn.user_text)
                    try:
                        self._profiles.forget_highlights(session, self._last_turn.request_id)
                    except Exception:
                        pass
                    if stored:
                        with self._manager.profile_context.bound(session.profile_id, session.speaker):
                            self._manager.retract_turn(
                                self._last_turn.request_id, since=self._last_turn.sent_at
                            )
                return (
                    f"Oke, yang itu tidak kusimpan dan tidak kuceritakan ke {owner.display_name}. Dia "
                    "tetap bisa melihat bahwa kita ngobrol dan topik umumnya."
                )
            self._keeps_next_turn = False
            if reply is None:
                self._after_reply = (
                    f"Yang barusan tidak kucatat, jadi tidak akan kuceritakan ke {owner.display_name}."
                )
            return reply

        claim = read_claim(text, owner_names=owner.known_names)
        if claim is not None and claim.denied:
            if speaker.has_record:
                self._social.withdraw(claim.relationship, profile_id=speaker.profile_id)
        elif claim is not None:
            self._social.claim(
                claim.relationship,
                profile=self._profiles.get(speaker.profile_id) if speaker.has_record else None,
                name=speaker.name,
                session_id=session.session_id,
                statement=claim.statement,
            )
        return reply

    def _answer_owner_locked(self, message: str) -> Optional[str]:
        session = self._session
        assert session is not None
        if not self._speakers.speaker.permissions.administer:
            return self._recall.refuse(message)
        history = self.get_isolated_history(self._speakers.speaker, limit=20)
        reply = self._recall.answer(
            message,
            session_id=session.session_id,
            told_by_owner=[m["content"] for m in history if m["role"] == "user"],
        )
        if reply is not None:
            self._last_turn = None
            try:
                with self._manager.profile_context.bound(session.profile_id, session.speaker):
                    self._extractor.learn_people(
                        user_message=message,
                        recent_user_messages=[m["content"] for m in history if m["role"] == "user"][-5:],
                    )
            except Exception:
                pass
        return reply

    def _remember_speaker_locked(self) -> Optional[str]:
        try:
            speaker = self._speakers.remember_speaker()
        except ProfileError as exc:
            return f"Maaf, obrolan ini belum bisa kusimpan. {exc}"
        session = self._switch_to_locked(speaker, merge=True)
        history = self.get_isolated_history(speaker, limit=24)
        # Extract earlier non-secret turns into the newly consented speaker's isolated memory space
        kept_pairs = []
        for u, a in zip(history[::2], history[1::2]):
            content = str(u.get("content", ""))
            if not asks_to_keep_quiet(content) and content not in self._quiet_messages:
                kept_pairs.append((content, str(a.get("content", ""))))
        with self._manager.profile_context.bound(session.profile_id, session.speaker):
            recent: list[str] = []
            for u_txt, a_txt in kept_pairs:
                try:
                    self._extractor.process_turn(
                        user_message=u_txt,
                        assistant_response=a_txt,
                        source_request_id=None,
                        recent_user_messages=recent[-4:],
                    )
                except Exception:
                    pass
                recent.append(u_txt)
                self._note_visit_locked(session, u_txt, "")
        return None

    def _stored_last_turn_locked(self) -> bool:
        turn = self._last_turn
        return (
            turn is not None
            and not turn.session.is_guest
            and turn.request_id == self._last_stored_request
        )

    def _ask_about_disputed_turn_locked(self, decision: SpeakerDecision) -> Optional[str]:
        disputed, self._disputed = self._disputed, None
        speaker = self._speakers.speaker
        if (
            disputed is None
            or speaker.is_unknown
            or disputed.session.profile_id == speaker.profile_id
        ):
            return None
        self._asked_about = disputed
        is_bare = (
            not decision.takes_held_message
            and "?" not in decision.message
            and len(decision.message.split()) <= _BARE_CORRECTION_WORDS
        )
        return self._speakers.ask_about_last_message(None if is_bare else decision.message)

    def _take_turn_locked(self, turn: _RecordedTurn) -> str:
        """Retract a misattributed turn from the wrong person and re-extract into the active speaker."""
        with self._manager.profile_context.bound(turn.session.profile_id, turn.session.speaker):
            self._manager.retract_turn(turn.request_id, since=turn.sent_at)
        try:
            self._profiles.forget_highlights(turn.session, turn.request_id)
        except Exception:
            pass
        # Move the exchange from the previous speaker's isolated history buffer
        if turn.session.speaker is not None:
            prev_key = speaker_thread_key(turn.session.speaker)
            buf = self._speaker_histories.get(prev_key, [])
            if len(buf) >= 2 and buf[-2].get("content") == turn.user_text:
                del buf[-2:]
        cur_session = self._session
        if cur_session is not None and self._speakers.speaker.is_remembered:
            with self._manager.profile_context.bound(cur_session.profile_id, cur_session.speaker):
                try:
                    self._extractor.process_turn(
                        user_message=turn.user_text,
                        assistant_response=turn.assistant_text,
                        source_request_id=turn.request_id,
                    )
                except Exception:
                    pass
        return turn.request_id
