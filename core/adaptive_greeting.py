"""Adaptive Indonesian Greeting Engine for CASSANDRA (M4.2).

Generates one calm, natural Indonesian session opening adapted from real,
verified active personal memories (projects, goals, active commitments, or
listening preferences) while strictly enforcing:
- Never fabricating memories or user activities
- Never assuming the user's current emotional state
- Asking at most ONE proactive question at a time
- Avoiding repeated greetings within the same session
- Respecting a configurable cooldown window
- Allowing the user to disable adaptive greetings completely
- Not always introducing CASSANDRA by name
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Optional

from continual_learning.memory.memory_manager import (
    MemoryItem,
    MemoryManager,
    parse_iso_utc,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from continual_learning.user_profiles import name_tokens
from core.identity import ActiveIdentity
from core.social_profile import LISTENING, wants_listening

logger = logging.getLogger(__name__)

DEFAULT_STATIC_GREETING_ID = (
    "Halo! Kamu bisa menuliskan apa yang sedang kamu pikirkan atau rasakan. "
    "Aku di sini untuk menemanimu berefleksi."
)
COOLDOWN_NEUTRAL_GREETING_ID = (
    "Aku di sini kapan pun kamu ingin mencatat pikiran atau bercerita."
)


class GreetingMode(str, Enum):
    """Mode chosen for a session opening message."""

    DISABLED = "disabled"
    SESSION_ALREADY_GREETED = "session_already_greeted"
    COOLDOWN_NEUTRAL = "cooldown_neutral"
    NO_HISTORY = "no_history"
    LISTENING_PREFERENCE = "listening_preference"
    ACTIVE_COMMITMENT = "active_commitment"
    ACTIVE_PROJECT = "active_project"
    ACTIVE_GOAL = "active_goal"
    DYNAMIC_LLM = "dynamic_llm"


@dataclass(frozen=True)
class GreetingResult:
    """Structured opening greeting decision and provenance."""

    message: str
    mode: GreetingMode
    adaptive: bool
    used_memory_ids: tuple[str, ...] = ()
    cooldown_active: bool = False
    should_display: bool = True


def _compact_reference(text: str, max_chars: int = 72) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip()).strip(" .!?;:")
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].strip()
    return clipped if len(clipped) >= 12 else cleaned[:max_chars].strip()


def _enforce_single_question(text: str) -> str:
    """Guarantee at most one question mark in a proactive greeting."""
    if text.count("?") <= 1:
        return text
    first_idx = text.find("?")
    head = text[: first_idx + 1]
    tail = text[first_idx + 1 :].replace("?", ".")
    return head + tail


def _local_time_of_day_id(now_local: Optional[datetime] = None) -> str:
    """Map local clock hour to natural Indonesian time-of-day label."""
    dt = now_local or datetime.now()
    hr = dt.hour
    if 4 <= hr < 11:
        return "pagi"
    if 11 <= hr < 15:
        return "siang"
    if 15 <= hr < 18:
        return "sore"
    return "malam"


_SENSITIVE_GREETING_LEAK_RE = re.compile(
    r"\b(mantan|ex[\s_-]?partner|putus|bertengkar|berantem|konflik|cekcok"
    r"|alamat\s+rumah|jl\.|jalan\s+\w+\s+no\.?|diagnos[ai]|obat\s+psikiater)\b",
    re.IGNORECASE,
)

_FAKE_HUMAN_EXPERIENCE_RE = re.compile(
    r"\b(aku\s+(?:juga\s+)?(?:capek|lelah|baru\s+bangun|habis\s+makan|sedang\s+sakit|merasa\s+sedih)"
    r"|hari\s+ini\s+aku\s+(?:sibuk|lelah|capek))\b",
    re.IGNORECASE,
)


class AdaptiveGreetingEngine:
    """Generates context-aware, non-intrusive Indonesian session greetings."""

    def __init__(
        self,
        memory_manager: MemoryManager,
        *,
        static_fallback_message: str = DEFAULT_STATIC_GREETING_ID,
    ) -> None:
        self._manager = memory_manager
        self._static_fallback = (
            static_fallback_message.strip() or DEFAULT_STATIC_GREETING_ID
        )
        self._greeted_sessions: set[str] = set()

    def reset_session_guard(self, session_id: Optional[str] = None) -> None:
        """Clear in-memory session repeat guard (mainly for starting a fresh chat)."""
        if session_id is None:
            self._greeted_sessions.clear()
        else:
            self._greeted_sessions.discard(session_id)

    def _is_in_cooldown(self, now_dt: datetime) -> bool:
        cooldown_mins = self._manager.get_greeting_cooldown_minutes()
        if cooldown_mins <= 0:
            return False
        last_ts_str, _last_mode = self._manager.get_last_greeting_info()
        last_dt = parse_iso_utc(last_ts_str)
        if last_dt is None:
            return False
        return (now_dt - last_dt) < timedelta(minutes=cooldown_mins)

    @staticmethod
    def _extract_name(active_items: list[MemoryItem]) -> Optional[str]:
        """Extract ONLY preferred/calling name — NEVER full legal name."""
        by_key = {
            item.memory_key.strip().lower(): item
            for item in active_items
            if item.category == MemoryCategory.PROFILE.value and item.confidence >= 0.70
        }
        for key in ("profile.preferred_name", "profile.nickname"):
            item = by_key.get(key)
            if item is not None:
                val = item.memory_value.strip()
                if 2 <= len(val) <= 32:
                    return val

        legacy = by_key.get("profile.name")
        if legacy is not None:
            val = legacy.memory_value.strip()
            full_item = by_key.get("profile.full_name")
            if (
                full_item is not None
                and val.lower() == full_item.memory_value.strip().lower()
                and len(val.split()) >= 2
            ):
                return None
            if len(val.split()) >= 3:
                return None
            first = val.split()[0]
            if 2 <= len(first) <= 24:
                return first
        return None

    def generate_greeting(
        self,
        *,
        session_id: str,
        now_utc: Optional[datetime] = None,
        record_timestamp: bool = True,
        ignore_cooldown: bool = False,
    ) -> GreetingResult:
        """Produce at most one opening greeting for a new conversation session.

        ``ignore_cooldown`` is for a change of speaker, where the new person must be
        greeted as themselves no matter when they were last greeted.
        """
        if session_id in self._greeted_sessions:
            return GreetingResult(
                message="",
                mode=GreetingMode.SESSION_ALREADY_GREETED,
                adaptive=False,
                should_display=False,
            )

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)

        if not self._manager.is_adaptive_greeting_enabled():
            self._greeted_sessions.add(session_id)
            return GreetingResult(
                message=self._static_fallback,
                mode=GreetingMode.DISABLED,
                adaptive=False,
                should_display=True,
            )

        if not ignore_cooldown and self._is_in_cooldown(now_dt):
            self._greeted_sessions.add(session_id)
            return GreetingResult(
                message=COOLDOWN_NEUTRAL_GREETING_ID,
                mode=GreetingMode.COOLDOWN_NEUTRAL,
                adaptive=False,
                cooldown_active=True,
                should_display=True,
            )

        # Expire stale temporary memories before selecting greeting context
        active_items = self._manager.list_memories(
            status=MemoryStatus.ACTIVE.value,
            include_expired_sweep=True,
            now_utc=now_dt,
            limit=100,
        )

        name = (
            self._manager.longitudinal.get_preferred_addressing_name()
            or self._extract_name(active_items)
        )
        salutation = f"Hai {name}!" if name else "Hai!"

        # Check explicit user preference for listening-first style
        listening_pref = next(
            (
                m
                for m in active_items
                if m.category == MemoryCategory.PREFERENCE.value
                and m.memory_key == LISTENING
                and wants_listening(m.memory_value)
            ),
            None,
        )
        if listening_pref is not None:
            msg = _enforce_single_question(
                "Aku siap mendengarkan. Ada hal yang ingin kamu ceritakan hari ini?"
            )
            used_ids = (listening_pref.memory_id,)
            mode = GreetingMode.LISTENING_PREFERENCE
        else:
            # Priority 1: Recent active temporary commitment (non-expired)
            recent_commitment = next(
                (
                    m
                    for m in active_items
                    if m.category == MemoryCategory.TEMPORARY_CONTEXT.value
                    and m.confidence >= 0.70
                ),
                None,
            )
            # Priority 2: Recent active project
            recent_project = next(
                (
                    m
                    for m in active_items
                    if m.category == MemoryCategory.PROJECT.value
                    and m.confidence >= 0.70
                ),
                None,
            )
            # Priority 3: Recent active goal
            recent_goal = next(
                (
                    m
                    for m in active_items
                    if m.category == MemoryCategory.GOAL.value
                    and m.confidence >= 0.70
                ),
                None,
            )

            if recent_commitment is not None:
                ref = _compact_reference(recent_commitment.memory_value)
                msg = _enforce_single_question(
                    f"{salutation} Sebelumnya kamu sempat menyebut soal {ref}. "
                    "Bagaimana perkembangannya?"
                )
                used_ids = (recent_commitment.memory_id,)
                mode = GreetingMode.ACTIVE_COMMITMENT
            elif recent_project is not None:
                ref = _compact_reference(recent_project.memory_value)
                msg = _enforce_single_question(
                    f"{salutation} Bagaimana perkembangan {ref} yang sedang kamu kerjakan?"
                )
                used_ids = (recent_project.memory_id,)
                mode = GreetingMode.ACTIVE_PROJECT
            elif recent_goal is not None:
                ref = _compact_reference(recent_goal.memory_value)
                msg = _enforce_single_question(
                    f"{salutation} Bagaimana langkahmu menuju target {ref} sejauh ini?"
                )
                used_ids = (recent_goal.memory_id,)
                mode = GreetingMode.ACTIVE_GOAL
            else:
                msg = _enforce_single_question(
                    f"{salutation} Ada sesuatu yang ingin kamu ceritakan hari ini?"
                )
                used_ids = ()
                mode = GreetingMode.NO_HISTORY

        self._greeted_sessions.add(session_id)
        if record_timestamp:
            self._manager.record_greeting_shown(
                mode=mode.value,
                timestamp=now_dt.isoformat(timespec="microseconds"),
                message=msg,
            )
            if used_ids:
                try:
                    self._manager.record_memory_access(
                        used_ids,
                        request_id=f"greeting:{session_id}",
                        access_type="greeting",
                    )
                except Exception as exc:
                    logger.warning("Failed to record greeting memory access: %s", exc)

        return GreetingResult(
            message=msg,
            mode=mode,
            adaptive=True,
            used_memory_ids=used_ids,
            cooldown_active=False,
            should_display=True,
        )

    def generate_dynamic_llm_greeting(
        self,
        backend: object,
        *,
        session_id: str,
        now_utc: Optional[datetime] = None,
        now_local: Optional[datetime] = None,
        cancel_event: Optional[object] = None,
        record_timestamp: bool = True,
    ) -> GreetingResult:
        """Generate ONE dynamic, privacy-safe Indonesian greeting via loaded Qwen3.5.

        Falls back gracefully to ``generate_greeting()`` if the model is unavailable,
        cancelled, fails, or produces output violating privacy/grounding guards.
        """
        if session_id in self._greeted_sessions:
            return GreetingResult(
                message="",
                mode=GreetingMode.SESSION_ALREADY_GREETED,
                adaptive=False,
                should_display=False,
            )

        now_dt = now_utc.astimezone(timezone.utc) if now_utc else datetime.now(timezone.utc)

        if not self._manager.is_adaptive_greeting_enabled():
            self._greeted_sessions.add(session_id)
            return GreetingResult(
                message=self._static_fallback,
                mode=GreetingMode.DISABLED,
                adaptive=False,
                should_display=True,
            )

        if self._is_in_cooldown(now_dt):
            self._greeted_sessions.add(session_id)
            return GreetingResult(
                message=COOLDOWN_NEUTRAL_GREETING_ID,
                mode=GreetingMode.COOLDOWN_NEUTRAL,
                adaptive=False,
                cooldown_active=True,
                should_display=True,
            )

        if backend is None or not hasattr(backend, "generate"):
            return self.generate_greeting(
                session_id=session_id,
                now_utc=now_dt,
                record_timestamp=record_timestamp,
            )

        # Gather ONLY lightweight, greeting-safe context (NEVER full legal name or sensitive memories)
        active_items = self._manager.list_memories(
            status=MemoryStatus.ACTIVE.value,
            include_expired_sweep=True,
            now_utc=now_dt,
            limit=80,
        )
        store = self._manager.longitudinal
        active_profile_id = self._manager.active_profile.profile_id
        preferred_name = store.get_preferred_addressing_name() or self._extract_name(active_items)
        full_name = store.get_full_name()
        pronoun_style = store.get_pronoun_style()
        time_of_day = _local_time_of_day_id(now_local)
        last_greeting_text = self._manager.get_last_greeting_text() or ""

        safe_threads = store.list_greeting_safe_threads(limit=2)
        safe_topic_hint: Optional[str] = None
        used_ids: list[str] = []

        if safe_threads:
            safe_topic_hint = _compact_reference(safe_threads[0].title, max_chars=64)
        else:
            for cat in (
                MemoryCategory.TEMPORARY_CONTEXT.value,
                MemoryCategory.PROJECT.value,
                MemoryCategory.GOAL.value,
            ):
                match_item = next(
                    (
                        m
                        for m in active_items
                        if m.category == cat
                        and m.confidence >= 0.70
                        and not _SENSITIVE_GREETING_LEAK_RE.search(m.memory_value)
                    ),
                    None,
                )
                if match_item is not None:
                    safe_topic_hint = _compact_reference(match_item.memory_value, max_chars=64)
                    used_ids.append(match_item.memory_id)
                    break

        listening_pref = any(
            m.category == MemoryCategory.PREFERENCE.value
            and m.memory_key == LISTENING
            and wants_listening(m.memory_value)
            for m in active_items
        )
        # A name alone proves nothing: a newly remembered person has one before their first chat
        is_returning = bool(safe_topic_hint or active_items or last_greeting_text)

        style_map = {
            "gue-lo": "santai akrab pakai gue/lo",
            "saya-Anda": "sopan hangat pakai saya/Anda",
            "name_based": f"hangat menyapa {preferred_name}" if preferred_name else "hangat alami",
            "neutral": "netral dan sopan",
            "aku-kamu": "hangat santai pakai aku/kamu",
            "auto_mirror": "hangat santai pakai aku/kamu",
        }
        style_hint = style_map.get(pronoun_style, "hangat santai pakai aku/kamu")

        context_lines = [
            f"- Waktu lokal: {time_of_day}",
            f"- Status pengguna: {'pengguna kembali' if is_returning else 'pengguna baru (BELUM ada riwayat percakapan sebelumnya)'}",
            f"- Nama panggilan pengguna: {preferred_name if preferred_name else '(belum diketahui)'}",
            f"- Gaya sapaan: {style_hint}",
        ]
        if safe_topic_hint:
            context_lines.append(f"- Topik aman terbaru yang boleh disinggung ringan (opsional): {safe_topic_hint}")
        if listening_pref:
            context_lines.append("- Preferensi: pengguna nyaman didengarkan dulu tanpa langsung diberi saran.")
        if last_greeting_text:
            context_lines.append(
                f"- Sapaan sesi sebelumnya (gunakan kalimat yang BERBEDA agar tidak monoton): {last_greeting_text[:140]}"
            )

        system_prompt = (
            "Kamu adalah CASSANDRA, pendamping percakapan personal berbahasa Indonesia yang hangat dan natural.\n"
            "Tugasmu: tulis SATU sapaan pembuka sesi singkat (1 sampai 2 kalimat, maksimal 32 kata).\n"
            "ATURAN WAJIB:\n"
            "1. Tanpa Markdown, tanpa tanda kutip pembungkus, maksimal 1 tanda tanya.\n"
            "2. Jika pengguna baru, JANGAN bilang 'senang bertemu kembali' atau mengarang percakapan lalu.\n"
            "3. Panggil hanya dengan nama panggilan yang diberikan (jika ada); jangan mengarang nama.\n"
            "4. Jangan menyinggung topik sensitif (konflik, mantan, kesehatan, alamat) dan jangan mengklaim perasaan/aktivitas fisik manusia pada dirimu.\n"
            "5. Buat sapaan terasa tulus, santai, dan tidak kaku.\n\n"
            f"{ActiveIdentity.load(self._manager).prompt_block}"
        )
        user_prompt = "Susun 1 sapaan pembuka sesi berdasarkan konteks berikut:\n" + "\n".join(context_lines)

        try:
            from core.backends.base_backend import BackendGenerateRequest
            from core.prompt_manager import PromptManager

            req = BackendGenerateRequest(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                max_new_tokens=64,
                temperature=0.65,
                top_p=0.85,
                top_k=25,
                repetition_penalty=1.10,
                do_sample=True,
                enable_thinking=False,
                thinking_disabled=True,
                cancel_event=cancel_event,  # type: ignore[arg-type]
            )
            resp = backend.generate(req)
            raw_text = str(getattr(resp, "content", "") or "")
            cleaned = PromptManager.strip_markdown_markers(
                PromptManager.strip_residual_think_tags(raw_text)
            ).strip().strip("\"'“”")
            cleaned = re.sub(r"\s+", " ", cleaned).strip()
            cleaned = _enforce_single_question(cleaned)

            # Validate output against privacy, grounding, and repetition guards
            invalid_reason: Optional[str] = None
            if len(cleaned) < 10 or len(cleaned) > 260:
                invalid_reason = "length_out_of_bounds"
            elif _SENSITIVE_GREETING_LEAK_RE.search(cleaned):
                invalid_reason = "sensitive_topic_leak"
            elif any(
                other.profile_id != active_profile_id
                and name_tokens(cleaned) & name_tokens(*other.known_names)
                - name_tokens(preferred_name)
                for other in self._manager.profiles.list_profiles(include_inactive=True)
            ):
                invalid_reason = "other_profile_named"
            elif _FAKE_HUMAN_EXPERIENCE_RE.search(cleaned):
                invalid_reason = "fake_human_experience"
            elif (
                full_name
                and preferred_name
                and full_name.lower() != preferred_name.lower()
                and full_name.lower() in cleaned.lower()
            ):
                invalid_reason = "full_legal_name_exposed"
            elif (
                not is_returning
                and re.search(
                    r"\b(bertemu\s+kembali|ketemu\s+lagi|kemarin\s+kita|sebelumnya\s+kamu)\b",
                    cleaned,
                    re.IGNORECASE,
                )
            ):
                invalid_reason = "fabricated_prior_history"
            elif last_greeting_text and cleaned.lower() == last_greeting_text.lower():
                invalid_reason = "exact_repetition_of_last_greeting"

            # Also verify no decrypted sensitive value leaked into greeting
            if invalid_reason is None and store.contains_sensitive_value(cleaned):
                invalid_reason = "sensitive_record_leak"

            if invalid_reason is not None:
                logger.info(
                    "Dynamic LLM greeting rejected by guard (%s); using deterministic fallback.",
                    invalid_reason,
                )
                return self.generate_greeting(
                    session_id=session_id,
                    now_utc=now_dt,
                    record_timestamp=record_timestamp,
                )

            self._greeted_sessions.add(session_id)
            if record_timestamp:
                self._manager.record_greeting_shown(
                    mode=GreetingMode.DYNAMIC_LLM.value,
                    timestamp=now_dt.isoformat(timespec="microseconds"),
                    message=cleaned,
                )
                if used_ids:
                    try:
                        self._manager.record_memory_access(
                            tuple(used_ids),
                            request_id=f"greeting:{session_id}",
                            access_type="greeting",
                        )
                    except Exception as exc:
                        logger.warning("Failed to record greeting memory access: %s", exc)

            return GreetingResult(
                message=cleaned,
                mode=GreetingMode.DYNAMIC_LLM,
                adaptive=True,
                used_memory_ids=tuple(used_ids),
                cooldown_active=False,
                should_display=True,
            )
        except Exception as exc:
            logger.info("Dynamic LLM greeting skipped (%s); using deterministic fallback.", exc)
            return self.generate_greeting(
                session_id=session_id,
                now_utc=now_dt,
                record_timestamp=record_timestamp,
            )
