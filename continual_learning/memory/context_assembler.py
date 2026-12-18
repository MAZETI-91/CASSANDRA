"""M5.7 Query Intent Understanding, 2-Stage Context Assembly & Sensitive Memory Filtering.

Separates memory retrieval into two explicit stages:
1. Candidate Retrieval (handled by SQLiteFTS5RetrievalBackend + LongitudinalMemoryStore)
2. Context Assembly (this module):
   - Understands query intent, scope (specific / multi-attribute / broad / episodic / conversational),
     and subject (DEVICE_OWNER / THIRD_PARTY_PERSON / BOTH).
   - Selects the minimum sufficient set of grounded facts for the query.
   - Filters sensitive/medical/private/unrelated social records unless directly relevant and authorized.
   - Produces a structured local-only ``RetrievalDiagnosticTrace`` for Monitoring / Memory Inspector.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Optional, Sequence


class QueryScope(str, Enum):
    """Expected breadth of facts needed to answer the user's message."""

    SPECIFIC_ATTRIBUTE = "specific_attribute"
    PERSON_PROFILE_RECALL = "person_profile_recall"
    MULTI_ATTRIBUTE = "multi_attribute"
    BROAD_RECALL = "broad_recall"
    EPISODIC_OR_STORY = "episodic_or_story"
    CONVERSATIONAL = "conversational"


class SubjectScope(str, Enum):
    """Whose facts the user is asking about."""

    DEVICE_OWNER = "DEVICE_OWNER"
    THIRD_PARTY_PERSON = "THIRD_PARTY_PERSON"
    BOTH = "BOTH"
    UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class QueryIntentAnalysis:
    """Structured query understanding produced prior to Context Assembly."""

    original_query: str
    intent_name: str
    scope: QueryScope
    subject_scope: SubjectScope
    resolved_subject_label: str
    requested_fact_keys: tuple[str, ...]
    requested_categories: tuple[str, ...]
    allow_episodes: bool
    allow_threads: bool
    allow_sensitive_domains: tuple[str, ...] = ()
    is_followup: bool = False
    inherited_subject_from_history: bool = False


@dataclass(frozen=True)
class CandidateRecord:
    """Normalized representation of a retrieved candidate with full provenance."""

    source_type: str  # memory_item | person_fact | person_profile | episode | thread | sensitive_record
    record_id: str
    subject: str
    fact_key: str
    summary: str
    score: float = 0.0
    sensitivity_tags: tuple[str, ...] = ()
    subject_id: str = ""
    subject_name: str = ""
    fact_value: str = ""
    source: str = ""
    confidence: float = 0.0
    status: str = "active"
    acceptance_reason: str = ""

    def with_acceptance(self, reason: str) -> "CandidateRecord":
        return CandidateRecord(
            source_type=self.source_type,
            record_id=self.record_id,
            subject=self.subject,
            fact_key=self.fact_key,
            summary=self.summary,
            score=self.score,
            sensitivity_tags=self.sensitivity_tags,
            subject_id=self.subject_id,
            subject_name=self.subject_name,
            fact_value=self.fact_value,
            source=self.source,
            confidence=self.confidence,
            status=self.status,
            acceptance_reason=reason,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_type": self.source_type,
            "record_id": self.record_id,
            "subject": self.subject,
            "subject_id": self.subject_id,
            "subject_name": self.subject_name,
            "fact_key": self.fact_key,
            "fact_value": self.fact_value or self.summary,
            "summary": self.summary,
            "source": self.source,
            "confidence": round(float(self.confidence), 4),
            "status": self.status,
            "score": round(float(self.score), 4),
            "sensitivity_tags": list(self.sensitivity_tags),
            "acceptance_reason": self.acceptance_reason,
        }


@dataclass(frozen=True)
class RejectedCandidate:
    """A candidate excluded during Stage 2 Context Assembly, with an explicit reason."""

    candidate: CandidateRecord
    reason_code: str
    reason_detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate": self.candidate.to_dict(),
            "reason_code": self.reason_code,
            "reason_detail": self.reason_detail,
        }


@dataclass(frozen=True)
class SensitiveFilterDecision:
    """Structured audit of sensitive memory gating for one retrieval turn."""

    evaluated_count: int
    blocked_count: int
    allowed_domains: tuple[str, ...]
    blocked_domains: tuple[str, ...]
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "evaluated_count": self.evaluated_count,
            "blocked_count": self.blocked_count,
            "allowed_domains": list(self.allowed_domains),
            "blocked_domains": list(self.blocked_domains),
            "summary": self.summary,
        }


@dataclass
class RetrievalDiagnosticTrace:
    """Local-only diagnostic trace for one retrieval + response grounding cycle.

    Stored strictly in local memory for Monitoring / Memory Inspector inspection.
    Never transmitted off-device.
    """

    trace_id: str
    request_id: Optional[str]
    timestamp_utc: str
    original_query: str
    detected_intent: str
    query_scope: str
    resolved_subject: str
    requested_fact_keys: tuple[str, ...]
    requested_categories: tuple[str, ...]
    retrieved_candidates: tuple[CandidateRecord, ...]
    selected_facts: tuple[CandidateRecord, ...]
    rejected_facts: tuple[RejectedCandidate, ...]
    sensitive_filter_decision: SensitiveFilterDecision
    tokens_before_filtering: int
    tokens_after_filtering: int
    missing_requested_fact: bool = False
    resolution_path: str = "context_assembly_llm"
    final_response: str = ""
    subject_scope: str = ""
    resolved_person_ids: tuple[str, ...] = ()
    final_context_block: str = ""
    relationship_direction: tuple[str, ...] = ()
    interaction_history_summary: tuple[str, ...] = ()
    detected_conversation_depth: str = ""
    detected_response_scope: str = ""
    selected_response_length: str = ""
    explicit_user_override: Optional[str] = None
    response_budget: str = ""
    actual_response_length: int = 0
    question_budget: int = 0

    @property
    def selected_person_facts(self) -> tuple[CandidateRecord, ...]:
        return tuple(
            f for f in self.selected_facts if f.source_type in ("person_fact", "person_profile")
        )

    @property
    def rejected_owner_facts(self) -> tuple[RejectedCandidate, ...]:
        return tuple(
            r
            for r in self.rejected_facts
            if r.candidate.subject.startswith("DEVICE_OWNER")
            or r.candidate.source_type == "memory_item"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "request_id": self.request_id,
            "timestamp_utc": self.timestamp_utc,
            "original_query": self.original_query,
            "detected_intent": self.detected_intent,
            "query_scope": self.query_scope,
            "subject_scope": self.subject_scope,
            "resolved_subject": self.resolved_subject,
            "resolved_person_ids": list(self.resolved_person_ids),
            "requested_fact_keys": list(self.requested_fact_keys),
            "requested_categories": list(self.requested_categories),
            "retrieved_candidates": [c.to_dict() for c in self.retrieved_candidates],
            "selected_facts": [c.to_dict() for c in self.selected_facts],
            "selected_person_facts": [c.to_dict() for c in self.selected_person_facts],
            "rejected_facts": [r.to_dict() for r in self.rejected_facts],
            "rejected_owner_facts": [r.to_dict() for r in self.rejected_owner_facts],
            "sensitive_filter_decision": self.sensitive_filter_decision.to_dict(),
            "tokens_before_filtering": self.tokens_before_filtering,
            "tokens_after_filtering": self.tokens_after_filtering,
            "missing_requested_fact": self.missing_requested_fact,
            "resolution_path": self.resolution_path,
            "relationship_direction": list(self.relationship_direction),
            "interaction_history_summary": list(self.interaction_history_summary),
            "detected_conversation_depth": self.detected_conversation_depth,
            "detected_response_scope": self.detected_response_scope,
            "selected_response_length": self.selected_response_length,
            "explicit_user_override": self.explicit_user_override,
            "response_budget": self.response_budget,
            "actual_response_length": self.actual_response_length,
            "question_budget": self.question_budget,
            "final_context_block": self.final_context_block,
            "final_response": self.final_response,
        }


# ---------------------------------------------------------------------------
# Knowledge State & Directed Relationship Graph (M5.7 Refinement)
# ---------------------------------------------------------------------------

_REL_EDGE_LABELS: dict[str, str] = {
    "partner": "PARTNER_OF",
    "ex_partner": "EX_PARTNER_OF",
    "mother": "MOTHER_OF",
    "father": "FATHER_OF",
    "parent": "PARENT_OF",
    "sibling": "SIBLING_OF",
    "family": "FAMILY_OF",
    "best_friend": "BEST_FRIEND_OF",
    "friend": "FRIEND_OF",
    "classmate": "CLASSMATE_OF",
    "colleague": "COLLEAGUE_OF",
    "lecturer": "LECTURER_OF",
    "mentor": "MENTOR_OF",
    "acquaintance": "ACQUAINTANCE_OF",
}

_REL_ID_PHRASE: dict[str, str] = {
    "partner": "pasangan/pacar",
    "ex_partner": "mantan pasangan",
    "mother": "ibu",
    "father": "ayah",
    "parent": "orang tua",
    "sibling": "saudara",
    "family": "anggota keluarga",
    "best_friend": "sahabat",
    "friend": "teman",
    "classmate": "teman kampus",
    "colleague": "rekan kerja",
    "lecturer": "dosen",
    "mentor": "mentor",
    "acquaintance": "kenalan",
}


@dataclass(frozen=True)
class PersonKnowledgeState:
    """Explicit separation of knowledge source, direct interaction, and identity verification."""

    person_id: str
    canonical_name: str
    preferred_reference: str
    owner_name: str
    knowledge_about_person: bool
    knowledge_source: str  # OWNER_STORY_AND_MEMORY | DIRECT_AND_OWNER
    direct_interaction: bool
    direct_interaction_count: int
    last_interaction_at: Optional[str]
    identity_verification: str  # NONE_OWNER_MENTION_ONLY | TEXT_SELF_INTRODUCTION_ONLY | BIOMETRIC_VERIFIED
    relationship_type: str
    relationship_verification: str  # OWNER_CONFIRMED | SELF_CLAIMED | UNCONFIRMED
    directed_relationship: str
    compact_summary: str


def format_assistant_role_edge(owner_name: str) -> str:
    owner = (owner_name or "pemilik perangkat").strip()
    return (
        f"CASSANDRA --AI_COMPANION_OF--> {owner} "
        f"(CASSANDRA adalah pendamping/asisten AI milik {owner}, BUKAN pasangan romantis)"
    )


def format_directed_relationship(
    person: Any,
    owner_name: str,
    relationship_verification: str = "OWNER_CONFIRMED",
) -> str:
    """Render an unambiguous directed relationship edge (Subject --EDGE--> Target)."""
    owner = (owner_name or "Device Owner").strip()
    canon = str(getattr(person, "canonical_name", "") or "Orang")
    pref = str(getattr(person, "effective_reference", canon) or canon)
    rel_raw = str(getattr(person, "relationship_to_user", "acquaintance") or "acquaintance").strip().lower()
    rel_status = str(getattr(person, "relationship_status", "active") or "active").strip().lower()
    edge = _REL_EDGE_LABELS.get(rel_raw, f"{rel_raw.upper()}_OF")
    phrase = _REL_ID_PHRASE.get(rel_raw, rel_raw)
    subj_disp = f"{canon} ({pref})" if pref.lower() != canon.lower() else canon
    status_note = f", status={rel_status}" if rel_status and rel_status != "active" else ""
    return (
        f"{subj_disp} --{edge}--> {owner} "
        f"({pref} adalah {phrase} {owner}; relasi: {relationship_verification}{status_note})"
    )


def inspect_person_knowledge_state(
    manager: Any,
    person: Any,
    *,
    owner_name: str = "",
) -> PersonKnowledgeState:
    """Inspect real SQLite tables to separate knowledge, direct interaction, and verification."""
    pid = str(getattr(person, "person_id", "") or "")
    canon = str(getattr(person, "canonical_name", "") or "")
    pref = str(getattr(person, "effective_reference", canon) or canon)
    rel_raw = str(getattr(person, "relationship_to_user", "acquaintance") or "acquaintance").strip().lower()
    owner = (owner_name or getattr(getattr(manager, "active_profile", None), "preferred_name", "") or "Device Owner").strip()

    direct_count = 0
    last_interaction_at: Optional[str] = None
    evidence_vals: list[str] = []
    rel_verif = "OWNER_CONFIRMED"

    try:
        with manager._transaction() as conn:
            # 1. Relationship verification from relationship_records (scoped by active_profile())
            rel_row = conn.execute(
                """
                SELECT verification_status, source, person_profile_id
                FROM relationship_records
                WHERE profile_id = active_profile()
                  AND known_person_id = ?
                  AND valid_until IS NULL
                ORDER BY updated_at DESC
                LIMIT 1
                """,
                (pid,),
            ).fetchone()
            linked_profile_ids: set[str] = set()
            if rel_row is not None:
                rel_verif = str(rel_row["verification_status"] or "OWNER_CONFIRMED")
                if rel_row["person_profile_id"]:
                    linked_profile_ids.add(str(rel_row["person_profile_id"]))

            # 2. Direct speaker profiles linked to this known_person_id
            prof_rows = conn.execute(
                """
                SELECT profile_id, identity_evidence
                FROM user_profiles
                WHERE profile_type != 'owner'
                  AND known_person_id = ?
                """,
                (pid,),
            ).fetchall()
            for pr in prof_rows:
                linked_profile_ids.add(str(pr["profile_id"]))
                if pr["identity_evidence"]:
                    evidence_vals.append(str(pr["identity_evidence"]))

            # 3. Direct conversation_sessions with turn_count > 0 for linked non-owner profiles
            if linked_profile_ids:
                placeholders = ",".join("?" for _ in linked_profile_ids)
                sess_rows = conn.execute(
                    f"""
                    SELECT started_at, turn_count, identity_evidence
                    FROM conversation_sessions
                    WHERE profile_id IN ({placeholders})
                      AND turn_count > 0
                    ORDER BY started_at DESC
                    """,
                    tuple(linked_profile_ids),
                ).fetchall()
                direct_count = len(sess_rows)
                if sess_rows:
                    last_interaction_at = str(sess_rows[0]["started_at"] or "") or None
                    for sr in sess_rows:
                        if sr["identity_evidence"]:
                            evidence_vals.append(str(sr["identity_evidence"]))

            # 4. Also check guest visits whose speaker_name matches canonical/preferred/aliases
            # ONLY if an actual guest session with turn_count > 0 exists AND matches a linked relationship claim
            if direct_count == 0:
                guest_rows = conn.execute(
                    """
                    SELECT s.started_at, s.identity_evidence
                    FROM conversation_sessions s
                    JOIN relationship_records r ON r.session_id = s.session_id
                    WHERE r.profile_id = active_profile()
                      AND r.known_person_id = ?
                      AND r.source = 'person'
                      AND s.turn_count > 0
                    ORDER BY s.started_at DESC
                    """,
                    (pid,),
                ).fetchall()
                if guest_rows:
                    direct_count = len(guest_rows)
                    last_interaction_at = str(guest_rows[0]["started_at"] or "") or None
                    for gr in guest_rows:
                        if gr["identity_evidence"]:
                            evidence_vals.append(str(gr["identity_evidence"]))
    except Exception:
        pass

    has_direct = direct_count > 0
    if not has_direct:
        id_verif = "NONE_OWNER_MENTION_ONLY"
        know_src = "OWNER_STORY_AND_MEMORY"
    elif any("biometric" in e.lower() or "voice" in e.lower() or "face" in e.lower() for e in evidence_vals):
        id_verif = "BIOMETRIC_VERIFIED"
        know_src = "DIRECT_AND_OWNER"
    else:
        id_verif = "TEXT_SELF_INTRODUCTION_ONLY"
        know_src = "DIRECT_AND_OWNER"

    directed_rel = format_directed_relationship(person, owner, rel_verif)
    if has_direct:
        compact = (
            f"{pref}: KNOWLEDGE_ABOUT_PERSON=True ({know_src}), "
            f"DIRECT_INTERACTION=True ({direct_count} sesi langsung), "
            f"IDENTITY_VERIFICATION={id_verif}"
        )
    else:
        compact = (
            f"{pref}: KNOWLEDGE_ABOUT_PERSON=True (hanya dari cerita/memori {owner}), "
            f"DIRECT_INTERACTION=False (BELUM PERNAH ngobrol langsung), "
            f"IDENTITY_VERIFICATION={id_verif}"
        )

    return PersonKnowledgeState(
        person_id=pid,
        canonical_name=canon,
        preferred_reference=pref,
        owner_name=owner,
        knowledge_about_person=True,
        knowledge_source=know_src,
        direct_interaction=has_direct,
        direct_interaction_count=direct_count,
        last_interaction_at=last_interaction_at,
        identity_verification=id_verif,
        relationship_type=rel_raw,
        relationship_verification=rel_verif,
        directed_relationship=directed_rel,
        compact_summary=compact,
    )


# ---------------------------------------------------------------------------
# Query intent patterns (Indonesian + English, possessive-suffix aware)
# ---------------------------------------------------------------------------

_QUESTION_OR_LOOKUP_CUE_RE = re.compile(
    r"(?:\?|\b(?:apa|apakah|mana|di\s*mana|dimana|siapa|berapa|keberapa|kapan|kenapa|bagaimana|gimana"
    r"|sebut(?:in|kan)?|jelas(?:in|kan)|kasih\s+tahu|kasih\s+tau|beri\s+tahu|rangkum|ringkas|rekap"
    r"|cerita(?:in|kan)\s+(?:soal|tentang|semua)|ingat(?:\s+nggak|\s+gak|\s+ga|\s+tidak)?|tahu|tau"
    r"|what|where|who|which|tell\s+me|summarize|remember)\b)",
    re.IGNORECASE,
)

_FOLLOWUP_CUE_RE = re.compile(
    r"^\s*(?:terus|trus|lalu|kalau|kalo|nah|dan|oh\s+iya|btw|ngomong-ngomong|jadi|semester\s+berapa|jurusan\s+apa|prodi\s+apa|magang\s+apa)\b",
    re.IGNORECASE,
)

_FIRST_PERSON_EXPLICIT_RE = re.compile(
    r"\b(?:aku|akunya|saya|gue|gua|gw|diriku|my|i|i'm|i've|me"
    r"|(?:kuliah|kampus|univ|universitas|institusi|jurusan|prodi|studi|semester|magang|peran|posisi|tugas|kerja|pekerjaan|profesi|hobi|nama|lengkap|panjang|resmi|panggilan|lahir|ultah|umur|usia|domisili|asal|rumah|alamat|pacar|pasangan|kesibukan|kegiatan|aktivitas|akademik|proyek|target|tujuan|rutinitas|kebiasaan|tentang|pengalaman|cerita)ku)\b",
    re.IGNORECASE,
)

_BROAD_RECALL_RE = re.compile(
    r"\b(?:rangkum(?:\s+semua)?|ringkas(?:\s+semua)?|rekap(?:\s+semua)?"
    r"|cerita(?:in|kan)\s+semua|sebut(?:in|kan)?\s+semua"
    r"|apa\s+(?:saja\s+)?yang\s+(?:kamu\s+)?(?:ingat|tahu|tau|simpan)"
    r"|semua\s+(?:hal\s+|info(?:rmasi)?\s+|fakta\s+)?yang\s+(?:kamu\s+)?(?:ingat|tahu|tau|simpan)"
    r"|semua\s+(?:info(?:rmasi)?|fakta)\s+(?:tentang|soal)"
    r"|summarize\s+(?:everything|all)|what\s+do\s+you\s+(?:know|remember)\s+about)\b",
    re.IGNORECASE,
)

_PERSON_PROFILE_RECALL_RE = re.compile(
    r"\b(?:kamu\s+(?:tahu|tau|kenal|ingat)\s+(?:siapa\s+)?[a-z]{2,25}"
    r"|(?:tahu|tau|kenal|ingat)\s+[a-z]{2,25}\s*(?:nggak|gak|ga|tidak|\?)"
    r"|siapa\s+(?:itu\s+)?[a-z]{2,25}\s*\?"
    r"|(?:coba\s+)?cerita(?:in|kan)\s+(?:semua\s+(?:yang\s+kamu\s+(?:ingat|tahu|tau|simpan)\s+)?)?(?:tentang|soal)\s+"
    r"|apa\s+(?:saja\s+)?yang\s+(?:kamu\s+)?(?:tahu|tau|ingat|simpan)\s+(?:tentang|soal)\s+"
    r"|apa\s+(?:saja\s+)?yang\s+pernah\s+(?:aku|saya|gue)\s+(?:cerita(?:kan|in)?|sampaikan|bilang)\s+(?:tentang|soal)\s+"
    r"|sekarang\s+kegiatan(?:nya)?\s+apa|kegiatan(?:nya)?\s+(?:sekarang\s+)?apa"
    r"|tell\s+me\s+(?:everything\s+)?about|do\s+you\s+(?:know|remember)\s+[a-z]{2,25})\b",
    re.IGNORECASE,
)

_PERSON_STORY_EXPLICIT_RE = re.compile(
    r"\b(?:(?:coba\s+)?cerita(?:in|kan)\s+(?:semua\s+(?:yang\s+kamu\s+(?:ingat|tahu|tau|simpan)\s+)?)?(?:tentang|soal)"
    r"|apa\s+(?:saja\s+)?yang\s+pernah\s+(?:aku|saya|gue)\s+(?:cerita(?:kan|in)?|sampaikan|bilang)\s+(?:tentang|soal)"
    r"|semua\s+(?:hal\s+|fakta\s+|cerita\s+)?yang\s+(?:kamu\s+)?(?:ingat|tahu|tau)\s+(?:tentang|soal)"
    r"|rangkum(?:\s+semua)?\s+(?:tentang|soal))\b",
    re.IGNORECASE,
)

_OWNER_IDENTITY_RECALL_RE = re.compile(
    r"\b(?:kamu\s+(?:kenal|tahu|tau|ingat)\s+(?:aku|saya|gue|diriku|siapa\s+(?:aku|saya))"
    r"|(?:kenal|tahu|tau|ingat)\s+(?:aku|saya|gue)\s*(?:nggak|gak|ga|tidak|\?)"
    r"|do\s+you\s+(?:know|remember)\s+me)\b",
    re.IGNORECASE,
)

_INTERACTION_HISTORY_CUE_RE = re.compile(
    r"\b(?:(?:kamu\s+)?pernah\s+(?:ngobrol|bicara|berbicara|ketemu|bertemu|berinteraksi|chat|kenalan)\s+(?:sama|dengan)\s+"
    r"|[a-z]{2,25}\s+(?:pernah\s+)?(?:kenal|tahu|tau|ngobrol|bicara|chat)\s+(?:sama\s+|dengan\s+)?(?:kamu|cassandra)"
    r"|apakah\s+[a-z]{2,25}\s+(?:kenal|tahu|tau|pernah\s+ngobrol)\s+(?:sama\s+|dengan\s+)?(?:kamu|cassandra)"
    r"|have\s+you\s+(?:ever\s+)?(?:met|talked|chatted|spoken)\s+(?:to|with)\s+)\b",
    re.IGNORECASE,
)

_FAMILY_GROUP_QUERY_RE = re.compile(
    r"\b(?:(?:kamu\s+)?(?:tahu|tau|kenal|ingat)\s+(?:tentang\s+|soal\s+)?(?:keluarga|orang\s*tua|ortu|saudara)(?:ku|\s+(?:saya|aku))"
    r"|siapa\s+(?:saja\s+)?(?:anggota\s+)?(?:keluarga|orang\s*tua|ortu|saudara)(?:ku|\s+(?:saya|aku))"
    r"|apa\s+(?:yang\s+)?kamu\s+(?:tahu|tau|ingat)\s+tentang\s+(?:keluarga|orang\s*tua|ortu)(?:ku|\s+(?:saya|aku)))\b",
    re.IGNORECASE,
)

_COMPARISON_CUE_RE = re.compile(
    r"\b(?:perbedaan|beda(?:nya)?|banding(?:kan|in)?|dibanding(?:kan)?|compare|difference\s+between)\b",
    re.IGNORECASE,
)

_MULTI_ACADEMIC_ACTIVITY_RE = re.compile(
    r"\b(?:kesibukan\s+(?:kuliah|kampus|akademik|sekarang|akhir-akhir\s+ini)(?:ku|mu|nya)?"
    r"|kesibukan(?:ku|mu|nya)\s+(?:di\s+kampus|kuliah|akademik|sekarang)?"
    r"|kegiatan\s+(?:kuliah|kampus|akademik)(?:ku|mu|nya)?"
    r"|aktivitas\s+(?:kuliah|kampus|akademik)(?:ku|mu|nya)?"
    r"|apa\s+saja\s+(?:kesibukan|kegiatan|aktivitas)(?:\s+(?:kuliah|kampus|akademik))?(?:ku|mu|nya)?"
    r"|kuliah\s+dan\s+magang(?:ku|mu|nya)?"
    r"|magang\s+dan\s+(?:kuliah|semester)(?:ku|mu|nya)?"
    r"|semester\s+dan\s+magang(?:ku|mu|nya)?)\b",
    re.IGNORECASE,
)

_EPISODE_STORY_CUE_RE = re.compile(
    r"\b(?:lanjut(?:kan|in)?\s+(?:cerita|bahas|pembahasan|obrolan|topik)"
    r"|cerita(?:ku|\s+yang\s+kemarin|\s+kemarin|\s+tadi|\s+soal|\s+tentang\s+masalah)"
    r"|pernah\s+(?:ku|aku|saya)?\s*cerita(?:kan|in)?"
    r"|pembahasan\s+(?:sebelumnya|kemarin|yang\s+kemarin)"
    r"|masalah(?:ku|\s+itu|\s+kemarin|\s+yang\s+kemarin|\s+yang\s+pernah)"
    r"|topik\s+(?:yang\s+)?kemarin|yang\s+kemarin"
    r"|kelanjutan(?:nya)?|kepikiran\s+soal|kepikiran\s+tentang"
    r"|gimana\s+(?:kabar|kondisi|keadaan|kelanjutan)|bagaimana\s+(?:kabar|kondisi|keadaan))\b",
    re.IGNORECASE,
)

# Careful: "Kesehatan Masyarakat" is an academic major, NOT a medical history trigger!
_ACADEMIC_PUBLIC_HEALTH_RE = re.compile(
    r"\b(?:kesehatan\s+masyarakat|kesmas|fkm)\b",
    re.IGNORECASE,
)

_MEDICAL_QUERY_CUE_RE = re.compile(
    r"\b(?:fraktur|dislokasi|disokasi|pemulihan|patah\s+tulang|cedera|luka|operasi"
    r"|rawat\s+inap|rumah\s+sakit|dirawat|dokter|penyakit|sembuh|recovery|terapi|obat"
    r"|sakit(?:nya)?|kesehatan(?:nya|ku|mu)?|kondisi\s+(?:fisik|kesehatan|pemulihan|kaki|tangan))\b",
    re.IGNORECASE,
)

_RELATIONSHIP_CONFLICT_QUERY_CUE_RE = re.compile(
    r"\b(?:marah(?:an)?|bertengkar|berantem|konflik|ngambek|debat|ribut|putus|baikan"
    r"|masalah\s+(?:sama|dengan)|hubungan\s+(?:kami|kita)\s+(?:lagi|sedang))\b",
    re.IGNORECASE,
)

_EXPLICIT_ADDRESS_QUERY_RE = re.compile(
    r"\b(?:alamat(?:\s+rumah)?(?:ku|\s+(?:saya|aku))?|rumah(?:ku|\s+(?:saya|aku))\s+di\s*mana"
    r"|alamat\s+yang\s+(?:pernah\s+)?(?:ku|aku|saya)\s*(?:simpan|kasih|sebut)"
    r"|my\s+(?:home\s+|saved\s+)?address)\b",
    re.IGNORECASE,
)

# Specific attribute matchers: (intent_name, fact_keys, categories, compiled_regex)
_SPECIFIC_ATTRIBUTE_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...], re.Pattern[str]], ...] = (
    (
        "education.institution",
        ("education.institution",),
        ("education",),
        re.compile(
            r"\b(?:(?:kuliah|studi|belajar)\s+di\s*mana"
            r"|di\s*mana\s+(?:[a-z]+\s+){0,3}(?:kuliah|studi|belajar)"
            r"|(?:nama\s+)?(?:kampus|universitas|univ|institusi)(?:ku|mu|nya)\b"
            r"|(?:nama\s+)?(?:kampus|universitas|univ|institusi)\s+(?:apa|di\s*mana|namanya)"
            r"|(?:apa|di\s*mana|sebut(?:in|kan)?)\s+(?:nama\s+)?(?:kampus|universitas|univ|institusi)(?:ku|mu|nya)?"
            r"|where\s+do\s+i\s+study|what\s+(?:university|college|school))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "education.current_semester",
        ("education.current_semester",),
        ("education",),
        re.compile(
            r"\b(?:semester\s+(?:berapa|keberapa)"
            r"|semester(?:ku|mu|nya)\b"
            r"|(?:udah|sudah|sekarang|lagi|terus|kalau|kalo)\s+semester\b"
            r"|what\s+semester)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "education.major",
        ("education.major",),
        ("education",),
        re.compile(
            r"\b(?:(?:program\s+studi|jurusan|prodi|bidang\s+studi)(?:ku|mu|nya)\b"
            r"|(?:program\s+studi|jurusan|prodi|bidang\s+studi)\s+(?:apa|mana|namanya)"
            r"|(?:apa|sebut(?:in|kan)?)\s+(?:program\s+studi|jurusan|prodi|bidang\s+studi)(?:ku|mu|nya)?"
            r"|(?:ambil|mengambil|kuliah)\s+(?:program\s+studi|jurusan|prodi|bidang\s+studi)\s+apa"
            r"|(?:kalau|kalo|terus)\s+(?:program\s+studi|jurusan|prodi)(?:ku|mu|nya)?"
            r"|what(?:'s|\s+is)\s+(?:my|her|his)\s+major|majoring\s+in)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "experience.internship.program",
        ("experience.internship.program",),
        ("experience",),
        re.compile(
            r"\b(?:(?:nama\s+)?program\s+magang(?:ku|mu|nya)?(?:\s+(?:apa|di\s*mana|namanya))?"
            r"|(?:ikut|mengikuti|sedang|lagi)\s+(?:program\s+)?magang\s+(?:apa|di\s*mana)"
            r"|magang(?:ku|mu|nya)?\s+(?:apa|di\s*mana|namanya)"
            r"|di\s*mana\s+(?:aku|saya|[a-z]+)\s+magang"
            r"|(?:sebut(?:in|kan)?|apa)\s+(?:nama\s+)?(?:program\s+)?magang(?:ku|mu|nya)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "experience.internship.role",
        ("experience.internship.role", "experience.role"),
        ("experience",),
        re.compile(
            r"\b(?:(?:peran|posisi|role|jabatan)(?:ku|mu|nya)?\s+(?:di|saat|dalam|pada)?\s*(?:program\s+)?(?:magang|bengkel\s+koding)"
            r"|(?:jadi|berperan\s+sebagai)\s+apa\s+(?:di|saat)\s*(?:program\s+)?(?:magang|bengkel\s+koding))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "experience.internship.responsibilities",
        ("experience.internship.responsibilities", "experience.responsibilities"),
        ("experience",),
        re.compile(
            r"\b(?:(?:tanggung\s+jawab|tugas|kerjaan)(?:ku|mu|nya)?\s+(?:di|saat|dalam|pada)?\s*(?:program\s+)?(?:magang|bengkel\s+koding)"
            r"|(?:ngapain|ngerjain\s+apa|mengerjakan\s+apa)\s+(?:aja\s+)?(?:di|saat)\s*(?:program\s+)?(?:magang|bengkel\s+koding))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "work.role",
        ("work.role",),
        ("work",),
        re.compile(
            r"\b(?:(?:kerja|bekerja)\s+(?:sebagai\s+apa|apa|di\s*mana)"
            r"|di\s*mana\s+(?:aku|saya|[a-z]+)\s+(?:kerja|bekerja)"
            r"|(?:pekerjaan|profesi|kantor)(?:ku|mu|nya)?\s+(?:apa|di\s*mana)"
            r"|(?:apa|di\s*mana)\s+(?:pekerjaan|profesi|kantor)(?:ku|mu|nya)?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "profile.location",
        ("profile.location",),
        ("profile",),
        re.compile(
            r"\b(?:tinggal\s+di\s*mana|di\s*mana\s+(?:aku|saya|[a-z]+)\s+tinggal"
            r"|(?:domisili|kota\s+asal)(?:ku|mu|nya)?(?:\s+(?:di\s*mana|apa))?"
            r"|asal(?:ku|mu|nya)?\s+(?:dari\s+)?mana)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "profile.hobbies",
        ("profile.hobbies",),
        ("profile",),
        re.compile(
            r"\b(?:hobi(?:ku|mu|nya)?(?:\s+[a-z]{2,20})?\s+(?:apa|apa\s+saja)"
            r"|(?:apa|sebut(?:in|kan)?)\s+(?:saja\s+)?hobi(?:ku|mu|nya)?(?:\s+[a-z]{2,20})?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "profile.birth_date",
        ("profile.birth_date", "profile.birthday"),
        ("profile",),
        re.compile(
            r"\b(?:(?:tanggal|tgl\.?)\s+lahir(?:ku|mu|nya)?"
            r"|kapan\s+(?:aku|saya|[a-z]{2,20})\s+lahir"
            r"|lahir\s+(?:tanggal|tgl\.?)\s+berapa"
            r"|(?:ulang\s*tahun|ultah)(?:ku|mu|nya)?"
            r"|(?:umur|usia)(?:ku|mu|nya)?\s+(?:berapa|sekarang)"
            r"|berapa\s+(?:umur|usia)(?:ku|mu|nya)?"
            r"|date\s+of\s+birth|birth\s*date|birthday|how\s+old)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "profile.full_name",
        ("profile.full_name",),
        ("profile",),
        re.compile(r"\b(?:nama\s+(?:lengkap|panjang|resmi)(?:ku|mu|nya)?|full\s+name)\b", re.IGNORECASE),
    ),
    (
        "person.preferred_reference",
        ("person.preferred_reference",),
        (),
        re.compile(
            r"\b(?:panggilan\s+(?:khusus|sayang|akrab|pilihan)"
            r"|(?:orang(?:-orang)?|aku|saya)\s+(?:biasa\s+)?(?:panggil|manggil)\s+.{1,30}\s+(?:apa|siapa)"
            r"|manggil\s+(?:pacar|pasangan|dia|[a-z]+)(?:ku|nya)?\s+(?:apa|siapa)"
            r"|dipanggil\s+(?:apa|siapa))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "relationship.partner",
        ("relationship.partner",),
        (),
        re.compile(
            r"\b(?:siapa\s+(?:nama\s+)?(?:pacar|pasangan)(?:ku|mu|nya)?"
            r"|(?:pacar|pasangan)(?:ku|mu|nya)?\s+siapa"
            r"|hubungan(?:ku|mu)?\s+(?:dengan|sama)\s+[a-z]{2,25}"
            r"|hubungan\s+[a-z]{2,25}\s+(?:dengan|sama)(?:ku|mu|\s+(?:aku|saya|[a-z]{2,25})))\b",
            re.IGNORECASE,
        ),
    ),
    (
        "profile.preferred_name",
        ("profile.preferred_name", "profile.name"),
        ("profile",),
        re.compile(
            r"\b(?:siapa\s+nama(?:ku|mu|saya)|nama(?:ku|saya)\s+siapa"
            r"|sebut(?:in|kan)?\s+(?:siapa\s+)?nama(?:ku|\s+(?:saya|aku)))\b",
            re.IGNORECASE,
        ),
    ),
)

# ---------------------------------------------------------------------------
# Sensitive content classification (NEVER deletes DB rows; gates context only)
# ---------------------------------------------------------------------------

_SENSITIVE_MEDICAL_CONTENT_RE = re.compile(
    r"\b(?:fraktur|dislokasi|disokasi|pemulihan|patah\s+tulang|cedera|luka\s+parah|operasi"
    r"|rawat\s+inap|rumah\s+sakit|dirawat|dokter|penyakit|diagnosis|diagnosa|terapi|obat\s+dokter"
    r"|depresi|kecemasan|trauma|lagi\s+sakit|sedang\s+sakit|sakit\s+(?:kaki|tangan|kepala|perut|punggung|demam|parah|kronis))\b",
    re.IGNORECASE,
)

_SENSITIVE_RELATIONSHIP_CONFLICT_RE = re.compile(
    r"\b(?:marahan|bertengkar|berantem|konflik\s+(?:hubungan|pacar|pasangan)|putus|selingkuh|ngambek|debat\s+sama)\b",
    re.IGNORECASE,
)

_SENSITIVE_ADDRESS_CONTENT_RE = re.compile(
    r"\b(?:alamat\s+rumah|jl\.\s*[a-z]|jalan\s+[a-z]+\s+no\.?\s*\d+|rt\s*\d+\s*/?\s*rw\s*\d+|kode\s+pos)\b",
    re.IGNORECASE,
)


def classify_sensitivity_tags(
    text: str,
    *,
    source_type: str = "",
    fact_key: str = "",
) -> tuple[str, ...]:
    """Tag potentially sensitive domains without misclassifying 'Kesehatan Masyarakat'."""
    raw = (text or "").strip()
    tags: list[str] = []

    if fact_key.startswith("sensitive.") or source_type == "sensitive_record":
        tags.append("sensitive_record")

    # Strip the academic major "Kesehatan Masyarakat" before scanning medical terms
    cleaned_for_medical = _ACADEMIC_PUBLIC_HEALTH_RE.sub("", raw)
    if _SENSITIVE_MEDICAL_CONTENT_RE.search(cleaned_for_medical):
        tags.append("medical")
    if _SENSITIVE_RELATIONSHIP_CONFLICT_RE.search(raw):
        tags.append("relationship_conflict")
    if _SENSITIVE_ADDRESS_CONTENT_RE.search(raw) or "address" in fact_key.lower():
        tags.append("home_address")
    if source_type in ("episode", "thread"):
        tags.append("private_episode")

    return tuple(dict.fromkeys(tags))


def detect_allowed_sensitive_domains(query: str) -> tuple[str, ...]:
    """Determine which sensitive domains are explicitly relevant to the user's query."""
    cleaned = (query or "").strip()
    if not cleaned:
        return ()
    allowed: list[str] = []

    cleaned_no_major = _ACADEMIC_PUBLIC_HEALTH_RE.sub("", cleaned)
    if _MEDICAL_QUERY_CUE_RE.search(cleaned_no_major):
        allowed.append("medical")
    if _RELATIONSHIP_CONFLICT_QUERY_CUE_RE.search(cleaned):
        allowed.append("relationship_conflict")
    if _EXPLICIT_ADDRESS_QUERY_RE.search(cleaned):
        allowed.append("home_address")
    if _EPISODE_STORY_CUE_RE.search(cleaned):
        allowed.append("private_episode")
        # Story continuation / emotional check-in ("kepikiran soal Sari kemarin") may reference conflict
        if re.search(r"\b(?:kepikiran|masalah|cerita|lanjut|kemarin|kabar|kondisi)\b", cleaned, re.IGNORECASE):
            allowed.append("relationship_conflict")
            if re.search(r"\b(?:kabar|kondisi|keadaan|lanjut|cerita)\b", cleaned, re.IGNORECASE):
                allowed.append("medical")

    return tuple(dict.fromkeys(allowed))


def _query_mentions_own_name(query: str, own_names: Sequence[str]) -> bool:
    for nm in own_names:
        cleaned = (nm or "").strip()
        if cleaned and re.search(rf"\b{re.escape(cleaned)}\b", query, re.IGNORECASE):
            return True
    return False


def _recent_user_messages(history: Optional[Sequence[dict[str, str]]], limit: int = 2) -> list[str]:
    if not history:
        return []
    msgs: list[str] = []
    for turn in reversed(history):
        if turn.get("role") == "user":
            content = (turn.get("content") or "").strip()
            if content:
                msgs.append(content)
                if len(msgs) >= limit:
                    break
    return msgs


def analyze_query_intent(
    query: str,
    *,
    detected_categories: Sequence[str] = (),
    resolved_people: Sequence[Any] = (),
    history: Optional[Sequence[dict[str, str]]] = None,
    own_names: Sequence[str] = (),
    owner_display_name: str = "",
    store: Optional[Any] = None,
) -> QueryIntentAnalysis:
    """Analyze user query intent, scope, subject, requested fact keys, and sensitivity gating."""
    cleaned = (query or "").strip()
    allowed_sensitive = detect_allowed_sensitive_domains(cleaned)

    has_first_person = bool(
        _FIRST_PERSON_EXPLICIT_RE.search(cleaned) or _query_mentions_own_name(cleaned, own_names)
    )
    has_resolved_people = bool(resolved_people)
    is_question = bool(_QUESTION_OR_LOOKUP_CUE_RE.search(cleaned))
    is_followup = bool(_FOLLOWUP_CUE_RE.search(cleaned))
    inherited_subject = False

    # 1. Check specific attribute matches
    matched_intents: list[str] = []
    matched_keys: list[str] = []
    matched_cats: list[str] = []
    for intent_name, fact_keys, cats, pat in _SPECIFIC_ATTRIBUTE_RULES:
        if pat.search(cleaned):
            matched_intents.append(intent_name)
            for fk in fact_keys:
                if fk not in matched_keys:
                    matched_keys.append(fk)
            for c in cats:
                if c not in matched_cats:
                    matched_cats.append(c)

    # 2. Check broad recall / multi-attribute / comparison / person-profile / interaction / owner-recall / episodic cues
    is_broad = bool(_BROAD_RECALL_RE.search(cleaned))
    is_multi_academic = bool(_MULTI_ACADEMIC_ACTIVITY_RE.search(cleaned))
    is_comparison = bool(_COMPARISON_CUE_RE.search(cleaned))
    is_person_profile_cue = bool(_PERSON_PROFILE_RECALL_RE.search(cleaned))
    is_person_story_explicit = bool(_PERSON_STORY_EXPLICIT_RE.search(cleaned))
    is_owner_identity_recall = bool(_OWNER_IDENTITY_RECALL_RE.search(cleaned))
    is_interaction_history_q = bool(_INTERACTION_HISTORY_CUE_RE.search(cleaned))
    is_family_group_q = bool(_FAMILY_GROUP_QUERY_RE.search(cleaned))
    is_story_cue = bool(_EPISODE_STORY_CUE_RE.search(cleaned))
    is_medical_query = "medical" in allowed_sensitive
    is_conflict_query = "relationship_conflict" in allowed_sensitive

    # Disambiguate "ceritakan semua yang kamu ingat tentang kuliah..." -> BROAD_RECALL / PERSON_PROFILE_RECALL
    if (
        is_broad
        or is_multi_academic
        or is_person_profile_cue
        or is_comparison
        or is_owner_identity_recall
        or is_interaction_history_q
        or is_family_group_q
    ):
        if not is_medical_query and not is_conflict_query and not re.search(
            r"\b(?:cerita\s+kemarin|lanjut(?:kan|in)?\s+cerita|masalah\s+kemarin)\b",
            cleaned,
            re.IGNORECASE,
        ):
            is_story_cue = False

    # 3. Resolve subject scope (including follow-up subject inheritance from history)
    inherited_people: list[Any] = list(resolved_people)
    if has_resolved_people and has_first_person:
        # Careful: "Siapa pacarku?", "Apa yang kamu tahu tentang pacarku?", "Apa hubungan Cici denganku?"
        # contain "-ku" only to anchor the relationship to the owner — target subject is STILL THIRD_PARTY_PERSON
        # unless the query explicitly compares or asks about BOTH the owner and the third-party person!
        explicit_both_cue = bool(
            is_comparison
            or re.search(r"\b(?:dan|sedangkan)\s+(?:aku|saya)\b", cleaned, re.IGNORECASE)
            or re.search(
                r"\b(?:kuliah|akademik|kegiatan|aktivitas|magang|jurusan|prodi|kampus|pekerjaan)ku\b.*\b(?:dan|sama|dengan|vs)\b",
                cleaned,
                re.IGNORECASE,
            )
            or re.search(r"\b(?:aku|saya)\s+(?:dan|sama)\s+", cleaned, re.IGNORECASE)
        )
        if (
            not explicit_both_cue
            and (
                "relationship.partner" in matched_intents
                or "person.preferred_reference" in matched_intents
                or is_interaction_history_q
                or re.search(
                    r"\b(?:pernah\s+(?:aku|saya|gue)\s+(?:cerita(?:kan|in)?|sampaikan|bilang|sebut(?:kan)?)|(?:aku|saya|gue)\s+(?:pernah\s+)?cerita(?:kan|in)?)\s+(?:tentang|soal|mengenai)\b",
                    cleaned,
                    re.IGNORECASE,
                )
                or re.search(r"\b(?:pacar|pasangan|teman|sahabat|kakak|adik|ibu|ayah)(?:ku|saya)\b", cleaned, re.IGNORECASE)
            )
        ):
            subject_scope = SubjectScope.THIRD_PARTY_PERSON
        else:
            subject_scope = SubjectScope.BOTH
    elif has_resolved_people:
        subject_scope = SubjectScope.THIRD_PARTY_PERSON
    elif has_first_person:
        subject_scope = SubjectScope.DEVICE_OWNER
    else:
        # No explicit subject in current turn -> check recent user turns for follow-up inheritance
        prev_users = _recent_user_messages(history, limit=2)
        if prev_users and (is_followup or matched_intents):
            prev_text = prev_users[0]
            prev_has_fp = bool(
                _FIRST_PERSON_EXPLICIT_RE.search(prev_text)
                or _query_mentions_own_name(prev_text, own_names)
            )
            prev_people: tuple[Any, ...] = ()
            if store is not None:
                try:
                    prev_res = store.resolve_person_references(prev_text, history=None)
                    if not prev_res.ambiguous:
                        prev_people = prev_res.matched_people
                except Exception:
                    prev_people = ()
            if prev_people and not prev_has_fp:
                subject_scope = SubjectScope.THIRD_PARTY_PERSON
                inherited_people = list(prev_people)
                inherited_subject = True
                is_followup = True
            elif prev_has_fp:
                subject_scope = SubjectScope.DEVICE_OWNER
                inherited_subject = True
                is_followup = True
            else:
                subject_scope = SubjectScope.DEVICE_OWNER if matched_intents else SubjectScope.UNKNOWN
        else:
            subject_scope = SubjectScope.DEVICE_OWNER if matched_intents else SubjectScope.UNKNOWN

    owner_tag = f"DEVICE_OWNER ({owner_display_name})" if owner_display_name else "DEVICE_OWNER"
    if subject_scope is SubjectScope.DEVICE_OWNER:
        resolved_subject_label = owner_tag
    elif subject_scope is SubjectScope.THIRD_PARTY_PERSON:
        if inherited_people:
            names_lbl = ", ".join(
                f"{getattr(p, 'canonical_name', '')} ({getattr(p, 'effective_reference', '')})"
                if getattr(p, "effective_reference", "") != getattr(p, "canonical_name", "")
                else getattr(p, "canonical_name", "")
                for p in inherited_people[:3]
            )
            resolved_subject_label = f"PERSON: {names_lbl}"
        else:
            resolved_subject_label = "THIRD_PARTY_PERSON"
    elif subject_scope is SubjectScope.BOTH:
        names_lbl = ", ".join(getattr(p, "effective_reference", "") for p in inherited_people[:2])
        resolved_subject_label = f"BOTH: {owner_tag} + {names_lbl}"
    else:
        resolved_subject_label = owner_tag

    # 4. Determine QueryScope, requested categories, and episode/thread permissions
    cats_set = list(dict.fromkeys([*matched_cats, *detected_categories]))

    # Special case: Family group recall ("Kamu tahu keluargaku?", "Siapa keluargaku?")
    if is_family_group_q and not inherited_people:
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name="relationship.family",
            scope=QueryScope.SPECIFIC_ATTRIBUTE,
            subject_scope=SubjectScope.THIRD_PARTY_PERSON,
            resolved_subject_label=f"FAMILY_OF ({owner_display_name or 'DEVICE_OWNER'})",
            requested_fact_keys=("relationship.family",),
            requested_categories=(),
            allow_episodes=False,
            allow_threads=False,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    # Special case: Owner identity recall ("Kamu kenal aku?", "Kamu tahu aku?")
    if is_owner_identity_recall and not inherited_people:
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name="OWNER_IDENTITY_RECALL",
            scope=QueryScope.BROAD_RECALL,
            subject_scope=SubjectScope.DEVICE_OWNER,
            resolved_subject_label=owner_tag,
            requested_fact_keys=(),
            requested_categories=("profile", "education", "experience", "work"),
            allow_episodes=False,
            allow_threads=False,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    # Special case: Direct interaction check ("Kamu pernah ngobrol dengan Cici?", "Cici kenal kamu juga?")
    if is_interaction_history_q and inherited_people:
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name="person.interaction_history",
            scope=QueryScope.SPECIFIC_ATTRIBUTE,
            subject_scope=SubjectScope.THIRD_PARTY_PERSON,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=("person.interaction_history",),
            requested_categories=(),
            allow_episodes=False,
            allow_threads=False,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    # Special case: Comparison between Device Owner and Third-Party Person (or multiple people)
    if is_comparison and (subject_scope is SubjectScope.BOTH or len(inherited_people) >= 2):
        req_cats = list(dict.fromkeys([*cats_set]))
        if not req_cats or any(
            kw in cleaned.lower() for kw in ("akademik", "kuliah", "kampus", "kegiatan", "aktivitas", "kesibukan")
        ):
            req_cats = list(dict.fromkeys(["education", "experience", *req_cats]))
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name="comparison." + "+".join(req_cats[:3]),
            scope=QueryScope.MULTI_ATTRIBUTE,
            subject_scope=subject_scope,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=tuple(matched_keys),
            requested_categories=tuple(req_cats),
            allow_episodes=False,
            allow_threads=False,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    # Special case: PERSON_PROFILE_RECALL (M5.7.4)
    # "Kamu tahu Cici?", "Coba ceritakan tentang Cici.", "Apa yang kamu tahu tentang pacarku?",
    # "Ceritakan semua yang kamu ingat tentang Cici."
    if (
        subject_scope is SubjectScope.THIRD_PARTY_PERSON
        and inherited_people
        and not matched_intents
        and not is_medical_query
        and not is_conflict_query
        and (is_person_profile_cue or is_broad)
    ):
        # For explicit "Ceritakan (semua yang kamu ingat) tentang Cici", allow Cici's own linked stories
        # (including medical recovery ONLY when explicitly linked to target person_id).
        # For brief "Kamu tahu Cici?", keep medical history gated so replies stay clean and proportional.
        person_allowed_sens = list(allowed_sensitive)
        if is_person_story_explicit:
            for dom in ("private_episode", "medical"):
                if dom not in person_allowed_sens:
                    person_allowed_sens.append(dom)
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name="PERSON_PROFILE_RECALL",
            scope=QueryScope.PERSON_PROFILE_RECALL,
            subject_scope=SubjectScope.THIRD_PARTY_PERSON,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=(),
            requested_categories=tuple(cats_set),
            allow_episodes=True,
            allow_threads=True,
            allow_sensitive_domains=tuple(person_allowed_sens),
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    # Special case: "ceritain soal magang dan semesterku" / "rangkum pendidikan dan magangku" /
    # "bantu analisis mengatur kuliah dan magang" -> multi-attribute structured recall
    asks_magang_and_semester = bool(
        re.search(r"\bmagang(?:ku|mu|nya)?\b", cleaned, re.IGNORECASE)
        and re.search(
            r"\b(?:semester|kuliah|kampus|jurusan|prodi|pendidikan)(?:ku|mu|nya)?\b",
            cleaned,
            re.IGNORECASE,
        )
    )

    if is_broad:
        scope = QueryScope.BROAD_RECALL
        req_cats = list(cats_set)
        if any(c in req_cats for c in ("education",)) and re.search(
            r"\b(?:kuliah|akademik|kampus|kesibukan|magang)(?:ku|mu|nya)?\b", cleaned, re.IGNORECASE
        ):
            if "experience" not in req_cats and re.search(
                r"\b(?:magang|kesibukan|kegiatan|aktivitas|pengalaman)\b", cleaned, re.IGNORECASE
            ):
                req_cats.append("experience")
        if not req_cats:
            # General broad recall ("apa saja yang kamu ingat tentangku?")
            req_cats = [
                "profile", "education", "experience", "work", "project", "goal", "preference", "routine",
            ]
        intent_name = "broad." + "+".join(req_cats[:3])
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name=intent_name,
            scope=scope,
            subject_scope=subject_scope,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=tuple(matched_keys),
            requested_categories=tuple(dict.fromkeys(req_cats)),
            allow_episodes=bool(is_medical_query or is_conflict_query),
            allow_threads=bool(is_medical_query or is_conflict_query),
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    if is_multi_academic or asks_magang_and_semester:
        scope = QueryScope.MULTI_ATTRIBUTE
        req_cats = list(dict.fromkeys(["education", "experience", *cats_set]))
        eff_subj = (
            SubjectScope.DEVICE_OWNER
            if (subject_scope is SubjectScope.UNKNOWN and not inherited_people)
            else subject_scope
        )
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name="multi.education+experience",
            scope=scope,
            subject_scope=eff_subj,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=tuple(matched_keys),
            requested_categories=tuple(req_cats),
            allow_episodes=False,
            allow_threads=False,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    if is_story_cue or is_medical_query or is_conflict_query:
        scope = QueryScope.EPISODIC_OR_STORY
        if is_medical_query:
            intent_name = "episodic.medical_followup"
        elif is_conflict_query:
            intent_name = "episodic.relationship_followup"
        else:
            intent_name = "episodic.story_recall"
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name=intent_name,
            scope=scope,
            subject_scope=subject_scope,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=tuple(matched_keys),
            requested_categories=tuple(cats_set),
            allow_episodes=True,
            allow_threads=True,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    if len(matched_intents) >= 2 and (is_question or is_followup):
        scope = QueryScope.MULTI_ATTRIBUTE
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name="multi." + "+".join(matched_intents[:3]),
            scope=scope,
            subject_scope=subject_scope,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=tuple(matched_keys),
            requested_categories=tuple(cats_set),
            allow_episodes=False,
            allow_threads=False,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    if len(matched_intents) == 1 and (is_question or is_followup):
        scope = QueryScope.SPECIFIC_ATTRIBUTE
        return QueryIntentAnalysis(
            original_query=cleaned,
            intent_name=matched_intents[0],
            scope=scope,
            subject_scope=subject_scope,
            resolved_subject_label=resolved_subject_label,
            requested_fact_keys=tuple(matched_keys),
            requested_categories=tuple(matched_cats or cats_set),
            allow_episodes=False,
            allow_threads=False,
            allow_sensitive_domains=allowed_sensitive,
            is_followup=is_followup,
            inherited_subject_from_history=inherited_subject,
        )

    # Default: ordinary conversational message
    return QueryIntentAnalysis(
        original_query=cleaned,
        intent_name="conversational",
        scope=QueryScope.CONVERSATIONAL,
        subject_scope=subject_scope,
        resolved_subject_label=resolved_subject_label,
        requested_fact_keys=tuple(matched_keys),
        requested_categories=tuple(cats_set),
        allow_episodes=True,
        allow_threads=True,
        allow_sensitive_domains=allowed_sensitive,
        is_followup=is_followup,
        inherited_subject_from_history=inherited_subject,
    )


def evaluate_sensitive_gate(
    candidate: CandidateRecord,
    *,
    analysis: QueryIntentAnalysis,
) -> Optional[tuple[str, str]]:
    """Return ``(reason_code, reason_detail)`` if candidate must be blocked by sensitive filtering."""
    tags = set(candidate.sensitivity_tags)
    if not tags:
        return None
    allowed = set(analysis.allow_sensitive_domains)

    if "home_address" in tags and "home_address" not in allowed:
        return (
            "sensitive_address_filtered",
            "Alamat sensitif tidak diminta secara eksplisit.",
        )

    if "medical" in tags and "medical" not in allowed:
        return (
            "sensitive_medical_filtered",
            "Riwayat medis/pemulihan tidak relevan dengan pertanyaan pengguna saat ini.",
        )

    if "relationship_conflict" in tags and "relationship_conflict" not in allowed:
        # In casual mention of the person themselves (e.g. "Cici tadi chat"), block conflict episodes
        # unless user asked about conflict/story/feelings.
        if analysis.scope in (
            QueryScope.SPECIFIC_ATTRIBUTE,
            QueryScope.MULTI_ATTRIBUTE,
            QueryScope.BROAD_RECALL,
        ) or analysis.subject_scope is SubjectScope.DEVICE_OWNER:
            return (
                "sensitive_relationship_filtered",
                "Detail konflik hubungan tidak relevan dengan pertanyaan faktual saat ini.",
            )

    if "sensitive_record" in tags and not (allowed & {"home_address", "medical"}):
        return (
            "sensitive_record_filtered",
            "Catatan sensitif diblokir karena tidak diminta langsung.",
        )

    return None


def filter_person_facts_for_intent(
    person: Any,
    *,
    analysis: QueryIntentAnalysis,
) -> tuple[list[Any], list[CandidateRecord], list[RejectedCandidate]]:
    """Select only relevant, non-sensitive Person Facts for a resolved person."""
    from continual_learning.memory.name_provenance import InfoSource

    person_id_val = str(getattr(person, "person_id", "") or "")
    person_canon = str(getattr(person, "canonical_name", "unknown") or "unknown")
    person_pref = str(getattr(person, "effective_reference", person_canon) or person_canon)
    person_label = f"PERSON:{person_canon}"
    person_display = f"{person_canon} ({person_pref})" if person_pref != person_canon else person_canon
    all_candidates: list[CandidateRecord] = []
    kept_facts: list[Any] = []
    rejected: list[RejectedCandidate] = []

    req_keys = {k.lower() for k in analysis.requested_fact_keys}
    req_cats = {c.lower() for c in analysis.requested_categories}

    for idx, fact in enumerate(getattr(person, "facts", ())):
        fact_source = getattr(fact, "source", None)
        if fact_source is InfoSource.UNKNOWN:
            continue
        fact_status = str(getattr(fact, "status", "active") or "active")
        if fact_status != "active":
            continue

        fk = (getattr(fact, "fact_key", "") or "").strip()
        fv = (getattr(fact, "fact_value", "") or getattr(fact, "text", "") or "").strip()
        f_text = f"{fk}: {fv}" if fk else fv
        src_str = getattr(fact_source, "value", str(fact_source or "OWNER_STATEMENT"))
        conf_val = float(getattr(fact, "confidence", 0.9) or 0.9)
        tags = classify_sensitivity_tags(f_text, source_type="person_fact", fact_key=fk)
        cand = CandidateRecord(
            source_type="person_fact",
            record_id=f"{person_id_val[:8] or 'p'}:fact:{idx}",
            subject=person_label,
            subject_id=person_id_val,
            subject_name=person_display,
            fact_key=fk or "person.fact",
            fact_value=fv,
            summary=fv[:120],
            source=src_str,
            confidence=conf_val,
            status=fact_status,
            score=1.0,
            sensitivity_tags=tags,
        )
        all_candidates.append(cand)

        # Sensitive gate
        sens_block = evaluate_sensitive_gate(cand, analysis=analysis)
        if sens_block is not None:
            rejected.append(RejectedCandidate(cand, sens_block[0], sens_block[1]))
            continue

        # Attribute-level precision for specific factual queries
        if analysis.scope is QueryScope.SPECIFIC_ATTRIBUTE:
            # Identity / relationship / interaction-history lookups don't need education/hobby facts
            if req_keys & {
                "relationship.partner",
                "relationship.family",
                "person.preferred_reference",
                "person.interaction_history",
                "profile.preferred_name",
            }:
                rejected.append(
                    RejectedCandidate(
                        cand,
                        "unrequested_attribute",
                        f"Atribut '{fk or 'person.fact'}' tidak dibutuhkan untuk pertanyaan identitas/relasi/interaksi.",
                    )
                )
                continue
            if req_keys:
                if fk.lower() in req_keys:
                    kept_facts.append(fact)
                else:
                    rejected.append(
                        RejectedCandidate(
                            cand,
                            "unrequested_attribute",
                            f"Atribut '{fk or 'person.fact'}' tidak cocok dengan key yang diminta ({', '.join(sorted(req_keys))}).",
                        )
                    )
                continue

        if analysis.scope in (QueryScope.MULTI_ATTRIBUTE, QueryScope.BROAD_RECALL) and (req_keys or req_cats):
            fk_low = fk.lower()
            fk_cat = fk_low.split(".", 1)[0] if "." in fk_low else ""
            if (req_keys and fk_low in req_keys) or (req_cats and fk_cat in req_cats):
                kept_facts.append(fact)
            elif not fk_low and not req_keys:
                kept_facts.append(fact)
            else:
                rejected.append(
                    RejectedCandidate(
                        cand,
                        "unrequested_attribute",
                        f"Atribut '{fk or 'person.fact'}' di luar cakupan pertanyaan.",
                    )
                )
            continue

        # For explicit medical/health story queries, don't clutter with unrelated academic facts
        if analysis.intent_name == "episodic.medical_followup" and fk.lower().startswith("education."):
            rejected.append(
                RejectedCandidate(
                    cand,
                    "unrequested_attribute",
                    f"Atribut pendidikan '{fk}' tidak diperlukan saat menanyakan kondisi pemulihan/kesehatan.",
                )
            )
            continue

        # Conversational / episodic query about this person -> include non-sensitive facts
        kept_facts.append(fact)

    return kept_facts, all_candidates, rejected


_STRICT_SUBJECT_ISOLATION_RULE_ID = (
    "ATURAN ISOLASI SUBJEK KETAT: Jangan memindahkan atribut antarorang; fakta Device Owner "
    "tidak berlaku untuk Third-Party Person, dan jika info tidak ada di profil target jangan menyimpulkannya."
)


def build_response_grounding_instruction(
    trace: RetrievalDiagnosticTrace,
    *,
    response_scope: str = "",
    explicit_user_override: Optional[str] = None,
) -> str:
    """Produce concise, scope-aware response grounding guidance for the configured Qwen model."""
    scope = trace.query_scope
    subj_scope = trace.subject_scope
    intent = trace.detected_intent
    resp_scope = (response_scope or "").strip().upper()
    override = (explicit_user_override or "").strip().lower()
    needs_isolation_rule = bool(
        scope
        in (
            QueryScope.PERSON_PROFILE_RECALL.value,
            QueryScope.SPECIFIC_ATTRIBUTE.value,
            QueryScope.MULTI_ATTRIBUTE.value,
            QueryScope.BROAD_RECALL.value,
        )
        and (
            subj_scope in (SubjectScope.THIRD_PARTY_PERSON.value, SubjectScope.BOTH.value)
            or scope == QueryScope.PERSON_PROFILE_RECALL.value
            or bool(trace.resolved_person_ids)
        )
    )

    parts: list[str] = []

    if intent == "OWNER_IDENTITY_RECALL":
        brevity_tail = (
            " Jawab singkat dalam 1–2 kalimat hangat (tanpa daftar panjang kecuali diminta)."
            if resp_scope == "SIMPLE_SOCIAL" and override not in ("detailed", "broad_recall")
            else ""
        )
        parts.append(
            "ATURAN GROUNDING IDENTITAS PEMILIK (OWNER_IDENTITY_RECALL): "
            "Jawab hangat dan natural bahwa kamu adalah CASSANDRA (pendamping AI lokal milik pengguna) yang mengenal "
            "pengguna dari cerita dan fakta terverifikasi pada blok DEVICE_OWNER di bawah ini (sebutkan nama dan ringkasan "
            "singkat fakta utamanya seperti kampus/jurusan/semester secara natural). "
            "DILARANG KERAS menyiratkan hubungan romantis, menyebut diri sebagai pasangan, atau menggunakan kalimat ambigu seperti 'pasangannya sendiri'."
            + brevity_tail
        )
    elif intent == "person.interaction_history":
        parts.append(
            "ATURAN GROUNDING RIWAYAT INTERAKSI LANGSUNG: "
            "Periksa KNOWLEDGE_STATE (DIRECT_INTERACTION) pada blok PERSON target. "
            "Jika DIRECT_INTERACTION=False, nyatakan dengan jujur dan natural bahwa kamu BELUM pernah ngobrol langsung "
            "dengan orang tersebut dan hanya tahu tentang dia dari cerita pemilik perangkat (sehingga kamu juga tidak tahu "
            "apakah dia mengenalmu). JANGAN mengklaim pernah kenalan atau berbincang langsung. "
            "Jika DIRECT_INTERACTION=True, sebutkan riwayat obrolan teks sebelumnya secara akurat tanpa mengklaim verifikasi suara/wajah."
        )
    elif trace.missing_requested_fact and scope == QueryScope.SPECIFIC_ATTRIBUTE.value:
        keys_str = ", ".join(trace.requested_fact_keys) or intent
        parts.append(
            f"ATURAN GROUNDING FAKTA KOSONG ({keys_str}): "
            "Informasi spesifik yang ditanyakan pengguna BELUM tersimpan di memori lokal saat ini. "
            "Jawab dengan jujur dan singkat bahwa kamu belum memiliki informasi tersebut, "
            "JANGAN mengarang fakta atau hubungan sosial baru, dan JANGAN mengambil fakta milik subjek/relasi lain."
        )
    elif scope == QueryScope.PERSON_PROFILE_RECALL.value:
        if (resp_scope == "SIMPLE_SOCIAL" or override == "concise") and override not in ("detailed", "broad_recall"):
            parts.append(
                "ATURAN GROUNDING PROFIL ORANG (PERSON_PROFILE_RECALL — SIMPLE_SOCIAL RINGKAS): "
                "Pengguna hanya bertanya singkat apakah kamu tahu/kenal orang pada blok PERSON target. "
                "Jawab cukup dalam 1 kalimat singkat, hangat, dan natural (maksimal ~25 kata) yang menyebut nama/panggilan "
                "dan hubungannya saja (contoh gaya alami: 'Tahu dong! Aku tahu tentang dia dari ceritamu—Cici itu Cinta Dina Puspita, pasanganmu.'). "
                "JANGAN merangkum kuliah, jurusan, atau cerita panjang kecuali pengguna memintanya, dan JANGAN menutup dengan pertanyaan penutup generik. "
                "Perhatikan KNOWLEDGE_STATE: jika DIRECT_INTERACTION=False, DILARANG mengatakan 'aku kenalan sama dia' atau mengklaim pernah ngobrol langsung. "
                "Ikuti arah RELATIONSHIP secara persis dan JANGAN memindahkan aktivitas Device Owner ke orang ini."
            )
        else:
            parts.append(
                "ATURAN GROUNDING PROFIL ORANG (PERSON_PROFILE_RECALL): "
                "Jadikan orang pada blok PERSON target sebagai pusat jawaban dan gunakan HANYA fakta di blok tersebut. "
                "Perhatikan KNOWLEDGE_STATE: jika DIRECT_INTERACTION=False, katakan kamu 'tahu tentang dia dari cerita kamu' "
                "dan DILARANG mengatakan 'aku kenalan sama dia' atau mengklaim pernah mengobrol langsung. "
                "Jika DIRECT_INTERACTION=True, kamu boleh menyebut pernah ngobrol dengannya sebelumnya tanpa mengklaim verifikasi biometrik. "
                "Ikuti arah RELATIONSHIP secara persis (CASSANDRA adalah AI pendamping, bukan pasangan siapa pun) dan JANGAN memindahkan aktivitas Device Owner ke orang ini."
            )
    elif intent == "relationship.partner" and scope == QueryScope.SPECIFIC_ATTRIBUTE.value:
        parts.append(
            "ATURAN GROUNDING ARAH HUBUNGAN: "
            "Jawab LANGSUNG dalam 1 kalimat singkat berdasarkan arah RELATIONSHIP pada blok PERSON (siapa pasangan siapa). "
            "Jangan membalik arah hubungan, jangan menyiratkan CASSANDRA sebagai pasangan, dan jangan menambahkan fakta lain yang tidak diminta."
        )
    elif scope == QueryScope.SPECIFIC_ATTRIBUTE.value:
        parts.append(
            "ATURAN GROUNDING PERTANYAAN SPESIFIK (MINIMUM SUFFICIENT RESPONSE): "
            "Jawab LANGSUNG dan singkat (1 kalimat natural, maksimal ~25 kata) menggunakan HANYA fakta spesifik yang diminta pada blok subjek yang sesuai. "
            "DILARANG menambahkan fakta lain yang tidak ditanyakan (seperti semester, jurusan, magang, peran, hubungan, atau riwayat medis/cerita pribadi). "
            "JANGAN tambahkan pertanyaan lanjutan, tawaran bantuan generik (seperti 'Ada yang ingin kamu tanyakan lagi?'), atau pamer memori."
        )
    elif subj_scope == SubjectScope.BOTH.value and intent.startswith("comparison."):
        parts.append(
            "ATURAN GROUNDING PERBANDINGAN SUBJEK: "
            "Bandingkan informasi masing-masing subjek secara tegas sesuai blok DEVICE_OWNER dan blok PERSON pada referensi memori. "
            "Jika satu subjek memiliki informasi (seperti magang atau semester) yang tidak tercatat pada subjek lain, "
            "nyatakan secara akurat hanya untuk subjek pemiliknya dan jangan menyamakan keduanya."
        )
    elif scope in (QueryScope.MULTI_ATTRIBUTE.value, QueryScope.BROAD_RECALL.value):
        if override == "concise":
            parts.append(
                "ATURAN GROUNDING RANGKUMAN SINGKAT (OVERRIDE): "
                "Pengguna meminta jawaban singkat. Ringkas inti fakta relevan dari blok subjek yang sesuai dalam 1 kalimat padat tanpa mencampur subjek lain."
            )
        else:
            parts.append(
                "ATURAN GROUNDING RANGKUMAN TERSTRUKTUR: "
                "Sampaikan seluruh fakta relevan yang tersedia pada blok subjek yang sesuai secara rapi, jelas, dan terkelompok. "
                "JANGAN mencampurkan fakta milik subjek lain, riwayat medis sensitif yang tidak diminta, atau cerita orang lain. "
                "Gunakan hanya fakta yang benar-benar ada tanpa mengarang tambahan."
            )

    if needs_isolation_rule:
        parts.append(_STRICT_SUBJECT_ISOLATION_RULE_ID)

    return "\n- ".join(parts)


def make_trace_id() -> str:
    return uuid.uuid4().hex[:12]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()
