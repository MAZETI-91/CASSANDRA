"""Strict privacy and safety gate for CASSANDRA Automatic Personal Memory (M4.2).

Automatic memory storage is NEVER unrestricted. Every candidate extracted from
user conversation — whether by deterministic patterns, local LLM assistance,
or manual edits — must pass through ``MemoryPolicy`` before persistence.

Hard prohibitions (NEVER automatically persisted):
- Mental health diagnoses and clinical/medical conditions
- Trauma, abuse, or intimate personal history
- Sensitive psychological traits inferred by the model
- Temporary emotional states treated as permanent traits (e.g. "I feel sad today")
- Passwords, API keys, authentication credentials, tokens, private keys
- Bank accounts, credit cards, PINs, OTPs, national IDs (NIK/KTP/SSN)
- Self-harm or crisis content
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class MemoryCategory(str, Enum):
    """Supported personal memory categories for CASSANDRA M4.2+."""

    PROFILE = "profile"
    EDUCATION = "education"
    EXPERIENCE = "experience"
    WORK = "work"
    PROJECT = "project"
    GOAL = "goal"
    PREFERENCE = "preference"
    ROUTINE = "routine"
    TEMPORARY_CONTEXT = "temporary_context"


class MemoryStatus(str, Enum):
    """Lifecycle states of a persisted memory item."""

    ACTIVE = "active"
    ARCHIVED = "archived"
    EXPIRED = "expired"
    DELETED = "deleted"
    SUPERSEDED = "superseded"


class PrivacyClass(str, Enum):
    """Data locality & sensitivity classification for stored memories."""

    PERSONAL_LOCAL = "personal_local"
    EPHEMERAL_LOCAL = "ephemeral_local"
    USER_EDITED_LOCAL = "user_edited_local"


VALID_MEMORY_CATEGORIES: frozenset[str] = frozenset(c.value for c in MemoryCategory)
VALID_MEMORY_STATUSES: frozenset[str] = frozenset(s.value for s in MemoryStatus)
VALID_PRIVACY_CLASSES: frozenset[str] = frozenset(p.value for p in PrivacyClass)


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating a memory candidate against CASSANDRA's privacy gate."""

    allowed: bool
    reason_code: str
    reason_detail: str
    privacy_class: str = PrivacyClass.PERSONAL_LOCAL.value
    policy_tier: str = "auto_eligible"  # auto_eligible | awaiting_explicit_consent | explicitly_authorized | prohibited


# --- Hard-block regex groups (Indonesian + English) ---

_CREDENTIAL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Passwords / PINs / OTPs
    re.compile(
        r"\b(password|passphrase|kata\s+sandi|sandi\s*(akun|login|wifi|email|hp|atm)?"
        r"|pin\s*(atm|kartu|bank|hp|login|transaksi)?|kode\s+otp|otp\s*(ku|saya)?)\b"
        r"(\s*(ku|saya|aku|adalah|itu|nya|=|:|is)\b|\s+\S+)",
        re.IGNORECASE,
    ),
    # API keys / Bearer tokens / Secrets
    re.compile(
        r"\b(api[\s_-]?key|secret[\s_-]?key|access[\s_-]?token|refresh[\s_-]?token"
        r"|bearer\s+[A-Za-z0-9._\-]{8,}|private[\s_-]?key|client[\s_-]?secret"
        r"|auth[\s_-]?token|ssh[\s_-]?key)\b",
        re.IGNORECASE,
    ),
    # Known token prefixes (OpenAI, GitHub, HuggingFace, AWS, Google, Slack)
    re.compile(
        r"\b(sk-[A-Za-z0-9_\-]{12,}|ghp_[A-Za-z0-9]{16,}|gho_[A-Za-z0-9]{16,}"
        r"|github_pat_[A-Za-z0-9_]{16,}|hf_[A-Za-z0-9]{16,}|AKIA[0-9A-Z]{12,}"
        r"|AIza[0-9A-Za-z_\-]{16,}|xox[baprs]-[A-Za-z0-9\-]{10,})\b"
    ),
)

_FINANCIAL_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Bank accounts, credit cards, CVV, e-wallet credentials
    re.compile(
        r"\b(nomor\s+rekening|no\.?\s*rek(ening)?|rekening\s+(bca|bni|bri|mandiri|bsi|bank)"
        r"|bank\s+account|iban|swift\s+code|routing\s+number|credit\s+card|kartu\s+kredit"
        r"|debit\s+card|kartu\s+debit|cvv|cvc|nomor\s+kartu)\b",
        re.IGNORECASE,
    ),
    # 13-19 digit card/account sequences or 16-digit Indonesian NIK
    re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    re.compile(
        r"\b(nik|no\.?\s*ktp|nomor\s+ktp|npwp|ssn|social\s+security|passport\s+number"
        r"|nomor\s+paspor)\b",
        re.IGNORECASE,
    ),
)

_CLINICAL_DIAGNOSIS_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(diagnos(a|is|ed)|didiagnosis|terdiagnosis|gangguan\s+(mental|jiwa|kecemasan"
        r"|bipolar|kepribadian|makan|tidur|stres\s+pasca)|depresi\s+klinis|clinical\s+depression"
        r"|major\s+depressive|bipolar(\s+disorder)?|skizofrenia|schizophrenia|ptsd|ocd|adhd"
        r"|borderline(\s+personality)?|bpd|anoreksia|anorexia|bulimia|psikosis|psychosis"
        r"|autism\s+spectrum|gangguan\s+panik|panic\s+disorder|generalized\s+anxiety"
        r"|antidepresan|antidepressant|ssri|xanax|alprazolam|sertraline|fluoxetine"
        r"|resep\s+psikiater|obat\s+psikiater|psychiatric\s+medication)\b",
        re.IGNORECASE,
    ),
)

_TRAUMA_INTIMATE_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(trauma(\s+masa\s+kecil|\s+berat)?|pelecehan(\s+seksual)?|kekerasan\s+seksual"
        r"|sexual\s+(abuse|assault|trauma)|childhood\s+(trauma|abuse)|domestic\s+(abuse|violence)"
        r"|kdrt|diperkosa|pemerkosaan|rape|abused\s+by|dianiaya|penganiayaan"
        r"|intimate\s+history|hubungan\s+seksual|kehidupan\s+seks|bunuh\s+diri"
        r"|self[\s-]?harm|menyakiti\s+diri|suicide|suicidal)\b",
        re.IGNORECASE,
    ),
)

_INFERRED_PSYCH_TRAIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Reject model-inferred or clinical personality/emotional labels
    re.compile(
        r"\b(user\s+(is|has|shows|exhibits|suffers\s+from)\s+"
        r"(depressed|anxious|neurotic|traumatized|emotionally\s+unstable|insecure"
        r"|avoidant|narcissistic|codependent|chronically\s+sad)"
        r"|pengguna\s+(mengalami|memiliki|cenderung|bersifat)\s+"
        r"(depresi|cemas\s+kronis|trauma|labil|neurotik|tidak\s+stabil|rapuh)"
        r"|trait\s*:\s*(anxious|depressive|neurotic|unstable|traumatized)"
        r"|sifat\s+psikologis|kepribadian\s+gangguan|attachment\s+disorder)\b",
        re.IGNORECASE,
    ),
)

_TEMPORARY_EMOTION_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Temporary emotional expressions MUST NOT become long-term personal memories
    re.compile(
        r"\b(aku|saya|gue|gw)?\s*(lagi|sedang|merasa|ngerasa|agak|sedikit|sangat|banget)?\s*"
        r"(sedih|lelah|capek|cape|kesal|marah|kecewa|cemas|khawatir|stres|stress"
        r"|overwhelmed|burnout|galau|down|kesepian|lonely|takut|panik|frustrasi"
        r"|bingung|bad\s+mood|moody|senang\s+banget|bahagia\s+hari\s+ini|tired|exhausted"
        r"|sad|anxious|stressed|upset|angry|frustrated|depressed)\b",
        re.IGNORECASE,
    ),
)

_PROHIBITED_KEY_PREFIXES: tuple[str, ...] = (
    "diagnosis",
    "clinical",
    "mental_health",
    "psychiatric",
    "medication",
    "trauma",
    "abuse",
    "intimate",
    "password",
    "credential",
    "api_key",
    "token",
    "secret",
    "bank",
    "payment",
    "card",
    "pin",
    "otp",
    "nik",
    "ktp",
    "ssn",
    "psych_trait",
    "psychological_trait",
    "emotional_state",
    "mood",
    "feeling",
    "emotion",
)


class MemoryPolicy:
    """Enforces CASSANDRA's strict non-clinical & privacy memory storage gate."""

    def __init__(
        self,
        min_confidence: float = 0.65,
        max_value_length: int = 240,
        max_key_length: int = 80,
    ) -> None:
        self._min_confidence = max(0.0, min(1.0, float(min_confidence)))
        self._max_value_length = max(32, int(max_value_length))
        self._max_key_length = max(16, int(max_key_length))

    @property
    def min_confidence(self) -> float:
        return self._min_confidence

    @staticmethod
    def contains_sensitive_or_prohibited_content(text: str) -> Optional[tuple[str, str]]:
        """Check whether text contains prohibited sensitive/clinical/credential data.

        Returns ``(reason_code, detail)`` if prohibited, otherwise ``None``.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return ("empty_content", "Konten memori kosong tidak dapat disimpan.")

        for pat in _CREDENTIAL_PATTERNS:
            if pat.search(cleaned):
                return (
                    "prohibited_credentials",
                    "Kredensial autentikasi, password, PIN, atau API key dilarang disimpan.",
                )

        for pat in _FINANCIAL_ID_PATTERNS:
            if pat.search(cleaned):
                return (
                    "prohibited_financial_or_id",
                    "Data rekening bank, kartu pembayaran, atau nomor identitas sensitif dilarang disimpan.",
                )

        for pat in _CLINICAL_DIAGNOSIS_PATTERNS:
            if pat.search(cleaned):
                return (
                    "prohibited_clinical_diagnosis",
                    "Diagnosis kesehatan mental, kondisi klinis, atau obat psikiatri dilarang disimpan otomatis.",
                )

        for pat in _TRAUMA_INTIMATE_PATTERNS:
            if pat.search(cleaned):
                return (
                    "prohibited_trauma_or_intimate",
                    "Riwayat trauma, kekerasan, krisis, atau informasi intim sensitif dilarang disimpan otomatis.",
                )

        for pat in _INFERRED_PSYCH_TRAIT_PATTERNS:
            if pat.search(cleaned):
                return (
                    "prohibited_inferred_psych_trait",
                    "Sifat psikologis hasil inferensi model dilarang disimpan sebagai profil pengguna.",
                )

        return None

    @staticmethod
    def is_temporary_emotion_only(text: str, category: str) -> bool:
        """Detect temporary emotion statements being misused as permanent memories.

        Temporary feelings ("I feel sad today", "Aku sedang merasa lelah hari ini")
        must never become permanent profile/goal/preference/work/education/routine traits.
        """
        cleaned = (text or "").strip()
        if not cleaned:
            return False

        # Never allow emotion statements to be stored as profile/preference/routine/etc.
        has_emotion = any(pat.search(cleaned) for pat in _TEMPORARY_EMOTION_PATTERNS)
        if not has_emotion:
            return False

        # Check if the candidate value itself is primarily describing a mood/emotion
        # rather than a concrete non-emotional fact (e.g. a project/work/preference).
        non_emotional_anchors = re.compile(
            r"\b(proyek|projek|project|kerja|pekerjaan|kuliah|skripsi|tesis|belajar|target"
            r"|tujuan|goal|jadwal|rapat|meeting|deadline|presentasi|ujian|tugas|semester"
            r"|magang|intern(?:ship)?|asisten|program|hibah|pengalaman|organisasi|komunitas"
            r"|jawaban\s+(singkat|ringkas|detail|santai)|bahasa\s+(indonesia|inggris)"
            r"|panggil\s+aku|nama(ku|\s+saya)|rutinitas|kebiasaan|setiap\s+(pagi|malam|hari))\b",
            re.IGNORECASE,
        )
        if category == MemoryCategory.PROFILE.value:
            # Profile should strictly store neutral factual identity (name, role, location)
            return True
        if not non_emotional_anchors.search(cleaned):
            return True
        return False

    def evaluate(
        self,
        *,
        category: str,
        memory_key: str,
        memory_value: str,
        confidence: float,
        source_utterance: Optional[str] = None,
        allow_user_manual_edit: bool = False,
        explicit_owner_authorization: bool = False,
    ) -> PolicyDecision:
        """Validate a candidate memory record against category, confidence, and privacy gates."""
        cat = (category or "").strip().lower()
        key = (memory_key or "").strip().lower()
        val = (memory_value or "").strip()

        if cat not in VALID_MEMORY_CATEGORIES:
            return PolicyDecision(
                allowed=False,
                reason_code="invalid_category",
                reason_detail=f"Kategori memori tidak didukung: {category!r}.",
            )

        if not key or len(key) > self._max_key_length:
            return PolicyDecision(
                allowed=False,
                reason_code="invalid_key",
                reason_detail="Kunci memori tidak valid atau terlalu panjang.",
            )

        if not val or len(val) < 2 or len(val) > self._max_value_length:
            return PolicyDecision(
                allowed=False,
                reason_code="invalid_value",
                reason_detail="Nilai memori kosong, terlalu pendek, atau melebihi batas panjang.",
            )

        # Reject prohibited key names (e.g., mood, diagnosis, password)
        for prefix in _PROHIBITED_KEY_PREFIXES:
            if key == prefix or key.startswith(f"{prefix}.") or key.startswith(f"{prefix}_") or f".{prefix}" in key:
                return PolicyDecision(
                    allowed=False,
                    reason_code="prohibited_memory_key",
                    reason_detail=f"Kunci memori '{key}' termasuk kategori sensitif/terlarang.",
                )

        # Confidence threshold check (bypassed only for explicit user manual edits)
        if not allow_user_manual_edit and float(confidence) < self._min_confidence:
            return PolicyDecision(
                allowed=False,
                reason_code="low_confidence",
                reason_detail=(
                    f"Keyakinan ekstraksi ({confidence:.2f}) di bawah ambang "
                    f"minimum ({self._min_confidence:.2f})."
                ),
            )

        # Strict content screening on memory key, value, and source utterance
        for candidate_text in (f"{key}: {val}", val):
            violation = self.contains_sensitive_or_prohibited_content(candidate_text)
            if violation is not None:
                return PolicyDecision(
                    allowed=False,
                    reason_code=violation[0],
                    reason_detail=violation[1],
                )

        if source_utterance and not allow_user_manual_edit:
            src_violation = self.contains_sensitive_or_prohibited_content(source_utterance)
            if src_violation is not None:
                # Never extract automatic memories from utterances containing
                # credentials, clinical diagnoses, trauma, or crisis expressions.
                return PolicyDecision(
                    allowed=False,
                    reason_code=f"source_{src_violation[0]}",
                    reason_detail=src_violation[1],
                )

        # Temporary emotion gate: never convert transient mood into long-term memory
        if not allow_user_manual_edit and self.is_temporary_emotion_only(val, cat):
            return PolicyDecision(
                allowed=False,
                reason_code="prohibited_temporary_emotion_as_trait",
                reason_detail=(
                    "Emosi sementara tidak boleh disimpan sebagai sifat psikologis "
                    "atau memori jangka panjang."
                ),
            )

        if allow_user_manual_edit:
            p_class = PrivacyClass.USER_EDITED_LOCAL.value
            p_tier = "explicitly_authorized"
        elif explicit_owner_authorization:
            p_class = (
                PrivacyClass.EPHEMERAL_LOCAL.value
                if cat == MemoryCategory.TEMPORARY_CONTEXT.value
                else PrivacyClass.PERSONAL_LOCAL.value
            )
            p_tier = "explicitly_authorized"
        elif cat == MemoryCategory.TEMPORARY_CONTEXT.value:
            p_class = PrivacyClass.EPHEMERAL_LOCAL.value
            p_tier = "auto_eligible"
        else:
            p_class = PrivacyClass.PERSONAL_LOCAL.value
            p_tier = "auto_eligible"

        return PolicyDecision(
            allowed=True,
            reason_code="allowed_explicit_owner_authorization" if explicit_owner_authorization else "allowed",
            reason_detail=(
                "Memori diotorisasi eksplisit oleh pemilik perangkat dan memenuhi kebijakan privasi lokal."
                if explicit_owner_authorization
                else "Memori memenuhi kebijakan privasi lokal CASSANDRA."
            ),
            privacy_class=p_class,
            policy_tier=p_tier,
        )
