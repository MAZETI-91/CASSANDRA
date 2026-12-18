"""Adaptive Conversation Policy ("Ask, Don't Assume") for CASSANDRA (M5.1).

Defines CASSANDRA's core behavioral rules for natural, non-assuming,
progressive Indonesian conversation, plus conservative post-generation
guardrails (question-budget enforcement and literal Markdown cleanup)
that keep replies warm and concise without replacing model generation.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

CONVERSATION_POLICY_VERSION: str = "cassandra-aci-v1"

CONVERSATION_POLICY_INSTRUCTIONS_ID: str = (
    "Prinsip percakapan (Ask, don't assume. Say only what is relevant.):\n"
    "- Jawab dalam Bahasa Indonesia yang alami, hangat, sesuai gaya pengguna (default 'aku'/'kamu'), tanpa Markdown (*, **, #, `).\n"
    "- Hanya tanggapi pesan & fakta nyata pengguna; jangan tebak penyebab/perasaan, jangan pamer memori, jangan pakai penutup generik.\n"
    "- Jangan bilang 'bertemu kembali' tanpa riwayat; dengarkan dulu, maks 1 pertanyaan bila perlu, jangan ubah obrolan ringan jadi konseling.\n"
    "- Jangan mendiagnosis; hormati koreksi/ganti topik; tetap detail untuk pertanyaan teknis atau deep talk."
)

_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_FALSE_FAMILIARITY_FIRST_MEETING_RE = re.compile(
    r"\b(senang\s+bertemu\s+kembali|senang\s+ketemu\s+lagi|kembali\s+bertemu"
    r"|seperti\s+biasa\s+kita|seperti\s+yang\s+sudah\s+sering\s+kita\s+bahas"
    r"|nice\s+to\s+see\s+you\s+again|good\s+to\s+see\s+you\s+again)\b",
    re.IGNORECASE,
)


def build_response_relevance_guidance(
    *,
    conversation_level: str,
    response_length: str,
    interaction_style: str,
    max_questions: int,
    response_scope: str = "",
    explicit_user_override: str | None = None,
) -> str:
    """Build concise zero-LLM proportionality guidance from the active M5.1/M5.7.5 strategy."""
    lvl = (conversation_level or "casual").strip().lower()
    length = (response_length or "short").strip().lower()
    style = (interaction_style or "").strip().lower()
    scope = (response_scope or "").strip().upper()
    override = (explicit_user_override or "").strip().lower()

    if override == "concise" or scope == "DIRECT_FACT":
        return (
            "PROPORSIONALITAS (SINGKAT): Jawab langsung 1 kalimat (<=25 kata) hanya dengan fakta diminta; "
            "tanpa info tambahan atau penutup generik."
        )
    if override == "detailed" or override.startswith("explanatory_persona") or scope in ("ANALYSIS", "ACTION_PLANNING", "EXPLANATION"):
        if length in ("medium", "deep"):
            q_tail = (
                " Akhiri dengan tuntas tanpa pertanyaan penutup atau basa-basi bantuan generik."
                if int(max_questions) == 0
                else " Hindari penutup generik."
            )
            return (
                f"PROPORSIONALITAS ({scope or 'TERSTRUKTUR'}): "
                f"Uraikan komprehensif & terstruktur sesuai permintaan, hubungkan fakta memori relevan.{q_tail}"
            )
    if scope == "SIMPLE_SOCIAL" and (length == "very_short" or "casual" in lvl):
        q_hint = (
            "JANGAN tutup dengan pertanyaan/penutup generik."
            if int(max_questions) == 0
            else "Pertanyaan opsional (maks 1 bila natural; tanpa penutup generik)."
        )
        return f"PROPORSIONALITAS (SIMPLE_SOCIAL): 1 kalimat singkat & hangat (<=25 kata), jangan rangkum memori. {q_hint}"
    if scope == "REFLECTIVE" or "reflective" in lvl:
        return (
            "PROPORSIONALITAS (REFLECTIVE): 1–3 paragraf pendek (40–120 kata), dengarkan dulu sebelum solusi, maks 1 pertanyaan bermakna."
        )
    if "casual" in lvl or length in ("very_short", "short"):
        q_hint = (
            "Tanpa pertanyaan balik."
            if int(max_questions) == 0
            else "Maks 1 pertanyaan ringan bila natural."
        )
        return f"PROPORSIONALITAS (RINGAN/LANGSUNG): 1–2 kalimat langsung sesuai pesan, tanpa paragraf panjang/penutup generik. {q_hint}"
    if style == "structured_technical":
        return (
            "PROPORSIONALITAS RESPONS (TEKNIS): "
            "Berikan penjelasan teknis yang jelas, akurat, dan cukup detail tanpa basa-basi konseling atau penutup generik."
        )
    if "deep_talk" in lvl:
        return (
            "PROPORSIONALITAS RESPONS (DEEP TALK): "
            "Berikan refleksi mendalam berdasarkan fakta yang disampaikan pengguna; tetap hindari penutup generik dan diagnosis."
        )
    return (
        "PROPORSIONALITAS RESPONS: "
        "Fokus pada maksud pesan saat ini, sampaikan hanya yang relevan, hindari penutup generik dan pengulangan fakta yang sudah jelas."
    )


def count_questions(text: str) -> int:
    """Count question marks in an assistant reply."""
    return (text or "").count("?")


_RHETORICAL_TAG_Q_RE = re.compile(
    r"(,\s*(?:kan|bukan|ya|nggak|gak|sama\s+nggak|iya\s+kan|iya\s+nggak))\?",
    re.IGNORECASE,
)

# Repetitive chatbot/helpdesk closing questions & generic filler offers (ACI-POLISH-1).
# Intentionally narrow so genuine reflective follow-ups and ambiguity clarifications are NEVER stripped.
_ROBOTIC_CLOSING_HELP_RE = re.compile(
    r"^\s*(?:"
    r"(?:apakah\s+)?ada\s+(?:hal\s+|sesuatu\s+)?lagi\s+yang\s+(?:bisa|dapat)\s+(?:aku|saya|ku)\s*bantu\b"
    r"|(?:apakah\s+)?ada\s+(?:yang|hal\s+lain\s+yang)\s+(?:bisa|dapat)\s+(?:aku|saya|ku)\s*bantu(?:\s+lagi)?\b"
    r"|(?:apakah\s+)?ada\s+(?:hal|pertanyaan|topik|info(?:rmasi)?)\s+lain\s+yang\s+(?:ingin|mau|perlu)\s+(?:kamu|anda)\s+(?:tanyakan|bahas|ketahui|diskusikan|cek)\b"
    r"|(?:apakah\s+)?ada\s+lagi\s+yang\s+(?:ingin|mau|perlu)\s+(?:kamu|anda)\s+(?:tanyakan|bahas|ketahui|diskusikan|bantu)\b"
    r"|is\s+there\s+anything\s+else\s+i\s+can\s+help(?:\s+you)?\s+with\b"
    r"|anything\s+else\s+i\s+can\s+help\s+with\b"
    r"|do\s+you\s+have\s+any\s+(?:other|more)\s+questions\b"
    r")",
    re.IGNORECASE,
)

_GENERIC_CLOSING_OFFER_RE = re.compile(
    r"^\s*(?:"
    r"(?:kalau|jika|bila)\s+ada\s+(?:hal|pertanyaan|kode|topik|sesuatu|info(?:rmasi)?|bantuan)?\s*lain\b[^.!?]{0,90}\b(?:beri\s+tahu|kasih\s+tahu|bilang|tanya(?:kan)?|hubungi|sampaikan)\b"
    r"|(?:kalau|jika|bila)\s+(?:kamu|anda)\s+(?:butuh|perlu|ingin)\s+bantuan\s+lain\b"
    r"|jangan\s+ragu\s+(?:untuk\s+)?(?:bertanya|tanya|menghubungi|bilang)\b"
    r"|silakan\s+(?:bertanya|tanyakan|beri\s+tahu|kasih\s+tahu)\s+(?:jika|kalau|bila)\s+ada\s+(?:hal|pertanyaan)?\s*lain\b"
    r"|(?:beri\s+tahu|kasih\s+tahu)\s+(?:aku|saya)\s+(?:ya\s+)?(?:kalau|jika|bila)\s+ada\s+(?:hal|pertanyaan|kode|lagi)\b"
    r"|(?:mau|kita\s+mau)\s+(?:ngobrol(?:in)?|bahas)\s+apa\s+lagi(?:\s+(?:nih|ya|hari\s+ini|sekarang))?\s*\??\s*$"
    r"|let\s+me\s+know\s+if\s+(?:you\s+need|there\s+is)\s+anything\s+else\b"
    r"|feel\s+free\s+to\s+ask\s+if\s+you\s+have\s+any\s+(?:other|more)\s+questions\b"
    r")",
    re.IGNORECASE,
)


def strip_generic_closing_questions(
    text: str,
    *,
    preserve_reflective: bool = False,
) -> str:
    """Remove repetitive robotic closing questions/offers at the tail of a completed answer.

    Guarantees:
    - Never erases the entire reply (only trims trailing boilerplate when substantive text precedes it).
    - Never touches code blocks or genuine reflective/empathic/clarification questions.
    - When ``preserve_reflective=True``, only strips ultra-robotic helpdesk closings
      ('Ada lagi yang bisa aku bantu hari ini?'), keeping warm reflective invitations intact.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""

    def _is_generic_closing(sent: str) -> bool:
        s = sent.strip()
        if not s or "```" in s:
            return False
        if _ROBOTIC_CLOSING_HELP_RE.search(s):
            return True
        if not preserve_reflective and _GENERIC_CLOSING_OFFER_RE.search(s):
            return True
        return False

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    if not paragraphs:
        return cleaned

    # Iteratively trim generic closing sentences ONLY from the end of the reply
    while paragraphs:
        last_para = paragraphs[-1]
        if "```" in last_para:
            break
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", last_para) if s.strip()]
        trimmed_any = False
        while sents and _is_generic_closing(sents[-1]):
            # Ensure we still have substantive content left in this paragraph or earlier paragraphs
            if len(sents) == 1 and len(paragraphs) == 1:
                break
            sents.pop()
            trimmed_any = True
        if not trimmed_any:
            break
        if sents:
            paragraphs[-1] = " ".join(sents)
            break
        paragraphs.pop()

    result = "\n\n".join(paragraphs).strip()
    return result or cleaned


def enforce_question_budget(text: str, max_questions: int) -> str:
    """Conservatively trim redundant stacked questions exceeding ``max_questions``.

    When ``max_questions >= 1`` and multiple question marks appear, leading
    rhetorical confirmation tags (e.g. ``", kan?"``, ``", bukan?"``) are
    neutralized to periods first so a genuine open question at the end is
    preserved instead of being trimmed. Never erases the entire response.
    """
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    limit = max(0, int(max_questions))
    if cleaned.count("?") <= limit:
        return cleaned

    if limit >= 1 and cleaned.count("?") > limit:
        # Neutralize rhetorical tags ("..., kan?" -> "..., kan.") first so real open questions win
        neutralized = _RHETORICAL_TAG_Q_RE.sub(r"\1.", cleaned)
        if neutralized.count("?") <= limit:
            return neutralized
        cleaned = neutralized

    paragraphs = [p.strip() for p in cleaned.split("\n\n") if p.strip()]
    kept_paragraphs: list[str] = []
    questions_used = 0
    non_question_exists = False

    # First pass: detect if any non-question content exists so we never return empty
    for para in paragraphs:
        for sent in re.split(r"(?<=[.!?])\s+", para):
            s = sent.strip()
            if s and "?" not in s:
                non_question_exists = True
                break
        if non_question_exists:
            break

    # If max_questions == 0 and the entire reply is a single question, allow 1 rather than blanking
    effective_limit = 1 if (limit == 0 and not non_question_exists) else limit

    for para in paragraphs:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        kept_sents: list[str] = []
        for sent in sentences:
            if "?" in sent:
                if questions_used < effective_limit:
                    # Normalize rare multi-question-mark single sentence ("..? ..?") to 1
                    if sent.count("?") > 1:
                        first_q = sent.find("?")
                        sent = sent[: first_q + 1].strip()
                    kept_sents.append(sent)
                    questions_used += 1
                # Drop extra stacked questions cleanly
            else:
                kept_sents.append(sent)
        if kept_sents:
            kept_paragraphs.append(" ".join(kept_sents))

    result = "\n\n".join(kept_paragraphs).strip()
    return result or cleaned


def sanitize_first_meeting_claims(text: str, *, is_first_meeting: bool) -> str:
    """Replace accidental 'senang bertemu kembali' phrasing on verified first meetings."""
    cleaned = (text or "").strip()
    if not cleaned or not is_first_meeting:
        return cleaned
    if not _FALSE_FAMILIARITY_FIRST_MEETING_RE.search(cleaned):
        return cleaned
    replaced = re.sub(
        r"\bsenang\s+bertemu\s+kembali\b",
        "senang kenalan",
        cleaned,
        flags=re.IGNORECASE,
    )
    replaced = re.sub(
        r"\bsenang\s+ketemu\s+lagi\b",
        "senang kenalan",
        replaced,
        flags=re.IGNORECASE,
    )
    replaced = re.sub(
        r"\b(?:nice|good)\s+to\s+see\s+you\s+again\b",
        "nice to meet you",
        replaced,
        flags=re.IGNORECASE,
    )
    return replaced.strip()


_PLURAL_GROUP_CUE_RE = re.compile(
    r"\b(?:teman-teman(?:ku|mu|nya)?|temen-temen(?:ku|mu|nya)?|orang-orang|"
    r"orang\s+tua(?:ku|mu|nya)?|ortu(?:ku|mu|nya)?|keluarga(?:ku|mu|nya)?|"
    r"rekan-rekan(?:ku|mu|nya)?|saudara-saudara(?:ku|mu|nya)?|anak-anak(?:ku|mu|nya)?|"
    r"dosen-dosen(?:ku|mu|nya)?|para\s+\w+|semua\s+orang|banyak\s+orang|"
    r"beberapa\s+(?:orang|teman|rekan|anggota)|dua\s+orang|tiga\s+orang|keduanya|"
    r"tim\s+(?:kami|kita|ku|kerja|kuliah)|kelompok\s+(?:kami|kita|ku)|"
    r"kalian\s+semua|mereka\s+semua)\b",
    re.IGNORECASE,
)

_USER_PLURAL_INTENT_RE = re.compile(
    r"\b(?:teman-teman(?:ku|mu|nya)?|temen-temen(?:ku|mu|nya)?|orang-orang|"
    r"orang\s+tua(?:ku|mu|nya)?|ortu(?:ku|mu|nya)?|keluarga(?:ku|mu|nya)?|"
    r"rekan-rekan(?:ku|mu|nya)?|saudara-saudara(?:ku|mu|nya)?|anak-anak(?:ku|mu|nya)?|"
    r"para\s+\w+|semua\s+orang|banyak\s+orang|"
    r"beberapa\s+(?:orang|teman|rekan)|dua\s+orang|tiga\s+orang|mereka|keduanya|"
    r"tim\s+(?:kami|kita|ku)|kelompok\s+(?:kami|kita|ku))\b",
    re.IGNORECASE,
)

_MEREKA_WORD_RE = re.compile(r"\bmereka(?:\s+berdua)?\b", re.IGNORECASE)


def enforce_singular_person_reference(
    text: str,
    *,
    resolved_people: Sequence[Any] = (),
    user_message: str = "",
) -> str:
    """Context-aware Indonesian singular reference guard for single-person entities.

    NEVER performs blind global replacement:
    - Does nothing when 0 or 2+ distinct people are resolved.
    - Does nothing when the user message genuinely discusses a plural group
      (e.g. 'teman-teman', 'orang tua', 'keluarga', 'mereka', 'beberapa orang').
    - Within individual sentences, preserves valid plural 'mereka' if that sentence
      introduces a genuine plural noun antecedent.
    - Only corrects mistaken singular 'mereka' -> 'dia' when the context is strictly
      about one confirmed person (e.g. canonical name + nickname referring to same person).
    """
    cleaned = (text or "").strip()
    if not cleaned or len(resolved_people) != 1:
        return cleaned
    if not _MEREKA_WORD_RE.search(cleaned):
        return cleaned
    if _USER_PLURAL_INTENT_RE.search(user_message or ""):
        return cleaned

    def _replace_preserving_case(m: re.Match[str]) -> str:
        word = m.group(0)
        return "Dia" if word[0].isupper() else "dia"

    paragraphs = cleaned.split("\n\n")
    fixed_paragraphs: list[str] = []
    for para in paragraphs:
        sentences = re.split(r"(?<=[.!?])\s+", para)
        fixed_sents: list[str] = []
        for sent in sentences:
            if _MEREKA_WORD_RE.search(sent) and not _PLURAL_GROUP_CUE_RE.search(sent):
                fixed_sents.append(_MEREKA_WORD_RE.sub(_replace_preserving_case, sent))
            else:
                fixed_sents.append(sent)
        fixed_paragraphs.append(" ".join(fixed_sents))
    return "\n\n".join(fixed_paragraphs).strip()


# Conservative guard against first-person assistant bodily/human-activity hallucinations
# (e.g. "aku juga lelah", "aku sedang magang", "aku juga sakit").
_ASSISTANT_HALLUCINATED_EXP_RE = re.compile(
    r"\b(?:"
    r"(?:sama\s*,?\s*)?aku\s+juga\s+(?:lagi\s+|sedang\s+|merasa\s+|ikut\s+)?"
    r"(?:lelah|capek|cape|sakit|stres|stress|sibuk(?:\s+magang|\s+kuliah|\s+kerja)?|magang|kuliah|marah|kesal|sedih|kesepian|kewalahan)"
    r"|aku\s+(?:lagi|sedang)\s+(?:sibuk\s+)?(?:magang|kuliah|sakit|lelah|capek|cape|demam|marahan)"
    r"|aku\s+pernah\s+(?:mengalami\s+hal\s+yang\s+sama|merasakan\s+lelah\s+yang\s+sama|magang\s+seperti\s+itu)"
    r"|aku\s+(?:tunggu|menunggu(?:mu)?)\s+(?:di\s+depan\s+pintu|di\s+rumah|kamu\s+datang)"
    r"|kita\s+bisa\s+(?:ketemu\s+di|cari\s+tempat\s+santai)"
    r")\b",
    re.IGNORECASE,
)


def sanitize_assistant_experience_hallucinations(text: str) -> str:
    """Remove false first-person assistant bodily/activity claims without breaking empathy.

    Never performs blind pronoun conversion; only removes sentences where the
    assistant erroneously claims human experiences (e.g., 'aku juga lelah',
    'aku sedang magang'). If removing would empty the entire reply, falls back
    gracefully to a neutral acknowledgment.
    """
    cleaned = (text or "").strip()
    if not cleaned or not _ASSISTANT_HALLUCINATED_EXP_RE.search(cleaned):
        return cleaned

    paragraphs = cleaned.split("\n\n")
    kept_paragraphs: list[str] = []
    for para in paragraphs:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
        kept_sents = [s for s in sentences if not _ASSISTANT_HALLUCINATED_EXP_RE.search(s)]
        if kept_sents:
            kept_paragraphs.append(" ".join(kept_sents))

    result = "\n\n".join(kept_paragraphs).strip()
    if result:
        return result
    # Safe neutral fallback if the entire single-sentence output was a hallucinated self-claim
    return "Aku mengerti kondisimu sekarang. Mau lanjut cerita bagian mana dulu?"
