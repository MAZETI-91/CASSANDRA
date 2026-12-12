"""Adaptive Conversation Depth Controller for CASSANDRA (M5.1).

Determines per-turn conversation strategy without adding any second AI model:
- Classifies conversation depth across 4 adaptive levels:
  - LEVEL 0 — CASUAL (greetings, light banter, simple questions, quick topic shifts)
  - LEVEL 1 — CONVERSATIONAL (daily updates, interests, self-intro, vague tiredness)
  - LEVEL 2 — REFLECTIVE (substantive personal feelings, disappointment, conflict)
  - LEVEL 3 — DEEP TALK (explicit deep discussion, multi-faceted dilemmas, complex design)
- Distinguishes user needs (Listening Before Advising):
  listen-only vs sharing story vs asking opinion/solution vs declining topic vs
  correcting assumption vs deep reflection.
- Produces bounded adaptive response length targets and token budgets.
- Keeps every decision reversible turn-by-turn (never locks the user into one level).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence

from core.social_profile import BRIEF, CASUAL, DETAILED, resolve_turn_style

class ConversationLevel(str, Enum):
    """Four adaptive conversation depth levels (M5.1)."""

    CASUAL = "level_0_casual"
    CONVERSATIONAL = "level_1_conversational"
    REFLECTIVE = "level_2_reflective"
    DEEP_TALK = "level_3_deep_talk"

    @property
    def numeric(self) -> int:
        return {
            ConversationLevel.CASUAL: 0,
            ConversationLevel.CONVERSATIONAL: 1,
            ConversationLevel.REFLECTIVE: 2,
            ConversationLevel.DEEP_TALK: 3,
        }[self]


class ResponseLength(str, Enum):
    """Adaptive response length strategy matched to conversational need."""

    VERY_SHORT = "very_short"  # 1-2 sentences (greetings, casual, boundary ack)
    DIRECT = "direct"          # concise direct answer (simple factual question)
    SHORT = "short"            # 1-3 sentences (daily chat, listen-only, correction)
    MEDIUM = "medium"          # 2-4 sentences or crisp steps (reflective / practical)
    DEEP = "deep"              # thorough multi-angle reflection or complex explanation


class InteractionStyle(str, Enum):
    """Conversational posture CASSANDRA should take on the current turn."""

    CASUAL_WARM = "casual_warm"
    DIRECT_INFORMATIVE = "direct_informative"
    CURIOUS_CONVERSATIONAL = "curious_conversational"
    LISTENING_ONLY = "listening_only"
    EMPATHETIC_REFLECTIVE = "empathetic_reflective"
    PRACTICAL_SOLUTION = "practical_solution"
    DEEP_COLLABORATIVE = "deep_collaborative"
    RESPECT_BOUNDARY = "respect_boundary"
    OPEN_CORRECTION = "open_correction"


class QuestionStrategy(str, Enum):
    """How CASSANDRA should handle follow-up questions on the current turn."""

    NONE = "none"
    LIGHT_OPEN = "light_open"
    SINGLE_OPEN = "single_open"
    CLARIFY_LISTEN_OR_SOLVE = "clarify_listen_or_solve"
    MEANINGFUL_REFLECTIVE = "meaningful_reflective"
    DEEP_INVITE_CORRECTION = "deep_invite_correction"


class UserNeed(str, Enum):
    """Detected user conversational intent / support need (Listening Before Advising)."""

    CASUAL_CHAT = "casual_chat"
    DIRECT_INFO = "direct_info"
    SHARE_STORY = "share_story"
    LISTEN_ONLY = "listen_only"
    SEEK_OPINION = "seek_opinion"
    SEEK_SOLUTION = "seek_solution"
    DEEP_REFLECTION = "deep_reflection"
    DECLINE_TOPIC = "decline_topic"
    CORRECT_ASSISTANT = "correct_assistant"
    MEMORY_UPDATE = "memory_update"
    UNCLEAR_PROBLEM = "unclear_problem"


@dataclass(frozen=True)
class ConversationStrategy:
    """Turn-level adaptive conversation plan produced by ConversationDepthController."""

    conversation_level: ConversationLevel
    response_length: ResponseLength
    interaction_style: InteractionStyle
    question_strategy: QuestionStrategy
    reason: str
    user_need: UserNeed
    max_new_tokens: int
    max_questions: int
    is_first_meeting: bool = False
    topic_shifted: bool = False
    memory_contradiction_detected: bool = False
    memory_relevance_allowed: bool = True
    temperature_cap: float = 0.55
    instruction_block: str = ""
    reply_language: Optional[str] = None  # only when it is not Indonesian


# --- Conservative Indonesian + English signal regexes ---

_GREETING_ONLY_RE = re.compile(
    r"^\s*(?:hai|halo|hello|hi|hey|hei|pagi|selamat\s+(?:pagi|siang|sore|malam)"
    r"|assalamualaikum|p|permisi|tes|test)(?:\s+(?:cassandra|cas|candra|kamu|kak|bro|sob|dong|nih|ya|juga))*"
    r"(?:\s*,?\s*(?:apa\s+kabar|gimana\s+kabar(?:mu)?|lagi\s+apa|lagi\s+ngapain))?\s*[!?.~]*\s*$",
    re.IGNORECASE,
)

_CASUAL_SHORT_RE = re.compile(
    r"^\s*(?:(?:wkwk+|haha+|hehe+|hihi+|lol|lmao|anjir|waduh|wah|eh|nah|oke+|ok|sip|siap|makasih|terima\s+kasih|thanks|thank\s+you|mantap|keren|lucu|asik|yey|hore|nice|cool|good\s+night|selamat\s+tidur|baru\s+bangun|baru\s+selesai|lagi\s+santai|gabut|bosen\s+aja).*)$",
    re.IGNORECASE,
)

_SELF_INTRO_RE = re.compile(
    r"\b(?:kenal(?:in|kan|an)(?:\s+(?:dulu|yuk|dong|deh|nih|aja|saja)){0,3}"
    r"|nama(?:ku|\s+(?:saya|aku))\s+[A-Za-z]"
    r"|panggil\s+(?:aku|saya)\s+[A-Za-z]"
    r"|my\s+name\s+is|call\s+me\s+[A-Za-z])\b",
    re.IGNORECASE,
)

_DECLINE_TOPIC_RE = re.compile(
    r"\b(?:(?:aku|saya)?\s*(?:lagi\s+)?(?:nggak|gak|ga|tidak|tak|belum)\s+(?:mau|pengen|ingin|siap)\s+"
    r"(?:cerita|bahas|ngomong(?:in)?|bicarain|jawab|jelasin)\b"
    r"|skip\s*(?:dulu|aja)?\b|lewat(?:in)?\s*(?:dulu|aja)\b"
    r"|jangan\s+(?:tanya|bahas)\s+(?:soal|tentang)?\s*(?:itu|ini)\b"
    r"|malas\s+(?:bahas|cerita)\s+(?:itu|ini|soal\s+itu)\b"
    r"|rahasia\s*(?:dulu|aja)?\b"
    r"|i\s+(?:don'?t|do\s+not)\s+want\s+to\s+(?:talk|answer)\s+about\s+(?:that|it)"
    r"|rather\s+not\s+(?:say|talk\s+about\s+it))\b",
    re.IGNORECASE,
)

_CORRECTION_RE = re.compile(
    r"\b(?:bukan\s+(?:gitu|begitu|itu\s+maksud(?:ku|\s+saya)|karena\s+itu|soal\s+itu)"
    r"|bukan\s+(?:aku|saya|gue|dia|[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,20})\s+yang\s+[^,.!?\n]{2,50}\s*,?\s*(?:tapi|tetapi|melainkan)"
    r"|yang\s+[^,.!?\n]{2,50}\s+(?:itu\s+)?(?:dia|aku|saya|[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,20})\s*,\s*bukan\s+(?:aku|saya|gue|dia)"
    r"|bukan\s+(?:kemarin|minggu\s+lalu|bulan\s+lalu|semalam)\s*,?\s*(?:tapi|tetapi|melainkan)"
    r"|nggak\s+(?:gitu|begitu)|gak\s+(?:gitu|begitu)|tidak\s+begitu"
    r"|kamu\s+(?:salah\s+(?:paham|tangkap|mengerti|duga|asumsi)|keliru)"
    r"|salah\s+(?:paham|tangkap)|maksud(?:ku|\s+saya)\s+bukan"
    r"|aku\s+(?:nggak|gak|ga|tidak)\s+(?:lagi\s+)?(?:stres|stress|sedih|marah|cemas|tertekan|kesepian)"
    r"|that'?s\s+not\s+what\s+i\s+meant|you\s+misunderstood)\b",
    re.IGNORECASE,
)

_MEMORY_CONTRADICTION_RE = re.compile(
    r"\b(?:(?:sekarang\s+)?(?:aku|saya)\s+(?:sudah|udah)\s+(?:pindah|ganti|berhenti|resign|lulus|tidak\s+di|nggak\s+di|gak\s+di)"
    r"|bukan\s+(?:di|jurusan|prodi|mahasiswa|kerja\s+di|tinggal\s+di)\s+\S+\s+lagi"
    r"|(?:aku|saya)\s+bukan\s+\S+\s+lagi"
    r"|ganti\s+(?:kampus|jurusan|prodi|pekerjaan|kerjaan|nama\s+panggilan)"
    r"|sebenarnya\s+(?:aku|saya)\s+(?:kuliah|kerja|tinggal|di)\b"
    r"|pindah\s+(?:kampus|kuliah|universitas|kota|kerja|rumah)\s+ke\b)\b",
    re.IGNORECASE,
)

_TOPIC_SHIFT_RE = re.compile(
    r"\b(?:ganti\s+topik|bahas\s+(?:yang\s+)?lain\s*(?:aja|dulu|deh)?|btw\b|by\s+the\s+way"
    r"|ngomong[\s-]ngomong|eh\s+btw|oh\s+iya\s+beda\s+topik|lupakan\s+(?:yang\s+)?tadi)\b",
    re.IGNORECASE,
)

_LISTEN_ONLY_RE = re.compile(
    r"\b(?:(?:cuma|hanya|sekadar|cukup)\s+(?:pengen|ingin|mau)\s+(?:cerita|curhat|didengerin|didengarkan|keluarin\s+uneg|ngeluarin)"
    r"|(?:pengen|ingin|mau)\s+(?:didengerin|didengarkan)\s*(?:dulu|aja|saja)?"
    r"|belum\s+(?:mau|butuh|perlu)\s+(?:cari\s+)?(?:solusi|saran|nasihat)"
    r"|jangan\s+(?:kasih|beri)\s+(?:solusi|saran|nasihat)\s*(?:dulu)?"
    r"|dengerin\s+(?:aku|saya)?\s*(?:dulu|aja|saja)?"
    r"|just\s+want\s+to\s+vent|just\s+listen|don'?t\s+need\s+advice)\b",
    re.IGNORECASE,
)

_DIRECT_SOLUTION_RE = re.compile(
    r"\b(?:(?:tolong|bisa|coba)?\s*(?:kasih|beri|berikan|bantu\s+cari)\s+(?:aku\s+|saya\s+)?(?:langkah|solusi|saran|tips|cara|strategi|rekomendasi|prioritas)"
    r"|gimana\s+cara(?:nya)?\s+(?:mengatur|ngatur|mengatasi|menyelesaikan|biar|supaya)"
    r"|bagaimana\s+cara(?:nya)?\s+(?:mengatur|mengatasi|menyelesaikan)"
    r"|apa\s+yang\s+(?:sebaiknya|harus|bisa)\s+(?:aku|saya)\s+lakukan"
    r"|bantu\s+(?:aku|saya)\s+(?:atur|mengatur|bikin\s+rencana|susun|memprioritaskan)"
    r"|langkah\s+(?:praktis|konkret|kecil)|give\s+me\s+(?:steps|advice|a\s+solution))\b",
    re.IGNORECASE,
)

_ASKS_EXPLANATION_RE = re.compile(
    r"\b(?:jelas(?:in|kan)|kenapa|mengapa|bagaimana|gimana\s+(?:cara|caranya|sih)|apa\s+(?:itu|bedanya|perbedaan|maksud|fungsi)"
    r"|cara\s+kerja|ajarin|ajari|terangkan|explain|how\s+(?:do|does|to)|why)\b",
    re.IGNORECASE,
)

_DEEP_TALK_EXPLICIT_RE = re.compile(
    r"\b(?:deep\s*talk|ngobrol\s+(?:lebih\s+)?(?:dalam|mendalam|serius)"
    r"|bahas\s+(?:secara\s+)?(?:lebih\s+)?mendalam|diskusi\s+mendalam"
    r"|refleksi\s+(?:lebih\s+)?(?:jauh|mendalam)|secara\s+mendalam"
    r"|trade[\s-]?off|prinsip\s+desain|arsitektur.*jangka\s+panjang"
    r"|arah\s+hidup(?:ku|\s+saya)?|makna\s+hidup|dilema\s+(?:besar|hidup|karier)"
    r"|saling\s+tarik\s+menarik|melihat\s+dari\s+beberapa\s+sisi"
    r"|let'?s\s+go\s+deep|deep\s+discussion|in[\s-]depth)\b",
    re.IGNORECASE,
)

_BRIEF_OVERRIDE_RE = re.compile(
    r"\b(?:secara\s+singkat|singkat\s*(?:aja|saja)?|ringkas\s*(?:aja|saja)?"
    r"|jawab\s+singkat|langsung\s+ke\s+inti|to\s+the\s+point|in\s+short|briefly)\b",
    re.IGNORECASE,
)

_SIMPLE_FACTUAL_OR_OPINION_Q_RE = re.compile(
    r"(?:^\s*(?:eh\s*,?\s*)?(?:apa\s+(?:itu|beda(?:nya)?|perbedaan|arti)|beda(?:nya)?\s+[^?!.]{2,40}?\s+(?:sama|dan|dengan)"
    r"|menurutmu\s+.{3,90}\s+lebih\s+enak|berapa\s+|kapan\s+|siapa\s+|di\s*mana\s+|kenapa\s+langit|what\s+is|what'?s\s+the\s+difference)"
    r"|\b(?:lebih\s+enak|enakan\s+mana|rekomendasi\s+(?:film|musik|lagu|makanan|kopi))\b)",
    re.IGNORECASE,
)

_SUBSTANTIVE_REFLECTIVE_RE = re.compile(
    r"\b(?:kecewa(?:\s+(?:banget|sekali|sedikit|agak|sih)){0,2}\s+(?:dengan|sama)|kecewa\s+banget|gagal|berantakan|konflik|bertengkar|berantem"
    r"|bingung\s+(?:antara|banget|harus\s+milih|dengan\s+diriku)|khawatir\s+(?:soal|kalau|banget|tentang)"
    r"|merasa\s+(?:tidak\s+cukup|nggak\s+cukup|gagal|bersalah|sendirian|kewalahan|terbebani|kecewa)"
    r"|takut\s+(?:gagal|mengecewakan|salah\s+pilih|masa\s+depan)"
    r"|beban\s+(?:pikiran|keluarga|ekspektasi)|ekspektasi|overthinking|hubungan\s+dengan)\b",
    re.IGNORECASE,
)

_VAGUE_EMOTION_OR_TIRED_RE = re.compile(
    r"\b(?:capek|cape|lelah|letih|ngantuk|sedih|stres|stress|takut|kesal|bete|galau|burnout|pusing)\b",
    re.IGNORECASE,
)

_NEGATED_EMOTION_RE = re.compile(
    r"\b(?:nggak|gak|ga|tidak|tak|bukan)\s+(?:lagi\s+|sedang\s+)?(?:merasa\s+)?"
    r"(?:capek|cape|lelah|sedih|stres|stress|takut|kesal|marah|cemas|tertekan|kecewa|khawatir)\b",
    re.IGNORECASE,
)

_CASUAL_MEDIA_OR_JOKE_RE = re.compile(
    r"\b(?:wkwk+|haha+|hehe+|film\s+horor|game|nonton|drakor|anime|bola|tim\s+favorit|meme|becanda|canda)\b",
    re.IGNORECASE,
)

_DAILY_ACTIVITY_RE = re.compile(
    r"\b(?:hari\s+ini|tadi|kemarin|minggu\s+ini|barusan|sekarang)\s+.*?"
    r"\b(?:sibuk|padat|kampus|kantor|kerja|kuliah|kelas|rapat|meeting|ngopi|olahraga|jalan|masak|nugas|belajar|bikin|ngerjain|mengerjakan)\b",
    re.IGNORECASE,
)

_ALREADY_ASKED_LISTEN_OR_SOLVE_RE = re.compile(
    r"(?:ingin\s+cerita\s+dulu.*(?:jalan\s+keluar|solusi)|mau\s+didengarkan.*(?:solusi|saran)|cerita\s+dulu\s+atau\s+(?:cari|kita\s+cari)\s+(?:solusi|jalan\s+keluar))",
    re.IGNORECASE,
)

_COMPLEX_TECHNICAL_RE = re.compile(
    r"\b(?:arsitektur|architecture|trade[\s-]?off|prinsip\s+desain|skalabilitas|concurrency"
    r"|database|sqlite|python|algoritma|sistem\s+terdistribusi|refactor|optimasi|performa)\b",
    re.IGNORECASE,
)

_LONGITUDINAL_REF_RE = re.compile(
    r"\b(?:dia|orang\s+itu|si\s+dia|doi|mantan(?:ku)?|pacar(?:ku)?|pasangan(?:ku)?|teman(?:ku)?"
    r"|rekan\s+kerja|kemarin|minggu\s+lalu|cerita(?:ku|\s+kemarin)?|chat\s+aku|nelpon|ketemu"
    r"|baikan|putus|debat|alamat(?:\s+rumah)?(?:ku)?)\b",
    re.IGNORECASE,
)

_GUE_LO_CUE_RE = re.compile(r"\b(?:gue|gw|gua|lo|lu|elu)\b", re.IGNORECASE)
_FORMAL_SAYA_ANDA_CUE_RE = re.compile(r"\b(?:saya\b.*\banda\b|\banda\b.*\bsaya\b|selamat\s+(?:pagi|siang|sore|malam)\s+cassandra,\s+saya)\b", re.IGNORECASE)


def _word_count(text: str) -> int:
    return len(re.findall(r"[A-Za-z0-9']+", text or ""))


def _assistant_already_asked_listen_vs_solve(
    history: Optional[Sequence[dict[str, str]]],
) -> bool:
    if not history:
        return False
    for msg in history[-6:]:
        if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "assistant":
            if _ALREADY_ASKED_LISTEN_OR_SOLVE_RE.search(str(msg.get("content", ""))):
                return True
    return False


def _user_already_stated_listening_or_solution_in_history(
    history: Optional[Sequence[dict[str, str]]],
) -> Optional[UserNeed]:
    if not history:
        return None
    for msg in reversed(history[-6:]):
        if isinstance(msg, dict) and str(msg.get("role", "")).lower() == "user":
            txt = str(msg.get("content", ""))
            if _LISTEN_ONLY_RE.search(txt):
                return UserNeed.LISTEN_ONLY
            if _DIRECT_SOLUTION_RE.search(txt):
                return UserNeed.SEEK_SOLUTION
    return None


def _prior_history_was_reflective_or_deep(
    history: Optional[Sequence[dict[str, str]]],
) -> bool:
    if not history:
        return False
    recent_user = [
        str(m.get("content", ""))
        for m in history[-4:]
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "user"
    ]
    for txt in recent_user:
        if _SUBSTANTIVE_REFLECTIVE_RE.search(txt) or _DEEP_TALK_EXPLICIT_RE.search(txt):
            return True
    return False


def _resolve_turn_pronoun_guidance(
    user_message: str,
    *,
    explicit_style: str = "auto_mirror",
    preferred_name: Optional[str] = None,
    register: Optional[str] = None,
) -> str:
    """Resolve natural Indonesian pronoun/register guidance without locking from 1 turn."""
    style = (explicit_style or "auto_mirror").strip()
    if style == "gue-lo":
        base = "Gunakan gaya santai akrab 'gue'/'lo' sesuai preferensi pengguna."
    elif style == "saya-Anda":
        base = "Gunakan gaya sopan dan rapi 'saya'/'Anda' sesuai preferensi pengguna."
    elif style == "name_based" and preferred_name:
        base = f"Sapa pengguna menggunakan nama '{preferred_name}' secara natural tanpa kaku."
    elif style == "neutral":
        base = "Gunakan gaya bahasa Indonesia yang netral, sopan, dan alami."
    elif style == "aku-kamu":
        base = "Gunakan sapaan hangat 'aku'/'kamu' sesuai preferensi pengguna."
    else:
        # auto_mirror: gently match user's current register without forcing permanent lock
        if _GUE_LO_CUE_RE.search(user_message or ""):
            base = "Pengguna memakai gaya santai 'gue/lo'; balas santai senada ('gue/lo' atau 'aku/kamu' yang rileks)."
        elif register != CASUAL and _FORMAL_SAYA_ANDA_CUE_RE.search(user_message or ""):
            base = "Pengguna memakai gaya formal 'saya/Anda'; balas sopan dan hangat senada."
        else:
            base = "Gunakan sapaan hangat dan santai 'aku'/'kamu' (hindari nada kaku)."

    if preferred_name:
        base += (
            f" Jika menyapa nama pengguna, gunakan nama panggilan '{preferred_name}' "
            "(jangan memanggil dengan nama lengkap resmi kecuali diminta)."
        )
    return base


def _build_turn_instruction_block(
    *,
    level: ConversationLevel,
    response_length: ResponseLength,
    interaction_style: InteractionStyle,
    question_strategy: QuestionStrategy,
    user_need: UserNeed,
    max_questions: int,
    is_first_meeting: bool,
    has_history: bool,
    topic_shifted: bool,
    memory_contradiction_detected: bool,
    pronoun_guidance: str = "",
    person_guidance: Sequence[str] = (),
) -> str:
    """Build a compact, concrete per-turn directive card for Qwen3.5."""
    level_labels = {
        ConversationLevel.CASUAL: "LEVEL 0 — CASUAL (ringan & santai)",
        ConversationLevel.CONVERSATIONAL: "LEVEL 1 — CONVERSATIONAL (mengenal bertahap & hangat)",
        ConversationLevel.REFLECTIVE: "LEVEL 2 — REFLECTIVE (empatik & eksplorasi bertahap)",
        ConversationLevel.DEEP_TALK: (
            "LEVEL 3 — PENJELASAN TEKNIS MENDALAM (terstruktur, konkret, langsung ke pokok)"
            if interaction_style == InteractionStyle.PRACTICAL_SOLUTION
            else "LEVEL 3 — DEEP TALK (mendalam, multi-sisi, tetap membumi)"
        ),
    }
    length_rules = {
        ResponseLength.VERY_SHORT: "Sangat singkat: cukup 1–2 kalimat alami. Jangan bertele-tele atau membuat paragraf panjang.",
        ResponseLength.DIRECT: "Langsung menjawab inti pertanyaan dalam 2–3 kalimat jelas dan padat.",
        ResponseLength.SHORT: "Ringkas: 1–3 kalimat hangat dan fokus pada apa yang baru disampaikan pengguna.",
        ResponseLength.MEDIUM: "Sedang: 2–4 kalimat (atau poin langkah praktis ringkas jika diminta solusi). Hindari ceramah panjang.",
        ResponseLength.DEEP: "Mendalam & terstruktur sesuai kompleksitas topik, jangan menghakimi atau memberi kesimpulan mutlak soal kepribadian.",
    }
    style_rules = {
        InteractionStyle.CASUAL_WARM: (
            "Ramah, akrab, dan ringan. Balas santai sesuai isi pesan pengguna tanpa "
            "analisis mendalam atau bahasa kaku."
        ),
        InteractionStyle.DIRECT_INFORMATIVE: (
            "Jawab pertanyaan secara langsung, akurat, dan ringkas tanpa basa-basi emosional."
        ),
        InteractionStyle.CURIOUS_CONVERSATIONAL: (
            "Tanggapi hangat HANYA hal yang benar-benar disebut pengguna, lalu beri ruang "
            "pengguna bercerita lebih lanjut. Hindari menebak hal yang belum disebut pengguna."
        ),
        InteractionStyle.LISTENING_ONLY: (
            "Pengguna HANYA ingin cerita dan didengarkan. Tanggapi dengan tenang, serius, "
            "dan hangat (jangan tertawa). Akui ceritanya singkat dan beri ruang bercerita. "
            "DILARANG memberi solusi, tips, saran, atau menebak penyebab masalahnya."
        ),
        InteractionStyle.EMPATHETIC_REFLECTIVE: (
            "Akui perasaan yang benar-benar diungkap pengguna secara singkat dan tulus tanpa "
            "ceramah atau asumsi berlebihan; bantu refleksi lewat 1 pertanyaan lembut."
        ),
        InteractionStyle.PRACTICAL_SOLUTION: (
            "Pengguna meminta langkah/penjelasan teknis yang konkret. Langsung berikan "
            "penjelasan atau 2–4 poin langkah/prinsip yang praktis, jelas, dan langsung bisa "
            "diterapkan tanpa metafora puitis, tanpa basa-basi emosional, dan tanpa menyebut panduan internal."
        ),
        InteractionStyle.DEEP_COLLABORATIVE: (
            "Bahas pengalaman/dilema yang diceritakan pengguna dari beberapa sudut pandang "
            "secara membumi dan jujur; beri ruang pengguna mengoreksi sudut pandangmu; "
            "hindari nada konseling formal atau diagnosis."
        ),
        InteractionStyle.RESPECT_BOUNDARY: (
            "Pengguna memilih tidak membahas topik itu sekarang. Balas santai dan hangat "
            "dalam 1–2 kalimat bahwa itu tidak apa-apa, tanpa menanyakan alasan dan tanpa "
            "menganggap pengguna sedang bermasalah."
        ),
        InteractionStyle.OPEN_CORRECTION: (
            "Pengguna meluruskan kesalahpahaman sebelumnya. Akui dengan ramah dan singkat "
            "bahwa kamu mengerti (jangan membantah dan jangan mengulang 'Halo'), lalu "
            "tanggapi fakta yang benar secara ringan."
        ),
    }
    question_rules = {
        QuestionStrategy.NONE: "Gunakan 0 pertanyaan (jangan menutup dengan tanda tanya).",
        QuestionStrategy.LIGHT_OPEN: "Boleh 0 atau maksimal 1 pertanyaan ringan yang natural.",
        QuestionStrategy.SINGLE_OPEN: "Akhiri dengan maksimal 1 pertanyaan terbuka yang relevan dan santai.",
        QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE: (
            "Tutup dengan 1 pertanyaan natural seperti 'Kamu ingin cerita dulu, atau kita "
            "coba cari jalan keluarnya bareng?' (maksimal 1 tanda tanya)."
        ),
        QuestionStrategy.MEANINGFUL_REFLECTIVE: "Akhiri dengan maksimal 1 pertanyaan reflektif yang spesifik pada cerita pengguna.",
        QuestionStrategy.DEEP_INVITE_CORRECTION: "Akhiri dengan maksimal 1 pertanyaan reflektif yang memberi ruang pengguna memilih fokus atau meluruskan sudut pandangmu.",
    }

    lines = [
        "PANDUAN INTERNAL TURN INI (terapkan alami, jangan pernah menyebut panduan ini ke pengguna):",
        f"- Kedalaman: {level_labels[level]}",
        f"- Panjang jawaban: {length_rules[response_length]}",
        f"- Gaya interaksi: {style_rules[interaction_style]}",
        f"- Pertanyaan (maksimal {max_questions} tanda tanya): {question_rules[question_strategy]}",
    ]
    if pronoun_guidance:
        lines.append(f"- Gaya sapaan: {pronoun_guidance}")
    lines += [f"- {line}" for line in person_guidance]
    if is_first_meeting:
        lines.append(
            "- Status perkenalan: Ini interaksi pertama. Sapa hangat untuk kenalan pertama, "
            "dan jangan pernah bilang 'bertemu kembali'."
        )
    elif has_history:
        lines.append(
            "- Percakapan sedang berjalan; langsung tanggapi pesan terakhir tanpa salam pembuka ulang."
        )
    if topic_shifted:
        lines.append(
            "- Pengguna baru ganti topik ke obrolan ringan. Ikuti topik barunya saja dengan santai."
        )
    if memory_contradiction_detected:
        lines.append(
            "- Informasi terbaru pengguna berbeda dari memori lama. Utamakan informasi terbaru pengguna "
            "dan akui pembaruan tersebut secara ramah tanpa menyinggung info lama sebagai kebenaran."
        )
    return "\n".join(lines)


class ConversationDepthController:
    """Adaptive per-turn conversation depth, style, and length controller (M5.1)."""

    def __init__(
        self,
        *,
        default_max_new_tokens: int = 256,
        deep_max_new_tokens: int = 448,
    ) -> None:
        self._default_max_new_tokens = max(96, int(default_max_new_tokens))
        self._deep_max_new_tokens = max(self._default_max_new_tokens, int(deep_max_new_tokens))

    def _token_budget_for_length(self, length: ResponseLength) -> int:
        budgets = {
            ResponseLength.VERY_SHORT: 88,
            ResponseLength.DIRECT: 128,
            ResponseLength.SHORT: 140,
            ResponseLength.MEDIUM: min(self._default_max_new_tokens, 240),
            ResponseLength.DEEP: self._deep_max_new_tokens,
        }
        return budgets[length]

    def decide(
        self,
        user_message: str,
        *,
        history: Optional[Sequence[dict[str, str]]] = None,
        user_preferences: Optional[Mapping[str, Any]] = None,
        has_known_user_history: bool = False,
        retrieved_memories: Optional[Sequence[Any]] = None,
        may_ask: bool = True,
    ) -> ConversationStrategy:
        """Compute the adaptive ConversationStrategy for the current user turn."""
        text = (user_message or "").strip()
        words = _word_count(text)
        sanitized_history = [
            m
            for m in (history or ())
            if isinstance(m, dict)
            and str(m.get("role", "")).lower() in ("user", "assistant")
            and str(m.get("content", "")).strip()
        ]
        has_history = bool(sanitized_history)
        is_first_meeting = (not has_history) and (not has_known_user_history)

        raw_prefs = {str(k).lower(): str(v) for k, v in (user_preferences or {}).items()}
        style = resolve_turn_style(text, sanitized_history, raw_prefs)
        preferred_name = raw_prefs.get("_preferred_name", "").strip() or None
        known_names_raw = raw_prefs.get("_known_person_names", "").strip()
        known_person_names = [n.strip() for n in known_names_raw.split("|") if len(n.strip()) >= 2]
        mentions_known_person = any(
            re.search(rf"(?<!\w){re.escape(nm)}(?!\w)", text, re.IGNORECASE)
            for nm in known_person_names
        )
        has_longitudinal_ref = mentions_known_person or bool(_LONGITUDINAL_REF_RE.search(text))
        # "aku/kamu" only exists in Indonesian
        pronoun_guidance = "" if style.language else _resolve_turn_pronoun_guidance(
            text,
            explicit_style=style.pronoun_style,
            preferred_name=preferred_name,
            register=style.register,
        )

        asks_brief_now = style.asks_length_now and style.length == BRIEF
        asks_detail_now = style.asks_length_now and style.length == DETAILED
        explicit_brief = asks_brief_now or (
            bool(_BRIEF_OVERRIDE_RE.search(text)) and not asks_detail_now
        )
        memory_contradiction = bool(_MEMORY_CONTRADICTION_RE.search(text))
        topic_shifted = bool(
            has_history
            and _TOPIC_SHIFT_RE.search(text)
            and not _SUBSTANTIVE_REFLECTIVE_RE.search(text)
            and not _DEEP_TALK_EXPLICIT_RE.search(text)
        )

        # Helper to construct final ConversationStrategy cleanly
        def _finalize(
            *,
            level: ConversationLevel,
            length: ResponseLength,
            interaction: InteractionStyle,
            q_strategy: QuestionStrategy,
            need: UserNeed,
            reason: str,
            max_questions: int,
            memory_allowed: bool = True,
            temperature_cap: Optional[float] = None,
        ) -> ConversationStrategy:
            eff_length = length
            if not may_ask:
                q_strategy, max_questions = QuestionStrategy.NONE, 0
            wants_explanation = need in (UserNeed.DIRECT_INFO, UserNeed.SEEK_SOLUTION) or bool(
                _ASKS_EXPLANATION_RE.search(text)
            )
            # Respect explicit user "singkat" request or stored brevity preference (unless deep talk explicitly requested)
            if (explicit_brief or style.length == BRIEF) and level != ConversationLevel.DEEP_TALK:
                if eff_length in (ResponseLength.MEDIUM, ResponseLength.DEEP):
                    eff_length = ResponseLength.SHORT
                elif explicit_brief and eff_length == ResponseLength.SHORT and need == UserNeed.DIRECT_INFO:
                    eff_length = ResponseLength.DIRECT
            elif asks_detail_now and (has_history or not style.corrects_style):
                # "Jawabanmu kurang detail" wants the last answer again, "jelasin detail" a full one
                eff_length = ResponseLength.MEDIUM if style.corrects_style else ResponseLength.DEEP
            # Liking detail concerns explanations; it does not make small talk longer
            elif style.length == DETAILED and wants_explanation and eff_length != ResponseLength.DEEP:
                eff_length = ResponseLength.MEDIUM

            tok_budget = self._token_budget_for_length(eff_length)
            block = _build_turn_instruction_block(
                level=level,
                response_length=eff_length,
                interaction_style=interaction,
                question_strategy=q_strategy,
                user_need=need,
                max_questions=max_questions,
                is_first_meeting=is_first_meeting,
                has_history=has_history,
                topic_shifted=topic_shifted,
                memory_contradiction_detected=memory_contradiction,
                pronoun_guidance=pronoun_guidance,
                person_guidance=style.guidance,
            )
            temp_cap = (
                float(temperature_cap)
                if temperature_cap is not None
                else (0.60 if level == ConversationLevel.DEEP_TALK else 0.50)
            )
            return ConversationStrategy(
                conversation_level=level,
                response_length=eff_length,
                interaction_style=interaction,
                question_strategy=q_strategy,
                reason=reason,
                user_need=need,
                max_new_tokens=tok_budget,
                max_questions=max_questions,
                is_first_meeting=is_first_meeting,
                topic_shifted=topic_shifted,
                memory_contradiction_detected=memory_contradiction,
                memory_relevance_allowed=memory_allowed,
                temperature_cap=temp_cap,
                instruction_block=block,
                reply_language=style.language,
            )

        # 1. Explicit boundary: user declines answering a personal question
        if _DECLINE_TOPIC_RE.search(text):
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.RESPECT_BOUNDARY,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.DECLINE_TOPIC,
                reason="user_declined_personal_topic",
                max_questions=0,
                memory_allowed=False,
            )

        # 2. User corrects CASSANDRA's assumption
        if _CORRECTION_RE.search(text):
            return _finalize(
                level=ConversationLevel.CONVERSATIONAL,
                length=ResponseLength.SHORT,
                interaction=InteractionStyle.OPEN_CORRECTION,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.CORRECT_ASSISTANT,
                reason="user_corrected_assumption",
                max_questions=1,
                memory_allowed=False,
                temperature_cap=0.35,
            )

        # 3. User explicitly contradicts / updates stored personal memory
        if memory_contradiction:
            return _finalize(
                level=ConversationLevel.CONVERSATIONAL,
                length=ResponseLength.SHORT,
                interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.MEMORY_UPDATE,
                reason="user_updated_contradicting_memory",
                max_questions=1,
                memory_allowed=True,
            )

        # 4. Abrupt topic shift to light/casual conversation (must drop heavy depth immediately)
        if topic_shifted:
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT if words <= 18 else ResponseLength.SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.CASUAL_CHAT,
                reason="abrupt_topic_shift_to_casual",
                max_questions=1,
                memory_allowed=False,
            )

        # 5. Pure greeting (Level 0 Casual — very short, warm, zero assumptions)
        if _GREETING_ONLY_RE.match(text):
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.CASUAL_CHAT,
                reason="casual_greeting",
                max_questions=1,
                memory_allowed=False,
            )

        # 6. First-time or direct self-introduction (Level 1 Conversational — warm, brief, NO assumptions about their life)
        if _SELF_INTRO_RE.search(text) and words <= 30 and not _SUBSTANTIVE_REFLECTIVE_RE.search(text):
            return _finalize(
                level=ConversationLevel.CONVERSATIONAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.SHARE_STORY,
                reason="user_self_introduction",
                max_questions=1,
                memory_allowed=False,
            )

        # 7. Explicit deep talk or complex multi-faceted problem / design discussion (Level 3 — NEVER downgrade)
        is_complex_technical = bool(_COMPLEX_TECHNICAL_RE.search(text) and words >= 18)
        if _DEEP_TALK_EXPLICIT_RE.search(text) or is_complex_technical:
            is_tech_q = is_complex_technical and not _SUBSTANTIVE_REFLECTIVE_RE.search(text)
            return _finalize(
                level=ConversationLevel.DEEP_TALK,
                length=ResponseLength.DEEP,
                interaction=(
                    InteractionStyle.PRACTICAL_SOLUTION
                    if is_tech_q
                    else InteractionStyle.DEEP_COLLABORATIVE
                ),
                q_strategy=(
                    QuestionStrategy.LIGHT_OPEN
                    if is_tech_q
                    else QuestionStrategy.DEEP_INVITE_CORRECTION
                ),
                need=UserNeed.DEEP_REFLECTION,
                reason=(
                    "complex_technical_depth_requested"
                    if is_tech_q
                    else "explicit_deep_talk_requested"
                ),
                max_questions=1,
                memory_allowed=True,
            )

        # 8. Explicit listening-only request (Listening Before Advising — zero unsolicited solutions!)
        if _LISTEN_ONLY_RE.search(text):
            return _finalize(
                level=ConversationLevel.REFLECTIVE,
                length=ResponseLength.SHORT,
                interaction=InteractionStyle.LISTENING_ONLY,
                q_strategy=QuestionStrategy.SINGLE_OPEN,
                need=UserNeed.LISTEN_ONLY,
                reason="user_requested_listening_only",
                max_questions=1,
                memory_allowed=True,
            )

        # 9. Explicit direct solution / practical steps request
        if _DIRECT_SOLUTION_RE.search(text):
            return _finalize(
                level=ConversationLevel.CONVERSATIONAL if words < 20 else ConversationLevel.REFLECTIVE,
                length=ResponseLength.DEEP if words >= 35 else ResponseLength.MEDIUM,
                interaction=InteractionStyle.PRACTICAL_SOLUTION,
                q_strategy=QuestionStrategy.NONE if explicit_brief else QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.SEEK_SOLUTION,
                reason="user_requested_direct_solution",
                max_questions=0 if explicit_brief else 1,
                memory_allowed=True,
            )

        # 10. Simple factual or light opinion question (Level 0 Casual — direct concise answer)
        if _SIMPLE_FACTUAL_OR_OPINION_Q_RE.search(text) and words <= 24:
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.DIRECT,
                interaction=InteractionStyle.DIRECT_INFORMATIVE,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.DIRECT_INFO,
                reason="simple_direct_question",
                max_questions=0,
                memory_allowed=False,
            )

        # 11. Casual media / joke / light banter (even if it contains words like 'takut'/'sedih'!)
        if _CASUAL_MEDIA_OR_JOKE_RE.search(text) and words <= 18 and not _SUBSTANTIVE_REFLECTIVE_RE.search(text):
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.CASUAL_CHAT,
                reason="casual_banter_or_media",
                max_questions=1,
                memory_allowed=False,
            )

        # 12. Substantive reflective sharing (disappointment, conflict, personal dilemma) -> Level 2
        has_negated_emotion = bool(_NEGATED_EMOTION_RE.search(text))
        if _SUBSTANTIVE_REFLECTIVE_RE.search(text) and not has_negated_emotion:
            prior_need = _user_already_stated_listening_or_solution_in_history(sanitized_history)
            already_clarified = _assistant_already_asked_listen_vs_solve(sanitized_history)

            if prior_need == UserNeed.LISTEN_ONLY or (style.listening_first and prior_need is None):
                return _finalize(
                    level=ConversationLevel.REFLECTIVE,
                    length=ResponseLength.SHORT,
                    interaction=InteractionStyle.LISTENING_ONLY,
                    q_strategy=QuestionStrategy.MEANINGFUL_REFLECTIVE,
                    need=UserNeed.LISTEN_ONLY,
                    reason="reflective_sharing_with_listening_preference",
                    max_questions=1,
                    memory_allowed=True,
                )

            # Decide whether to explore reflectively or clarify listen-vs-solve
            q_strat = (
                QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE
                if (words >= 16 and not already_clarified and prior_need is None)
                else QuestionStrategy.MEANINGFUL_REFLECTIVE
            )
            return _finalize(
                level=ConversationLevel.REFLECTIVE,
                length=ResponseLength.SHORT if words <= 14 else ResponseLength.MEDIUM,
                interaction=InteractionStyle.EMPATHETIC_REFLECTIVE,
                q_strategy=q_strat,
                need=UserNeed.UNCLEAR_PROBLEM if q_strat == QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE else UserNeed.SHARE_STORY,
                reason="substantive_reflective_experience",
                max_questions=1,
                memory_allowed=True,
            )

        # 13. Short vague tiredness / emotion WITHOUT explanation (e.g., "Aku lagi capek banget hari ini.")
        # RULE: Do NOT escalate to heavy reflective analysis merely on a single emotion keyword!
        if _VAGUE_EMOTION_OR_TIRED_RE.search(text) and not has_negated_emotion:
            if words <= 12 and not _prior_history_was_reflective_or_deep(sanitized_history):
                return _finalize(
                    level=ConversationLevel.CONVERSATIONAL,
                    length=ResponseLength.SHORT,
                    interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
                    q_strategy=QuestionStrategy.SINGLE_OPEN,
                    need=UserNeed.SHARE_STORY,
                    reason="brief_unexplained_fatigue_or_emotion_ask_dont_assume",
                    max_questions=1,
                    memory_allowed=True,
                )
            # Longer emotional sharing or ongoing reflective thread -> Level 2 Reflective
            return _finalize(
                level=ConversationLevel.REFLECTIVE,
                length=ResponseLength.SHORT if words <= 20 else ResponseLength.MEDIUM,
                interaction=InteractionStyle.EMPATHETIC_REFLECTIVE,
                q_strategy=QuestionStrategy.MEANINGFUL_REFLECTIVE,
                need=UserNeed.SHARE_STORY,
                reason="contextual_emotional_continuation",
                max_questions=1,
                memory_allowed=True,
            )

        # 14. Daily activity sharing ("Hari ini aku lumayan sibuk di kampus.") -> Level 1 Conversational
        if _DAILY_ACTIVITY_RE.search(text):
            return _finalize(
                level=ConversationLevel.CONVERSATIONAL,
                length=ResponseLength.SHORT,
                interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
                q_strategy=QuestionStrategy.SINGLE_OPEN,
                need=UserNeed.SHARE_STORY,
                reason="daily_activity_update",
                max_questions=1,
                memory_allowed=True,
            )

        # 15. Short casual remark ("Wkwk baru bangun siang nih.", "Oke sip") -> Level 0 Casual
        # IMPORTANT: Do NOT disable memory retrieval if the short remark references a known person or ongoing story!
        if words <= 9 and not has_longitudinal_ref and (
            _CASUAL_SHORT_RE.match(text)
            or (not _prior_history_was_reflective_or_deep(sanitized_history) and "?" not in text)
        ):
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.CASUAL_CHAT,
                reason="short_casual_message",
                max_questions=1,
                memory_allowed=False,
            )

        # 16. Fallback when uncertain: simple, warm, non-assuming conversational default (Level 1)
        return _finalize(
            level=ConversationLevel.CONVERSATIONAL,
            length=ResponseLength.SHORT,
            interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
            q_strategy=QuestionStrategy.SINGLE_OPEN,
            need=UserNeed.SHARE_STORY,
            reason="uncertain_default_simple_non_assuming",
            max_questions=1,
            memory_allowed=True,
        )
