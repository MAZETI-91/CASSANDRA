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

from core.person_names import mentions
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


class ResponseScope(str, Enum):
    """Per-turn response need classification combined with ConversationLevel (M5.7.5)."""

    DIRECT_FACT = "DIRECT_FACT"
    SIMPLE_SOCIAL = "SIMPLE_SOCIAL"
    MULTI_FACT = "MULTI_FACT"
    BROAD_RECALL = "BROAD_RECALL"
    EXPLANATION = "EXPLANATION"
    ANALYSIS = "ANALYSIS"
    REFLECTIVE = "REFLECTIVE"
    ACTION_PLANNING = "ACTION_PLANNING"


@dataclass(frozen=True)
class ResponseBudget:
    """Soft adaptive response-length & question budget guidance (never a rigid template)."""

    target_sentences: str
    max_words_guide: Optional[int]
    min_words_guide: int
    max_new_tokens: int
    question_budget: int
    summary: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "target_sentences": self.target_sentences,
            "max_words_guide": self.max_words_guide,
            "min_words_guide": self.min_words_guide,
            "max_new_tokens": self.max_new_tokens,
            "question_budget": self.question_budget,
            "summary": self.summary,
        }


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
    response_scope: ResponseScope = ResponseScope.SIMPLE_SOCIAL
    explicit_user_override: Optional[str] = None
    response_budget: Optional[ResponseBudget] = None


# --- Conservative Indonesian + English signal regexes ---

_GREETING_ONLY_RE = re.compile(
    r"^\s*(?:hai|halo|hello|hi|hey|hei|pagi|selamat\s+(?:pagi|siang|sore|malam)"
    r"|assalamualaikum|p|permisi|tes|test)(?:\s+(?:cassandra|cas|candra|kamu|kak|bro|sob|dong|nih|ya|juga))*"
    r"(?:\s*,?\s*(?:apa\s+kabar|gimana\s+kabar(?:mu)?|lagi\s+apa|lagi\s+ngapain))?\s*[!?.~]*\s*$",
    re.IGNORECASE,
)

_GRATITUDE_OR_CLOSING_RE = re.compile(
    r"^\s*(?:(?:terima\s+kasih|makasih|makasi|trims|thanks|thank\s+you|thx)"
    r"|(?:oke+|ok|sip|siap|baik|paham|mengerti|mantap|keren|noted|got\s+it|udah\s+(?:jelas|paham|cukup))"
    r"|(?:selamat\s+tidur|good\s+night|met\s+tidur|sampai\s+jumpa|dadah|bye+))"
    r"(?:[\s,!.]*(?:oke+|ok|sip|siap|baik|paham|mengerti|mantap|keren|noted|terima\s+kasih|makasih|makasi|thanks|thx"
    r"|banyak|banget|sekali|ya|yah|cassandra|cas|candra|deh|nih|dong|kak|bro|juga"
    r"|atas\s+bantuan(?:nya|mu)?|sudah\s+membantu|untuk\s+(?:penjelasan|info|informasi|jawaban)(?:nya)?))*[\s!?.~]*$",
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
    r"\b(?:secara\s+singkat|singkat\s*(?:aja|saja|dong)|ringkas\s*(?:aja|saja|dong)"
    r"|jawab(?:nya)?\s+(?:dengan\s+|secara\s+)?(?:singkat|ringkas|pendek)(?:\s+(?:aja|saja|dong))?"
    r"|langsung\s+ke\s+inti(?:nya)?|to\s+the\s+point|in\s+short|briefly|keep\s+it\s+(?:short|brief))\b",
    re.IGNORECASE,
)

_DETAILED_OVERRIDE_RE = re.compile(
    r"\b(?:jelas(?:in|kan)\s+(?:dengan\s+|secara\s+)?(?:lebih\s+)?(?:detail|rinci|lengkap|mendalam|panjang)"
    r"|(?:bahas|urai(?:in|kan)|jawab|cerita(?:in|kan))\s+(?:dengan\s+|secara\s+)?(?:lebih\s+)?(?:detail|rinci|lengkap|mendalam)"
    r"|lebih\s+(?:detail|rinci|lengkap|mendalam)(?:\s+(?:dong|ya|lagi))?"
    r"|secara\s+(?:detail|rinci|lengkap)|panjang\s+lebar"
    r"|explain\s+(?:in\s+)?(?:more\s+)?detail|more\s+detail(?:ed|s)?)\b",
    re.IGNORECASE,
)

_EXPLANATORY_PERSONA_RE = re.compile(
    r"\b(?:(?:coba\s+|tolong\s+)?jelas(?:in|kan)\s+(?:seperti|kayak|layaknya|ala)\s+"
    r"(?P<persona>dosen|guru|mentor|tutor|senior|praktisi|teman|anak\s+kecil|pemula)"
    r"|explain\s+like\s+(?:a\s+)?(?P<persona2>professor|teacher|mentor|i'?m\s+five))\b",
    re.IGNORECASE,
)

_BROAD_RECALL_OVERRIDE_RE = re.compile(
    r"\b(?:(?:coba\s+|tolong\s+)?(?:rangkum|ringkas|sebut(?:in|kan)|cerita(?:in|kan))\s+"
    r"(?:semua(?:nya)?(?:\s+yang\s+kamu\s+(?:ingat|tahu|tau|simpan))?"
    r"|seluruh\s+(?:info|informasi|fakta|memori))"
    r"|summarize\s+everything)\b",
    re.IGNORECASE,
)

_ANALYSIS_REQUEST_RE = re.compile(
    r"\b(?:(?:bantu|coba|tolong)\s+(?:aku\s+|saya\s+)?(?:analisis|analisa|menganalisis|bedah|evaluasi)"
    r"|(?:analisis|analisa|menganalisis)\s+(?:bagaimana|gimana|cara|strategi|kelebihan|kekurangan|pro\s+dan\s+kontra|trade[\s-]?off|kenapa|mengapa|dampak|opsi|pilihan|manajemen)"
    r"|bandingkan\s+(?:pro\s+dan\s+kontra|kelebihan\s+dan\s+kekurangan|opsi|pilihan)"
    r"|help\s+me\s+analy[sz]e)\b",
    re.IGNORECASE,
)

_ACTION_PLANNING_RE = re.compile(
    r"\b(?:(?:buat(?:in|kan)?|susun(?:kan)?|bikin(?:in|kan)?)\s+(?:aku\s+|saya\s+)?(?:rencana|jadwal|strategi|langkah|prioritas|roadmap)"
    r"|bantu\s+(?:aku\s+|saya\s+)?(?:mengatur|atur|ngatur|menyusun|merencanakan)\s+(?:waktu|jadwal|prioritas|kuliah|magang|kerja|tugas|rencana)"
    r"|langkah\s+(?:konkret|praktis|strategis)\s+(?:untuk|buat))\b",
    re.IGNORECASE,
)

_MULTI_FACT_RE = re.compile(
    r"\b(?:(?:coba\s+|tolong\s+)?(?:rangkum|ringkas|sebut(?:in|kan))\s+"
    r"(?:pendidikan|kuliah|akademik|magang|pengalaman|profil)\s+(?:dan|serta)\s+"
    r"(?:magang|pengalaman|pendidikan|kuliah|aktivitas|pekerjaan)(?:ku|mu|nya)?"
    r"|apa\s+saja\s+(?:kesibukan|kegiatan|aktivitas)(?:\s+kuliah)?(?:ku|mu|nya)?"
    r"|perbedaan\s+(?:kegiatan|kuliah|akademik|jurusan|prodi|aktivitas))\b",
    re.IGNORECASE,
)

_DIRECT_FACT_PERSONAL_RE = re.compile(
    r"\b(?:(?:aku|saya|gue|[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,20})\s+(?:sekarang\s+)?(?:kuliah|sekolah|kerja|magang)\s+di\s*mana"
    r"|(?:aku|saya|gue|[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,20})\s+(?:sekarang\s+)?semester\s+berapa"
    r"|semester\s+berapa|kuliah\s+di\s*mana|magang\s+di\s*mana"
    r"|(?:program\s+)?magang(?:ku|mu|nya)?\s+(?:apa|di\s*mana)"
    r"|(?:apa\s+)?peran(?:ku|mu|nya)?\s+di\b"
    r"|(?:ambil\s+|mengambil\s+)?(?:jurusan|prodi|program\s+studi)(?:ku|mu|nya|\s+\S+)?\s+apa"
    r"|apa\s+(?:jurusan|prodi|program\s+studi|hobi|pekerjaan|profesi)(?:ku|mu|nya|\s+\S+)"
    r"|(?:hobi|pekerjaan|profesi|kampus|universitas|univ|institusi|domisili|asal)(?:ku|mu|nya)\s+(?:apa|di\s*mana)"
    r"|apa\s+hubungan\s+\S+\s+(?:dengan|sama)"
    r"|siapa\s+(?:nama\s+)?(?:pacar|pasangan)(?:ku|mu|nya|\s+\S+)?"
    r"|pernah\s+(?:ngobrol|bicara|ketemu)\s+(?:dengan|sama)\s+\S+"
    r"|\bkenal\s+kamu\s+juga\b"
    r"|(?:kamu\s+)?(?:tahu|tau|kenal)\s+keluarga(?:ku|saya)"
    r"|nama\s+(?:lengkap|panjang|resmi|panggilan)(?:ku|mu|nya|\s+\S+)"
    r"|(?:siapa|apa|sebut(?:in|kan)?)\s+(?:siapa\s+|apa\s+)?nama(?:ku|mu|nya|\s+(?:saya|aku|(?:lengkap|panjang|resmi|panggilan)(?:ku|mu|nya|\s+\S+)?))"
    r"|(?:berapa|kapan|apa|sebut(?:in|kan)?)\s+(?:tanggal|tgl\.?)\s+lahir(?:ku|mu|nya|\s+\S+)"
    r"|(?:tanggal|tgl\.?)\s+lahir(?:ku|mu|nya|\s+\S+)\s+(?:berapa|kapan|apa)"
    r"|kapan\s+(?:aku|saya|[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,20})\s+lahir"
    r"|(?:berapa\s+(?:umur|usia)(?:ku|mu|nya|\s+\S+)|(?:umur|usia)(?:ku|mu|nya|\s+\S+)(?:\s+sekarang)?\s+berapa)"
    r"|(?:kapan\s+(?:ulang\s*tahun|ultah)(?:ku|mu|nya|\s+\S+)|(?:ulang\s*tahun|ultah)(?:ku|mu|nya|\s+\S+)\s+kapan))\b",
    re.IGNORECASE,
)

_SIMPLE_SOCIAL_PERSON_CHECK_RE = re.compile(
    r"^\s*(?:eh\s*,?\s*)?(?:kamu\s+)?(?:masih\s+)?(?:tahu|tau|kenal|ingat|inget)\s+"
    r"(?:sama\s+|dengan\s+)?(?P<target>aku|saya|gue|pacarku|pasanganku|[A-Za-zÀ-ÖØ-öø-ÿ'\-]{2,25})"
    r"(?:\s+(?:nggak|gak|ga|tidak|kan|ya|juga))?\s*[?!.]*\s*$",
    re.IGNORECASE,
)

_PERSON_STORY_OR_SUMMARY_RE = re.compile(
    r"\b(?:cerita(?:in|kan)\s+(?:semua\s+)?(?:yang\s+kamu\s+ingat\s+)?tentang"
    r"|apa\s+(?:saja\s+)?yang\s+(?:kamu\s+)?(?:tahu|tau|ingat)\s+tentang"
    r"|apa\s+(?:saja\s+)?yang\s+pernah\s+(?:aku|saya|gue)\s+(?:cerita(?:kan|in)?|sampaikan|bilang)\s+(?:tentang|soal)"
    r"|rangkum\s+.*tentang)\b",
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
    r"\b(?:dia|orang\s+itu|si\s+dia|doi|mantan(?:ku)?|pacar(?:ku)?|pasangan(?:ku)?|teman(?:ku)?|keluarga(?:ku)?|orang\s*tua(?:ku)?|ortu(?:ku)?|ibu(?:ku)?|ayah(?:ku)?|kakak(?:ku)?|adik(?:ku)?"
    r"|rekan\s+kerja|kemarin|minggu\s+lalu|cerita(?:ku|in|kan|\s+kemarin)?|chat\s+aku|nelpon|ketemu"
    r"|baikan|putus|debat|alamat(?:\s+rumah)?(?:ku)?"
    r"|kenal\s+(?:aku|saya|gue|kamu)|tahu\s+(?:aku|saya|keluarga)|tau\s+(?:aku|saya|keluarga)|pernah\s+(?:ngobrol|bicara|ketemu)"
    r"|ingat\s+tentang|tahu\s+tentang|tau\s+tentang|tentang\s+(?:aku|saya|diriku|ku)"
    r"|(?:kuliah|akademik|kegiatan|aktivitas|magang|jurusan|prodi|semester|kampus|pekerjaan|hobi|kesibukan|nama|lengkap|panjang|panggilan|lahir|ultah|umur|usia)ku)\b",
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
    return _detect_history_depth(history) in (
        ConversationLevel.REFLECTIVE,
        ConversationLevel.DEEP_TALK,
    )


def _detect_history_depth(
    history: Optional[Sequence[dict[str, str]]],
) -> ConversationLevel:
    """Detect the ongoing conversation depth from recent user turns (stops at topic shifts)."""
    if not history:
        return ConversationLevel.CASUAL
    recent_user = [
        str(m.get("content", "")).strip()
        for m in history[-8:]
        if isinstance(m, dict) and str(m.get("role", "")).lower() == "user" and str(m.get("content", "")).strip()
    ]
    if not recent_user:
        return ConversationLevel.CASUAL

    # Scan newest -> oldest; an explicit topic shift resets prior deep/reflective depth
    best = ConversationLevel.CASUAL
    for txt in reversed(recent_user[-4:]):
        if _TOPIC_SHIFT_RE.search(txt) and not _DEEP_TALK_EXPLICIT_RE.search(txt):
            break
        w_cnt = _word_count(txt)
        if (
            _DEEP_TALK_EXPLICIT_RE.search(txt)
            or (_COMPLEX_TECHNICAL_RE.search(txt) and w_cnt >= 18)
            or _ANALYSIS_REQUEST_RE.search(txt)
        ):
            return ConversationLevel.DEEP_TALK
        if _SUBSTANTIVE_REFLECTIVE_RE.search(txt) or _LISTEN_ONLY_RE.search(txt):
            if best.numeric < ConversationLevel.REFLECTIVE.numeric:
                best = ConversationLevel.REFLECTIVE
        elif not _GREETING_ONLY_RE.match(txt) and not _CASUAL_SHORT_RE.match(txt):
            if best.numeric < ConversationLevel.CONVERSATIONAL.numeric:
                best = ConversationLevel.CONVERSATIONAL
    return best


def detect_explicit_user_override(
    text: str,
    style: Any = None,
) -> Optional[str]:
    """Detect an explicit current-turn override (highest priority over automatic sizing)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    if _LISTEN_ONLY_RE.search(cleaned):
        return "listen_only"
    persona_m = _EXPLANATORY_PERSONA_RE.search(cleaned)
    if persona_m is not None:
        persona = (persona_m.group("persona") or persona_m.group("persona2") or "educator").strip().lower()
        persona = re.sub(r"\s+", "_", persona)
        return f"explanatory_persona:{persona}"
    asks_detail_now = bool(style is not None and getattr(style, "asks_length_now", False) and getattr(style, "length", None) == DETAILED)
    asks_brief_now = bool(style is not None and getattr(style, "asks_length_now", False) and getattr(style, "length", None) == BRIEF)
    if asks_brief_now or (_BRIEF_OVERRIDE_RE.search(cleaned) and not asks_detail_now and not _DETAILED_OVERRIDE_RE.search(cleaned)):
        return "concise"
    if _BROAD_RECALL_OVERRIDE_RE.search(cleaned):
        return "broad_recall"
    if asks_detail_now or _DETAILED_OVERRIDE_RE.search(cleaned):
        return "detailed"
    return None


def compute_response_budget(
    *,
    level: ConversationLevel,
    scope: ResponseScope,
    response_length: ResponseLength,
    max_questions: int,
    default_max_tokens: int,
    deep_max_tokens: int,
    explicit_override: Optional[str] = None,
) -> ResponseBudget:
    """Compute soft adaptive response budget guidance (not a rigid template or forced target)."""
    q_budget = max(0, int(max_questions))

    if explicit_override == "concise":
        tok = 88 if response_length == ResponseLength.VERY_SHORT else 104
        return ResponseBudget(
            target_sentences="1 kalimat",
            max_words_guide=25,
            min_words_guide=0,
            max_new_tokens=tok,
            question_budget=0,
            summary=f"1 kalimat (<=25 kata, ~{tok} tok, max_q=0, override=concise)",
        )

    if explicit_override == "detailed" or (explicit_override and explicit_override.startswith("explanatory_persona")):
        tok = deep_max_tokens
        return ResponseBudget(
            target_sentences="terstruktur & komprehensif",
            max_words_guide=None,
            min_words_guide=60,
            max_new_tokens=tok,
            question_budget=q_budget,
            summary=f"terstruktur & komprehensif (fleksibel, ~{tok} tok, max_q={q_budget}, override={explicit_override})",
        )

    if scope == ResponseScope.DIRECT_FACT:
        tok = 104
        return ResponseBudget(
            target_sentences="1 kalimat",
            max_words_guide=25,
            min_words_guide=0,
            max_new_tokens=tok,
            question_budget=0,
            summary=f"1 kalimat (<=25 kata, ~{tok} tok, max_q=0)",
        )

    if scope == ResponseScope.SIMPLE_SOCIAL:
        if level == ConversationLevel.CASUAL or response_length == ResponseLength.VERY_SHORT:
            tok = 88
            return ResponseBudget(
                target_sentences="1 kalimat",
                max_words_guide=25,
                min_words_guide=0,
                max_new_tokens=tok,
                question_budget=q_budget,
                summary=f"1 kalimat (<=25 kata, ~{tok} tok, max_q={q_budget})",
            )
        tok = 140
        return ResponseBudget(
            target_sentences="1–3 kalimat",
            max_words_guide=60,
            min_words_guide=0,
            max_new_tokens=tok,
            question_budget=q_budget,
            summary=f"1–3 kalimat (<=60 kata, ~{tok} tok, max_q={q_budget})",
        )

    if scope in (ResponseScope.MULTI_FACT, ResponseScope.BROAD_RECALL):
        is_deep = response_length == ResponseLength.DEEP or level == ConversationLevel.DEEP_TALK or explicit_override == "broad_recall"
        tok = deep_max_tokens if is_deep else max(default_max_tokens, 260)
        return ResponseBudget(
            target_sentences="terkelompok & rapi (2–6 kalimat / poin)",
            max_words_guide=None if is_deep else 160,
            min_words_guide=25,
            max_new_tokens=tok,
            question_budget=q_budget,
            summary=f"terkelompok & rapi ({'fleksibel' if is_deep else '<=160 kata'}, ~{tok} tok, max_q={q_budget})",
        )

    if scope == ResponseScope.REFLECTIVE:
        if response_length == ResponseLength.DEEP or level == ConversationLevel.DEEP_TALK:
            tok = deep_max_tokens
            return ResponseBudget(
                target_sentences="2–3 paragraf pendek / multi-sudut pandang",
                max_words_guide=None,
                min_words_guide=60,
                max_new_tokens=tok,
                question_budget=q_budget,
                summary=f"mendalam & fleksibel (~{tok} tok, max_q={q_budget})",
            )
        if response_length == ResponseLength.SHORT:
            tok = 150
            return ResponseBudget(
                target_sentences="1–2 paragraf pendek (2–4 kalimat)",
                max_words_guide=80,
                min_words_guide=25,
                max_new_tokens=tok,
                question_budget=q_budget,
                summary=f"1–2 paragraf pendek (25–80 kata, ~{tok} tok, max_q={q_budget})",
            )
        tok = min(default_max_tokens, 240)
        return ResponseBudget(
            target_sentences="1–3 paragraf pendek",
            max_words_guide=120,
            min_words_guide=40,
            max_new_tokens=tok,
            question_budget=q_budget,
            summary=f"1–3 paragraf pendek (40–120 kata, ~{tok} tok, max_q={q_budget})",
        )

    if scope in (ResponseScope.ANALYSIS, ResponseScope.ACTION_PLANNING, ResponseScope.EXPLANATION):
        if response_length == ResponseLength.DEEP:
            tok = deep_max_tokens
            return ResponseBudget(
                target_sentences="terstruktur & komprehensif sesuai kompleksitas",
                max_words_guide=None,
                min_words_guide=60,
                max_new_tokens=tok,
                question_budget=q_budget,
                summary=f"komprehensif & fleksibel (~{tok} tok, max_q={q_budget})",
            )
        tok = min(default_max_tokens, 256)
        return ResponseBudget(
            target_sentences="1–3 paragraf pendek / poin praktis",
            max_words_guide=150,
            min_words_guide=35,
            max_new_tokens=tok,
            question_budget=q_budget,
            summary=f"terstruktur sedang (<=150 kata, ~{tok} tok, max_q={q_budget})",
        )

    # Default CONVERSATIONAL budget
    tok = 144
    return ResponseBudget(
        target_sentences="1–3 kalimat",
        max_words_guide=60,
        min_words_guide=0,
        max_new_tokens=tok,
        question_budget=q_budget,
        summary=f"1–3 kalimat (<=60 kata, ~{tok} tok, max_q={q_budget})",
    )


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
    response_scope: ResponseScope = ResponseScope.SIMPLE_SOCIAL,
    response_budget: Optional[ResponseBudget] = None,
    explicit_user_override: Optional[str] = None,
) -> str:
    """Build a compact, concrete per-turn directive card for Qwen3.5."""
    level_labels = {
        ConversationLevel.CASUAL: "LEVEL 0 — CASUAL (ringan & santai)",
        ConversationLevel.CONVERSATIONAL: "LEVEL 1 — CONVERSATIONAL (mengenal bertahap & hangat)",
        ConversationLevel.REFLECTIVE: "LEVEL 2 — REFLECTIVE (empatik & mendengarkan dulu)",
        ConversationLevel.DEEP_TALK: (
            "LEVEL 3 — PENJELASAN/ANALISIS MENDALAM (terstruktur, konkret, langsung ke pokok)"
            if interaction_style == InteractionStyle.PRACTICAL_SOLUTION
            else "LEVEL 3 — DEEP TALK (mendalam, multi-sisi, tetap membumi)"
        ),
    }
    length_rules = {
        ResponseLength.VERY_SHORT: "Sangat singkat: 1 kalimat alami (<=25 kata), jangan rangkum profil/paragraf panjang.",
        ResponseLength.DIRECT: "Langsung ke inti dalam 1 kalimat padat (<=25 kata; maks 2–3 kalimat bila perlu penjelasan), tanpa fakta tambahan.",
        ResponseLength.SHORT: "Ringkas: 1–3 kalimat hangat (<=60 kata), fokus pada pesan pengguna.",
        ResponseLength.MEDIUM: "Sedang: 2–4 kalimat atau 1–3 paragraf pendek (40–120 kata) / poin rapi sesuai kebutuhan.",
        ResponseLength.DEEP: "Komprehensif & terstruktur (sekitar 150–240 kata, tuntas tanpa terpotong), hubungkan konteks relevan dan langkah konkret bila perlu.",
    }
    style_rules = {
        InteractionStyle.CASUAL_WARM: "Ramah dan santai sesuai isi pesan tanpa analisis panjang atau nada kaku.",
        InteractionStyle.DIRECT_INFORMATIVE: "Jawab langsung, akurat, dan ringkas tanpa basa-basi emosional.",
        InteractionStyle.CURIOUS_CONVERSATIONAL: "Tanggapi hangat HANYA hal yang disebut pengguna; jangan menebak hal yang belum disebut.",
        InteractionStyle.LISTENING_ONLY: (
            "Pengguna HANYA ingin didengarkan. Tanggapi tenang & hangat; "
            "DILARANG memberi solusi, tips, saran, atau menebak penyebab."
        ),
        InteractionStyle.EMPATHETIC_REFLECTIVE: (
            "Akui perasaan pengguna secara tulus (1–3 paragraf pendek). Utamakan mendengarkan dulu; "
            "JANGAN terburu-buru memberi solusi/nasihat atau asumsi."
        ),
        InteractionStyle.PRACTICAL_SOLUTION: (
            "Berikan penjelasan/analisis atau langkah praktis yang terstruktur, jelas, dan konkret "
            "tanpa basa-basi emosional atau metafora puitis."
        ),
        InteractionStyle.DEEP_COLLABORATIVE: (
            "Bahas pengalaman/dilema dari beberapa sudut pandang secara membumi; beri ruang pengguna "
            "mengoreksi sudut pandangmu; hindari diagnosis/konseling formal."
        ),
        InteractionStyle.RESPECT_BOUNDARY: (
            "Pengguna menolak membahas topik itu. Balas santai dalam 1 kalimat bahwa tidak apa-apa, tanpa bertanya alasan."
        ),
        InteractionStyle.OPEN_CORRECTION: (
            "Pengguna meluruskan kesalahpahaman. Akui ramah & singkat (tanpa membantah/ulang 'Halo'), tanggapi fakta benarnya."
        ),
    }
    question_rules = {
        QuestionStrategy.NONE: (
            "Gunakan 0 pertanyaan; akhiri dengan tenang dan alami tanpa pertanyaan balik "
            "atau penutup basa-basi seperti 'Ada lagi yang bisa aku bantu?'."
        ),
        QuestionStrategy.LIGHT_OPEN: (
            "Jangan tambahkan pertanyaan penutup jika jawaban sudah tuntas; "
            "maks 1 pertanyaan ringan HANYA jika konteks benar-benar mengundang lanjutan, tanpa penutup generik."
        ),
        QuestionStrategy.SINGLE_OPEN: "Maksimal 1 pertanyaan terbuka relevan; hindari penutup generik.",
        QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE: (
            "Tutup dengan 1 pertanyaan natural: ingin cerita dulu atau cari jalan keluar bareng."
        ),
        QuestionStrategy.MEANINGFUL_REFLECTIVE: "Maksimal 1 pertanyaan reflektif bermakna jika diperlukan.",
        QuestionStrategy.DEEP_INVITE_CORRECTION: "Maksimal 1 pertanyaan eksploratif agar pengguna bisa memilih fokus/mengoreksi.",
    }

    budget_part = f" ({response_budget.target_sentences})" if response_budget is not None else ""
    lines = [
        "PANDUAN TURN INI (terapkan alami, jangan disebut ke pengguna):",
        f"- Level & Scope: {level_labels[level]} | {response_scope.value}{budget_part}",
        f"- Panjang: {length_rules[response_length]}",
        f"- Gaya: {style_rules[interaction_style]}",
        f"- Pertanyaan (maks {max_questions}): {question_rules[question_strategy]}",
    ]
    if explicit_user_override:
        if explicit_user_override == "concise":
            lines.append(
                "- OVERRIDE EKSPLISIT PENGGUNA (SINGKAT): Pengguna secara eksplisit meminta jawaban singkat. "
                "Prioritaskan jawaban sangat ringkas (1 kalimat, maksimal ~25 kata), langsung ke inti, tanpa elaborasi tambahan."
            )
        elif explicit_user_override == "detailed":
            lines.append(
                "- OVERRIDE EKSPLISIT PENGGUNA (DETAIL): Pengguna secara eksplisit meminta penjelasan lebih detail. "
                "Berikan uraian yang lengkap, terstruktur, dan jelas mengikuti konteks percakapan."
            )
        elif explicit_user_override.startswith("explanatory_persona:"):
            persona_lbl = explicit_user_override.split(":", 1)[1].replace("_", " ")
            lines.append(
                f"- OVERRIDE EKSPLISIT PENGGUNA (GAYA PENJELASAN): Jelaskan materi secara edukatif, runtut, "
                f"dan mudah dipahami dengan gaya seperti {persona_lbl} secara natural."
            )
        elif explicit_user_override == "listen_only":
            lines.append(
                "- OVERRIDE EKSPLISIT PENGGUNA (DENGARKAN DULU): Pengguna secara eksplisit hanya ingin didengarkan. "
                "DILARANG memberi solusi, saran, atau langkah perbaikan."
            )
        elif explicit_user_override == "broad_recall":
            lines.append(
                "- OVERRIDE EKSPLISIT PENGGUNA (RANGKUM SEMUA): Rangkum seluruh informasi relevan yang tersimpan "
                "secara terstruktur dan mudah dibaca, hanya dari fakta terverifikasi."
            )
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

    @property
    def default_max_new_tokens(self) -> int:
        return self._default_max_new_tokens

    @property
    def deep_max_new_tokens(self) -> int:
        return self._deep_max_new_tokens

    def _token_budget_for_length(self, length: ResponseLength) -> int:
        budgets = {
            ResponseLength.VERY_SHORT: 88,
            ResponseLength.DIRECT: 108,
            ResponseLength.SHORT: 144,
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
        history_depth = _detect_history_depth(sanitized_history)

        raw_prefs = {str(k).lower(): str(v) for k, v in (user_preferences or {}).items()}
        style = resolve_turn_style(text, sanitized_history, raw_prefs)
        preferred_name = raw_prefs.get("_preferred_name", "").strip() or None
        known_names_raw = raw_prefs.get("_known_person_names", "").strip()
        known_person_names = [n.strip() for n in known_names_raw.split("|") if len(n.strip()) >= 2]
        mentions_known_person = any(mentions(text, nm) for nm in known_person_names)
        has_longitudinal_ref = mentions_known_person or bool(_LONGITUDINAL_REF_RE.search(text))
        # "aku/kamu" only exists in Indonesian
        pronoun_guidance = "" if style.language else _resolve_turn_pronoun_guidance(
            text,
            explicit_style=style.pronoun_style,
            preferred_name=preferred_name,
            register=style.register,
        )

        explicit_override = detect_explicit_user_override(text, style)
        asks_brief_now = style.asks_length_now and style.length == BRIEF
        asks_detail_now = style.asks_length_now and style.length == DETAILED
        explicit_brief = explicit_override == "concise" or asks_brief_now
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
            scope: ResponseScope = ResponseScope.SIMPLE_SOCIAL,
            memory_allowed: bool = True,
            temperature_cap: Optional[float] = None,
        ) -> ConversationStrategy:
            eff_length = length
            eff_scope = scope
            eff_interaction = interaction
            eff_need = need
            eff_q_strategy = q_strategy
            eff_max_q = max_questions
            eff_memory_allowed = memory_allowed

            if not may_ask:
                eff_q_strategy, eff_max_q = QuestionStrategy.NONE, 0
            wants_explanation = eff_need in (UserNeed.DIRECT_INFO, UserNeed.SEEK_SOLUTION) or bool(
                _ASKS_EXPLANATION_RE.search(text)
            )

            # 1. Explicit current-turn user override ALWAYS has higher priority than automatic sizing (M5.7.5 Section 5)
            if explicit_override == "concise":
                eff_length = (
                    ResponseLength.DIRECT
                    if eff_scope == ResponseScope.DIRECT_FACT
                    else ResponseLength.VERY_SHORT
                )
                eff_q_strategy = QuestionStrategy.NONE
                eff_max_q = 0
            elif explicit_override == "listen_only":
                eff_scope = ResponseScope.REFLECTIVE
                eff_interaction = InteractionStyle.LISTENING_ONLY
                eff_need = UserNeed.LISTEN_ONLY
                if eff_length in (ResponseLength.VERY_SHORT, ResponseLength.DIRECT):
                    eff_length = ResponseLength.SHORT
            elif explicit_override and explicit_override.startswith("explanatory_persona:"):
                eff_scope = ResponseScope.EXPLANATION
                eff_interaction = InteractionStyle.PRACTICAL_SOLUTION
                eff_length = ResponseLength.DEEP
                eff_memory_allowed = True
            elif explicit_override == "broad_recall":
                eff_scope = ResponseScope.BROAD_RECALL
                if eff_length in (ResponseLength.VERY_SHORT, ResponseLength.DIRECT, ResponseLength.SHORT):
                    eff_length = ResponseLength.MEDIUM
                eff_q_strategy = QuestionStrategy.NONE
                eff_max_q = 0
                eff_memory_allowed = True
            elif explicit_override == "detailed":
                if style.corrects_style:
                    eff_length = ResponseLength.MEDIUM
                else:
                    eff_length = ResponseLength.DEEP
                    if eff_scope in (ResponseScope.SIMPLE_SOCIAL, ResponseScope.DIRECT_FACT):
                        eff_scope = ResponseScope.EXPLANATION
                eff_memory_allowed = True
            else:
                # 2. Stored lasting style preferences (only when no explicit current-turn override)
                if style.length == BRIEF and level != ConversationLevel.DEEP_TALK:
                    if eff_length in (ResponseLength.MEDIUM, ResponseLength.DEEP):
                        eff_length = ResponseLength.SHORT
                elif asks_detail_now and (has_history or not style.corrects_style):
                    eff_length = ResponseLength.MEDIUM if style.corrects_style else ResponseLength.DEEP
                elif style.length == DETAILED and wants_explanation and eff_length != ResponseLength.DEEP:
                    eff_length = ResponseLength.MEDIUM

            # Question budget rules (M5.7.5 Section 8): DIRECT_FACT never forces a follow-up question
            if eff_scope == ResponseScope.DIRECT_FACT:
                eff_q_strategy = QuestionStrategy.NONE
                eff_max_q = 0

            budget = compute_response_budget(
                level=level,
                scope=eff_scope,
                response_length=eff_length,
                max_questions=eff_max_q,
                default_max_tokens=self._default_max_new_tokens,
                deep_max_tokens=self._deep_max_new_tokens,
                explicit_override=explicit_override,
            )
            tok_budget = budget.max_new_tokens
            block = _build_turn_instruction_block(
                level=level,
                response_length=eff_length,
                interaction_style=eff_interaction,
                question_strategy=eff_q_strategy,
                user_need=eff_need,
                max_questions=budget.question_budget,
                is_first_meeting=is_first_meeting,
                has_history=has_history,
                topic_shifted=topic_shifted,
                memory_contradiction_detected=memory_contradiction,
                pronoun_guidance=pronoun_guidance,
                person_guidance=style.guidance,
                response_scope=eff_scope,
                response_budget=budget,
                explicit_user_override=explicit_override,
            )
            temp_cap = (
                float(temperature_cap)
                if temperature_cap is not None
                else (0.60 if level == ConversationLevel.DEEP_TALK or eff_length == ResponseLength.DEEP else 0.50)
            )
            return ConversationStrategy(
                conversation_level=level,
                response_length=eff_length,
                interaction_style=eff_interaction,
                question_strategy=eff_q_strategy,
                reason=reason,
                user_need=eff_need,
                max_new_tokens=tok_budget,
                max_questions=budget.question_budget,
                is_first_meeting=is_first_meeting,
                topic_shifted=topic_shifted,
                memory_contradiction_detected=memory_contradiction,
                memory_relevance_allowed=eff_memory_allowed,
                temperature_cap=temp_cap,
                instruction_block=block,
                reply_language=style.language,
                response_scope=eff_scope,
                explicit_user_override=explicit_override,
                response_budget=budget,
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
                scope=ResponseScope.SIMPLE_SOCIAL,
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
                scope=ResponseScope.SIMPLE_SOCIAL,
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
                scope=ResponseScope.SIMPLE_SOCIAL,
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
                scope=ResponseScope.SIMPLE_SOCIAL,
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
                scope=ResponseScope.SIMPLE_SOCIAL,
                memory_allowed=False,
            )

        # 5b. Gratitude / brief closing / simple acknowledgment ("Terima kasih, Cassandra.", "Oke sip, paham.")
        # Warm, natural, brief reply WITHOUT appending robotic closing questions.
        if _GRATITUDE_OR_CLOSING_RE.match(text):
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.CASUAL_CHAT,
                reason="gratitude_or_closing_ack",
                max_questions=0,
                scope=ResponseScope.SIMPLE_SOCIAL,
                memory_allowed=False,
                temperature_cap=0.40,
            )

        # 6. First-time or direct self-introduction (Level 1 Conversational — warm, brief, NO assumptions)
        if _SELF_INTRO_RE.search(text) and words <= 30 and not _SUBSTANTIVE_REFLECTIVE_RE.search(text):
            return _finalize(
                level=ConversationLevel.CONVERSATIONAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.SHARE_STORY,
                reason="user_self_introduction",
                max_questions=1,
                scope=ResponseScope.SIMPLE_SOCIAL,
                memory_allowed=False,
            )

        # 7. Explicit listening-only request (Listening Before Advising — zero unsolicited solutions!)
        if _LISTEN_ONLY_RE.search(text):
            return _finalize(
                level=ConversationLevel.REFLECTIVE,
                length=ResponseLength.SHORT,
                interaction=InteractionStyle.LISTENING_ONLY,
                q_strategy=QuestionStrategy.SINGLE_OPEN,
                need=UserNeed.LISTEN_ONLY,
                reason="user_requested_listening_only",
                max_questions=1,
                scope=ResponseScope.REFLECTIVE,
                memory_allowed=True,
            )

        # 8. Explicit explanatory persona override ("Coba jelaskan seperti dosen...")
        if explicit_override and explicit_override.startswith("explanatory_persona:"):
            return _finalize(
                level=(
                    ConversationLevel.DEEP_TALK
                    if history_depth == ConversationLevel.DEEP_TALK or words >= 12
                    else ConversationLevel.CONVERSATIONAL
                ),
                length=ResponseLength.DEEP,
                interaction=InteractionStyle.PRACTICAL_SOLUTION,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.DIRECT_INFO,
                reason="explicit_explanatory_persona_requested",
                max_questions=0,
                scope=ResponseScope.EXPLANATION,
                memory_allowed=True,
            )

        # 9. Explicit deep talk or complex multi-faceted problem / design discussion (Level 3)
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
                    QuestionStrategy.NONE
                    if is_tech_q
                    else QuestionStrategy.DEEP_INVITE_CORRECTION
                ),
                need=UserNeed.DEEP_REFLECTION,
                reason=(
                    "complex_technical_depth_requested"
                    if is_tech_q
                    else "explicit_deep_talk_requested"
                ),
                max_questions=0 if is_tech_q else 1,
                scope=ResponseScope.ANALYSIS if is_tech_q else ResponseScope.REFLECTIVE,
                memory_allowed=True,
            )

        # 10. Explicit Analysis request (elevates scope even if ongoing chat is CASUAL: CASUAL + ANALYSIS -> DEEP!)
        if _ANALYSIS_REQUEST_RE.search(text):
            in_casual_chat = has_history and history_depth == ConversationLevel.CASUAL
            return _finalize(
                level=ConversationLevel.CASUAL if in_casual_chat else ConversationLevel.DEEP_TALK,
                length=ResponseLength.DEEP,
                interaction=InteractionStyle.PRACTICAL_SOLUTION,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.SEEK_SOLUTION,
                reason=(
                    "casual_depth_elevated_by_analysis_scope"
                    if in_casual_chat
                    else "comprehensive_analysis_requested"
                ),
                max_questions=0,
                scope=ResponseScope.ANALYSIS,
                memory_allowed=True,
            )

        # 11. Broad recall or Multi-fact memory query ("Coba rangkum pendidikan dan magangku.", "Rangkum semuanya")
        if _BROAD_RECALL_OVERRIDE_RE.search(text) or _PERSON_STORY_OR_SUMMARY_RE.search(text):
            active_lvl = (
                ConversationLevel.DEEP_TALK
                if history_depth == ConversationLevel.DEEP_TALK
                else ConversationLevel.CONVERSATIONAL
            )
            return _finalize(
                level=active_lvl,
                length=(
                    ResponseLength.DEEP
                    if active_lvl == ConversationLevel.DEEP_TALK
                    else ResponseLength.MEDIUM
                ),
                interaction=InteractionStyle.DIRECT_INFORMATIVE,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.DIRECT_INFO,
                reason="broad_memory_recall_requested",
                max_questions=0,
                scope=ResponseScope.BROAD_RECALL,
                memory_allowed=True,
                temperature_cap=0.40,
            )

        if _MULTI_FACT_RE.search(text):
            active_lvl = (
                ConversationLevel.DEEP_TALK
                if history_depth == ConversationLevel.DEEP_TALK
                else ConversationLevel.CONVERSATIONAL
            )
            return _finalize(
                level=active_lvl,
                length=ResponseLength.MEDIUM,
                interaction=InteractionStyle.DIRECT_INFORMATIVE,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.DIRECT_INFO,
                reason="multi_fact_summary_requested",
                max_questions=0,
                scope=ResponseScope.MULTI_FACT,
                memory_allowed=True,
                temperature_cap=0.40,
            )

        # 12. Direct personal / known-person single-fact lookup (DEEP_TALK + DIRECT_FACT stays concise!)
        if (
            _DIRECT_FACT_PERSONAL_RE.search(text)
            and words <= 22
            and not _ANALYSIS_REQUEST_RE.search(text)
        ):
            active_lvl = (
                ConversationLevel.DEEP_TALK
                if history_depth == ConversationLevel.DEEP_TALK
                else ConversationLevel.CASUAL
            )
            return _finalize(
                level=active_lvl,
                length=ResponseLength.DIRECT,
                interaction=InteractionStyle.DIRECT_INFORMATIVE,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.DIRECT_INFO,
                reason=(
                    "direct_fact_during_deep_talk_stays_concise"
                    if active_lvl == ConversationLevel.DEEP_TALK
                    else "direct_personal_fact_lookup"
                ),
                max_questions=0,
                scope=ResponseScope.DIRECT_FACT,
                memory_allowed=True,
                temperature_cap=0.35,
            )

        # 13. Lightweight social recognition check ("Kamu tahu Cici?", "Kamu kenal Cici?", "Kamu kenal aku?")
        if _SIMPLE_SOCIAL_PERSON_CHECK_RE.match(text):
            active_lvl = (
                ConversationLevel.DEEP_TALK
                if history_depth == ConversationLevel.DEEP_TALK
                else ConversationLevel.CASUAL
            )
            return _finalize(
                level=active_lvl,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.CASUAL_CHAT,
                reason="simple_social_recognition_check",
                max_questions=0,
                scope=ResponseScope.SIMPLE_SOCIAL,
                memory_allowed=True,
                temperature_cap=0.40,
            )

        # 14. Action planning / explicit direct solution / practical steps request
        if _ACTION_PLANNING_RE.search(text) or _DIRECT_SOLUTION_RE.search(text):
            is_action_plan = bool(_ACTION_PLANNING_RE.search(text))
            has_reflective_tone = bool(_SUBSTANTIVE_REFLECTIVE_RE.search(text))
            return _finalize(
                level=(
                    ConversationLevel.DEEP_TALK
                    if history_depth == ConversationLevel.DEEP_TALK
                    else (ConversationLevel.CONVERSATIONAL if words < 20 else ConversationLevel.REFLECTIVE)
                ),
                length=ResponseLength.DEEP if words >= 35 else ResponseLength.MEDIUM,
                interaction=InteractionStyle.PRACTICAL_SOLUTION,
                q_strategy=(
                    QuestionStrategy.MEANINGFUL_REFLECTIVE
                    if (has_reflective_tone and not explicit_brief)
                    else QuestionStrategy.NONE
                ),
                need=UserNeed.SEEK_SOLUTION,
                reason=(
                    "user_requested_action_planning"
                    if is_action_plan
                    else "user_requested_direct_solution"
                ),
                max_questions=1 if (has_reflective_tone and not explicit_brief) else 0,
                scope=ResponseScope.ACTION_PLANNING,
                memory_allowed=True,
            )

        # 15. Simple factual or light opinion question (Level 0 Casual — direct concise answer)
        # NEVER disable personal memory when the question references the user's own life or a known person!
        if _SIMPLE_FACTUAL_OR_OPINION_Q_RE.search(text) and words <= 24 and not has_longitudinal_ref:
            active_lvl = (
                ConversationLevel.DEEP_TALK
                if history_depth == ConversationLevel.DEEP_TALK
                else ConversationLevel.CASUAL
            )
            return _finalize(
                level=active_lvl,
                length=ResponseLength.DIRECT,
                interaction=InteractionStyle.DIRECT_INFORMATIVE,
                q_strategy=QuestionStrategy.NONE,
                need=UserNeed.DIRECT_INFO,
                reason=(
                    "simple_direct_question_during_deep_talk"
                    if active_lvl == ConversationLevel.DEEP_TALK
                    else "simple_direct_question"
                ),
                max_questions=0,
                scope=ResponseScope.DIRECT_FACT,
                memory_allowed=False,
            )

        # 16. Casual media / joke / light banter (even if it contains words like 'takut'/'sedih'!)
        if _CASUAL_MEDIA_OR_JOKE_RE.search(text) and words <= 18 and not _SUBSTANTIVE_REFLECTIVE_RE.search(text):
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.CASUAL_CHAT,
                reason="casual_banter_or_media",
                max_questions=1,
                scope=ResponseScope.SIMPLE_SOCIAL,
                memory_allowed=False,
            )

        # 17. Substantive reflective sharing (overwhelm, disappointment, conflict, personal dilemma) -> Level 2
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
                    scope=ResponseScope.REFLECTIVE,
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
                length=ResponseLength.MEDIUM,
                interaction=InteractionStyle.EMPATHETIC_REFLECTIVE,
                q_strategy=q_strat,
                need=UserNeed.UNCLEAR_PROBLEM if q_strat == QuestionStrategy.CLARIFY_LISTEN_OR_SOLVE else UserNeed.SHARE_STORY,
                reason="substantive_reflective_experience",
                max_questions=1,
                scope=ResponseScope.REFLECTIVE,
                memory_allowed=True,
            )

        # 18. Short vague tiredness / emotion WITHOUT explanation (e.g., "Aku lagi capek banget hari ini.")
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
                    scope=ResponseScope.SIMPLE_SOCIAL,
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
                scope=ResponseScope.REFLECTIVE,
                memory_allowed=True,
            )

        # 19. Explanatory question ("Jelasin cara kerja...", "Kenapa...", "Bagaimana...")
        if _ASKS_EXPLANATION_RE.search(text):
            active_lvl = (
                history_depth
                if history_depth in (ConversationLevel.DEEP_TALK, ConversationLevel.REFLECTIVE)
                else ConversationLevel.CONVERSATIONAL
            )
            keep_reflective_q = active_lvl == ConversationLevel.REFLECTIVE
            return _finalize(
                level=active_lvl,
                length=(
                    ResponseLength.DEEP
                    if active_lvl == ConversationLevel.DEEP_TALK
                    else ResponseLength.SHORT
                ),
                interaction=InteractionStyle.DIRECT_INFORMATIVE,
                q_strategy=QuestionStrategy.MEANINGFUL_REFLECTIVE if keep_reflective_q else QuestionStrategy.NONE,
                need=UserNeed.DIRECT_INFO,
                reason="explanation_requested",
                max_questions=1 if keep_reflective_q else 0,
                scope=ResponseScope.EXPLANATION,
                memory_allowed=True,
            )

        # 20. Daily activity sharing ("Hari ini aku lumayan sibuk di kampus.") -> Level 1 Conversational
        if _DAILY_ACTIVITY_RE.search(text):
            return _finalize(
                level=ConversationLevel.CONVERSATIONAL,
                length=ResponseLength.SHORT,
                interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
                q_strategy=QuestionStrategy.SINGLE_OPEN,
                need=UserNeed.SHARE_STORY,
                reason="daily_activity_update",
                max_questions=1,
                scope=ResponseScope.SIMPLE_SOCIAL,
                memory_allowed=True,
            )

        # 21. Short casual remark ("Wkwk baru bangun siang nih.", "Oke sip") -> Level 0 Casual
        if (
            words <= 9
            and not has_longitudinal_ref
            and explicit_override is None
            and (
                _CASUAL_SHORT_RE.match(text)
                or (not _prior_history_was_reflective_or_deep(sanitized_history) and "?" not in text)
            )
        ):
            return _finalize(
                level=ConversationLevel.CASUAL,
                length=ResponseLength.VERY_SHORT,
                interaction=InteractionStyle.CASUAL_WARM,
                q_strategy=QuestionStrategy.LIGHT_OPEN,
                need=UserNeed.CASUAL_CHAT,
                reason="short_casual_message",
                max_questions=1,
                scope=ResponseScope.SIMPLE_SOCIAL,
                memory_allowed=False,
            )

        # 22. Follow-up consistency: preserve ongoing DEEP_TALK or REFLECTIVE depth on non-shifted follow-ups
        if has_history and history_depth == ConversationLevel.DEEP_TALK:
            return _finalize(
                level=ConversationLevel.DEEP_TALK,
                length=ResponseLength.DEEP,
                interaction=InteractionStyle.DEEP_COLLABORATIVE,
                q_strategy=QuestionStrategy.DEEP_INVITE_CORRECTION,
                need=UserNeed.DEEP_REFLECTION,
                reason="followup_deep_talk_continuation",
                max_questions=1,
                scope=ResponseScope.ANALYSIS if explicit_override == "detailed" else ResponseScope.REFLECTIVE,
                memory_allowed=True,
            )
        if has_history and history_depth == ConversationLevel.REFLECTIVE:
            return _finalize(
                level=ConversationLevel.REFLECTIVE,
                length=ResponseLength.MEDIUM,
                interaction=InteractionStyle.EMPATHETIC_REFLECTIVE,
                q_strategy=QuestionStrategy.MEANINGFUL_REFLECTIVE,
                need=UserNeed.SHARE_STORY,
                reason="followup_reflective_continuation",
                max_questions=1,
                scope=ResponseScope.REFLECTIVE,
                memory_allowed=True,
            )

        # 23. Fallback when uncertain: simple, warm, non-assuming conversational default (Level 1)
        return _finalize(
            level=ConversationLevel.CONVERSATIONAL,
            length=ResponseLength.SHORT,
            interaction=InteractionStyle.CURIOUS_CONVERSATIONAL,
            q_strategy=QuestionStrategy.SINGLE_OPEN,
            need=UserNeed.SHARE_STORY,
            reason="uncertain_default_simple_non_assuming",
            max_questions=1,
            scope=ResponseScope.SIMPLE_SOCIAL,
            memory_allowed=True,
        )
