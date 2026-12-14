"""How each person likes to be talked to (M5.6).

One reader turns what somebody says about CASSANDRA's way of talking into style
statements. The memory extractor stores the lasting ones in that person's own memory
space, and the conversation depth controller applies all of them, so the same sentence
never means two things.

What counts, strongest first: the message being answered, the conversation so far,
stored preferences. Nothing is derived from a name, a relationship, or being the owner.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from enum import IntEnum
from typing import Any, Iterable, Mapping, Optional, Sequence

LENGTH = "preference.response_length"
STYLE = "preference.communication_style"
LANGUAGE = "preference.language"
PRONOUN = "preference.pronoun_style"
LISTENING = "preference.listening_first"
LIKED = "preference.liked_topics"
AVOIDED = "preference.avoid_topics"
CONTEXT_PREFIX = "preference.context"
HOBBIES = "profile.hobbies"

BRIEF, DETAILED = "singkat", "detail"
CASUAL, FORMAL = "santai", "formal"
LISTEN_FIRST = "Lebih nyaman didengarkan terlebih dahulu sebelum diberi saran"
ADVICE_FIRST = "Lebih suka langsung diberi saran"
_NO_TOPICS = "(tidak ada)"
_TOPIC_LABELS = {LIKED: "Topik yang disukai", AVOIDED: "Topik yang dihindari"}
_MAX_TOPICS = 12


class Scope(IntEnum):
    """How long a statement applies."""

    MESSAGE = 0
    CONVERSATION = 1
    LASTING = 2


@dataclass(frozen=True)
class StyleStatement:
    key: str
    value: str
    scope: Scope
    withdraws: bool = False  # for topics: "boleh kok bahas politik lagi"


# ----------------------------------------------------------------------
# Vocabulary
# ----------------------------------------------------------------------

_ME = r"(?:aku|saya|gue|gw|gua)"
_NOT = r"(?:nggak|ngga|enggak|gak|ga|tidak|tak|kurang)"
_REPLY = r"(?:jawab\w*|respon\w*|balas\w*|bales\w*|penjelasan\w*|jelasin\w*|jelaskan)"
_BRIEF_WORD = (
    r"(?:singkat|ringkas|pendek|padat|simpel|to\s+the\s+point|langsung\s+ke\s+inti(?:nya)?|short|brief(?:ly)?|concise(?:ly)?)"
)
_DETAILED_WORD = r"(?:(?:men)?detail|mendalam|panjang(?:\s+lebar)?|lengkap|rinci|terperinci|detailed|thorough)"
_CASUAL_WORD = r"(?:santai|akrab|kasual|casual|gaul|rileks|luwes)"
_FORMAL_WORD = r"(?:formal|sopan|baku|resmi|rapi|profesional)"
_INTENSIFIER = r"(?:(?:yang|lebih|agak|sedikit|terlalu|dengan|secara|masih|sering|kok|itu|ini|tuh|ya|selalu|kamu|banget)\s+)*"

# A style preference has to name a style: "aku suka bahasa pemrograman Python" does not
_STYLE_DESCRIPTION_RE = re.compile(
    rf"\b(?:{_CASUAL_WORD}|{_FORMAL_WORD}|hangat|humoris|lucu|bercanda|serius|langsung|lugas|lembut|jujur|"
    r"blak-?blakan|ceria|tenang|puitis|sederhana|sabar|tegas|apa\s+adanya|"
    r"(?:gampang|mudah)\s+(?:di\w+)|(?:tanpa|nggak|gak|tidak)\s+(?:basa-?basi|bertele-?tele|kaku)|"
    r"warm|direct|friendly|formal|casual|playful|honest)\b",
    re.IGNORECASE,
)

_LASTING_RE = re.compile(
    r"\b(?:mulai\s+(?:sekarang|hari\s+ini|besok)|(?:untuk\s+|ke\s*)?(?:seterusnya|depannya)|ke\s+depan|"
    r"lain\s+kali|selalu|setiap\s+kali|tiap\s+kali|biasakan|from\s+now\s+on|always|"
    rf"(?:kalau|kalo|setiap|tiap)\s+(?:{_ME}\s+)(?:nanya|tanya|bertanya|ngobrol|cerita|curhat))\b",
    re.IGNORECASE,
)

# Everything that can stand before a request without changing that it is one
_LEAD_RE = re.compile(
    r"^(?:(?:eh|hei|hey|oke|ok|iya|ya|nah|hmm|duh|tapi|dan|terus|jadi|tolong|mohon|coba|please|yuk|ayo|kita|"
    r"kamu|bisa|bisakah|boleh|cassandra|cas|sekarang|mending|selalu|lain\s+kali|mulai\s+\w+(?:\s+ini)?|"
    r"kalau\s+bisa|kalo\s+bisa|ke\s*depannya|from\s+now\s+on|gimana\s+kalau|can\s+you|could\s+you|let'?s)[\s,]+)*",
    re.IGNORECASE,
)

_LANGUAGES = {
    "inggris": "Inggris", "english": "Inggris", "indonesia": "Indonesia", "indonesian": "Indonesia",
    "jawa": "Jawa", "sunda": "Sunda", "melayu": "Melayu", "minang": "Minang", "bali": "Bali",
    "betawi": "Betawi", "batak": "Batak", "madura": "Madura", "jepang": "Jepang", "japanese": "Jepang",
    "korea": "Korea", "mandarin": "Mandarin", "arab": "Arab", "spanyol": "Spanyol", "prancis": "Prancis",
    "jerman": "Jerman", "belanda": "Belanda",
}  # fmt: skip
_LANGUAGE = rf"(?:bahasa\s+)?(?P<language>{'|'.join(_LANGUAGES)})"
_TALK = r"(?:jawab|balas|bales|ngobrol|ngomong|bicara|chat|respon|ngobrolnya|jawabnya|balasnya|ngomongnya|jelasin|jelaskan)"
_END = r"(?:\s+(?:aja|saja|ya|yah|yuk|dong|deh|please|terus|lagi|dulu|sama|ke|dengan|aku|saya|gue|kamu|buat|biar|supaya|soalnya|karena)\b|\s*[,.!?:]|\s*$)"

_PRONOUN_STYLES: tuple[tuple[str, str], ...] = (
    ("gue-lo", r"(?:gue|gw|gua)[\s\-/]+(?:lo|lu|elo|elu)"),
    ("saya-Anda", r"saya[\s\-/]+anda|formal(?:\s+saya[\s\-/]+anda)?"),
    ("aku-kamu", r"aku[\s\-/]+kamu"),
    ("neutral", r"netral"),
)
_OTHER_PRONOUNS = {"gue-lo": "aku-kamu", "saya-Anda": "aku-kamu", "aku-kamu": "neutral"}


# ----------------------------------------------------------------------
# Readers: each looks at one sentence
# ----------------------------------------------------------------------

_WANTS_LENGTH_RE = re.compile(
    rf"\b{_ME}\s+(?:(?P<not>{_NOT})\s+(?:terlalu\s+)?)?(?P<verb>lebih\s+suka|suka|lebih\s+nyaman|nyaman|prefer|pilih|maunya|mau|ingin|pengen|butuh)\s+"
    rf"(?:(?:kalau|kalo|sama|dengan|kamu|yang|di)\s+)*{_REPLY}\s+{_INTENSIFIER}(?:(?P<brief>{_BRIEF_WORD})|(?P<detailed>{_DETAILED_WORD}))\b",
    re.IGNORECASE,
)
# Feedback about CASSANDRA's replies. "Balasan dia singkat banget" is about somebody else
_YOUR_REPLY = (
    r"(?:(?P<mine>\b(?:jawaban|respons?|balasan|penjelasan)(?:mu|\s+kamu)|^kamu\s+(?:jawab|balas|jelasin)(?:nya)?)"
    r"|^(?:(?:jawaban|respons?|balasan|penjelasan)(?:nya)?|(?:jawab|balas|jelasin)nya))"
    r"\s+(?:(?:yang|itu|ini|tuh|tadi|barusan|kok|masih|agak|sering|selalu|suka)\s+)*"
)
_TOO_LONG_RE = re.compile(
    rf"{_YOUR_REPLY}(?:kepanjangan|(?:terlalu|ke)\s*panjang|panjang\s+(?:banget|amat|sekali)|bertele-?tele)\b"
    r"|\byour\s+(?P<mine2>answers?|replies)\s+(?:are|is)\s+too\s+long\b",
    re.IGNORECASE,
)
_TOO_SHORT_RE = re.compile(
    rf"{_YOUR_REPLY}(?:kependekan|kesingkatan|(?:terlalu|ke)\s*(?:pendek|singkat)|(?:pendek|singkat)\s+(?:banget|amat|sekali)"
    r"|kurang\s+(?:detail|lengkap|rinci|jelas|mendalam))\b"
    r"|\byour\s+(?P<mine2>answers?|replies)\s+(?:are|is)\s+too\s+short\b",
    re.IGNORECASE,
)
_BARE_TOO_LONG_RE = re.compile(
    r"^(?:kepanjangan|terlalu\s+panjang|bertele-?tele|jangan\s+(?:kepanjangan|(?:terlalu\s+)?panjang(?:-|\s+)?(?:panjang)?|bertele-?tele))"
    rf"(?:\s+(?:banget|ah|nih|ya|dong|jawab\w*|balas\w*|jelasin\w*))*$",
    re.IGNORECASE,
)
_BARE_TOO_SHORT_RE = re.compile(
    r"^(?:kependekan|terlalu\s+(?:singkat|pendek)|kurang\s+(?:detail|lengkap|rinci)|jangan\s+(?:terlalu\s+)?(?:singkat|pendek)(?:-|\s+)?(?:singkat|pendek)?)"
    rf"(?:\s+(?:banget|ah|nih|ya|dong|jawab\w*|balas\w*|jelasin\w*))*$",
    re.IGNORECASE,
)
_ASKS_BRIEF_RE = re.compile(
    rf"^(?:{_REPLY}\s+{_INTENSIFIER}{_BRIEF_WORD}|{_BRIEF_WORD}\s*(?:aja|saja|dong)|(?:lebih\s+)?{_BRIEF_WORD}\s+(?:dong|ya)|persingkat|ringkas(?:in|kan)?\s+(?:dong|ya|jawab\w*))\b"
    rf"|\bsecara\s+singkat\b|^(?:(?:kasih|beri|minta)\s+)?{_REPLY}\s+(?:\w+\s+){{0,6}}?{_BRIEF_WORD}\s*(?:aja|saja)\b",
    re.IGNORECASE,
)
_ASKS_DETAILED_RE = re.compile(
    rf"^(?:{_REPLY}\s+(?:(?!singkat|ringkas)\w+\s+){{0,6}}?(?:secara|dengan|lebih|yang)\s+{_INTENSIFIER}{_DETAILED_WORD}|{_REPLY}\s+{_DETAILED_WORD}|"
    rf"(?:lebih|yang)\s+{_DETAILED_WORD}\s*(?:dong|ya|lagi)?$)"
    rf"|\bsecara\s+(?:detail|rinci|lengkap)\b",
    re.IGNORECASE,
)


def _read_length(sentence: str, request: str) -> Iterable[StyleStatement]:
    wants = _WANTS_LENGTH_RE.search(sentence)
    if wants is not None:
        brief = (wants.group("brief") is not None) != (wants.group("not") is not None)
        # "Aku mau penjelasan yang detail" asks for this answer, "aku suka" describes the person
        asks_now = re.fullmatch(r"mau|ingin|pengen|butuh", wants.group("verb"), re.IGNORECASE)
        yield _length(brief, Scope.MESSAGE if asks_now else Scope.LASTING)
    elif (feedback := _TOO_LONG_RE.search(sentence) or _TOO_SHORT_RE.search(sentence)) is not None:
        about_one_reply = re.search(r"\b(?:tadi|barusan|yang\s+(?:ini|itu))\b", sentence, re.IGNORECASE)
        names_cassandra = feedback.group("mine") or feedback.group("mine2")
        yield _length(
            feedback.re is _TOO_LONG_RE,
            Scope.LASTING if names_cassandra and not about_one_reply else Scope.CONVERSATION,
        )
    elif _BARE_TOO_LONG_RE.match(request) or _BARE_TOO_SHORT_RE.match(request):
        yield _length(_BARE_TOO_LONG_RE.match(request) is not None, Scope.CONVERSATION)
    elif _ASKS_BRIEF_RE.search(request):
        yield _length(True, Scope.MESSAGE)
    elif _ASKS_DETAILED_RE.search(request):
        yield _length(False, Scope.MESSAGE)


def _length(brief: bool, scope: Scope) -> StyleStatement:
    return StyleStatement(LENGTH, f"Preferensi panjang respons: {BRIEF if brief else DETAILED}", scope)


_MANNER = r"(?:gaya|bahasa|cara\s+(?:ngomong|bicara|ngobrol|jawab)|ngobrol|ngomong|bicara|komunikasi|obrolan)\w*"
_WANTS_STYLE_RE = re.compile(
    rf"\b{_ME}\s+(?:(?P<not>{_NOT})\s+)?(?:lebih\s+suka|suka|lebih\s+nyaman|nyaman)\s+(?:(?:kalau|kalo|sama|dengan|kamu|pakai|pake)\s+)*"
    rf"{_MANNER}\s+(?:(?:yang|pakai|pake|bahasa|bahasanya|dengan|lebih)\s+)*(?P<style>[^,.!?]{{3,70}})",
    re.IGNORECASE,
)
_ENGLISH_STYLE_RE = re.compile(
    r"\b(?:i\s+prefer|please\s+keep)\s+(?:your\s+)?(?:responses?|replies|reply|answers?)\s+(?P<style>[^,.!?]{3,70})",
    re.IGNORECASE,
)
_ABOUT_MANNER = (
    r"(?:(?:kamu|lo|lu|anda)(?:\s+(?:itu|ini|tuh|kok|masih|agak|jawabnya|ngomongnya|bahasanya|balasnya|orangnya))*"
    r"|(?:bahasa|gaya|jawaban|balasan|ngomong|jawab|obrolan)(?:mu|nya)(?:\s+(?:itu|ini|tuh|kok|masih|agak|tadi))*"
    r"|(?:bahasa|gaya|jawaban)\s+kamu(?:\s+(?:itu|kok|masih|agak))*)"
)
_TOO_STIFF_RE = re.compile(
    rf"\b{_ABOUT_MANNER}\s+(?:(?:terlalu|ke)\s*(?:kaku|formal|baku|resmi|sopan)|(?:kaku|formal|baku)(?:\s+(?:banget|amat|sekali|ya|deh))?\s*$|kurang\s+(?:santai|luwes|akrab))\b",
    re.IGNORECASE,
)
_TOO_LOOSE_RE = re.compile(
    rf"\b{_ABOUT_MANNER}\s+(?:(?:terlalu|ke)\s*(?:santai|akrab|gaul)|sok\s+(?:akrab|asik|asyik)|kurang\s+(?:sopan|formal|rapi))\b",
    re.IGNORECASE,
)
_ASKS_CASUAL_RE = re.compile(
    rf"^(?:jangan\s+(?:(?:terlalu|pakai\s+bahasa|pake\s+bahasa|ngomong|jawab)\s+)*(?:kaku|formal|baku|resmi)\b"
    rf"|{_TALK}\s+{_INTENSIFIER}{_CASUAL_WORD}\b|(?:pakai|pake|gunakan)\s+(?:bahasa|gaya)\s+{_INTENSIFIER}{_CASUAL_WORD}\b"
    rf"|(?:lebih|yang)\s+{_CASUAL_WORD}\s*(?:dong|ya|aja|lagi|sedikit|dikit)?$)",
    re.IGNORECASE,
)
_ASKS_FORMAL_RE = re.compile(
    rf"^(?:jangan\s+(?:terlalu\s+(?:santai|akrab|gaul)|sok\s+(?:akrab|asik|asyik))\b"
    rf"|{_TALK}\s+{_INTENSIFIER}{_FORMAL_WORD}\b|(?:pakai|pake|gunakan)\s+(?:bahasa|gaya)\s+{_INTENSIFIER}{_FORMAL_WORD}\b"
    rf"|(?:lebih|yang)\s+{_FORMAL_WORD}\s*(?:dong|ya|aja|lagi|sedikit|dikit)?$)",
    re.IGNORECASE,
)


def _read_style(sentence: str, request: str) -> Iterable[StyleStatement]:
    wants = _WANTS_STYLE_RE.search(sentence) or _ENGLISH_STYLE_RE.search(sentence)
    if wants is not None:
        described = _clean(wants.group("style"))
        if _STYLE_DESCRIPTION_RE.search(described):
            if wants.groupdict().get("not"):
                register = _register_of(described)
                if register is None:
                    return
                described = FORMAL if register == CASUAL else CASUAL
            yield _style(described, Scope.LASTING)
    elif _TOO_STIFF_RE.search(sentence):
        yield _style(CASUAL, Scope.LASTING)
    elif _TOO_LOOSE_RE.search(sentence):
        yield _style(FORMAL, Scope.LASTING)
    elif _ASKS_CASUAL_RE.search(request):
        yield _style(CASUAL, Scope.CONVERSATION)
    elif _ASKS_FORMAL_RE.search(request):
        yield _style(FORMAL, Scope.CONVERSATION)


def _style(description: str, scope: Scope) -> StyleStatement:
    return StyleStatement(STYLE, f"Preferensi gaya komunikasi: {description}", scope)


def _register_of(description: str) -> Optional[str]:
    """``santai`` or ``formal``, reading "tidak terlalu formal" as ``santai``."""
    for word, meaning, opposite in ((_FORMAL_WORD, FORMAL, CASUAL), (_CASUAL_WORD, CASUAL, FORMAL)):
        found = re.search(rf"(?P<not>\b(?:{_NOT}|jangan|bukan)\s+(?:(?:terlalu|usah)\s+)?)?\b{word}\b", description, re.I)
        if found is not None:
            return opposite if found.group("not") else meaning
    return None


_WANTS_LANGUAGE_RE = re.compile(
    rf"\b{_ME}\s+(?:lebih\s+suka|lebih\s+nyaman|suka|nyaman)\s+(?:(?:kalau|kalo|kita|kamu)\s+)*"
    rf"(?:{_TALK}|dijawab|dibalas|pakai|pake)\s+(?:(?:pakai|pake|dengan|dalam|in)\s+)?{_LANGUAGE}\b",
    re.IGNORECASE,
)
_ASKS_LANGUAGE_RE = re.compile(
    rf"^(?:{_TALK}(?:\s+\w+)?\s+(?:pakai|pake|dengan|dalam|in)\s+{_LANGUAGE}{_END}"
    rf"|(?:pakai|pake|gunakan|ganti\s+(?:ke|pakai)|balik\s+(?:ke|pakai)|kembali\s+ke|switch\s+to)\s+bahasa\s+(?P<language2>{'|'.join(_LANGUAGES)}){_END}"
    r"|(?:speak|reply|answer|respond|talk|write|chat)(?:\s+to\s+me|\s+with\s+me)?\s+in\s+(?P<language3>english|indonesian|japanese)\b"
    r"|(?:in\s+)?(?P<language4>english|indonesian)\s+please\b)",
    re.IGNORECASE,
)
_TRANSLATION_RE = re.compile(r"\b(?:terjemah|translate|artinya|bahasa\s+\w+(?:nya)\b)", re.IGNORECASE)


def _read_language(sentence: str, request: str) -> Iterable[StyleStatement]:
    if _TRANSLATION_RE.search(sentence):
        return
    found, scope = _WANTS_LANGUAGE_RE.search(sentence), Scope.LASTING
    if found is None:
        found, scope = _ASKS_LANGUAGE_RE.search(request), Scope.CONVERSATION
    if found is not None:
        name = next(v for k, v in found.groupdict().items() if k.startswith("language") and v)
        yield StyleStatement(LANGUAGE, f"Bahasa yang disukai: {_LANGUAGES[name.lower()]}", scope)


_PRONOUN_LEAD = r"(?:pakai|pake|gunakan|gaya|panggilannya|sapaannya)\s+(?:(?:gaya|sapaan|bahasa|kata)\s+)*"
_STOP = r"(?:jangan|jgn|nggak\s+usah|gak\s+usah|ga\s+usah|gausah|tidak\s+usah|berhenti|stop)\s+"


def _read_pronouns(sentence: str, request: str) -> Iterable[StyleStatement]:
    for style, words in _PRONOUN_STYLES:
        found = re.search(rf"(?P<stop>\b{_STOP})?\b{_PRONOUN_LEAD}(?:{words})\b", sentence, re.IGNORECASE)
        if found is not None:
            stopped = found.group("stop") is not None
            yield StyleStatement(
                PRONOUN, _OTHER_PRONOUNS.get(style, "auto_mirror") if stopped else style, Scope.LASTING
            )
            return
    if re.search(rf"\bjangan\s+(?:panggil|sebut)\s+{_ME}\s+(?:pakai\s+)?(?:anda|lo|lu|elu)\b", sentence, re.IGNORECASE):
        yield StyleStatement(PRONOUN, "aku-kamu", Scope.LASTING)
    elif re.search(r"\b(?:panggil|sebut)\s+(?:pakai|pake)\s+nama\s+(?:aja|saja)\b", sentence, re.IGNORECASE):
        yield StyleStatement(PRONOUN, "name_based", Scope.LASTING)


_LISTEN_FIRST_RE = re.compile(
    rf"\b(?:{_ME}\s+(?:lebih\s+(?:suka|nyaman)|biasanya\s+(?:cuma|hanya|lebih\s+suka)(?:\s+(?:mau|ingin|pengen))?)\s+(?:kalau\s+)?(?:didengar\w*|didengerin|dengerin|curhat|cerita)"
    rf"|(?:kalau|kalo)\s+{_ME}\s+(?:lagi\s+)?(?:cerita|curhat|sedih|capek|kesal)[\s,]+(?:\w+\s+){{0,3}}(?:dengar\w*|dengerin|didengar\w*|didengerin|jangan\s+(?:langsung\s+)?(?:kasih|beri)\s+(?:saran|solusi)))\b",
    re.IGNORECASE,
)
_ADVICE_FIRST_RE = re.compile(
    rf"\b(?:{_ME}\s+(?:lebih\s+suka|suka|lebih\s+nyaman)\s+(?:kalau\s+)?(?:langsung\s+)?(?:dikasih|diberi|dapat|dapet)\s+(?:saran|solusi|masukan)"
    rf"|(?:kalau|kalo)\s+{_ME}\s+(?:lagi\s+)?(?:cerita|curhat)[\s,]+(?:\w+\s+){{0,2}}(?:langsung\s+)?(?:kasih|beri)\s+(?:saran|solusi|masukan))\b",
    re.IGNORECASE,
)


def _read_listening(sentence: str, request: str) -> Iterable[StyleStatement]:
    if _LISTEN_FIRST_RE.search(sentence):
        yield StyleStatement(LISTENING, LISTEN_FIRST, Scope.LASTING)
    elif _ADVICE_FIRST_RE.search(sentence):
        yield StyleStatement(LISTENING, ADVICE_FIRST, Scope.LASTING)


_ACTIVITY = (
    r"(?:main|nonton|menonton|baca|membaca|nulis|menulis|masak|memasak|bikin|membuat|berkebun|menanam|gambar|menggambar|"
    r"melukis|belajar|koleksi|mengoleksi|dengerin|mendengarkan|olahraga|lari|renang|berenang|sepedaan|bersepeda|"
    r"mendaki|naik\s+gunung|jalan-jalan|traveling|fotografi|musik|film|game|anime|komik|novel|puisi|sejarah|sains|"
    r"astronomi|coding|ngoding|pemrograman|desain|kopi|teh|kucing|anjing|tanaman|bola|basket|badminton|bulu\s+tangkis)"
)
_ABOUT = r"(?:(?:soal|tentang|masalah|topik)\s+)?"
_LIKES_RE = re.compile(
    rf"\b{_ME}\s+(?:lagi\s+)?(?:(?:suka|senang|seneng)\s+(?:banget\s+)?(?:bahas|ngobrolin|ngobrol|diskusi|ngomongin|membahas)\s+{_ABOUT}"
    rf"|tertarik\s+(?:banget\s+)?(?:sama|dengan|ke|pada)\s+{_ABOUT}|(?:suka|senang|seneng|hobi)\s+(?:banget\s+)?(?:sama\s+)?(?={_ACTIVITY}\b))(?P<topic>[^,.!?]{{3,80}})",
    re.IGNORECASE,
)
_AVOIDS_RE = re.compile(
    rf"\b(?:{_ME}\s+(?:(?:udah|sudah|lagi)\s+)?{_NOT}\s+(?:mau\s+|suka\s+|nyaman\s+|pengen\s+)+(?:lagi\s+)?(?:kalau\s+)?(?:bahas|membahas|ngomongin|ngobrolin|ditanya|ditanyain)"
    rf"|jangan\s+(?:bahas|bawa-bawa|singgung|ungkit|tanya|ngomongin)|hindari\s+(?:topik|bahasan|pembicaraan))\s+{_ABOUT}(?P<topic>[^,.!?]{{3,80}})",
    re.IGNORECASE,
)
_ALLOWS_RE = re.compile(
    rf"\b(?:boleh|(?:{_NOT}\s+)?(?:apa-?apa|papa|masalah)|gapapa|udah\s+bisa|udah\s+siap)\s+(?:kok\s+)?(?:kalau\s+)?(?:kita\s+)?(?:bahas|membahas|ngomongin|ngobrolin)\s+{_ABOUT}(?P<topic>[^,.!?]{{3,80}})",
    re.IGNORECASE,
)
_TOPIC_END_RE = re.compile(
    r"\s+(?:karena|soalnya|tapi|tetapi|biar|supaya|kalau|kalo|sejak|waktu|pas|kok|sih|deh|dong|ya|nih|dulu|lagi|banget|"
    r"sama\s+(?:temen|teman|pacar|keluarga|adik|kakak)\w*|bareng|di\s+sini|aja|saja)\b.*$",
    re.IGNORECASE,
)
_NO_TOPIC_RE = re.compile(
    r"^(?:itu|ini|yang|hal|soal|lagi|dulu|apa|apa-apa|apapun)\b|\b(?:kamu|kau|dia|mereka|beliau|aku|saya|gue|lo|lu)\b",
    re.IGNORECASE,
)


def _read_topics(sentence: str, request: str) -> Iterable[StyleStatement]:
    for key, pattern, withdraws in ((AVOIDED, _ALLOWS_RE, True), (AVOIDED, _AVOIDS_RE, False), (LIKED, _LIKES_RE, False)):
        found = pattern.search(sentence)
        if found is None:
            continue
        for_now = re.search(r"\bdulu\b", found.group("topic"), re.IGNORECASE) and not withdraws
        for part in re.split(r"\s+(?:dan|atau)\s+", _TOPIC_END_RE.sub("", f" {found.group('topic')}")):
            topic = _clean(part)
            if len(topic) >= 3 and not _NO_TOPIC_RE.search(topic):
                yield StyleStatement(key, topic, Scope.CONVERSATION if for_now else Scope.LASTING, withdraws)
        return


_CONTEXT_RE = re.compile(
    r"\b(?:kalau|kalo|saat|pas|setiap|tiap)\s+(?:(?:kita|aku|saya|gue|kamu|lagi|sedang)\s+)*"
    r"(?:bahas|membahas|ngomongin|ngobrolin|nanya|tanya|bertanya|diskusi|belajar|soal|tentang)\s+(?:(?:soal|tentang|masalah)\s+)?"
    r"(?P<topic>[^,.!?]{2,40}?)\s*(?:,|\b(?:tolong|jawab\w*|jelasin\w*|jelaskan|pakai|pake|kamu|jangan|lebih)\b)(?P<rest>[^.!?]*)$",
    re.IGNORECASE,
)


def _read_context(sentence: str) -> Optional[StyleStatement]:
    """"Kalau bahas kode, jelasin yang detail": a preference tied to one subject."""
    found = _CONTEXT_RE.search(sentence)
    if found is None:
        return None
    topic = _clean(found.group("topic"))
    if len(topic) < 2 or _NO_TOPIC_RE.search(topic):
        return None
    wish = sentence[found.end("topic") :]
    negated = re.search(rf"\b(?:jangan|{_NOT})\b", wish, re.IGNORECASE) is not None
    style = _register_of(wish)
    if re.search(rf"\b{_BRIEF_WORD}\b", wish, re.IGNORECASE):
        style = DETAILED if negated else BRIEF
    elif re.search(rf"\b(?:{_DETAILED_WORD}|kepanjangan|bertele-?tele)\b", wish, re.IGNORECASE):
        style = BRIEF if negated else DETAILED
    if style is None:
        return None
    slug = "_".join(_words(topic)[:4])
    return StyleStatement(f"{CONTEXT_PREFIX}.{slug}", f"Saat membahas {topic}: {style}", Scope.LASTING)


_CLAUSE_END_RE = re.compile(
    rf",|\s+(?=(?:tapi|dan)\s+(?:{_ME}|{_NOT}|jangan|tolong|kalau|kamu|{_TALK}|pakai|pake|lebih)\b)", re.IGNORECASE
)
_READERS = (_read_length, _read_style, _read_language, _read_pronouns, _read_listening, _read_topics)


def read_style_statements(text: str, *, lasting_only: bool = False) -> tuple[StyleStatement, ...]:
    """What the writer says here about how they want to be talked to.

    ``lasting_only`` is for storing: questions are skipped, and so is everything that
    only concerns the current message or conversation.
    """
    found: list[StyleStatement] = []
    for sentence in re.findall(r"[^.!?\n;]+[.!?\n;]?", text or ""):
        is_question = sentence.rstrip().endswith("?")
        sentence = sentence.strip().rstrip(".!?;").strip()
        if not sentence or (lasting_only and is_question):
            continue
        for_context = _read_context(sentence)
        if for_context is not None:
            found.append(for_context)
            continue
        lasting = _LASTING_RE.search(sentence) is not None
        for clause in (part.strip() for part in _CLAUSE_END_RE.split(sentence)):
            request = _LEAD_RE.sub("", clause, count=1)
            for reader in _READERS:
                for statement in reader(clause, request):
                    found.append(replace(statement, scope=Scope.LASTING) if lasting else statement)
        # "Kalau aku cerita, dengerin aja" only makes sense across the comma
        if not any(s.key == LISTENING for s in found):
            found.extend(_read_listening(sentence, sentence))
    if lasting_only:
        found = [s for s in found if s.scope is Scope.LASTING]
    return tuple(found)


# ----------------------------------------------------------------------
# Stored values
# ----------------------------------------------------------------------


def parse_topics(value: Optional[str]) -> tuple[str, ...]:
    listed = (value or "").split(":", 1)[-1].strip()
    if not listed or listed == _NO_TOPICS:
        return ()
    return tuple(topic.strip() for topic in listed.split(",") if topic.strip())


def values_to_store(statements: Iterable[StyleStatement], stored: Mapping[str, str]) -> dict[str, str]:
    """New value per preference key.

    Topics join the stored list instead of replacing it. A new style also corrects a stored
    one that says the opposite, so "jangan terlalu formal" does not leave "saya/Anda" behind.
    """
    values: dict[str, str] = {}
    topics = {key: parse_topics(stored.get(key)) for key in _TOPIC_LABELS}
    for statement in statements:
        if statement.key not in topics:
            values[statement.key] = statement.value
            continue
        for key in topics:  # liked and avoided exclude each other
            topics[key] = tuple(t for t in topics[key] if not _same_topic(t, statement.value))
        if not statement.withdraws:
            topics[statement.key] = (*topics[statement.key], statement.value)[-_MAX_TOPICS:]
    for key, listed in topics.items():
        if listed != parse_topics(stored.get(key)):
            values[key] = f"{_TOPIC_LABELS[key]}: {', '.join(listed) or _NO_TOPICS}"
    if STYLE in values and PRONOUN not in values and _contradicts(values[STYLE], stored.get(PRONOUN)):
        values[PRONOUN] = "auto_mirror"
    elif PRONOUN in values and STYLE not in values and _contradicts(stored.get(STYLE), values[PRONOUN]):
        values[STYLE] = f"Preferensi gaya komunikasi: {FORMAL if values[PRONOUN] == 'saya-Anda' else CASUAL}"
    return values


def _same_topic(a: str, b: str) -> bool:
    words_a, words_b = set(_words(a)), set(_words(b))
    return bool(words_a and words_b) and (words_a <= words_b or words_b <= words_a)


def wants_listening(value: Optional[str]) -> bool:
    return bool(value) and "langsung diberi saran" not in str(value).lower()


# ----------------------------------------------------------------------
# One person's style for one message
# ----------------------------------------------------------------------


@dataclass(frozen=True)
class TurnStyle:
    """What to apply to the message being answered."""

    length: Optional[str] = None  # BRIEF or DETAILED
    asks_length_now: bool = False
    register: Optional[str] = None  # CASUAL or FORMAL
    description: Optional[str] = None  # the person's own words about the style
    language: Optional[str] = None  # only when it is not Indonesian; the prompt manager applies it
    pronoun_style: str = "auto_mirror"
    listening_first: bool = False
    avoided_topics: tuple[str, ...] = ()
    interests: tuple[str, ...] = ()  # only the ones that fit this message
    corrects_style: bool = False
    is_known: bool = field(default=False)

    @property
    def guidance(self) -> tuple[str, ...]:
        """At most five short lines for the prompt."""
        lines: list[str] = []
        if self.description:
            lines.append(f"Gaya bahasa yang disukai orang ini: {self.description}.")
        if self.avoided_topics:
            lines.append(
                f"Jangan mengangkat topik ini: {', '.join(self.avoided_topics[-4:])}. "
                "Tanggapi hanya kalau orangnya sendiri yang memulai."
            )
        if self.interests:
            lines.append(f"Minat yang pernah ia sebut dan mungkin nyambung: {', '.join(self.interests[-4:])}.")
        if self.corrects_style:
            lines.append("Pengguna baru mengoreksi cara bicaramu: akui dalam satu kalimat pendek dan langsung terapkan.")
        if not self.is_known:
            lines.append(
                "Preferensi orang ini belum diketahui: ikuti gaya pesannya, jangan menebak selera "
                "atau sifatnya dari nama atau hubungannya."
            )
        return tuple(lines[:5])


_SEEKS_IDEAS_RE = re.compile(
    r"\b(?:bosen|bosan|gabut|rekomendasi|rekomen|saranin|ide|ngobrolin\s+apa|bahas\s+apa|cerita\s+apa|ngapain\s+ya|enaknya\s+ngapain|kegiatan|akhir\s+pekan|weekend|liburan)\b",
    re.IGNORECASE,
)
_CONVERSATION_MESSAGES = 8


def resolve_turn_style(
    message: str,
    history: Sequence[Mapping[str, str]] = (),
    preferences: Optional[Mapping[str, Any]] = None,
) -> TurnStyle:
    """Combine stored preferences, the conversation so far, and the current message."""
    values = {str(k).lower(): str(v).strip() for k, v in (preferences or {}).items() if str(v).strip()}
    is_known = any(
        key.startswith("preference.") and value not in ("auto_mirror",) for key, value in values.items()
    ) or HOBBIES in values

    earlier = [str(m.get("content", "")) for m in history if m.get("role") == "user"]
    current = read_style_statements(message)
    said = [
        s for text in earlier[-_CONVERSATION_MESSAGES:] for s in read_style_statements(text)
        if s.scope is not Scope.MESSAGE
    ]
    settled = dict(values)
    for statement in said:
        settled.update(values_to_store([statement], settled))
    # What was asked for one subject beats the general wish, and this message beats both
    settled.update(_context_preferences(settled, message))
    for statement in current:
        settled.update(values_to_store([statement], settled))

    description = _described(settled.get(STYLE))
    register = _register_of(description or "")
    pronouns = settled.get(PRONOUN, "auto_mirror") or "auto_mirror"
    if pronouns == "auto_mirror" and register == FORMAL:
        pronouns = "saya-Anda"
    language = _described(settled.get(LANGUAGE))
    return TurnStyle(
        length=_length_of(settled.get(LENGTH)),
        asks_length_now=any(s.key == LENGTH for s in current),
        register=register,
        description=description,
        language=language if language and language.lower() != "indonesia" else None,
        pronoun_style=pronouns,
        listening_first=wants_listening(settled.get(LISTENING)),
        avoided_topics=tuple(
            t for t in parse_topics(settled.get(AVOIDED)) if not set(_words(t)) & set(_words(message))
        ),
        interests=_fitting_interests(message, settled),
        corrects_style=any(
            s.scope is not Scope.MESSAGE and s.key in (LENGTH, STYLE, LANGUAGE, PRONOUN) for s in current
        ),
        is_known=is_known or bool(said or current),
    )


def _contradicts(style: Optional[str], pronouns: Optional[str]) -> bool:
    register = _register_of(_described(style) or "")
    return (register == CASUAL and pronouns == "saya-Anda") or (register == FORMAL and pronouns == "gue-lo")


def _context_preferences(values: Mapping[str, str], message: str) -> Iterable[tuple[str, str]]:
    words = set(_words(message))
    for key, value in values.items():
        if key.startswith(CONTEXT_PREFIX) and set(key.rsplit(".", 1)[-1].split("_")) & words:
            style = _described(value) or ""
            yield (LENGTH if style in (BRIEF, DETAILED) else STYLE), value


def _fitting_interests(message: str, values: Mapping[str, str]) -> tuple[str, ...]:
    interests = dict.fromkeys((*parse_topics(values.get(HOBBIES)), *parse_topics(values.get(LIKED))))
    if _SEEKS_IDEAS_RE.search(message):
        return tuple(interests)
    words = set(_words(message))
    return tuple(topic for topic in interests if set(_words(topic)) & words)


def _length_of(value: Optional[str]) -> Optional[str]:
    described = _described(value) or ""
    if re.search(rf"\b{_BRIEF_WORD}\b", described, re.IGNORECASE):
        return BRIEF
    return DETAILED if re.search(rf"\b{_DETAILED_WORD}\b", described, re.IGNORECASE) else None


def _described(value: Optional[str]) -> Optional[str]:
    """The part after the label, kept to one short line because it goes into a prompt."""
    return _clean((value or "").split(":", 1)[-1])[:60] or None


_FILLER = frozenset("yang dan atau di ke dari untuk dengan aku saya kamu gue itu ini soal tentang bahas lagi main".split())


def _words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-z0-9]+", (text or "").lower()) if w not in _FILLER and len(w) > 1]


def _clean(text: str) -> str:
    return re.sub(r"(?:\s+(?:aja|saja|ya|yah|dong|deh|nih|kok|sih|please))+$", "", re.sub(r"\s+", " ", text).strip(" .,!?:;\"'"), flags=re.I)
