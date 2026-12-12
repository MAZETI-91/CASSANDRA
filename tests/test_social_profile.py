"""How each person likes to be talked to (M5.6)."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator, Optional

import pytest

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.user_profiles import ActiveSpeaker, UserProfile
from core.conversation_depth import ConversationDepthController, ResponseLength
from core.identity_signals import IdentityEvidence
from core.prompt_manager import PromptManager
from core.social_profile import (
    ADVICE_FIRST,
    AVOIDED,
    LANGUAGE,
    LENGTH,
    LIKED,
    LISTEN_FIRST,
    LISTENING,
    PRONOUN,
    STYLE,
    Scope,
    read_style_statements,
    resolve_turn_style,
    values_to_store,
)

BRIEF = "Preferensi panjang respons: singkat"
DETAILED = "Preferensi panjang respons: detail"
CASUAL = "Preferensi gaya komunikasi: santai"
FORMAL = "Preferensi gaya komunikasi: formal"
ENGLISH = "Bahasa yang disukai: Inggris"
INDONESIAN = "Bahasa yang disukai: Indonesia"
MESSAGE, CONVERSATION, LASTING = Scope.MESSAGE, Scope.CONVERSATION, Scope.LASTING


@pytest.mark.parametrize(
    ("text", "key", "value", "scope"),
    [
        # How long answers should be
        ("Aku suka jawaban singkat.", LENGTH, BRIEF, LASTING),
        ("Aku lebih suka penjelasan yang detail", LENGTH, DETAILED, LASTING),
        ("Aku nggak suka jawaban yang panjang", LENGTH, BRIEF, LASTING),
        ("Jawabanmu kepanjangan", LENGTH, BRIEF, LASTING),
        ("menurutku jawabanmu kepanjangan", LENGTH, BRIEF, LASTING),
        ("jawabanmu terlalu singkat", LENGTH, DETAILED, LASTING),
        ("your answers are too long", LENGTH, BRIEF, LASTING),
        ("Mulai sekarang jawab singkat aja ya", LENGTH, BRIEF, LASTING),
        ("Jawabanmu tadi kepanjangan", LENGTH, BRIEF, CONVERSATION),
        ("penjelasannya kurang detail", LENGTH, DETAILED, CONVERSATION),
        ("jangan panjang-panjang ya jawabnya", LENGTH, BRIEF, CONVERSATION),
        ("kepanjangan ah", LENGTH, BRIEF, CONVERSATION),
        ("aku mau penjelasan yang detail dong", LENGTH, DETAILED, MESSAGE),
        ("Tolong jawab singkat 1-2 kalimat saja ya", LENGTH, BRIEF, MESSAGE),
        ("Jelasin lebih detail dong", LENGTH, DETAILED, MESSAGE),
        ("tolong jelaskan secara rinci soal fotosintesis", LENGTH, DETAILED, MESSAGE),
        ("jelasin fotosintesis singkat aja", LENGTH, BRIEF, MESSAGE),
        # Manner
        ("Kamu terlalu formal", STYLE, CASUAL, LASTING),
        ("bahasamu kaku banget", STYLE, CASUAL, LASTING),
        ("kamu sok akrab deh", STYLE, FORMAL, LASTING),
        ("aku lebih suka ngobrol yang santai", STYLE, CASUAL, LASTING),
        ("Aku lebih suka gaya yang hangat dan sedikit bercanda", STYLE,
         "Preferensi gaya komunikasi: hangat dan sedikit bercanda", LASTING),
        ("Ngobrol santai aja", STYLE, CASUAL, CONVERSATION),
        ("jangan terlalu formal ya", STYLE, CASUAL, CONVERSATION),
        ("lebih sopan dong", STYLE, FORMAL, CONVERSATION),
        # Language
        ("Ngobrol pakai bahasa Inggris aja ya", LANGUAGE, ENGLISH, CONVERSATION),
        ("Please answer in English", LANGUAGE, ENGLISH, CONVERSATION),
        ("balik ke bahasa Indonesia aja", LANGUAGE, INDONESIAN, CONVERSATION),
        ("Mulai sekarang pakai bahasa Inggris", LANGUAGE, ENGLISH, LASTING),
        ("Aku lebih nyaman ngobrol pakai bahasa Inggris", LANGUAGE, ENGLISH, LASTING),
        # Words of address
        ("Ngobrol pakai gue-lo aja biar santai.", PRONOUN, "gue-lo", LASTING),
        ("Pakai bahasa saya-Anda saja ya.", PRONOUN, "saya-Anda", LASTING),
        ("Jangan pakai gue-lo", PRONOUN, "aku-kamu", LASTING),
        ("jangan panggil aku Anda", PRONOUN, "aku-kamu", LASTING),
        # Listening or advice
        ("Aku lebih suka didengarkan dulu", LISTENING, LISTEN_FIRST, LASTING),
        ("Kalau aku curhat, dengerin aja dulu", LISTENING, LISTEN_FIRST, LASTING),
        ("aku lebih suka langsung dikasih solusi", LISTENING, ADVICE_FIRST, LASTING),
        # Topics
        ("aku suka bahas desain UI", LIKED, "desain UI", LASTING),
        ("aku suka masak rendang", LIKED, "masak rendang", LASTING),
        ("aku nggak suka bahas politik.", AVOIDED, "politik", LASTING),
        ("Jangan bahas mantan lagi ya", AVOIDED, "mantan", LASTING),
        ("jangan bahas kerjaan dulu", AVOIDED, "kerjaan", CONVERSATION),
        # Tied to one subject
        ("Kalau bahas kode, jelasin yang detail ya", "preference.context.kode",
         "Saat membahas kode: detail", LASTING),
        ("kalau ngomongin kerjaan jangan kepanjangan", "preference.context.kerjaan",
         "Saat membahas kerjaan: singkat", LASTING),
    ],
)  # fmt: skip
def test_wishes_are_read_with_the_right_reach(text: str, key: str, value: str, scope: Scope) -> None:
    assert [(s.key, s.value, s.scope) for s in read_style_statements(text)] == [(key, value, scope)]


@pytest.mark.parametrize(
    "text",
    [
        "aku suka bahasa pemrograman Python",
        "Aku suka bahasa Inggris",
        "terjemahkan ini pakai bahasa Inggris",
        "aku tadi ngobrol pakai bahasa Inggris sama dosen",
        "menurutmu bahasa Jawa susah nggak?",
        "aku cuma mau cerita dulu",
        "Santai aja, aku nggak marah kok",
        "jangan bahas itu",
        "aku suka kamu",
        "aku tertarik sama dia",
        "aku suka main sama dia",
        "Cici orangnya formal banget",
        "dosenku terlalu formal",
        "dia balas singkat banget",
        "Cici balasnya singkat banget, aku jadi bingung",
        "aku jawab singkat aja tadi ke bosku",
        "aku lagi nulis jawaban yang panjang buat ujian",
        "film itu kepanjangan menurutku",
        "rambutku kepanjangan",
        "apa arti kata formal?",
    ],
)
def test_ordinary_sentences_are_not_wishes(text: str) -> None:
    assert read_style_statements(text) == ()


def test_the_current_message_beats_the_conversation_and_stored_wishes() -> None:
    stored = {LENGTH: BRIEF, LANGUAGE: ENGLISH}
    said = [{"role": "user", "content": "Ngobrol pakai bahasa Indonesia aja"}]
    assert resolve_turn_style("Halo", [], stored).language == "Inggris"
    assert resolve_turn_style("Halo", said, stored).language is None
    assert resolve_turn_style("Halo", said, stored).length == "singkat"
    now = resolve_turn_style("Jelasin lebih detail dong", said, stored)
    assert now.length == "detail" and now.asks_length_now and not now.corrects_style
    assert resolve_turn_style("Makasih", [{"role": "user", "content": "Jelasin lebih detail dong"}], stored).length == "singkat"


def test_a_requested_language_is_the_last_instruction_and_replaces_the_standard_one() -> None:
    said = [
        {"role": "user", "content": "Ngobrol pakai bahasa Inggris dulu ya"},
        {"role": "assistant", "content": "Sure, what's up?"},
    ]
    strategy = ConversationDepthController().decide("Enaknya ngapain ya?", history=said)
    assert strategy.reply_language == "Inggris"
    manager = PromptManager()
    english = manager.build_prompt(
        "Enaknya ngapain ya?", said, memory_context="- fakta", reply_language=strategy.reply_language
    ).messages[0]["content"]
    assert "Bahasa Indonesia" not in english
    assert english.split("\n\n")[-1].startswith("BAHASA BALASAN: Inggris.")
    assert "Jawab dalam Bahasa Indonesia" in manager.build_prompt("Halo", said).messages[0]["content"]
    back = [*said, {"role": "user", "content": "Balik ke bahasa Indonesia aja"}]
    assert ConversationDepthController().decide("Halo", history=back).reply_language is None


def test_style_follows_the_subject_being_discussed() -> None:
    stored = {LENGTH: BRIEF, "preference.context.kode": "Saat membahas kode: detail"}
    decide = ConversationDepthController().decide
    coding = decide("Jelasin kode rekursi dong", user_preferences=stored)
    weather = decide("Kenapa langit biru?", user_preferences=stored)
    assert coding.response_length is ResponseLength.MEDIUM
    assert weather.response_length in (ResponseLength.DIRECT, ResponseLength.SHORT)


def test_liking_detail_does_not_stretch_small_talk() -> None:
    decide = ConversationDepthController().decide
    stored = {LENGTH: DETAILED}
    assert decide("Kenapa langit biru?", user_preferences=stored).response_length is ResponseLength.MEDIUM
    assert decide("Halo!", user_preferences=stored).response_length is ResponseLength.VERY_SHORT


def test_a_stored_listening_wish_gives_way_to_a_request_for_advice() -> None:
    decide = ConversationDepthController().decide
    sad = "Aku kecewa banget sama hasil ujianku kemarin"
    stored = {LISTENING: LISTEN_FIRST}
    assert decide(sad, user_preferences=stored).user_need.value == "listen_only"
    assert decide(sad, user_preferences={LISTENING: ADVICE_FIRST}).user_need.value != "listen_only"
    history = [
        {"role": "user", "content": "Kasih aku saran dong"},
        {"role": "assistant", "content": "Boleh, soal apa?"},
    ]
    assert decide(sad, history=history, user_preferences=stored).user_need.value != "listen_only"


def test_guidance_stays_short_and_mentions_only_what_fits() -> None:
    stored = {
        LANGUAGE: ENGLISH,
        STYLE: "Preferensi gaya komunikasi: " + "hangat " * 40,
        LIKED: "Topik yang disukai: " + ", ".join(f"musik {i}" for i in range(12)),
        AVOIDED: "Topik yang dihindari: politik, mantan",
    }
    busy = resolve_turn_style("Bosen nih, ngapain ya", [], stored).guidance
    assert len(busy) <= 5 and sum(map(len, busy)) < 700
    quiet = " ".join(resolve_turn_style("Tadi macet banget", [], stored).guidance)
    assert "musik" not in quiet and "politik" in quiet
    assert "politik" not in " ".join(resolve_turn_style("Gimana kabar politik?", [], stored).guidance)


# ----------------------------------------------------------------------
# No stereotypes
# ----------------------------------------------------------------------


@pytest.mark.parametrize("message", ["Halo!", "Jelasin cara kerja database", "Aku lagi sedih", "Bosen nih"])
def test_a_name_never_changes_the_style(message: str) -> None:
    """Without stated wishes, everybody gets the same treatment."""
    decide = ConversationDepthController().decide
    blocks = {
        decide(message, user_preferences={"_preferred_name": name}).instruction_block.replace(name, "X")
        for name in ("Aris", "Cici", "Bambang", "Siti")
    }
    assert len(blocks) == 1
    assert "jangan menebak selera" in blocks.pop()


# ----------------------------------------------------------------------
# Storage, one memory space per person
# ----------------------------------------------------------------------


class _Home:
    def __init__(self, path: Path) -> None:
        self.manager = MemoryManager(path)
        self.profiles = self.manager.profiles
        owner = self.profiles.get_owner()
        self.manager.rename_profile(owner.profile_id, "Aris", actor=owner)
        self.aris = self.profiles.get_owner()
        self.cici = self.profiles.register_person("Cici")
        self.extractor = MemoryExtractor(self.manager)
        self._count = 0

    def say(self, who: UserProfile, text: str) -> str:
        self._count += 1
        request_id = f"req-{self._count}"
        speaker = ActiveSpeaker.of(who, IdentityEvidence.SELF_INTRODUCTION)
        with self.manager.profile_context.bound(who.profile_id, speaker):
            self.extractor.process_turn(user_message=text, source_request_id=request_id)
        return request_id

    def preferences(self, who: UserProfile) -> dict[str, str]:
        with self.manager.profile_context.bound(who.profile_id):
            items = self.manager.list_memories(category="preference")
        assert len({i.memory_key for i in items}) == len(items), "one active row per preference"
        return {i.memory_key: i.memory_value for i in items}

    def pronoun_style(self, who: UserProfile) -> str:
        with self.manager.profile_context.bound(who.profile_id):
            return self.manager.longitudinal.get_pronoun_style()


@pytest.fixture()
def home(tmp_path: Path) -> Iterator[_Home]:
    yield _Home(tmp_path / "home.db")


def test_each_person_keeps_their_own_wishes(home: _Home) -> None:
    home.say(home.aris, "Aku lebih suka penjelasan yang detail")
    home.say(home.cici, "Aku suka jawaban singkat. Ngobrol pakai gue-lo aja")
    assert home.preferences(home.aris) == {LENGTH: DETAILED}
    assert home.preferences(home.cici) == {LENGTH: BRIEF, PRONOUN: "gue-lo"}


def test_a_correction_replaces_the_earlier_wish(home: _Home) -> None:
    home.say(home.cici, "Aku suka jawaban singkat")
    home.say(home.cici, "Jawabanmu terlalu singkat")
    assert home.preferences(home.cici) == {LENGTH: DETAILED}
    home.say(home.cici, "Pakai bahasa saya-Anda saja ya")
    home.say(home.cici, "Kamu terlalu formal")
    assert home.pronoun_style(home.cici) == "auto_mirror", "the opposite register is withdrawn too"
    assert home.preferences(home.cici)[STYLE] == CASUAL
    home.say(home.cici, "Pakai bahasa saya-Anda saja ya")
    assert home.preferences(home.cici)[STYLE] == FORMAL


def test_topics_add_up_and_can_be_taken_back(home: _Home) -> None:
    home.say(home.cici, "Aku suka bahas musik dan film")
    home.say(home.cici, "Aku suka bahas sejarah")
    home.say(home.cici, "Jangan bahas mantan ya")
    home.say(home.cici, "Aku nggak suka bahas politik")
    assert home.preferences(home.cici)[LIKED] == "Topik yang disukai: musik, film, sejarah"
    assert home.preferences(home.cici)[AVOIDED] == "Topik yang dihindari: mantan, politik"
    home.say(home.cici, "Aku nggak mau bahas film lagi")
    home.say(home.cici, "Sekarang gapapa bahas politik kok")
    assert home.preferences(home.cici)[LIKED] == "Topik yang disukai: musik, sejarah"
    assert home.preferences(home.cici)[AVOIDED] == "Topik yang dihindari: mantan, film"


@pytest.mark.parametrize(
    "text",
    [
        "Tolong jawab singkat aja, ibu kota Jepang apa?",
        "Jelasin lebih detail dong",
        "Ngobrol pakai bahasa Inggris aja ya",
        "Aku cuma mau cerita dulu",
        "Cici suka jawaban singkat",
        "Kata Cici aku suka jawaban singkat",
        "Aku suka jawaban singkat nggak menurutmu?",
    ],
)
def test_passing_requests_and_other_peoples_wishes_are_not_stored(home: _Home, text: str) -> None:
    home.say(home.aris, text)
    assert home.preferences(home.aris) == {}


def test_being_fond_of_a_person_is_not_a_topic(home: _Home) -> None:
    home.say(home.aris, "Temanku Rina kemarin pindah ke Bandung")
    home.say(home.aris, "Aku tertarik sama Rina")
    assert LIKED not in home.preferences(home.aris)


def test_a_wish_typed_by_somebody_else_is_restored(home: _Home) -> None:
    home.say(home.aris, "Aku lebih suka penjelasan yang detail")
    wrong = home.say(home.aris, "Aku suka jawaban singkat")
    with home.manager.profile_context.bound(home.aris.profile_id):
        assert home.manager.retract_turn(wrong, since="2000-01-01T00:00:00+00:00") == 1
    assert home.preferences(home.aris) == {LENGTH: DETAILED}


@pytest.mark.parametrize(
    ("stored", "text", "expected"),
    [
        ({}, "Aku nggak suka bahas politik", {AVOIDED: "Topik yang dihindari: politik"}),
        ({AVOIDED: "Topik yang dihindari: politik"}, "boleh kok bahas politik lagi",
         {AVOIDED: "Topik yang dihindari: (tidak ada)"}),
        ({AVOIDED: "Topik yang dihindari: politik"}, "Aku nggak suka bahas politik", {}),
        ({LIKED: "Topik yang disukai: politik"}, "Aku nggak suka bahas politik",
         {LIKED: "Topik yang disukai: (tidak ada)", AVOIDED: "Topik yang dihindari: politik"}),
    ],
)  # fmt: skip
def test_liked_and_avoided_topics_exclude_each_other(
    stored: dict[str, str], text: str, expected: Optional[dict[str, str]]
) -> None:
    assert values_to_store(read_style_statements(text), stored) == expected
