"""ACI-POLISH-1: Response Perspective Consistency & Conversational Quality Tests.

Verifies:
1. Owner pronoun perspective validation (catches 'Nama lengkapku...', 'Aku berusia 21 tahun',
   'Aku kuliah di UDINUS', etc. and repairs via at most 1 bounded revision).
2. Valid assistant first-person self-reference preservation ('Aku CASSANDRA', 'Namaku CASSANDRA',
   'Aku ingat kamu lahir...', 'Menurutku...', quoted user text, and code blocks -> 0 false positives).
3. Third-party subject attribution (owner asking about Cici: prevents attributing Cici's facts to
   'kamu'/'aku' and prevents leaking Aris's facts onto Cici).
4. Known-person speaker ('person' / 'known_person') and guest/unknown speaker perspective isolation.
5. Multi-intent factual & date answers: complete slots + accurate perspective + 0 generic closing questions.
6. Unnecessary follow-up question suppression on completed tasks and gratitude/closing messages.
7. Preservation of meaningful reflective follow-up questions & genuine ambiguity clarification questions.
8. Production runtime profile invariant: Gemma 4 E4B Full-VRAM D3 stays primary with reasoning_mode='off'.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.person_extractor import PersonExtractor
from continual_learning.person_registry import PersonRegistry
from core.speaker_identity import ActiveSpeakerContext
from core.conversation_depth import (
    ConversationDepthController,
    ConversationLevel,
    QuestionStrategy,
    ResponseLength,
)
from core.conversation_policy import strip_generic_closing_questions
from core.deliberate_response import (
    MAX_COMPLETENESS_REVISIONS,
    PerspectiveContext,
    build_perspective_guidance,
    check_perspective_consistency,
    decompose_user_intent,
    enrich_slots_with_verified_grounding,
    validate_answer_completeness,
)
from core.inference import InferenceEngine
from core.model_loader import MemorySnapshot, ModelLoader

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class _ScriptedBackend:
    """Deterministic multi-turn mock llama.cpp backend for bounded revision tests."""

    active_model_id = "gemma4-e4b-q4-k-m-full-vram"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    runtime_version = "llama.cpp-test"
    model_sha256 = "sha256-test"
    adapter_sha256 = None
    is_loaded = True

    def __init__(self, replies: Sequence[str]) -> None:
        self._replies = list(replies)
        self.requests: list[Any] = []
        self.server_manager = SimpleNamespace(
            config=SimpleNamespace(reasoning_mode="off", no_mmproj=True, mmproj_path=None),
            vision_enabled=False,
        )

    def load(self) -> None:
        return None

    def unload(self) -> None:
        return None

    def _memory_probe(self) -> MemorySnapshot:
        return MemorySnapshot(4096.0, 4096.0, 12288.0, 3200.0, 3200.0, 3300.0, 2800.0, 6144.0)

    def generate(self, req: Any, **_kw: Any) -> Any:
        self.requests.append(req)
        idx = min(len(self.requests) - 1, len(self._replies) - 1)
        reply = self._replies[idx]
        return SimpleNamespace(
            text=reply,
            content=reply,
            latency_ms=12.0,
            prompt_tokens=160,
            generated_tokens=max(1, len(reply.split())),
            peak_vram_mb=5050.0,
            device=self.device,
            dtype=self.dtype_name,
            thinking_disabled=True,
            tokens_per_second=45.0,
            runtime_backend="llama.cpp",
            runtime_version=self.runtime_version,
            model_sha256=self.model_sha256,
            tool_calls=(),
            finish_reason="stop",
        )


def _seed_owner_and_cici(db_path: Path) -> MemoryManager:
    mm = MemoryManager(db_path=db_path)
    mm.save_candidates_batch(
        [
            MemoryCandidate("profile", "profile.full_name", "Muhamad Aris Setiawan", 0.96, 0.95),
            MemoryCandidate("profile", "profile.name", "Aris", 0.95, 0.92),
            MemoryCandidate("profile", "profile.preferred_name", "Aris", 0.96, 0.95),
            MemoryCandidate("profile", "profile.birth_date", "2005-09-01", 0.96, 0.95),
            MemoryCandidate("education", "education.institution", "UDINUS Semarang", 0.92, 0.90),
            MemoryCandidate("education", "education.major", "Teknik Informatika", 0.92, 0.90),
            MemoryCandidate("education", "education.current_semester", "Semester 5", 0.92, 0.90),
            MemoryCandidate("experience", "experience.internship.program", "Bengkel Koding", 0.92, 0.90),
            MemoryCandidate("experience", "experience.internship.role", "Asisten mengajar dosen", 0.90, 0.88),
        ]
    )
    PersonExtractor(mm).learn(
        "Aku punya pacar, namanya Cinta Dina Puspita, biasa dipanggil orang Cinta, tapi aku manggilnya Cici.",
        source_request_id="seed-cici-rel",
    )
    MemoryExtractor(mm).process_turn(
        user_message="Jadi Cici itu kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        assistant_response="Dicatat.",
        source_request_id="seed-cici-edu",
    )
    return mm


def _make_engine(mm: MemoryManager, backend: _ScriptedBackend) -> InferenceEngine:
    retriever = MemoryRetriever(mm, top_k=4, max_context_tokens=360)
    engine = InferenceEngine(
        model_loader=ModelLoader(model_id="gemma4-e4b-q4-k-m-full-vram", project_root=PROJECT_ROOT),
        llama_backend=backend,
        memory_retriever=retriever,
        personal_fact_resolver=None,
        active_backend_name="llama.cpp",
        max_memory_context_tokens=360,
        max_new_tokens=256,
        deep_max_new_tokens=448,
    )
    engine._fact_resolver = None
    return engine


# ---------------------------------------------------------------------------
# 1. Owner Pronouns & Valid Assistant Self-Reference
# ---------------------------------------------------------------------------


def test_perspective_catches_owner_first_person_inversions() -> None:
    ctx = PerspectiveContext(
        assistant_name="CASSANDRA",
        speaker_role="owner",
        speaker_name="Aris",
        owner_name="Aris",
        owner_full_name="Muhamad Aris Setiawan",
        owner_fact_values=("Muhamad Aris Setiawan", "UDINUS Semarang", "Teknik Informatika", "Bengkel Koding"),
        subject_scope="DEVICE_OWNER",
    )

    bad_cases = [
        ("Nama lengkapku Muhamad Aris Setiawan.", "assistant_claimed_user_name_field"),
        ("Namaku Muhamad Aris Setiawan.", "assistant_claimed_person_name"),
        ("Aku adalah Muhamad Aris Setiawan.", "assistant_claimed_person_identity"),
        ("Aku sekarang berusia 21 tahun.", "assistant_claimed_user_age"),
        ("Umurku saat ini 21 tahun.", "assistant_claimed_user_age"),
        ("Tanggal lahirku 1 September 2005.", "assistant_claimed_user_birth_date"),
        ("Aku lahir tanggal 1 September 2005.", "assistant_claimed_user_birth_date"),
        ("Ulang tahunku berikutnya jatuh pada 1 September 2027.", "assistant_claimed_user_birth_date"),
        ("Aku kuliah di UDINUS Semarang.", "assistant_claimed_personal_attribute"),
        ("Jurusanku Teknik Informatika dan magangku di Bengkel Koding.", "assistant_claimed_personal_attribute"),
    ]
    for draft, expected_code in bad_cases:
        res = check_perspective_consistency(draft, ctx)
        assert res.passed is False, f"Expected violation for: {draft}"
        assert any(v.code == expected_code for v in res.violations), (
            f"Expected {expected_code} in {[v.code for v in res.violations]} for: {draft}"
        )
        assert "REVISI TERKONTROL PERSPEKTIF" in res.revision_instruction


def test_perspective_preserves_valid_owner_pronouns_and_assistant_self_reference() -> None:
    ctx = PerspectiveContext(
        assistant_name="CASSANDRA",
        speaker_role="owner",
        speaker_name="Aris",
        owner_name="Aris",
        owner_full_name="Muhamad Aris Setiawan",
        owner_fact_values=("Muhamad Aris Setiawan", "UDINUS Semarang", "Teknik Informatika", "Bengkel Koding"),
        third_party_names=("Cinta Dina Puspita", "Cici"),
        third_party_fact_values=("UNNES", "Kesehatan Masyarakat"),
        subject_scope="DEVICE_OWNER",
    )

    valid_cases = [
        "Nama lengkapmu Muhamad Aris Setiawan.",
        "Kamu sekarang berusia 21 tahun, dan ulang tahunmu berikutnya jatuh pada 1 September 2027.",
        "Aku CASSANDRA, asisten AI lokalmu.",
        "Namaku CASSANDRA.",
        "Aku adalah asisten AI milik Aris.",
        "Aku ingat kamu lahir tanggal 1 September 2005, jadi umurmu sekarang 21 tahun.",
        "Aku bisa membantu menganalisis kode Python ini dan memperbaiki bug-nya.",
        "Menurutku, pendekatan hybrid RAG lebih akurat untuk kebutuhanmu.",
        "Aku belum menyimpan informasi tanggal lahirmu di memori lokal.",
        "Aku tahu tentang Cici dari ceritamu, dia Cinta Dina Puspita, pasanganmu.",
        'Tadi kamu bilang "Aku kuliah di UDINUS", itu sudah aku catat.',
        "Ini contoh kode:\n```python\numurku = 21\nnama_lengkapku = 'Aris'\n```\nKamu bisa langsung jalankan.",
    ]
    for reply in valid_cases:
        res = check_perspective_consistency(reply, ctx)
        assert res.passed is True, f"Unexpected false positive for '{reply}': {res.violation_messages}"


# ---------------------------------------------------------------------------
# 2. Third-Party, Known-Person, and Guest Perspective Isolation
# ---------------------------------------------------------------------------


def test_perspective_third_party_subject_attribution() -> None:
    ctx = PerspectiveContext(
        assistant_name="CASSANDRA",
        speaker_role="owner",
        speaker_name="Aris",
        owner_name="Aris",
        owner_full_name="Muhamad Aris Setiawan",
        owner_fact_values=("UDINUS Semarang", "Teknik Informatika", "Bengkel Koding"),
        third_party_names=("Cinta Dina Puspita", "Cici", "Cinta"),
        third_party_fact_values=("UNNES", "Kesehatan Masyarakat"),
        subject_scope="THIRD_PARTY_PERSON",
    )

    # Valid third-party answers
    assert check_perspective_consistency(
        "Cici (Cinta Dina Puspita) adalah pasanganmu. Dia kuliah di UNNES jurusan Kesehatan Masyarakat.",
        ctx,
    ).passed is True
    assert check_perspective_consistency(
        "Kamu kuliah di UDINUS Semarang, sedangkan Cici kuliah di UNNES.",
        ctx,
    ).passed is True

    # Invalid: attributing Cici's facts/name to 'kamu' (Aris)
    r1 = check_perspective_consistency("Kamu kuliah di UNNES jurusan Kesehatan Masyarakat.", ctx)
    assert r1.passed is False
    assert any(v.code == "third_party_fact_attributed_to_speaker" for v in r1.violations)

    r2 = check_perspective_consistency("Nama lengkapmu Cinta Dina Puspita.", ctx)
    assert r2.passed is False
    assert any(v.code == "third_party_name_attributed_to_speaker" for v in r2.violations)

    # Invalid: leaking Aris's internship onto Cici
    r3 = check_perspective_consistency(
        "Cici kuliah di UNNES dan sedang menjalani magang di Bengkel Koding.",
        ctx,
    )
    assert r3.passed is False
    assert any(v.code == "owner_fact_leaked_to_third_party" for v in r3.violations)


def test_perspective_known_person_and_guest_speakers() -> None:
    # Known person (Cici) speaking directly
    known_ctx = PerspectiveContext(
        assistant_name="CASSANDRA",
        speaker_role="person",
        speaker_name="Cici",
        speaker_aliases=("Cinta Dina Puspita", "Cici", "Cinta"),
        owner_name="Aris",
        owner_full_name="Muhamad Aris Setiawan",
        owner_fact_values=("UDINUS Semarang", "Teknik Informatika", "Bengkel Koding"),
        third_party_fact_values=("UNNES", "Kesehatan Masyarakat"),
    )
    assert check_perspective_consistency(
        "Hai Cici! Kamu kuliah di UNNES jurusan Kesehatan Masyarakat.",
        known_ctx,
    ).passed is True
    assert "BUKAN pemilik perangkat" in build_perspective_guidance(known_ctx)

    r_own = check_perspective_consistency(
        "Kamu kuliah di UDINUS Semarang dan magang di Bengkel Koding.",
        known_ctx,
    )
    assert r_own.passed is False
    assert any(v.code == "owner_fact_attributed_to_non_owner_speaker" for v in r_own.violations)

    r_self = check_perspective_consistency("Namaku Cici.", known_ctx)
    assert r_self.passed is False
    assert any(v.code == "assistant_claimed_person_name" for v in r_self.violations)

    # Guest / unknown speaker
    guest_ctx = PerspectiveContext(
        assistant_name="CASSANDRA",
        speaker_role="unknown",
        speaker_name="",
        owner_name="Aris",
        owner_full_name="Muhamad Aris Setiawan",
        owner_fact_values=("UDINUS Semarang", "Bengkel Koding"),
    )
    assert check_perspective_consistency(
        "Halo! Aku CASSANDRA. Aku belum menyimpan informasi pribadimu di memori lokal.",
        guest_ctx,
    ).passed is True
    r_leak = check_perspective_consistency(
        "Nama lengkapmu Muhamad Aris Setiawan dan kamu kuliah di UDINUS Semarang.",
        guest_ctx,
    )
    assert r_leak.passed is False
    assert any(v.code in ("guest_owner_fact_leak", "owner_fact_attributed_to_non_owner_speaker") for v in r_leak.violations)


# ---------------------------------------------------------------------------
# 3. End-to-End Bounded Revision on Single-Fact & Multi-Intent Queries
# ---------------------------------------------------------------------------


def test_end_to_end_single_fact_and_multi_intent_perspective_repair(tmp_path: Path) -> None:
    mm = _seed_owner_and_cici(tmp_path / "polish_e2e.db")

    # 3a. Single-fact QUICK turn with inverted draft -> 1 bounded revision fixes it cleanly
    backend_quick = _ScriptedBackend(
        [
            "Nama lengkapku Muhamad Aris Setiawan.",
            "Nama lengkapmu Muhamad Aris Setiawan.",
        ]
    )
    engine_quick = _make_engine(mm, backend_quick)
    res_q = engine_quick.generate_reply("Siapa nama lengkapku?", history=[])
    assert "Nama lengkapmu Muhamad Aris Setiawan" in res_q.response_text
    assert "Nama lengkapku" not in res_q.response_text
    assert res_q.response_text.count("?") == 0
    assert len(backend_quick.requests) == 2
    tel_q = (res_q.deliberate_telemetry or {})
    assert tel_q.get("revision_count") == MAX_COMPLETENESS_REVISIONS
    assert tel_q.get("perspective_passed") is True

    # 3b. Clean QUICK turn -> ZERO extra revision calls
    backend_clean = _ScriptedBackend(["Nama lengkapmu Muhamad Aris Setiawan."])
    engine_clean = _make_engine(mm, backend_clean)
    res_c = engine_clean.generate_reply("Siapa nama lengkapku?", history=[])
    assert len(backend_clean.requests) == 1
    assert (res_c.deliberate_telemetry or {}).get("revision_count") == 0
    assert (res_c.deliberate_telemetry or {}).get("perspective_passed") is True

    # 3c. Three-part multi-intent DELIBERATE turn with inverted age/pronoun + robotic closing
    backend_multi = _ScriptedBackend(
        [
            "Nama lengkapku Muhamad Aris Setiawan. Aku kuliah di UDINUS Semarang dan magangku di Bengkel Koding. Ada lagi yang bisa aku bantu?",
            "Nama lengkapmu Muhamad Aris Setiawan. Kamu kuliah di UDINUS Semarang dan mengikuti magang Bengkel Koding. Ada lagi yang bisa aku bantu hari ini?",
        ]
    )
    engine_multi = _make_engine(mm, backend_multi)
    res_m = engine_multi.generate_reply(
        "Siapa nama lengkapku, di mana aku kuliah, dan apa program magangku?",
        history=[],
    )
    assert "Nama lengkapmu Muhamad Aris Setiawan" in res_m.response_text
    assert "UDINUS Semarang" in res_m.response_text
    assert "Bengkel Koding" in res_m.response_text
    assert "Nama lengkapku" not in res_m.response_text
    assert "ada lagi yang bisa aku bantu" not in res_m.response_text.lower()
    assert res_m.response_text.count("?") == 0
    assert len(backend_multi.requests) == 2
    assert (res_m.deliberate_telemetry or {}).get("validation_passed") is True
    assert (res_m.deliberate_telemetry or {}).get("perspective_passed") is True


def test_end_to_end_known_person_speaker_engine_perspective(tmp_path: Path) -> None:
    mm = _seed_owner_and_cici(tmp_path / "polish_known_speaker.db")
    owner = mm.profiles.get_owner()
    mm.rename_profile(owner.profile_id, "Aris", actor=owner)
    speaker_ctx = ActiveSpeakerContext(PersonRegistry(mm))
    speaker_ctx.handle("namaku Rara")
    mm.profile_context.activate(speaker_ctx.speaker.profile_id, speaker_ctx.speaker)
    assert mm.active_speaker.role.value == "person"
    assert mm.active_speaker.name == "Rara"

    backend = _ScriptedBackend(
        [
            "Kamu kuliah di UDINUS Semarang dan magang di Bengkel Koding.",
            "Aku CASSANDRA. Aku belum menyimpan info tempat kuliahmu di ruang memorimu saat ini.",
        ]
    )
    engine = _make_engine(mm, backend)
    res = engine.generate_reply("Halo, aku kuliah di mana ya?", history=[])
    assert "UDINUS" not in res.response_text
    assert "Bengkel Koding" not in res.response_text
    assert len(backend.requests) == 2
    assert (res.deliberate_telemetry or {}).get("perspective_passed") is True


# ---------------------------------------------------------------------------
# 4. Unnecessary Closing Questions vs Preserved Reflective & Clarification Qs
# ---------------------------------------------------------------------------


def test_gratitude_and_completed_tasks_suppress_unnecessary_followup_questions(tmp_path: Path) -> None:
    ctrl = ConversationDepthController()

    # Gratitude & simple closings -> max_questions=0, VERY_SHORT, warm
    for msg in (
        "Terima kasih, Cassandra.",
        "Makasih banyak ya Cassandra!",
        "Oke sip, paham.",
        "Selamat tidur Cassandra.",
    ):
        strat = ctrl.decide(msg, history=[{"role": "user", "content": "Halo"}, {"role": "assistant", "content": "Hai Aris!"}])
        assert strat.reason == "gratitude_or_closing_ack", f"Failed on {msg}: {strat.reason}"
        assert strat.max_questions == 0
        assert strat.question_strategy == QuestionStrategy.NONE
        assert strat.response_length == ResponseLength.VERY_SHORT

    # End-to-end thank-you strips robotic closing question while keeping warmth
    mm = _seed_owner_and_cici(tmp_path / "polish_thanks.db")
    backend = _ScriptedBackend(["Sama-sama, Aris! Senang bisa membantu. Ada lagi yang bisa aku bantu hari ini?"])
    engine = _make_engine(mm, backend)
    res = engine.generate_reply("Terima kasih, Cassandra.", history=[])
    assert "Sama-sama, Aris" in res.response_text
    assert res.response_text.count("?") == 0
    assert "ada lagi yang bisa aku bantu" not in res.response_text.lower()

    # Completed coding multi-intent task strips boilerplate closing offer while keeping code intact
    coding_reply = (
        "Bug-nya terjadi karena pembagian dengan nol saat daftar angka kosong.\n\n"
        "```python\ndef avg(nums):\n    return sum(nums) / len(nums) if nums else 0.0\n```\n\n"
        "Contoh test: assert avg([]) == 0.0.\n\n"
        "Jika ada kode lain yang perlu saya tinjau, beri tahu saya ya. Ada lagi yang bisa aku bantu?"
    )
    backend_code = _ScriptedBackend([coding_reply])
    engine_code = _make_engine(mm, backend_code)
    res_code = engine_code.generate_reply(
        "Temukan bug pada kode Python berikut, perbaiki kodenya, dan berikan contoh test:\n"
        "```python\ndef avg(nums):\n    return sum(nums) / len(nums)\n```",
        history=[],
    )
    assert "def avg" in res_code.response_text
    assert "assert avg" in res_code.response_text
    assert "beri tahu saya ya" not in res_code.response_text.lower()
    assert "ada lagi yang bisa aku bantu" not in res_code.response_text.lower()
    assert res_code.response_text.count("?") == 0


def test_reflective_followups_and_genuine_clarifications_are_preserved(tmp_path: Path) -> None:
    mm = _seed_owner_and_cici(tmp_path / "polish_reflective.db")

    # 1. Reflective emotional sharing preserves meaningful reflective question
    reflective_reply = (
        "Kedengarannya berat banget ya saat hasil kerja nggak sesuai harapan sendiri. "
        "Nggak apa-apa kok kalau kamu merasa kecewa dulu.\n\n"
        "Bagian mana yang paling bikin kamu kecewa sekarang?"
    )
    backend_ref = _ScriptedBackend([reflective_reply])
    engine_ref = _make_engine(mm, backend_ref)
    res_ref = engine_ref.generate_reply("Aku sebenarnya kecewa dengan hasil kerjaku sendiri.", history=[])
    assert res_ref.conversation_level == ConversationLevel.REFLECTIVE.value
    assert "Bagian mana yang paling bikin kamu kecewa sekarang?" in res_ref.response_text
    assert res_ref.response_text.count("?") == 1

    # 2. Reflective mode strips ONLY robotic helpdesk boilerplate, keeping the empathic question
    mixed_ref = (
        "Aku dengar kamu lagi capek banget soal ini. "
        "Kamu ingin cerita dulu, atau kita coba cari jalan keluarnya bareng? "
        "Ada lagi yang bisa aku bantu hari ini?"
    )
    cleaned_mixed = strip_generic_closing_questions(mixed_ref, preserve_reflective=True)
    assert "Kamu ingin cerita dulu, atau kita coba cari jalan keluarnya bareng?" in cleaned_mixed
    assert "ada lagi yang bisa aku bantu" not in cleaned_mixed.lower()

    # 3. Genuine clarification question on ambiguous entity is preserved
    b1, _ = mm.longitudinal.upsert_person(
        canonical_name="Budi Santoso",
        aliases=["Budi"],
        relationship_to_user="friend",
        disambiguator="SMP",
    )
    mm.longitudinal.upsert_person(
        canonical_name="Budi Pratama",
        aliases=["Budi"],
        relationship_to_user="friend",
        disambiguator="SMA",
        separate_from=[b1.person_id],
    )
    backend_ambig = _ScriptedBackend(["Budi yang mana ya?"])
    engine_ambig = _make_engine(mm, backend_ambig)
    res_ambig = engine_ambig.generate_reply("Bagaimana kabar Budi sekarang?", history=[])
    assert res_ambig.response_text.count("?") >= 1
    assert "maksudmu" in res_ambig.response_text.lower()
    assert res_ambig.used_model is False

    # 4. Genuine clarification question on ambiguous retrospective save (2 unrelated prior fact turns) is preserved
    res_save_ambig = engine_ambig.generate_reply(
        "Simpan itu ke memori.",
        history=[
            {"role": "user", "content": "Aku tinggal di Semarang."},
            {"role": "assistant", "content": "Oke, noted."},
            {"role": "user", "content": "Hobiku bermain gitar akustik."},
            {"role": "assistant", "content": "Keren banget!"},
        ],
    )
    assert res_save_ambig.response_text.count("?") >= 1
    assert res_save_ambig.used_model is False


def test_multi_intent_validator_combines_slot_and_perspective_checks(tmp_path: Path) -> None:
    mm = _seed_owner_and_cici(tmp_path / "polish_val.db")
    decomp = decompose_user_intent(
        "Tanggal lahirku berapa, berapa umurku sekarang, dan kapan ulang tahunku berikutnya?",
        reference_date=date(2026, 12, 18),
    )
    slots, sched, grounding = enrich_slots_with_verified_grounding(
        decomp,
        memory_manager=mm,
        reference_date=date(2026, 12, 18),
    )
    assert sched is not None
    assert "sudut pandang 'kamu'/'-mu'" in grounding

    ctx = PerspectiveContext(
        speaker_role="owner",
        speaker_name="Aris",
        owner_name="Aris",
        owner_full_name="Muhamad Aris Setiawan",
        subject_scope="DEVICE_OWNER",
    )

    # All slots present, BUT wrong 1st-person age -> validator catches it!
    bad_draft = (
        "Tanggal lahirmu 1 September 2005. Aku sekarang berusia 21 tahun, "
        "dan ulang tahunmu berikutnya jatuh pada 1 September 2027."
    )
    val_bad = validate_answer_completeness(
        bad_draft,
        decomposition=decomp,
        enriched_slots=slots,
        perspective_context=ctx,
    )
    assert val_bad.passed is False
    assert val_bad.needs_revision is True
    assert val_bad.perspective_passed is False
    assert any("assistant_claimed_user_age" in v for v in val_bad.perspective_violations)
    assert "PERBAIKI PERSPEKTIF" in val_bad.revision_instruction

    # Corrected draft -> passes 100%
    good_draft = (
        "Tanggal lahirmu 1 September 2005. Kamu sekarang berusia 21 tahun, "
        "dan ulang tahunmu berikutnya jatuh pada 1 September 2027."
    )
    val_good = validate_answer_completeness(
        good_draft,
        decomposition=decomp,
        enriched_slots=slots,
        perspective_context=ctx,
    )
    assert val_good.passed is True
    assert val_good.perspective_passed is True
    assert val_good.missing_slots == ()


def test_third_party_query_never_creates_owner_slots_or_leaks_owner_major(tmp_path: Path) -> None:
    """Regression from live Test H: 'Cici kuliah di mana dan ambil jurusan apa?' must NEVER
    create DEVICE_OWNER slots (like owner_major=Teknik Informatika)."""
    decomp = decompose_user_intent(
        "Cici kuliah di mana dan ambil jurusan apa?",
        known_person_names=("Cinta Dina Puspita", "Cici", "Cinta"),
    )
    assert decomp.needs_personal_retrieval is True
    assert all(s.subject != "DEVICE_OWNER" for s in decomp.required_slots)

    mm = _seed_owner_and_cici(tmp_path / "polish_third_party_cici.db")
    backend = _ScriptedBackend(["Cici kuliah di UNNES dan mengambil prodi Kesehatan Masyarakat."])
    engine = _make_engine(mm, backend)
    res = engine.generate_reply("Cici kuliah di mana dan ambil jurusan apa?", history=[])
    assert "UNNES" in res.response_text
    assert "Kesehatan Masyarakat" in res.response_text
    assert "Teknik Informatika" not in res.response_text
    assert "UDINUS" not in res.response_text
    assert len(backend.requests) == 1
    sys_txt = "\n".join(m["content"] for m in backend.requests[-1].messages if m["role"] == "system")
    assert "DATA TERVERIFIKASI & KALKULASI DETERMINISTIK MILIK PENGGUNA" not in sys_txt


def test_production_runtime_profile_preserves_gemma_d3_reasoning_off() -> None:
    rt_path = PROJECT_ROOT / "configs" / "runtime_profiles.json"
    data = json.loads(rt_path.read_text(encoding="utf-8"))
    primary_id = data.get("primary_model_id")
    profiles = {p["model_id"]: p for p in data.get("profiles", [])}
    assert primary_id == "gemma4-e4b-q4-k-m-text-fullvram"
    assert profiles[primary_id]["reasoning_mode"] == "off"
    assert (PROJECT_ROOT / "configs" / "experimental_gemma4_thinking_profile.json").exists()
