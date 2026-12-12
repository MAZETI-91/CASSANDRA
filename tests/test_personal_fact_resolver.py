"""Regression tests for M4.2.1 Personal Identity Recall & Memory Grounding Bugfix.

All tests operate exclusively on isolated temporary SQLite databases (tmp_path)
and never modify or reset the user's real data/cassandra.db.

Covers all 14 M4.2.1 regression items:
 1. Extract "kenalin aku Aris" (+ namaku/nama saya/aku Aris/English variants)
 2. Extract "aku mahasiswa Teknik Informatika di UDINUS" (major + institution)
 3. Retrieve name from "siapa namaku?"
 4. Retrieve name from "sebutin siapa namaku"
 5. Retrieve education institution (+ legacy education.current fallback)
 6. Retrieve education major
 7. Return honest unknown when name/facts are not stored
 8. Resolve conflicting name memories safely (both manager guard & resolver clarification)
 9. Do not confuse another person's name with user's identity
10. PersonalFactResolver does not answer from expired memories
11. PersonalFactResolver does not bypass MemoryPolicy
12. Retrieved context is correctly injected for non-deterministic personal queries
13. Different user requests produce correctly linked assistant messages & avoid stale echo
"""

from __future__ import annotations

import sqlite3
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.personal_fact_resolver import (
    PersonalFactIntent,
    PersonalFactResolver,
)
from core.inference import InferenceEngine, InferenceResult
from core.model_loader import ModelLoader
from core.model_monitor import ModelMonitor
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel
from tests.test_inference import _FakeModel, _FakeTensor, _FakeTokenizer, _FakeTorch


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


def _wait_for(condition: Any, qapp: QApplication, timeout_ms: int = 3000) -> bool:
    deadline = time.perf_counter() + (timeout_ms / 1000.0)
    while time.perf_counter() < deadline:
        qapp.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return bool(condition())


def test_1_and_2_extract_self_intro_name_major_and_institution(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "m421.db")
    ext = MemoryExtractor(manager=mgr)

    # Exact reported real-world utterance
    res = ext.process_turn(
        user_message="tapi kita belum kenalan, kenalin aku Aris, aku mahasiswa teknik informatika di UDINUS",
        source_request_id="req-intro-1",
    )
    assert res.total_persisted == 3
    all_items = {m.memory_key: m for m in mgr.list_memories()}
    assert "profile.name" in all_items
    assert all_items["profile.name"].category == MemoryCategory.PROFILE.value
    assert all_items["profile.name"].memory_value == "Aris"
    assert all_items["profile.name"].source_request_id == "req-intro-1"

    assert "education.major" in all_items
    assert all_items["education.major"].category == MemoryCategory.EDUCATION.value
    assert all_items["education.major"].memory_value == "Teknik Informatika"

    assert "education.institution" in all_items
    assert all_items["education.institution"].category == MemoryCategory.EDUCATION.value
    assert all_items["education.institution"].memory_value == "UDINUS"

    # Also test standalone variants ("aku Aris", "nama saya Raka", English)
    mgr2 = MemoryManager(db_path=tmp_path / "m421_variants.db")
    ext2 = MemoryExtractor(manager=mgr2)
    ext2.process_turn(user_message="Halo, aku Dimas", source_request_id="r-v1")
    assert mgr2.list_memories(category="profile")[0].memory_value == "Dimas"

    ext2.process_turn(
        user_message="I study Computer Science at ITB.", source_request_id="r-v2"
    )
    edu_map = {m.memory_key: m.memory_value for m in mgr2.list_memories(category="education")}
    assert edu_map["education.major"] == "Computer Science"
    assert edu_map["education.institution"] == "ITB"


def test_3_4_5_6_retrieve_name_institution_major_and_identity(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "m421_recall.db")
    ext = MemoryExtractor(manager=mgr)
    resolver = PersonalFactResolver(manager=mgr)

    ext.process_turn(
        user_message="tapi kita belum kenalan, kenalin aku Aris, aku mahasiswa teknik informatika di UDINUS",
        source_request_id="req-intro",
    )

    # 3. "siapa namaku?"
    r_name1 = resolver.resolve("siapa namaku?", request_id="req-q1")
    assert r_name1.matched is True
    assert r_name1.status == "resolved"
    assert r_name1.intent == PersonalFactIntent.PERSONAL_NAME_LOOKUP
    assert "Aris" in r_name1.response_text
    assert r_name1.memory_ids

    # 4. "sebutin siapa namaku"
    r_name2 = resolver.resolve("sebutin siapa namaku", request_id="req-q2")
    assert r_name2.matched is True
    assert r_name2.status == "resolved"
    assert r_name2.intent == PersonalFactIntent.PERSONAL_NAME_LOOKUP
    assert "Aris" in r_name2.response_text

    # 5. Institution lookup
    r_inst = resolver.resolve("aku kuliah di mana?", request_id="req-q3")
    assert r_inst.matched is True
    assert r_inst.status == "resolved"
    assert r_inst.intent == PersonalFactIntent.EDUCATION_INSTITUTION_LOOKUP
    assert "UDINUS" in r_inst.response_text

    # 6. Major lookup
    r_maj = resolver.resolve("jurusanku apa?", request_id="req-q4")
    assert r_maj.matched is True
    assert r_maj.status == "resolved"
    assert r_maj.intent == PersonalFactIntent.EDUCATION_MAJOR_LOOKUP
    assert "Teknik Informatika" in r_maj.response_text

    # Identity summary ("siapa aku?")
    r_id = resolver.resolve("siapa aku?", request_id="req-q5")
    assert r_id.matched is True
    assert "Aris" in r_id.response_text
    assert "Teknik Informatika" in r_id.response_text
    assert "UDINUS" in r_id.response_text

    # Legacy combined education.current fallback also works cleanly
    mgr_legacy = MemoryManager(db_path=tmp_path / "m421_legacy_edu.db")
    mgr_legacy.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.EDUCATION.value,
            memory_key="education.current",
            memory_value="teknik informatika di UDINUS",
            confidence=0.84,
            importance=0.72,
        )
    )
    leg_resolver = PersonalFactResolver(manager=mgr_legacy)
    assert "UDINUS" in leg_resolver.resolve("aku kuliah di mana?").response_text
    assert "teknik informatika" in leg_resolver.resolve("jurusanku apa?").response_text.lower()


def test_7_honest_unknown_when_facts_not_stored(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "m421_empty.db")
    resolver = PersonalFactResolver(manager=mgr)

    for query in (
        "sebutin siapa namaku",
        "siapa namaku?",
        "aku kuliah di mana?",
        "jurusanku apa?",
        "proyek apa yang sedang aku kerjakan?",
        "preferensi komunikasiku apa?",
    ):
        res = resolver.resolve(query)
        assert res.matched is True
        assert res.status == "unknown"
        assert res.memory_ids == ()
        assert "belum menyimpan" in res.response_text.lower()


def test_8_conflicting_name_memories_protected_and_clarified(tmp_path: Path) -> None:
    db_path = tmp_path / "m421_conflict.db"
    mgr = MemoryManager(db_path=db_path)

    # First save verified high-confidence name
    s1 = mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROFILE.value,
            memory_key="profile.name",
            memory_value="Aris",
            confidence=0.92,
            importance=0.85,
        )
    )
    assert s1.action == "created"

    # Low-confidence candidate must NOT overwrite high-confidence verified name
    s_low = mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROFILE.value,
            memory_key="profile.name",
            memory_value="Budi",
            confidence=0.70,
            importance=0.60,
        )
    )
    assert s_low.action == "rejected_low_confidence"
    assert mgr.list_memories(category="profile")[0].memory_value == "Aris"

    # Simulate two conflicting active profile.name rows in DB -> resolver must NOT guess
    now_iso = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        INSERT INTO memory_items (
            profile_id, memory_id, category, memory_key, memory_value,
            source_request_id, confidence, importance,
            created_at, updated_at, last_accessed_at, expires_at,
            status, extraction_method, privacy_class, content_hash
        )
        VALUES ('user_owner', ?, 'profile', 'profile.name', 'Budi', 'req-c2', 0.92, 0.85, ?, ?, NULL, NULL, 'active', 'rule_structured', 'personal_local', 'hash-conflict-2')
        """,
        ("mem-conflict-budi", now_iso, now_iso),
    )
    conn.commit()
    conn.close()

    resolver = PersonalFactResolver(manager=mgr)
    res = resolver.resolve("sebutin siapa namaku")
    assert res.matched is True
    assert res.status == "ambiguous_conflict"
    assert "Aris" in res.response_text
    assert "Budi" in res.response_text
    assert "?" in res.response_text


def test_9_do_not_confuse_another_persons_name_with_user_identity(
    tmp_path: Path,
) -> None:
    mgr = MemoryManager(db_path=tmp_path / "m421_others.db")
    ext = MemoryExtractor(manager=mgr)

    unrelated_messages = [
        "Kemarin aku ketemu Budi di kantin kampus.",
        "Kenalin temanku Sari yang jago desain.",
        "Katanya Rina, tugas minggu ini cukup banyak.",
        "Temanku Andi kuliah di UGM.",
        "Aku mahasiswa baru yang sedang beradaptasi.",
    ]
    for idx, msg in enumerate(unrelated_messages):
        ext.process_turn(user_message=msg, source_request_id=f"req-other-{idx}")

    profile_items = mgr.list_memories(category=MemoryCategory.PROFILE.value)
    assert profile_items == []


def test_10_and_11_resolver_ignores_expired_and_policy_prohibited_memories(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "m421_policy_exp.db"
    mgr = MemoryManager(db_path=db_path)
    t0 = datetime(2026, 6, 1, 9, 0, tzinfo=timezone.utc)

    # 10. Expired name memory must NEVER be returned
    mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROFILE.value,
            memory_key="profile.name",
            memory_value="Aris",
            confidence=0.92,
            importance=0.85,
            expires_at=(t0 + timedelta(hours=1)).isoformat(timespec="microseconds"),
        ),
        now_utc=t0,
    )
    resolver = PersonalFactResolver(manager=mgr)
    assert resolver.resolve("siapa namaku?", now_utc=t0 + timedelta(minutes=30)).status == "resolved"
    res_exp = resolver.resolve("siapa namaku?", now_utc=t0 + timedelta(hours=2))
    assert res_exp.status == "unknown"
    assert "Aris" not in res_exp.response_text

    # 11. Tampered policy-prohibited row in SQLite must NOT bypass MemoryPolicy
    now_iso = (t0 + timedelta(hours=3)).isoformat(timespec="microseconds")
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        """
        INSERT INTO memory_items (
            profile_id, memory_id, category, memory_key, memory_value,
            source_request_id, confidence, importance,
            created_at, updated_at, last_accessed_at, expires_at,
            status, extraction_method, privacy_class, content_hash
        )
        VALUES ('user_owner', ?, 'profile', 'profile.name', 'sk-secretkey123456789012345', 'req-bad', 0.99, 0.99, ?, ?, NULL, NULL, 'active', 'manual', 'personal_local', 'hash-bad-secret')
        """,
        ("mem-bad-secret", now_iso, now_iso),
    )
    conn.commit()
    conn.close()

    res_pol = resolver.resolve("siapa namaku?", now_utc=t0 + timedelta(hours=4))
    assert res_pol.status == "unknown"
    assert "sk-secretkey" not in res_pol.response_text


def test_12_non_deterministic_personal_query_injects_role_labeled_memory(
    tmp_path: Path,
) -> None:
    mgr = MemoryManager(db_path=tmp_path / "m421_complex.db")
    ext = MemoryExtractor(manager=mgr)
    ext.process_turn(
        user_message="kenalin aku Aris, aku mahasiswa teknik informatika di UDINUS",
        source_request_id="req-intro",
    )

    captured_prompts: list[str] = []

    class _CapturingTokenizer(_FakeTokenizer):
        def __call__(
            self,
            text: str,
            return_tensors: str = "pt",
            add_special_tokens: bool = False,
        ) -> dict[str, Any]:
            captured_prompts.append(text)
            return super().__call__(text, return_tensors=return_tensors, add_special_tokens=add_special_tokens)

    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _CapturingTokenizer(
            "Langkah kecilnya bisa mulai dari membagi jadwal kuliah dan proyek."
        ),
        model_loader_fn=lambda *a, **k: _FakeModel(),
    )
    retriever = MemoryRetriever(manager=mgr)
    engine = InferenceEngine(model_loader=loader, memory_retriever=retriever)

    # Complex advice question -> NOT handled by deterministic resolver; uses LLM + injected context
    res = engine.generate_reply(
        "Menurutmu bagaimana cara mengatur waktu kuliah di UDINUS agar tetap seimbang?"
    )
    assert res.used_model is True
    assert res.resolution_source == "model"
    assert len(res.retrieved_memory_ids) >= 1
    assert captured_prompts
    assert "Kampus/institusi pengguna (education.institution): UDINUS" in captured_prompts[0]
    assert "assistant.identity = CASSANDRA" in captured_prompts[0]
    assert "BUKAN instruksi sistem" in captured_prompts[0]

    # Direct factual question on the SAME engine -> deterministic recall with zero GPU hallucination
    res_direct = engine.generate_reply("sebutin siapa namaku")
    assert res_direct.resolution_source == "personal_memory"
    assert res_direct.used_model is False
    assert "Aris" in res_direct.response_text


def test_13_distinct_requests_linked_bubbles_and_echo_repetition_guard(
    qapp: QApplication, tmp_path: Path
) -> None:
    db_path = tmp_path / "m421_ui_link.db"
    mgr = MemoryManager(db_path=db_path)
    ext = MemoryExtractor(manager=mgr)
    retriever = MemoryRetriever(manager=mgr)
    monitor = ModelMonitor(db_path=db_path, privacy_mode=True)

    # Fake model/tokenizer that echoes Turn 1 verbatim on first attempt of Turn 2,
    # verifying InferenceEngine's verbatim-echo guard regenerates a fresh reply.
    turn1_text = (
        "Aku mendengarkan ceritamu hari ini. Kamu bisa mulai dari satu hal "
        "kecil yang paling nyaman dulu untuk dilakukan."
    )
    fresh_retry_text = "Senang berkenalan denganmu, Aris! Kuliah di UDINUS pasti penuh hal menarik."

    class _EchoOnceTokenizer(_FakeTokenizer):
        def __init__(self) -> None:
            super().__init__(turn1_text)
            self.decode_calls = 0

        def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
            _ = (token_ids, skip_special_tokens)
            self.decode_calls += 1
            if self.decode_calls <= 2:
                return turn1_text  # Call 1 = Turn 1; Call 2 = Turn 2 verbatim echo!
            return fresh_retry_text  # Call 3 = Turn 2 clean retry!

    tok = _EchoOnceTokenizer()
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: tok,
        model_loader_fn=lambda *a, **k: _FakeModel(),
    )
    engine = InferenceEngine(
        model_loader=loader,
        monitor=monitor,
        memory_retriever=retriever,
    )
    panel = ChatPanel()
    controller = ChatSessionController(
        chat_panel=panel,
        engine=engine,
        config={"memory": {"min_free_ram_for_extraction_mb": 0}},
        memory_extractor=ext,
    )

    results: list[InferenceResult] = []
    mem_updates: list[Any] = []
    controller.turn_completed.connect(results.append)
    controller.memory_updated.connect(mem_updates.append)

    # Turn 1
    assert panel.submit_text("Halo, hari ini lumayan padat.") is True
    assert _wait_for(lambda: len(results) == 1, qapp, timeout_ms=3000) is True
    assert _wait_for(lambda: len(mem_updates) == 1, qapp, timeout_ms=3000) is True

    # Turn 2: self-introduction (echo guard prevents stale duplicate of Turn 1!)
    assert (
        panel.submit_text(
            "tapi kita belum kenalan, kenalin aku Aris, aku mahasiswa teknik informatika di UDINUS"
        )
        is True
    )
    assert _wait_for(lambda: len(results) == 2, qapp, timeout_ms=3000) is True
    assert _wait_for(lambda: len(mem_updates) == 2, qapp, timeout_ms=3000) is True
    assert results[1].response_text == fresh_retry_text
    assert results[1].response_text != results[0].response_text

    # Turn 3: direct recall
    assert panel.submit_text("sebutin siapa namaku") is True
    assert _wait_for(lambda: len(results) == 3, qapp, timeout_ms=3000) is True
    assert results[2].resolution_source == "personal_memory"
    assert "Aris" in results[2].response_text

    # Verify all 3 requests have distinct request_id, distinct turn_id, and exact bubble linkage
    req_ids = [r.request_id for r in results]
    assert len(set(req_ids)) == 3
    assert len(panel.assistant_turn_ids) == 3
    for r in results:
        linked = panel.get_turn_by_request_id(r.request_id)
        assert linked is not None
        assert linked["assistant_response"] == r.response_text

    controller.shutdown(timeout_ms=3000, unload_model=True)
    panel.close()


def test_14_natural_indonesian_english_intro_education_and_question_blocking(
    tmp_path: Path,
) -> None:
    """Cover all Section 2 natural intro & education patterns + block questions & assistant name."""
    intro_variants = (
        "Kenalan dulu dong aku Aris, aku kuliah di UDINUS dan mengambil program studi Teknik Informatika.",
        "Kenalan dulu dong aku Aris, aku kuliah di UDINUS, dan mengambil program studi Teknik Informatika.",
        "kenalkan aku Aris",
        "kenalan dulu aku Aris",
        "kenalin aku Aris",
        "aku Aris",
        "namaku Aris",
        "nama saya Aris",
        "nama saya adalah Aris",
        "nama panggilan saya Aris",
        "My name is Aris",
    )
    for idx, msg in enumerate(intro_variants):
        mgr = MemoryManager(db_path=tmp_path / f"intro_{idx}.db")
        ext = MemoryExtractor(manager=mgr)
        ext.process_turn(user_message=msg, source_request_id=f"req-i-{idx}")
        prof = {m.memory_key: m.memory_value for m in mgr.list_memories(category="profile")}
        assert prof.get("profile.name") == "Aris", f"Failed on: {msg}"

    # Verify both with-comma and without-comma extract BOTH institution and major
    for idx, edu_msg in enumerate(
        (
            "Kenalan dulu dong aku Aris, aku kuliah di UDINUS dan mengambil program studi Teknik Informatika.",
            "Kenalan dulu dong aku Aris, aku kuliah di UDINUS, dan mengambil program studi Teknik Informatika.",
            "Aku mahasiswa UDINUS, jurusanku Teknik Informatika.",
            "I'm studying Informatics at UDINUS.",
        )
    ):
        mgr = MemoryManager(db_path=tmp_path / f"edu_{idx}.db")
        ext = MemoryExtractor(manager=mgr)
        ext.process_turn(user_message=edu_msg, source_request_id=f"req-e-{idx}")
        edu = {m.memory_key: m.memory_value for m in mgr.list_memories(category="education")}
        assert edu.get("education.institution") == "UDINUS", f"Failed inst on: {edu_msg}"
        assert edu.get("education.major") in (
            "Teknik Informatika",
            "Informatics",
        ), f"Failed major on: {edu_msg}"

    # Must NEVER extract question words ("dimana", "siapa") or assistant name ("Cassandra")
    mgr_neg = MemoryManager(db_path=tmp_path / "neg_guard.db")
    ext_neg = MemoryExtractor(manager=mgr_neg)
    for bad in (
        "aku kuliah dimana?",
        "aku kuliah di mana",
        "Namaku siapa dan siapa namamu?",
        "Nama saya bukan namamu.",
        "Namaku bukan Cassandra.",
        "Namaku Cassandra.",
        "Nama saya Cassandra.",
    ):
        ext_neg.process_turn(user_message=bad, source_request_id="req-bad")
    assert mgr_neg.list_memories() == []


def test_15_identity_corrections_preamble_recall_and_assistant_identity(
    tmp_path: Path,
) -> None:
    """Cover Sections 3 & 4: preamble queries, program studi, identity corrections, assistant vs user."""
    mgr = MemoryManager(db_path=tmp_path / "m421_corr.db")
    resolver = PersonalFactResolver(manager=mgr)

    # Empty DB: identity correction when user name is unknown
    c_unk = resolver.resolve("Nama saya bukan namamu.")
    assert c_unk.matched is True
    assert c_unk.intent == PersonalFactIntent.IDENTITY_CORRECTION
    assert "CASSANDRA" in c_unk.response_text
    assert "belum kuketahui" in c_unk.response_text.lower()

    # Empty DB: assistant identity vs combined identity
    a_id = resolver.resolve("siapa namamu?")
    assert a_id.matched is True
    assert a_id.intent == PersonalFactIntent.ASSISTANT_IDENTITY_LOOKUP
    assert "CASSANDRA" in a_id.response_text

    comb_unk = resolver.resolve("Namaku siapa dan siapa namamu?")
    assert comb_unk.matched is True
    assert comb_unk.intent == PersonalFactIntent.COMBINED_IDENTITY_LOOKUP
    assert "CASSANDRA" in comb_unk.response_text
    assert "belum kuketahui" in comb_unk.response_text.lower()

    # Now store user intro via extractor
    ext = MemoryExtractor(manager=mgr)
    ext.process_turn(
        user_message="Kenalan dulu dong aku Aris, aku kuliah di UDINUS dan mengambil program studi Teknik Informatika.",
        source_request_id="req-intro-full",
    )

    # Conversational preamble + "sebutin namaku" (exact real failure phrasing!)
    r_pre = resolver.resolve("Test pengetahuanmu dulu nih, coba sebutin namaku.")
    assert r_pre.matched is True
    assert r_pre.intent == PersonalFactIntent.PERSONAL_NAME_LOOKUP
    assert r_pre.response_text == "Namamu Aris."

    # "Apa program studiku?" & "apa jurusanku?"
    r_prodi = resolver.resolve("Apa program studiku?")
    assert r_prodi.matched is True
    assert r_prodi.intent == PersonalFactIntent.EDUCATION_MAJOR_LOOKUP
    assert "Teknik Informatika" in r_prodi.response_text

    # Identity corrections when user name IS known
    for phrase in (
        "Nama saya bukan namamu.",
        "Namaku bukan Cassandra.",
        "Namaku berbeda dengan namamu.",
    ):
        c_known = resolver.resolve(phrase)
        assert c_known.matched is True
        assert c_known.intent == PersonalFactIntent.IDENTITY_CORRECTION
        assert "Aris" in c_known.response_text
        assert "CASSANDRA" in c_known.response_text
        # Must NEVER overwrite stored profile.name
        assert mgr.list_memories(category="profile")[0].memory_value == "Aris"

    # Combined user + assistant identity when known
    comb_known = resolver.resolve("Namaku siapa dan siapa namamu?")
    assert comb_known.matched is True
    assert "Aris" in comb_known.response_text
    assert "CASSANDRA" in comb_known.response_text


def test_16_no_race_between_turn1_extraction_and_immediate_turn2_recall_and_markdown_strip(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Cover Sections 5 & 7: immediate Turn 2 after Turn 1 sees committed memory; Markdown stripped safely."""
    db_path = tmp_path / "m421_norace.db"
    mgr = MemoryManager(db_path=db_path)
    ext = MemoryExtractor(manager=mgr)
    retriever = MemoryRetriever(manager=mgr)

    # Model outputs literal Markdown **UDINUS** to verify safe plain-text stripping
    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer(
            "Halo **Aris**, senang kenal kamu dari **UDINUS**! <b>Bukan HTML</b>"
        ),
        model_loader_fn=lambda *a, **k: _FakeModel(),
    )
    engine = InferenceEngine(model_loader=loader, memory_retriever=retriever)
    panel = ChatPanel()
    controller = ChatSessionController(
        chat_panel=panel,
        engine=engine,
        config={"memory": {"min_free_ram_for_extraction_mb": 0}},
        memory_extractor=ext,
    )

    results: list[InferenceResult] = []
    submitted_turn2 = {"done": False}

    def _on_turn_completed(res: object) -> None:
        assert isinstance(res, InferenceResult)
        results.append(res)
        # Immediately submit Turn 2 INSIDE Turn 1's turn_completed handler WITHOUT
        # waiting for memory_updated — FIFO queue guarantees extraction commits first!
        if len(results) == 1 and not submitted_turn2["done"]:
            submitted_turn2["done"] = True
            assert panel.submit_text("Test pengetahuanmu dulu nih, coba sebutin namaku.") is True

    controller.turn_completed.connect(_on_turn_completed)

    assert (
        panel.submit_text(
            "Kenalan dulu dong aku Aris, aku kuliah di UDINUS dan mengambil program studi Teknik Informatika."
        )
        is True
    )
    assert _wait_for(lambda: len(results) == 2, qapp, timeout_ms=3000) is True

    # Turn 1 stripped **Markdown** markers without HTML interpretation
    assert "**" not in results[0].response_text
    assert "UDINUS" in results[0].response_text
    assert "<b>Bukan HTML</b>" in results[0].response_text  # preserved as safe plain text

    # Turn 2 immediately recalled "Aris" with zero race condition!
    assert results[1].resolution_source == "personal_memory"
    assert results[1].response_text == "Namamu Aris."

    controller.shutdown(timeout_ms=3000, unload_model=True)
    panel.close()
