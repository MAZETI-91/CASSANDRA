"""Comprehensive M5.2 Longitudinal Personal Memory test suite (26 scenarios + migration + 6-tab UI).

All tests use isolated temporary SQLite databases (``tmp_path``) and synthetic
identities — NEVER touching the user's real ``data/cassandra.db``.
"""

from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.longitudinal_memory import LongitudinalMemoryStore
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    MemoryCandidate,
    MemoryManager,
    MemoryPolicyRejectedError,
    verify_database_integrity,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.personal_fact_resolver import (
    PersonalFactIntent,
    PersonalFactResolver,
)
from continual_learning.memory.sensitive_crypto import (
    LocalSensitiveVault,
    SensitiveCryptoUnavailableError,
)
from core.adaptive_greeting import AdaptiveGreetingEngine
from core.conversation_depth import ConversationDepthController
from desktop.ui.memory_dialog import MemoryManagementDialog
from rag.query_sanitizer import QuerySanitizer


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


# ======================================================================
# PART 1: PROFILE SCENARIOS (Scenarios 1–6)
# ======================================================================


def test_scenarios_1_to_3_full_name_vs_preferred_name_and_never_greet_full_name(
    tmp_path: Path,
) -> None:
    """Scenarios 1, 2, 3: Separate full_name vs preferred_name, immediate update, never greet legal name."""
    mgr = MemoryManager(db_path=tmp_path / "profile.db")
    ext = MemoryExtractor(manager=mgr)
    resolver = PersonalFactResolver(manager=mgr)
    greeter = AdaptiveGreetingEngine(memory_manager=mgr)

    # Scenario 1: Store full name + preferred name separately
    batch1 = ext.process_turn(
        user_message="Nama lengkapku Bagus Pratama Putra, tapi panggil aku Bagus aja.",
        source_request_id="req-p1",
    )
    assert batch1.total_persisted >= 2
    assert mgr.longitudinal.get_full_name() == "Bagus Pratama Putra"
    assert mgr.longitudinal.get_preferred_addressing_name() == "Bagus"

    # Addressing & name queries use preferred name; full name only when asked
    r_name = resolver.resolve("Siapa namaku?")
    assert r_name.matched and r_name.status == "resolved"
    assert "Bagus" in r_name.response_text
    assert "Bagus Pratama Putra" not in r_name.response_text

    r_full = resolver.resolve("Siapa nama lengkapku?")
    assert r_full.matched and r_full.intent == PersonalFactIntent.FULL_NAME_LOOKUP
    assert "Bagus Pratama Putra" in r_full.response_text

    # Greeting uses preferred name, NEVER full legal name
    g1 = greeter.generate_greeting(session_id="sess-1", record_timestamp=False)
    assert "Bagus" in g1.message
    assert "Bagus Pratama Putra" not in g1.message

    # Scenario 2: Preferred name change updates immediately
    ext.process_turn(
        user_message="Sekarang panggil aku Bang Bagus ya.",
        source_request_id="req-p2",
    )
    assert mgr.longitudinal.get_preferred_addressing_name() == "Bang Bagus"
    assert mgr.longitudinal.get_full_name() == "Bagus Pratama Putra"
    r_pref = resolver.resolve("Kamu harus manggil aku apa?")
    assert r_pref.matched and "Bang Bagus" in r_pref.response_text

    # Scenario 3: If ONLY full legal name is stored without preferred name, never greet with legal name
    mgr_only_full = MemoryManager(db_path=tmp_path / "only_full.db")
    ext_only_full = MemoryExtractor(manager=mgr_only_full)
    ext_only_full.process_turn(
        user_message="Nama lengkapku Bagus Pratama Putra.",
        source_request_id="req-p3",
    )
    assert mgr_only_full.longitudinal.get_full_name() == "Bagus Pratama Putra"
    assert mgr_only_full.longitudinal.get_preferred_addressing_name() is None
    g_only = AdaptiveGreetingEngine(memory_manager=mgr_only_full).generate_greeting(
        session_id="sess-only", record_timestamp=False
    )
    assert "Bagus Pratama Putra" not in g_only.message


def test_scenarios_4_to_6_pronoun_styles_hobbies_topics_and_clean_updates(
    tmp_path: Path,
) -> None:
    """Scenarios 4, 5, 6: Diverse pronoun styles, hobbies/topics, clean preference updates."""
    mgr = MemoryManager(db_path=tmp_path / "prefs.db")
    ext = MemoryExtractor(manager=mgr)
    ctrl = ConversationDepthController()

    # Scenario 4: Explicit pronoun preference ("gue-lo" -> "saya-Anda") + natural auto-mirror
    assert mgr.longitudinal.get_pronoun_style() == "auto_mirror"
    strat_mirror = ctrl.decide("Gue lagi santai aja nih, lo lagi ngapain?", user_preferences={})
    assert "gue/lo" in strat_mirror.instruction_block.lower()

    ext.process_turn(user_message="Ngobrol pakai gue-lo aja biar santai.", source_request_id="req-pr1")
    assert mgr.longitudinal.get_pronoun_style() == "gue-lo"
    strat_gl = ctrl.decide("Halo!", user_preferences={"preference.pronoun_style": "gue-lo"})
    assert "gue" in strat_gl.instruction_block.lower()

    # Update cleanly to formal saya-Anda (supersedes old preference without duplicates)
    ext.process_turn(user_message="Pakai bahasa saya-Anda saja ya.", source_request_id="req-pr2")
    assert mgr.longitudinal.get_pronoun_style() == "saya-Anda"
    active_styles = [
        m for m in mgr.list_memories(category="preference", status="active")
        if m.memory_key == "preference.pronoun_style"
    ]
    assert len(active_styles) == 1

    # Scenario 5 & 6: Hobbies, liked topics, avoided topics, clean update
    ext.process_turn(
        user_message="Hobiku fotografi jalanan, aku suka bahas desain UI, dan aku nggak suka bahas politik.",
        source_request_id="req-pr3",
    )
    by_key = {m.memory_key: m.memory_value for m in mgr.list_memories(status="active")}
    assert "fotografi jalanan" in by_key.get("profile.hobbies", "").lower()
    assert "desain ui" in by_key.get("preference.liked_topics", "").lower()
    assert "politik" in by_key.get("preference.avoid_topics", "").lower()


# ======================================================================
# PART 2: PEOPLE & RELATIONSHIP SCENARIOS (Scenarios 7–14)
# ======================================================================


def test_scenarios_7_to_11_partner_alias_relationship_transition_and_unambiguous_pronoun(
    tmp_path: Path,
) -> None:
    """Scenarios 7–11: Introduce partner + alias, resolve alias & relationship, transition to ex, resolve 'dia'."""
    mgr = MemoryManager(db_path=tmp_path / "people.db")
    ext = MemoryExtractor(manager=mgr)
    retriever = MemoryRetriever(manager=mgr)
    store = mgr.longitudinal

    # Scenario 7: Partner + alias + story
    batch = ext.process_turn(
        user_message="Pacarku Dina, biasa dipanggil Din. Kemarin kami debat soal rencana kerja dan aku lumayan kecewa.",
        source_request_id="req-ppl-1",
    )
    assert batch.people_saved >= 1
    assert batch.episodes_saved >= 1
    assert batch.threads_updated >= 1

    people = store.list_people(status="active")
    assert len(people) == 1
    dina = people[0]
    assert dina.canonical_name == "Dina"
    assert "Din" in dina.aliases
    assert dina.relationship_to_user == "partner"

    # Scenario 8: Resolve by alias ("Din") in a new session
    res_alias = retriever.retrieve("Din chat aku lagi tadi pagi.")
    assert not res_alias.ambiguous_entity
    assert any(p.canonical_name == "Dina" for p in res_alias.resolved_people)
    assert "Dina" in res_alias.context_block
    assert "debat" in res_alias.context_block.lower()

    # Scenario 9: Resolve by relationship label ("pacarku")
    res_rel = store.resolve_person_references("Pacarku tadi nelpon minta ketemu.")
    assert not res_rel.ambiguous and len(res_rel.matched_people) == 1
    assert res_rel.matched_people[0].canonical_name == "Dina"

    # Scenario 11: Unambiguous pronoun ("dia") across sessions when single active thread is Dina
    res_pron = retriever.retrieve("Aku masih kepikiran soal dia.")
    assert not res_pron.ambiguous_entity
    assert len(res_pron.resolved_people) == 1
    assert res_pron.resolved_people[0].canonical_name == "Dina"
    assert "Dina" in res_pron.context_block

    # Scenario 10: Relationship transition (partner -> ex_partner) without contradictory duplicates!
    ext.process_turn(
        user_message="Aku sama Dina sudah putus kemarin malam.",
        source_request_id="req-ppl-2",
    )
    people_after = store.list_people(status="active")
    assert len(people_after) == 1
    dina_after = people_after[0]
    assert dina_after.relationship_to_user == "ex_partner"
    assert dina_after.relationship_status == "ended"
    assert len(dina_after.relationship_history) >= 1
    assert dina_after.relationship_history[-1]["from_relationship"] == "partner"
    assert dina_after.relationship_history[-1]["to_relationship"] == "ex_partner"

    # Now "mantanku" resolves cleanly to Dina!
    res_ex = store.resolve_person_references("Mantanku barusan kirim pesan.")
    assert len(res_ex.matched_people) == 1
    assert res_ex.matched_people[0].canonical_name == "Dina"


def test_scenarios_12_to_14_ambiguity_same_name_disambiguation_and_merge(
    tmp_path: Path,
) -> None:
    """Scenarios 12, 13, 14: Two people named Rina, ambiguous 'dia', explicit disambiguation, and merge."""
    mgr = MemoryManager(db_path=tmp_path / "disamb.db")
    ext = MemoryExtractor(manager=mgr)
    retriever = MemoryRetriever(manager=mgr)
    store = mgr.longitudinal

    # Scenario 13: Two distinct people with the SAME name ("Rina") kept separate via disambiguator
    ext.process_turn(
        user_message="Teman kampusku Rina tadi bantu aku ngerjain tugas susah banget.",
        source_request_id="req-r1",
    )
    ext.process_turn(
        user_message="Rekan kerjaku Rina di kantor tadi bilang proyek macet karena deadline ketat.",
        source_request_id="req-r2",
    )
    rinas = [p for p in store.list_people(status="active") if p.canonical_name == "Rina"]
    assert len(rinas) == 2
    assert {r.relationship_to_user for r in rinas} == {"classmate", "colleague"}

    # Scenario 12A: Ambiguous same-name reference WITHOUT disambiguator -> MUST NOT GUESS!
    ambig_name = retriever.retrieve("Rina tadi chat aku lagi.")
    assert ambig_name.ambiguous_entity is True
    assert ambig_name.clarification_hint is not None
    assert "AMBIGUITAS" in ambig_name.context_block

    # Narrowing with disambiguator cue ("kantor") resolves cleanly to colleague Rina!
    disamb_colleague = store.resolve_person_references("Rina yang di kantor tadi ngabarin.")
    assert not disamb_colleague.ambiguous
    assert len(disamb_colleague.matched_people) == 1
    assert disamb_colleague.matched_people[0].relationship_to_user == "colleague"

    # Scenario 12B: Ambiguous pronoun ("dia") across 2 ongoing threads -> MUST ASK CLARIFICATION!
    ambig_pron = store.resolve_person_references("Aku masih kesel sama dia.")
    assert ambig_pron.ambiguous is True
    assert len(ambig_pron.ambiguous_candidates) == 2

    # Scenario 14: Merging duplicate person records cleanly preserves aliases, episodes & threads
    p_main, _ = store.upsert_person(
        canonical_name="Bima", relationship_to_user="friend", context_note="Teman main futsal"
    )
    p_dup, _ = store.upsert_person(
        canonical_name="Bim", relationship_to_user="acquaintance", context_note="Sering nongkrong bareng"
    )
    store.record_episode(
        topic="personal_story",
        summary="Kemarin ketemu Bim di kafe membahas rencana lomba.",
        people_ids=[p_dup.person_id],
    )
    merged = store.merge_people(p_main.person_id, p_dup.person_id)
    assert "Bim" in merged.aliases
    assert len(store.list_episodes(status="active", person_id=p_main.person_id)) == 1
    dup_after = store.get_person(p_dup.person_id)
    assert dup_after is not None and dup_after.status == "merged"


# ======================================================================
# PART 3: EPISODIC MEMORY & ONGOING THREAD SCENARIOS (Scenarios 15–20)
# ======================================================================


def test_scenarios_15_to_20_episodes_corrections_resolution_retirement_and_greeting_safety(
    tmp_path: Path,
) -> None:
    """Scenarios 15–20: Episode feelings scope, follow-up without re-asking, correction, resolution, stale retirement."""
    mgr = MemoryManager(db_path=tmp_path / "episodes.db")
    ext = MemoryExtractor(manager=mgr)
    retriever = MemoryRetriever(manager=mgr)
    store = mgr.longitudinal

    # Scenario 15: Conflict story + explicit feeling is episode-scoped, NEVER permanent psych trait!
    ext.process_turn(
        user_message="Pacarku Sari kemarin debat sama aku soal liburan dan aku merasa kecewa.",
        source_request_id="req-ep1",
    )
    eps = store.list_episodes(status="active")
    assert len(eps) == 1
    assert eps[0].user_stated_feelings and "kecewa" in eps[0].user_stated_feelings
    # Ensure NO permanent emotion/psych trait was saved into profile!
    prof_items = mgr.list_memories(category="profile", status="active")
    assert all("kecewa" not in item.memory_value.lower() for item in prof_items)

    # Scenario 16: Cross-session follow-up retrieves already_explained so model doesn't re-ask!
    ret = retriever.retrieve("Aku masih kepikiran soal Sari kemarin.")
    assert "Sudah dijelaskan pengguna" in ret.context_block

    # Scenario 17: User corrects story detail ("bukan soal liburan, sebenarnya soal rencana kerja")
    ext.process_turn(
        user_message="Bukan soal liburan, sebenarnya soal rencana kerja tahun depan.",
        source_request_id="req-ep2",
    )
    eps_corr = store.list_episodes(status="active")
    assert len(eps_corr) == 1
    assert "rencana kerja" in eps_corr[0].summary.lower()

    # Scenario 20A: Conflict / ex-partner thread MUST NEVER appear in greeting-safe threads!
    safe_during_conflict = store.list_greeting_safe_threads()
    assert safe_during_conflict == []

    # Scenario 18: User reports issue resolved ("masalah sama Sari sudah selesai, kami sudah baikan")
    ext.process_turn(
        user_message="Masalah sama Sari sudah selesai kok, kami sudah baikan.",
        source_request_id="req-ep3",
    )
    assert store.list_threads(status="ongoing") == []
    assert len(store.list_threads(status="resolved")) == 1
    assert len(store.list_episodes(status="resolved")) == 1

    # Scenario 19: Multiple distinct non-sensitive stories (achievement + academic) + FTS5 recall
    ext.process_turn(
        user_message="Tadi presentasiku gagal di kelas karena slide bermasalah.",
        source_request_id="req-ep4",
    )
    ext.process_turn(
        user_message="Minggu lalu aku berhasil lolos seleksi lomba desain aplikasi.",
        source_request_id="req-ep5",
    )
    hits_presentasi = store.search_longitudinal("presentasi slide")
    assert any("presentasi" in ep.summary.lower() for ep in hits_presentasi["episodes"])
    hits_lomba = store.search_longitudinal("lomba desain")
    assert any("lomba" in ep.summary.lower() for ep in hits_lomba["episodes"])

    # Safe academic/achievement threads ARE allowed in greeting-safe threads
    safe_threads = store.list_greeting_safe_threads()
    assert len(safe_threads) >= 1

    # Scenario 20B: Old inactive ongoing threads retire to searchable 'historical' status
    future_dt = datetime.now(timezone.utc) + timedelta(days=35)
    retired = store.retire_stale_threads(max_age_days=21, now_utc=future_dt)
    assert retired >= 1
    assert store.list_threads(status="ongoing") == []
    assert len(store.list_threads(status="historical")) >= 1
    # Historical threads remain searchable!
    hist_hits = store.search_longitudinal("presentasi")
    assert len(hist_hits["threads"]) >= 1 or len(hist_hits["episodes"]) >= 1


# ======================================================================
# PART 4: PRIVACY, SENSITIVE ADDRESS DPAPI, RAG ISOLATION, MIGRATION & UI (21–26)
# ======================================================================


def test_scenarios_21_to_25_sensitive_address_dpapi_fail_closed_policy_and_rag_isolation(
    tmp_path: Path,
) -> None:
    """Scenarios 21–25: Casual address ignored, explicit address DPAPI encrypted, fail-closed, secrets blocked, RAG sanitized."""
    mgr = MemoryManager(db_path=tmp_path / "privacy.db")
    ext = MemoryExtractor(manager=mgr)
    retriever = MemoryRetriever(manager=mgr)
    resolver = PersonalFactResolver(manager=mgr)
    store = mgr.longitudinal

    # Scenario 21: Casual one-time address mention MUST NOT be stored anywhere!
    ext.process_turn(
        user_message="Tadi paketku salah kirim ke Jl. Melati No. 12, Semarang.",
        source_request_id="req-priv-1",
    )
    assert store.list_sensitive_records() == []
    assert all(
        "melati" not in m.memory_value.lower()
        for m in mgr.list_memories(status="all")
    )
    # Direct address query reports unknown cleanly
    r_unk = resolver.resolve("Apa alamat rumahku yang kusimpan?")
    assert r_unk.matched and r_unk.status == "unknown"

    # Scenario 22: Explicit save request -> stored encrypted via Windows DPAPI (NO plaintext in DB!)
    batch_addr = ext.process_turn(
        user_message="Tolong ingat alamat rumahku di Jl. Melati No. 12, Semarang.",
        source_request_id="req-priv-2",
    )
    assert batch_addr.sensitive_saved == 1
    metas = store.list_sensitive_records()
    assert len(metas) == 1
    assert "Melati" not in metas[0].masked_preview

    # Inspect raw SQLite bytes to prove ciphertext is NOT plaintext!
    conn = sqlite3.connect(str(mgr.db_path))
    raw_enc = conn.execute(
        "SELECT encrypted_value, encryption_scheme FROM memory_sensitive_records"
    ).fetchone()
    conn.close()
    assert raw_enc is not None
    assert "Melati" not in raw_enc[0]
    assert "Semarang" not in raw_enc[0]
    assert raw_enc[1] == "windows_dpapi_v1"

    # Unrelated turn MUST NOT inject the sensitive address into prompt context!
    ret_unrelated = retriever.retrieve("Hari ini aku lumayan sibuk ngerjain tugas.")
    assert not ret_unrelated.sensitive_used
    assert "Melati" not in ret_unrelated.context_block

    # Direct address recall decrypts on demand cleanly!
    r_addr = resolver.resolve("Apa alamat rumahku yang kusimpan?")
    assert r_addr.matched and r_addr.status == "resolved"
    assert "Jl. Melati No. 12, Semarang" in r_addr.response_text

    # Scenario 23: Fail-closed encryption (unavailable vault MUST raise and NEVER save plaintext!)
    class _BrokenVault(LocalSensitiveVault):
        def encrypt_text(self, plaintext: str) -> tuple[str, str]:
            raise SensitiveCryptoUnavailableError("DPAPI unavailable in test")

    broken_store = LongitudinalMemoryStore(mgr, vault=_BrokenVault())
    with pytest.raises(SensitiveCryptoUnavailableError):
        broken_store.save_sensitive_record(
            record_type="home_address",
            label="Alamat Cadangan",
            plaintext_value="Jl. Kenanga No. 99, Solo",
            explicit_user_request=True,
        )

    # Scenario 24: Hard block on passwords, PINs, API keys, bank accounts, NIK, clinical diagnoses
    prohibited_utterances = (
        "Tolong simpan password akun emailku Rahasia123!",
        "Ingat API key ku sk-proj-abc123456789012345",
        "Simpan PIN ATM ku 654321 ya.",
        "Aku didiagnosis depresi klinis dan minum sertraline.",
    )
    for idx, bad_msg in enumerate(prohibited_utterances):
        res_bad = ext.process_turn(user_message=bad_msg, source_request_id=f"req-bad-{idx}")
        assert res_bad.total_persisted == 0
        assert res_bad.rejected_policy_count >= 1

    # Also verify third-party PII (phone/address) is sanitized out of person context notes
    p_third, _ = store.upsert_person(
        canonical_name="Hendra",
        relationship_to_user="colleague",
        context_note="Nomor HP 081234567890 tinggal di Jl. Sudirman No. 5",
    )
    assert p_third.relevant_context == ()

    # Scenario 25: External RAG QuerySanitizer strips profile, people, AND DPAPI address!
    ext.process_turn(
        user_message="Nama lengkapku Bagus Pratama Putra, panggil aku Bagus. Temanku Raka suka kopi.",
        source_request_id="req-priv-3",
    )
    private_terms = QuerySanitizer.collect_private_memory_values(mgr)
    sanitizer = QuerySanitizer()
    san = sanitizer.sanitize(
        "Tolong carikan rekomendasi kedai kopi terbaik dekat Jl. Melati No. 12, Semarang untuk Bagus dan Raka",
        personal_memory_values=private_terms,
    )
    assert "Melati" not in san.sanitized_query
    assert "Semarang" not in san.sanitized_query
    assert "Bagus" not in san.sanitized_query
    assert "Raka" not in san.sanitized_query
    assert "kopi" in san.sanitized_query.lower()


def test_scenario_26_v1_to_v2_verified_backup_migration_and_six_tab_memory_ui(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Scenario 26: Verified backup + non-destructive v1->v2 migration + 6-category Memory UI."""
    _ = qapp
    db_path = tmp_path / "v1_existing.db"

    # Build a realistic pre-M5.2 v1 database with existing profile + feedback + inference logs
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE memory_schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO memory_schema_migrations VALUES (1, '2026-06-01T00:00:00+00:00')")
    conn.execute(
        """
        CREATE TABLE memory_items (
            memory_id TEXT PRIMARY KEY,
            category TEXT NOT NULL,
            memory_key TEXT NOT NULL,
            memory_value TEXT NOT NULL,
            source_request_id TEXT,
            confidence REAL NOT NULL,
            importance REAL NOT NULL DEFAULT 0.5,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            last_accessed_at TEXT,
            expires_at TEXT,
            status TEXT NOT NULL DEFAULT 'active',
            extraction_method TEXT NOT NULL DEFAULT 'rule_structured',
            privacy_class TEXT NOT NULL DEFAULT 'personal_local',
            content_hash TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        INSERT INTO memory_items VALUES (
            'mem-v1-1', 'profile', 'profile.name', 'Aris', 'req-v1',
            0.95, 0.90, '2026-06-01T00:00:00+00:00', '2026-06-01T00:00:00+00:00',
            NULL, NULL, 'active', 'rule_structured', 'personal_local', 'hash-v1-1'
        )
        """
    )
    conn.execute(
        "CREATE TABLE memory_settings (setting_key TEXT PRIMARY KEY, setting_value TEXT NOT NULL, updated_at TEXT NOT NULL)"
    )
    conn.execute("CREATE TABLE memory_history (history_id TEXT PRIMARY KEY, memory_id TEXT NOT NULL, action TEXT NOT NULL, old_value TEXT, new_value TEXT, old_status TEXT, new_status TEXT, source_request_id TEXT, reason TEXT NOT NULL DEFAULT '', timestamp TEXT NOT NULL)")
    conn.execute("CREATE TABLE memory_extraction_events (event_id TEXT PRIMARY KEY, source_request_id TEXT, timestamp TEXT NOT NULL, extraction_method TEXT NOT NULL, status TEXT NOT NULL, candidates_found INTEGER NOT NULL DEFAULT 0, saved_count INTEGER NOT NULL DEFAULT 0, updated_count INTEGER NOT NULL DEFAULT 0, duplicate_count INTEGER NOT NULL DEFAULT 0, rejected_policy_count INTEGER NOT NULL DEFAULT 0, rejected_low_confidence_count INTEGER NOT NULL DEFAULT 0, latency_ms REAL NOT NULL DEFAULT 0.0, error_type TEXT)")
    conn.execute("CREATE TABLE conversation_summaries (summary_id TEXT PRIMARY KEY, session_id TEXT NOT NULL, summary_text TEXT NOT NULL, topics_json TEXT NOT NULL DEFAULT '[]', turn_count INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE memory_access_logs (access_id TEXT PRIMARY KEY, memory_id TEXT NOT NULL, request_id TEXT, access_type TEXT NOT NULL, relevance_score REAL, timestamp TEXT NOT NULL)")
    conn.commit()
    conn.close()

    # Open via M5.2 MemoryManager -> auto-creates verified backup before applying v2 migration!
    mgr = MemoryManager(db_path=db_path)
    assert mgr.get_memory_schema_version() == CURRENT_MEMORY_SCHEMA_VERSION
    assert mgr.last_migration_backup_path is not None
    assert mgr.last_migration_backup_path.is_file()
    ok_bak, _ = verify_database_integrity(mgr.last_migration_backup_path)
    ok_live, _ = verify_database_integrity(db_path)
    assert ok_bak and ok_live

    # Existing v1 data preserved 100%!
    preserved = mgr.get_memory("mem-v1-1")
    assert preserved is not None and preserved.memory_value == "Aris"

    # Seed longitudinal data across all 6 UI categories
    store = mgr.longitudinal
    p1, _ = store.upsert_person(canonical_name="Dina", relationship_to_user="partner", aliases=["Din"])
    store.record_episode(
        topic="relationship_conflict",
        summary="Debat ringan soal jadwal akhir pekan.",
        people_ids=[p1.person_id],
        user_stated_feelings="kesal",
    )
    store.upsert_thread(
        topic="project_progress",
        title="Rencana skripsi",
        last_known_context="Sedang menyusun bab metodologi.",
        already_explained=["Topik sudah disetujui dosen"],
    )
    store.save_sensitive_record(
        record_type="home_address",
        label="Alamat Rumah",
        plaintext_value="Jl. Mawar No. 7, Yogyakarta",
        explicit_user_request=True,
    )

    dlg = MemoryManagementDialog(memory_manager=mgr, export_dir=tmp_path / "exports")
    assert dlg._tabs.count() >= 6
    assert dlg._people_table.rowCount() == 1
    assert dlg._episodes_table.rowCount() == 1
    assert dlg._threads_table.rowCount() == 1
    assert dlg._sensitive_table.rowCount() == 1

    # Sensitive value MUST be masked by default!
    assert "Mawar" not in dlg._sensitive_table.item(0, 2).text()

    # On-demand reveal decrypts and toggling again re-masks
    dlg._sensitive_table.selectRow(0)
    dlg._toggle_reveal_sensitive()
    assert "Jl. Mawar No. 7, Yogyakarta" in dlg._sensitive_table.item(0, 2).text()
    dlg._toggle_reveal_sensitive()
    assert "Mawar" not in dlg._sensitive_table.item(0, 2).text()

    # Local JSON export NEVER writes plaintext sensitive values!
    export_path = dlg._export_local()
    raw_export = export_path.read_text(encoding="utf-8")
    assert "Mawar" not in raw_export
    parsed_export = json.loads(raw_export)
    assert parsed_export["longitudinal"]["sensitive_record_count"] == 1

    # Separate deletion of sensitive records preserves regular profile & people!
    removed_sens = dlg._delete_all_sensitive(skip_confirmation=True)
    assert removed_sens == 1
    assert dlg._sensitive_table.rowCount() == 0
    assert mgr.get_memory("mem-v1-1") is not None
    assert len(store.list_people(status="active")) == 1

    # Archive episode & resolve thread via UI helpers
    dlg._episodes_table.selectRow(0)
    dlg._archive_selected_episode()
    assert store.list_episodes(status="archived") != []

    dlg._threads_table.selectRow(0)
    dlg._resolve_selected_thread()
    assert store.list_threads(status="resolved") != []

    dlg.close()
