"""Comprehensive tests for Multi-Fact Extraction, Batch Persistence, LLM Sync & Memory UI."""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_extractor import (
    MemoryExtractor,
    detect_explicit_memory_save_intent,
)
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    MemoryCandidate,
    MemoryManager,
    verify_database_integrity,
)
from continual_learning.memory.memory_policy import MemoryCategory
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.personal_fact_resolver import PersonalFactResolver
from core.inference import (
    build_verified_save_guidance,
    enforce_honest_save_confirmation,
)
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.memory_dialog import MemoryManagementDialog


REPORTED_MSG_1 = (
    "Ada info penting lagi, aku udah semester 5, dan aku lagi ikut program magang internal kampus "
    "yang bernama Bengkel Koding, dimana saya jadi asisten mengajar dosen sekaligus mengerjakan "
    "projek-projek yang dapat hibah."
)
REPORTED_MSG_2 = "Aku pengen kamu simpan info itu di memory kamu."


@pytest.fixture(scope="session")
def qapp() -> Iterator[QApplication]:
    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv[:1])
    yield app


def test_single_message_extracts_and_batch_saves_all_four_facts(tmp_path: Path) -> None:
    db = tmp_path / "multifact.db"
    mgr = MemoryManager(db_path=db)
    ext = MemoryExtractor(mgr)

    cands = ext.extract_candidates(REPORTED_MSG_1, source_request_id="req-m1")
    assert len(cands) == 4
    by_key = {c.memory_key: c for c in cands}

    assert by_key["education.current_semester"].category == MemoryCategory.EDUCATION.value
    assert by_key["education.current_semester"].memory_value == "Semester 5"

    assert by_key["experience.internship.program"].category == MemoryCategory.EXPERIENCE.value
    assert by_key["experience.internship.program"].memory_value == "Bengkel Koding"
    assert by_key["experience.internship.program"].detail == "Magang internal kampus"

    assert by_key["experience.internship.role"].category == MemoryCategory.EXPERIENCE.value
    assert by_key["experience.internship.role"].memory_value == "Asisten mengajar dosen"

    assert by_key["experience.internship.responsibilities"].category == MemoryCategory.EXPERIENCE.value
    assert "dosen" in by_key["experience.internship.responsibilities"].memory_value.lower()
    assert "mengajar" in by_key["experience.internship.responsibilities"].memory_value.lower()
    assert "hibah" in by_key["experience.internship.responsibilities"].memory_value.lower()

    batch = ext.process_turn(user_message=REPORTED_MSG_1, source_request_id="req-m1")
    assert batch.status == "completed"
    assert batch.batch_status == "success"
    assert batch.batch_result is not None
    assert batch.batch_result.created_count == 4
    assert batch.batch_result.updated_count == 0
    assert batch.batch_result.failed_count == 0
    assert batch.total_persisted == 4
    assert set(batch.persisted_categories) == {"education", "experience"}
    assert batch.episodes_saved == 0

    stored = {m.memory_key: m for m in mgr.list_memories(include_expired_sweep=False)}
    assert set(stored.keys()) == {
        "education.current_semester",
        "experience.internship.program",
        "experience.internship.role",
        "experience.internship.responsibilities",
    }
    assert stored["experience.internship.program"].detail == "Magang internal kampus"


def test_explicit_save_on_second_turn_recovers_prior_facts_even_when_auto_paused(
    tmp_path: Path,
) -> None:
    db = tmp_path / "paused_then_save.db"
    mgr = MemoryManager(db_path=db)
    mgr.pause_auto_memory()
    ext = MemoryExtractor(mgr)

    # Turn 1 skipped because auto-memory is paused
    b1 = ext.process_turn(user_message=REPORTED_MSG_1, source_request_id="req-p1")
    assert b1.status == "skipped_paused"
    assert mgr.list_memories(include_expired_sweep=False) == []

    # Turn 2 explicitly requests saving info from Turn 1 -> recovers & persists all 4 facts!
    assert detect_explicit_memory_save_intent(REPORTED_MSG_2) is True
    b2 = ext.process_turn(
        user_message=REPORTED_MSG_2,
        source_request_id="req-p2",
        recent_user_messages=[REPORTED_MSG_1],
    )
    assert b2.explicit_save_requested is True
    assert b2.explicit_save_committed is True
    assert b2.batch_status == "success"
    assert b2.batch_result is not None
    assert b2.batch_result.created_count == 4
    assert b2.batch_result.failed_count == 0
    assert b2.total_persisted == 4
    assert set(b2.persisted_categories) == {"education", "experience"}

    stored = {m.memory_key: m for m in mgr.list_memories(include_expired_sweep=False)}
    assert len(stored) == 4
    assert stored["education.current_semester"].memory_value == "Semester 5"
    assert stored["experience.internship.program"].memory_value == "Bengkel Koding"
    assert stored["experience.internship.program"].detail == "Magang internal kampus"


def test_resend_same_message_creates_zero_duplicates(tmp_path: Path) -> None:
    db = tmp_path / "dedup.db"
    mgr = MemoryManager(db_path=db)
    ext = MemoryExtractor(mgr)

    b1 = ext.process_turn(user_message=REPORTED_MSG_1, source_request_id="req-d1")
    assert b1.total_persisted == 4

    # Resend exact same message with a new request_id -> 0 new rows, 4 duplicates
    b2 = ext.process_turn(user_message=REPORTED_MSG_1, source_request_id="req-d2")
    assert b2.batch_status == "duplicate_only"
    assert b2.total_persisted == 0
    assert b2.duplicate_count == 4
    assert len(mgr.list_memories(status="all", include_expired_sweep=False)) == 4

    # Explicit save follow-up after already saved -> verified stored, 0 duplicates, 0 extra episodes
    b3 = ext.process_turn(
        user_message=REPORTED_MSG_2,
        source_request_id="req-d3",
        recent_user_messages=[REPORTED_MSG_1],
    )
    assert b3.explicit_save_committed is True
    assert b3.batch_status == "duplicate_only"
    assert b3.duplicate_count == 4
    assert len(b3.verified_stored_items) == 4
    assert len(mgr.list_memories(status="all", include_expired_sweep=False)) == 4
    assert mgr.longitudinal.list_episodes(status="all") == []


def test_five_turn_incremental_accumulation_and_temporal_history(tmp_path: Path) -> None:
    db = tmp_path / "multiturn.db"
    mgr = MemoryManager(db_path=db)
    ext = MemoryExtractor(mgr)

    turns = [
        "Aku sekarang sudah semester 5.",
        "Aku ikut program magang internal kampus.",
        "Programnya namanya Bengkel Koding.",
        "Aku menjadi asisten mengajar dosen.",
        "Aku juga mengerjakan proyek-proyek yang mendapatkan hibah.",
    ]
    recent: list[str] = []
    for idx, msg in enumerate(turns, start=1):
        res = ext.process_turn(
            user_message=msg,
            source_request_id=f"req-mt-{idx}",
            recent_user_messages=recent,
        )
        assert res.total_persisted >= 1, f"Turn {idx} failed to persist: {msg}"
        recent.append(msg)

    stored = {m.memory_key: m for m in mgr.list_memories(include_expired_sweep=False)}
    assert stored["education.current_semester"].memory_value == "Semester 5"
    assert stored["experience.internship.program"].memory_value == "Bengkel Koding"
    assert stored["experience.internship.program"].detail == "Magang internal kampus"
    assert stored["experience.internship.role"].memory_value == "Asisten mengajar dosen"
    assert "proyek-proyek yang mendapatkan hibah" in stored["experience.internship.responsibilities"].memory_value.lower()

    # Check program evolution history was preserved (Magang internal kampus -> Bengkel Koding)
    prog_hist = mgr.get_memory_history(stored["experience.internship.program"].memory_id)
    assert any(
        h.action == "conflict_updated"
        and h.old_value == "Magang internal kampus"
        and h.new_value == "Bengkel Koding"
        for h in prog_hist
    )

    # Temporal update: semester advances from 5 -> 6 while preserving history & other items
    res_sem6 = ext.process_turn(
        user_message="Sekarang aku sudah naik ke semester 6.",
        source_request_id="req-mt-6",
    )
    assert res_sem6.total_persisted == 1
    stored_after = {m.memory_key: m for m in mgr.list_memories(include_expired_sweep=False)}
    assert stored_after["education.current_semester"].memory_value == "Semester 6"
    assert stored_after["experience.internship.program"].memory_value == "Bengkel Koding"
    sem_hist = mgr.get_memory_history(stored_after["education.current_semester"].memory_id)
    assert any(
        h.action == "conflict_updated"
        and h.old_value == "Semester 5"
        and h.new_value == "Semester 6"
        for h in sem_hist
    )

    # Additive responsibility on Turn 7 enriches without wiping Turn 5
    res_add = ext.process_turn(
        user_message="Aku juga membantu menyusun modul praktikum.",
        source_request_id="req-mt-7",
    )
    assert res_add.total_persisted == 1
    resp_val = mgr.list_memories(category=MemoryCategory.EXPERIENCE.value, include_expired_sweep=False)
    resp_item = next(m for m in resp_val if m.memory_key == "experience.internship.responsibilities")
    assert "hibah" in resp_item.memory_value.lower()
    assert "modul praktikum" in resp_item.memory_value.lower()

    # Resending Turn 5 creates zero duplicates
    res_dup = ext.process_turn(
        user_message="Aku juga mengerjakan proyek-proyek yang mendapatkan hibah.",
        source_request_id="req-mt-8",
    )
    assert res_dup.total_persisted == 0
    assert res_dup.duplicate_count == 1


def test_partial_batch_failure_savepoint_and_honest_llm_confirmation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db = tmp_path / "partial.db"
    mgr = MemoryManager(db_path=db)

    # 1. Policy rejection of 1 item inside a 4-item batch
    batch_policy = mgr.save_candidates_batch(
        [
            MemoryCandidate(
                category="education",
                memory_key="education.current_semester",
                memory_value="Semester 5",
                confidence=0.90,
            ),
            MemoryCandidate(
                category="experience",
                memory_key="experience.internship.program",
                memory_value="Bengkel Koding",
                detail="Magang internal kampus",
                confidence=0.91,
            ),
            MemoryCandidate(
                category="experience",
                memory_key="experience.internship.role",
                memory_value="Asisten mengajar dosen",
                confidence=0.90,
            ),
            MemoryCandidate(
                category="experience",
                memory_key="experience.internship.responsibilities",
                memory_value="password akun portal adalah rahasia123",
                confidence=0.90,
            ),
        ]
    )
    assert batch_policy.status == "partial_success"
    assert batch_policy.created_count == 3
    assert batch_policy.rejected_count == 1
    assert batch_policy.failed_count == 0
    assert len(batch_policy.failed_or_rejected_items) == 1
    assert batch_policy.failed_or_rejected_items[0].reason_code == "prohibited_credentials"
    assert len(mgr.list_memories(include_expired_sweep=False)) == 3

    # 2. Simulated SQLite write error on 1 of 4 items via SAVEPOINT rollback
    db2 = tmp_path / "partial_sql.db"
    mgr2 = MemoryManager(db_path=db2)
    ext2 = MemoryExtractor(mgr2)
    orig_save = mgr2._save_validated_candidate_in_tx

    def _fail_one(conn: sqlite3.Connection, cand: MemoryCandidate, **kwargs: Any) -> Any:
        if cand.memory_key == "experience.internship.responsibilities":
            raise sqlite3.OperationalError("simulated disk busy on item 4")
        return orig_save(conn, cand, **kwargs)

    monkeypatch.setattr(mgr2, "_save_validated_candidate_in_tx", _fail_one)
    res = ext2.process_turn(
        user_message=REPORTED_MSG_2,
        source_request_id="req-partial-sql",
        recent_user_messages=[REPORTED_MSG_1],
    )
    assert res.batch_status == "partial_success"
    assert res.explicit_save_committed is False
    assert res.batch_result is not None
    assert res.batch_result.created_count == 3
    assert res.batch_result.failed_count == 1
    assert res.failed_items[0].memory_key == "experience.internship.responsibilities"
    assert "simulated disk busy" in res.failed_items[0].reason_detail

    # Only the 3 valid items exist in SQLite; item 4 was cleanly rolled back
    stored_keys = {m.memory_key for m in mgr2.list_memories(include_expired_sweep=False)}
    assert stored_keys == {
        "education.current_semester",
        "experience.internship.program",
        "experience.internship.role",
    }

    # Guidance explicitly forbids claiming full save and lists both succeeded & failed items
    guidance = build_verified_save_guidance(res, is_explicit_save=True, forget_target=None)
    assert "PARSIAL" in guidance
    assert "Bengkel Koding" in guidance
    assert "simulated disk busy" in guidance

    # Post-check catches a hallucinated full-success LLM reply and enforces honest breakdown
    hallucinated = "Siap Aris, semuanya sudah tersimpan aman di memori lokal!"
    enforced = enforce_honest_save_confirmation(hallucinated, res, is_explicit_save=True)
    assert "belum lengkap" in enforced.lower()
    assert "Bengkel Koding" in enforced
    assert "simulated disk busy" in enforced

    # Honest LLM reply is preserved as-is
    honest_reply = (
        "Penyimpanan belum lengkap: semester 5, Bengkel Koding, dan asisten mengajar dosen sudah tersimpan, "
        "tetapi tanggung jawab proyek hibah gagal disimpan."
    )
    assert enforce_honest_save_confirmation(honest_reply, res, is_explicit_save=True) == honest_reply


def test_restart_persistence_retrieval_ui_category_and_inspector(
    qapp: QApplication, tmp_path: Path
) -> None:
    _ = qapp
    db = tmp_path / "restart_ui.db"

    # Session 1: persist existing profile/education + 4 new multi-fact items
    mgr1 = MemoryManager(db_path=db)
    ext1 = MemoryExtractor(mgr1)
    ext1.process_turn(
        user_message="Namaku Aris, aku kuliah jurusan Teknik Informatika di UDINUS Semarang.",
        source_request_id="req-r0",
    )
    b1 = ext1.process_turn(user_message=REPORTED_MSG_1, source_request_id="req-r1")
    assert b1.total_persisted == 4

    # Session 2: simulate complete restart with fresh MemoryManager, Retriever & UI Dialog
    mgr2 = MemoryManager(db_path=db)
    assert mgr2.get_memory_schema_version() == CURRENT_MEMORY_SCHEMA_VERSION
    ok, _ = verify_database_integrity(db)
    assert ok

    retriever = MemoryRetriever(mgr2, top_k=6)
    ret = retriever.retrieve("ceritain soal magang dan semesterku", request_id="req-r2")
    assert "Semester 5" in ret.context_block
    assert "Bengkel Koding" in ret.context_block
    assert "Magang internal kampus" in ret.context_block
    assert "Asisten mengajar dosen" in ret.context_block

    # PersonalFactResolver summary includes semester + internship experience
    resolver = PersonalFactResolver(mgr2)
    summary = resolver.resolve("apa saja yang kamu tahu tentangku?")
    assert summary.matched and summary.status == "resolved"
    assert "Semester 5" in summary.response_text
    assert "Bengkel Koding" in summary.response_text

    # ChatPanel notification shows accurate count & categories (full and partial)
    panel = ChatPanel()
    panel.show_memory_saved_notice(b1.total_persisted, b1.persisted_categories)
    assert "4 item" in panel.memory_notice_text
    assert "education" in panel.memory_notice_text
    assert "experience" in panel.memory_notice_text

    panel.show_memory_saved_notice(3, ("education", "experience"), failed_count=1)
    assert "parsial" in panel.memory_notice_text.lower()
    assert "3 item" in panel.memory_notice_text
    assert "1 item gagal/ditolak" in panel.memory_notice_text
    panel.close()

    # MemoryManagementDialog displays 'Pengalaman' category and rich inspector details
    dlg = MemoryManagementDialog(memory_manager=mgr2, export_dir=tmp_path / "exports")
    idx_exp = dlg._category_filter.findData(MemoryCategory.EXPERIENCE.value)
    assert idx_exp >= 0
    assert dlg._category_filter.itemText(idx_exp) == "Pengalaman"

    dlg._category_filter.setCurrentIndex(idx_exp)
    assert dlg._table.rowCount() == 3

    # Select Bengkel Koding row and verify Memory Inspector displays key, value, detail & provenance
    bk_row = next(
        r for r in range(dlg._table.rowCount())
        if dlg._table.item(r, 1).text() == "experience.internship.program"
    )
    dlg._table.selectRow(bk_row)
    insp = dlg._inspector_text.toPlainText()
    assert "experience.internship.program" in insp
    assert "Bengkel Koding" in insp
    assert "Magang internal kampus" in insp
    assert "req-r1" in insp
    dlg.close()


def test_v10_to_v11_non_destructive_migration_creates_backup_and_preserves_rows(
    tmp_path: Path,
) -> None:
    db = tmp_path / "v10_upgrade.db"
    # Build a valid v10 database first, then simulate pre-v11 DDL + schema_version=10
    mgr = MemoryManager(db_path=db)
    mgr.save_candidate(
        MemoryCandidate(
            category="education",
            memory_key="education.institution",
            memory_value="UDINUS Semarang",
            confidence=0.86,
        )
    )
    conn = sqlite3.connect(db)
    try:
        conn.execute("PRAGMA foreign_keys = OFF;")
        conn.execute(
            """
            CREATE TABLE memory_items_old (
                memory_id TEXT PRIMARY KEY,
                category TEXT NOT NULL CHECK(category IN (
                    'profile', 'education', 'work', 'project',
                    'goal', 'preference', 'routine', 'temporary_context'
                )),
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
                content_hash TEXT NOT NULL,
                profile_id TEXT REFERENCES user_profiles(profile_id),
                attribution_json TEXT
            )
            """
        )
        conn.execute(
            """
            INSERT INTO memory_items_old (
                memory_id, category, memory_key, memory_value, source_request_id,
                confidence, importance, created_at, updated_at, last_accessed_at,
                expires_at, status, extraction_method, privacy_class, content_hash,
                profile_id, attribution_json
            )
            SELECT
                memory_id, category, memory_key, memory_value, source_request_id,
                confidence, importance, created_at, updated_at, last_accessed_at,
                expires_at, status, extraction_method, privacy_class, content_hash,
                profile_id, attribution_json
            FROM memory_items
            """
        )
        conn.execute("DROP TABLE memory_items")
        conn.execute("ALTER TABLE memory_items_old RENAME TO memory_items")
        conn.execute("DELETE FROM memory_schema_migrations WHERE version > 10")
        conn.commit()
    finally:
        conn.close()

    # Re-opening migrates v10 -> v11 with verified backup and enables 'experience' category
    upgraded = MemoryManager(db_path=db)
    assert upgraded.get_memory_schema_version() == CURRENT_MEMORY_SCHEMA_VERSION
    assert upgraded.last_migration_backup_path is not None
    assert upgraded.last_migration_backup_path.is_file()
    assert verify_database_integrity(upgraded.last_migration_backup_path)[0] is True
    assert verify_database_integrity(db)[0] is True

    # Existing v10 row intact
    existing = upgraded.list_memories(category="education", include_expired_sweep=False)
    assert len(existing) == 1 and existing[0].memory_value == "UDINUS Semarang"

    # New 'experience' row inserts cleanly and triggers remain active
    out = upgraded.save_candidate(
        MemoryCandidate(
            category="experience",
            memory_key="experience.internship.program",
            memory_value="Bengkel Koding",
            detail="Magang internal kampus",
            confidence=0.91,
        )
    )
    assert out.action == "created"
    assert out.memory is not None and out.memory.detail == "Magang internal kampus"

    # Triggers restored after rebuild (NULL profile_id must still abort)
    conn2 = sqlite3.connect(db)
    try:
        triggers = {
            r[0]
            for r in conn2.execute(
                "SELECT name FROM sqlite_master WHERE type='trigger' AND tbl_name='memory_items'"
            ).fetchall()
        }
        assert {
            "trg_memory_items_owner_required",
            "trg_memory_items_owner_immutable",
            "trg_memory_items_no_guest",
            "trg_memory_items_needs_consent",
        } <= triggers
        assert conn2.execute("PRAGMA foreign_key_check").fetchall() == []
    finally:
        conn2.close()


def test_optional_llm_extractor_complements_deterministic_without_four_item_cap(
    tmp_path: Path,
) -> None:
    db = tmp_path / "llm_ext.db"
    mgr = MemoryManager(db_path=db)

    def _fake_llm(_msg: str) -> str:
        return (
            '{"memories": ['
            '{"key": "experience.skill.python", "value": "Python", "category": "experience", "confidence": 0.85},'
            '{"key": "experience.skill.qt", "value": "PySide6", "category": "experience", "confidence": 0.85},'
            '{"key": "experience.skill.sql", "value": "SQLite", "category": "experience", "confidence": 0.85},'
            '{"key": "experience.skill.rust", "value": "Rust", "category": "experience", "confidence": 0.85},'
            '{"key": "experience.skill.cpp", "value": "llama.cpp", "category": "experience", "confidence": 0.85}'
            "]}"
        )

    ext = MemoryExtractor(mgr, llm_extract_fn=_fake_llm)
    msg = "Aku udah semester 5 dan memakai Python, PySide6, SQLite, Rust, serta llama.cpp."
    cands = ext.extract_candidates(msg, source_request_id="req-llm-1")
    keys = {c.memory_key for c in cands}
    assert "education.current_semester" in keys
    assert {
        "experience.skill.python",
        "experience.skill.qt",
        "experience.skill.sql",
        "experience.skill.rust",
        "experience.skill.cpp",
    } <= keys
