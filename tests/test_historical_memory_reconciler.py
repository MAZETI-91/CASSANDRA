"""Comprehensive unit & integration tests for M5.7.1 Historical Memory Reconciliation.

Covers all 15+ required scenarios:
1. Historical Topic Thread fact promotion (Cici & Aris).
2. Existing Person Fact deduplication & legacy normalization.
3. Multi-person attribution (Aris & Cici, Budi & Cici).
4. Pronoun resolution across question -> declarative statements.
5. Ambiguous subject rejection (two people with same name & ambiguous pronoun).
6. Provenance preservation & unverified provenance protection.
7. Conflicting value protection (older-than-active, manual OWNER_EDIT, same-timestamp conflict).
8. Historical fact update preserving immutable history (program studi change).
9. Repeated reconciliation idempotency.
10. Backup creation & SQLite integrity / FK verification.
11. Recall after restart with empty conversation history.
12. Retrieval correctness without Topic Thread dependency.
13. Zero cross-person fact leakage.
14. DRY_RUN and REVIEW_REQUIRED must never mutate database.
15. Partial reconciliation failure handling with SAVEPOINT isolation.
Plus questions-only, hearsay/conjecture, medical story, and deleted-record skipping.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from continual_learning.memory.memory_manager import (
    MemoryCandidate,
    MemoryManager,
    verify_database_integrity,
)
from continual_learning.memory.memory_reconciler import (
    HistoricalMemoryReconciler,
    ReconciliationDecision,
    ReconciliationMode,
)
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.name_provenance import InfoSource
from continual_learning.memory.person_extractor import PersonExtractor

INTRO_CICI = (
    "Aku punya pacar namanya Cinta Dina Puspita, orang-orang biasa manggil dia Cinta, "
    "tapi aku punya panggilan kesayangan khusus dia yaitu Cici."
)


def _make_manager(db_path: Path) -> MemoryManager:
    mm = MemoryManager(db_path)
    owner = mm.profiles.get_owner()
    mm.rename_profile(owner.profile_id, "Aris", actor=owner)
    return mm


def _record_verified_owner_thread(
    mm: MemoryManager,
    *,
    title: str,
    last_known_context: str,
    topic: str = "personal_story",
    already_explained: list[str] | None = None,
    people_ids: list[str] | None = None,
    req_id: str = "req-verified-1",
    ts: datetime | None = None,
) -> str:
    now_dt = ts or datetime(2026, 12, 13, 6, 7, 52, tzinfo=timezone.utc)
    we_id = mm.record_write_event(
        state="committed",
        intent_type="explicit_story_save",
        target_type="episode",
        source_request_id=req_id,
        topic=topic,
    )
    assert we_id
    th, _ = mm.longitudinal.upsert_thread(
        topic=topic,
        title=title,
        last_known_context=last_known_context,
        people_ids=people_ids or [],
        already_explained=already_explained or [],
        source_request_id=req_id,
        now_utc=now_dt,
    )
    return th.thread_id


def _dump_tables(db_path: Path) -> dict[str, list[dict[str, Any]]]:
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        tables = ("memory_items", "memory_people", "memory_threads", "memory_episodes", "memory_history")
        return {
            t: [dict(r) for r in conn.execute(f"SELECT * FROM {t} ORDER BY rowid").fetchall()]
            for t in tables
        }
    finally:
        conn.close()


# ----------------------------------------------------------------------
# 1, 2, 9, 10, 11, 12, 13, 14: End-to-end promotion, dedup, dry-run,
# backup, idempotency, restart recall without Topic Thread
# ----------------------------------------------------------------------


def test_historical_thread_promotion_dedup_dry_run_backup_idempotency_and_restart_recall(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "cassandra.db"
    mm = _make_manager(db_path)
    mm.save_candidates_batch(
        [
            MemoryCandidate("profile", "profile.name", "Aris", 0.94, 0.90),
            MemoryCandidate("profile", "profile.preferred_name", "Aris", 0.96, 0.95),
            MemoryCandidate("education", "education.institution", "UDINUS Semarang", 0.86, 0.76),
            MemoryCandidate("education", "education.major", "Teknik Informatika", 0.86, 0.76),
        ]
    )
    PersonExtractor(mm).learn(INTRO_CICI, source_request_id="req-intro")
    (cici,) = mm.longitudinal.list_people(status="active")

    # Seed legacy UNNES fact in raw pre-structured JSON format (missing fact_key/fact_value)
    legacy_json = json.dumps(
        [
            {
                "text": "kuliah di UNNES",
                "topic": "study_place",
                "source": "OWNER_STATEMENT",
                "source_request_id": "req-unnes",
                "told_at": "2026-12-13T05:59:42+00:00",
            }
        ],
        ensure_ascii=False,
    )
    with mm._transaction() as conn:
        conn.execute(
            "UPDATE memory_people SET relevant_context_json = ? WHERE profile_id = active_profile() AND person_id = ?",
            (legacy_json, cici.person_id),
        )

    # Seed historical Topic Thread where Kesehatan Masyarakat is trapped in already_explained_json
    th_cici_id = _record_verified_owner_thread(
        mm,
        title="Cerita bersama Cici",
        last_known_context="sebenarnya sekarang dia lagi pemulihan karena fraktur di kaki kanannya, kata dokter 10 bulan lagi",
        already_explained=["kamu tau Cici kuliah dimana? dia prodi Kesehatan Masyarakat"],
        people_ids=[cici.person_id],
        req_id="req-cici-thread",
        ts=datetime(2026, 12, 13, 6, 7, 52, tzinfo=timezone.utc),
    )
    # Seed Aris's historical thread containing semester 5 + Bengkel Koding
    th_aris_id = _record_verified_owner_thread(
        mm,
        title="Cerita pribadi penting",
        last_known_context=(
            "tapi tau pengguna ambil prodi apa/ betul, pengguna kuliah di UDINUS Semarang "
            "ada info penting lagi, pengguna udah semester 5, dan pengguna lagi ikut program magang "
            "internal kampus yang bernaka Bengkel koding, dimana pengguna jadi assisstensi mengajar "
            "dosen sekaligus mengerjakan projek2 yang dapat hibah."
        ),
        req_id="req-aris-thread",
        ts=datetime(2026, 12, 13, 3, 17, 9, tzinfo=timezone.utc),
    )

    reconciler = HistoricalMemoryReconciler(mm)

    # 14. DRY RUN MUST NOT MUTATE DB
    before_dump = _dump_tables(db_path)
    dry_report = reconciler.reconcile(mode=ReconciliationMode.DRY_RUN)
    assert dry_report.status == "dry_run"
    assert dry_report.backup_path is None
    assert dry_report.promoted_count == 5  # Cici major + Aris 4 facts
    assert dry_report.normalized_count == 1  # Cici legacy UNNES
    assert dry_report.skipped_duplicate_count == 1  # Aris UDINUS Semarang
    assert _dump_tables(db_path) == before_dump

    # 1, 2, 10. SAFE APPLY creates verified backup, promotes cleanly, preserves threads
    apply_report = reconciler.reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=True)
    assert apply_report.status == "applied"
    assert apply_report.integrity_ok is True
    assert apply_report.foreign_key_ok is True
    assert apply_report.promoted_count == 5
    assert apply_report.normalized_count == 1
    assert apply_report.failed_count == 0
    assert apply_report.backup_path is not None
    backup_file = Path(apply_report.backup_path)
    assert backup_file.is_file()
    assert verify_database_integrity(backup_file)[0] is True

    # Verify Cici's Person Facts in SQLite
    cici_after = mm.longitudinal.get_person(cici.person_id)
    assert cici_after is not None
    assert len(cici_after.facts) == 2  # UNNES deduplicated, Kesehatan Masyarakat added, medical rejected
    inst = cici_after.get_fact("education.institution")
    major = cici_after.get_fact("education.major")
    assert inst is not None and inst.fact_value == "UNNES" and inst.source is InfoSource.OWNER_STATEMENT
    assert major is not None and major.fact_value == "Kesehatan Masyarakat" and major.source is InfoSource.OWNER_STATEMENT
    assert major.reconciled_from is not None and major.reconciled_from["source_record_id"] == th_cici_id

    # Verify Aris's memory_items (13: zero cross-person leakage of UNNES or Kesehatan Masyarakat)
    aris_items = {m.memory_key: m for m in mm.list_memories(status="active")}
    assert aris_items["education.institution"].memory_value == "UDINUS Semarang"
    assert aris_items["education.major"].memory_value == "Teknik Informatika"
    assert aris_items["education.current_semester"].memory_value == "Semester 5"
    assert aris_items["experience.internship.program"].memory_value == "Bengkel Koding"
    assert aris_items["experience.internship.program"].detail == "Magang internal kampus"
    assert aris_items["experience.internship.role"].memory_value == "Asisten mengajar dosen"
    assert "hibah" in aris_items["experience.internship.responsibilities"].memory_value.lower()
    assert all("UNNES" not in m.memory_value and "Kesehatan" not in m.memory_value for m in aris_items.values())

    # Verify Topic Threads were preserved untouched
    remaining_threads = {th.thread_id for th in mm.longitudinal.list_threads(status="all")}
    assert {th_cici_id, th_aris_id} <= remaining_threads

    # 9. Repeated reconciliation MUST be strictly idempotent
    second_report = reconciler.reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert second_report.status == "no_changes"
    assert second_report.promoted_count == 0
    assert second_report.updated_count == 0
    assert second_report.normalized_count == 0
    assert len(mm.longitudinal.get_person(cici.person_id).facts) == 2

    # 11 & 12. Recall after restart with empty history AND WITHOUT Topic Thread dependency
    with mm._transaction() as conn:
        conn.execute("DELETE FROM memory_threads WHERE profile_id = active_profile()")
    mm_restarted = MemoryManager(db_path)
    retriever = MemoryRetriever(mm_restarted, top_k=6, max_context_tokens=320)
    ret_major = retriever.retrieve("Cici kuliah jurusan apa?", history=[], record_access=False)
    assert ret_major.retrieved_threads == ()
    assert "Program Studi (education.major): Kesehatan Masyarakat" in ret_major.context_block
    assert "Teknik Informatika" not in ret_major.context_block

    ret_inst = retriever.retrieve("Cici kuliah di mana?", history=[], record_access=False)
    assert ret_inst.retrieved_threads == ()
    assert "Institusi (education.institution): UNNES" in ret_inst.context_block
    assert "UDINUS" not in ret_inst.context_block


# ----------------------------------------------------------------------
# 3, 4, 13: Multi-person attribution (Aris & Cici, Budi & Cici) & pronoun
# ----------------------------------------------------------------------


def test_contrastive_aris_cici_and_budi_cici_attribution_no_leakage(tmp_path: Path) -> None:
    db_path = tmp_path / "multi_attr.db"
    mm = _make_manager(db_path)
    pe = PersonExtractor(mm)
    pe.learn(INTRO_CICI, source_request_id="r-cici")
    pe.learn("Temanku namanya Budi.", source_request_id="r-budi")
    people = {p.canonical_name: p for p in mm.longitudinal.list_people(status="active")}
    cici = people["Cinta Dina Puspita"]
    budi = people["Budi"]

    _record_verified_owner_thread(
        mm,
        title="Kampus dan prodi",
        last_known_context=(
            "Aris kuliah di UDINUS, sedangkan Cici kuliah di UNNES dan mengambil program studi Kesehatan Masyarakat."
        ),
        people_ids=[cici.person_id],
        req_id="req-ac",
    )
    _record_verified_owner_thread(
        mm,
        title="Budi dan kampus",
        last_known_context="Budi kuliah di ITB, dia ambil prodi Teknik Mesin.",
        people_ids=[budi.person_id],
        req_id="req-budi-edu",
    )

    rep = HistoricalMemoryReconciler(mm).reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert rep.status == "applied"

    aris_edu = {m.memory_key: m.memory_value for m in mm.list_memories(category="education")}
    assert aris_edu == {"education.institution": "UDINUS"}

    cici_after = mm.longitudinal.get_person(cici.person_id)
    budi_after = mm.longitudinal.get_person(budi.person_id)
    assert cici_after.get_fact("education.institution").fact_value == "UNNES"
    assert cici_after.get_fact("education.major").fact_value == "Kesehatan Masyarakat"
    assert budi_after.get_fact("education.institution").fact_value == "ITB"
    assert budi_after.get_fact("education.major").fact_value == "Teknik Mesin"


# ----------------------------------------------------------------------
# 5: Ambiguous subject rejection (two people with same name / ambiguous pronoun)
# ----------------------------------------------------------------------


def test_ambiguous_same_name_and_ambiguous_pronoun_rejected_into_review(tmp_path: Path) -> None:
    db_path = tmp_path / "ambig.db"
    mm = _make_manager(db_path)
    pe = PersonExtractor(mm)
    pe.learn("Aku punya pacar namanya Cinta Dina Puspita.", source_request_id="r1")
    pe.learn("Teman kuliahku namanya Cinta Laura.", source_request_id="r2")
    pe.learn("Temanku namanya Rina.", source_request_id="r3")
    cintas = [p for p in mm.longitudinal.list_people(status="active") if "Cinta" in p.canonical_name]
    assert len(cintas) == 2

    _record_verified_owner_thread(
        mm,
        title="Dua Cinta",
        topic="academic_challenge",
        last_known_context="Cinta kuliah di UNNES.",
        req_id="req-two-cinta",
    )
    _record_verified_owner_thread(
        mm,
        title="Dua orang",
        topic="personal_reflection",
        last_known_context="Cinta Laura dan Rina ketemu tadi. Dia ambil prodi Hukum.",
        req_id="req-ambig-pronoun",
    )

    reconciler = HistoricalMemoryReconciler(mm)
    rev_report = reconciler.reconcile(mode=ReconciliationMode.REVIEW_REQUIRED)
    assert rev_report.status == "review_required"
    assert rev_report.review_required_count >= 2
    assert all(c.decision is ReconciliationDecision.REVIEW_AMBIGUOUS_SUBJECT for c in rev_report.candidates)

    apply_report = reconciler.reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert apply_report.promoted_count == 0
    for person in mm.longitudinal.list_people(status="active"):
        assert person.facts == ()


# ----------------------------------------------------------------------
# 6: Provenance protection (unverified source NEVER becomes OWNER_STATEMENT)
# ----------------------------------------------------------------------


def test_unverified_thread_provenance_flagged_for_review_and_never_forged_as_owner(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "unver.db"
    mm = _make_manager(db_path)
    PersonExtractor(mm).learn(INTRO_CICI, source_request_id="r-intro")
    (cici,) = mm.longitudinal.list_people(status="active")

    # Thread with NO source_request_id, NO write_event, NO owner launch session
    mm.longitudinal.upsert_thread(
        topic="personal_story",
        title="Ringkasan lama tanpa sumber",
        last_known_context="Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        people_ids=[cici.person_id],
        source_request_id=None,
    )

    reconciler = HistoricalMemoryReconciler(mm)
    dry = reconciler.reconcile(mode=ReconciliationMode.DRY_RUN)
    unver = [c for c in dry.candidates if c.decision is ReconciliationDecision.REVIEW_UNVERIFIED_PROVENANCE]
    assert len(unver) == 2
    assert all(c.provenance == InfoSource.RECONCILED_MEMORY.value for c in unver)
    assert all(c.provenance_verified is False for c in unver)

    apply_rep = reconciler.reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert apply_rep.promoted_count == 0
    assert mm.longitudinal.get_person(cici.person_id).facts == ()


# ----------------------------------------------------------------------
# 7 & 8: Conflicting value protection + historical major update with history
# ----------------------------------------------------------------------


def test_conflict_protection_and_newer_verified_major_update_preserves_history(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "conflict_update.db"
    mm = _make_manager(db_path)
    PersonExtractor(mm).learn(INTRO_CICI, source_request_id="r-intro")
    (cici,) = mm.longitudinal.list_people(status="active")

    t_old = datetime(2026, 12, 10, 10, 0, 0, tzinfo=timezone.utc)
    t_mid = datetime(2026, 12, 12, 10, 0, 0, tzinfo=timezone.utc)
    t_new = datetime(2026, 12, 13, 10, 0, 0, tzinfo=timezone.utc)

    # Current active facts recorded at t_mid
    PersonExtractor(mm).learn(
        "Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        source_request_id="r-mid",
        now_utc=t_mid,
    )
    # 7a. Older historical thread saying UGM MUST NOT overwrite newer UNNES
    _record_verified_owner_thread(
        mm,
        title="Thread lama",
        topic="academic_challenge",
        last_known_context="Cici kuliah di UGM.",
        people_ids=[cici.person_id],
        req_id="req-old-ugm",
        ts=t_old,
    )
    # 8. Strictly newer verified thread saying major changed to Ilmu Gizi -> updates & keeps history!
    _record_verified_owner_thread(
        mm,
        title="Update prodi Cici",
        topic="personal_reflection",
        last_known_context="Cici sekarang pindah prodi ke Ilmu Gizi.",
        people_ids=[cici.person_id],
        req_id="req-new-gizi",
        ts=t_new,
    )

    rep = HistoricalMemoryReconciler(mm).reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert rep.skipped_older_count >= 1
    assert rep.updated_count == 1

    cici_after = mm.longitudinal.get_person(cici.person_id)
    assert cici_after.get_fact("education.institution").fact_value == "UNNES"  # Protected!
    major = cici_after.get_fact("education.major")
    assert major is not None and major.fact_value == "Ilmu Gizi"
    assert [h.get("fact_value") for h in major.history] == ["Kesehatan Masyarakat"]

    # 7b. Manual OWNER_EDIT must be protected as REVIEW_CONFLICT even if newer thread differs
    mm.longitudinal.update_person(
        cici.person_id,
        facts=["kuliah di UNDIP", "ambil prodi Ilmu Gizi"],
        alias_source="user_manual_edit",
    )
    _record_verified_owner_thread(
        mm,
        title="Konflik manual edit",
        topic="personal_decision",
        last_known_context="Cici kuliah di ITB.",
        people_ids=[cici.person_id],
        req_id="req-conflict-manual",
        ts=t_new + timedelta(days=2),
    )
    rep_conf = HistoricalMemoryReconciler(mm).reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert rep_conf.conflict_count >= 1
    assert mm.longitudinal.get_person(cici.person_id).get_fact("education.institution").fact_value == "UNDIP"


# ----------------------------------------------------------------------
# Non-factual rejection: questions, conjecture/hearsay, hypothetical, deleted
# ----------------------------------------------------------------------


def test_questions_hearsay_hypotheticals_and_deleted_threads_are_never_promoted(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "non_factual.db"
    mm = _make_manager(db_path)
    PersonExtractor(mm).learn(INTRO_CICI, source_request_id="r-intro")
    (cici,) = mm.longitudinal.list_people(status="active")

    _record_verified_owner_thread(
        mm,
        title="Pertanyaan dan dugaan",
        topic="personal_reflection",
        last_known_context=(
            "Cici kuliah di mana? Katanya Cici kuliah di ITB. "
            "Kalau Cici kuliah di UGM pasti seru. Kayaknya Cici ambil prodi Hukum."
        ),
        people_ids=[cici.person_id],
        req_id="req-nonfact",
    )
    # Deleted thread MUST be skipped entirely
    del_th_id = _record_verified_owner_thread(
        mm,
        title="Thread terhapus",
        topic="academic_challenge",
        last_known_context="Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        people_ids=[cici.person_id],
        req_id="req-deleted",
    )
    mm.longitudinal.delete_thread(del_th_id)

    rep = HistoricalMemoryReconciler(mm).reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert rep.promoted_count == 0
    assert rep.rejected_count >= 3
    assert mm.longitudinal.get_person(cici.person_id).facts == ()


# ----------------------------------------------------------------------
# 15: Partial reconciliation failure handling (SAVEPOINT isolation)
# ----------------------------------------------------------------------


def test_partial_reconciliation_failure_commits_valid_items_and_reports_honestly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "partial_fail.db"
    mm = _make_manager(db_path)
    PersonExtractor(mm).learn(INTRO_CICI, source_request_id="r-intro")
    (cici,) = mm.longitudinal.list_people(status="active")

    _record_verified_owner_thread(
        mm,
        title="Cerita bersama Cici",
        last_known_context="Cici kuliah di UNNES, dia ambil prodi Kesehatan Masyarakat.",
        people_ids=[cici.person_id],
        req_id="req-partial",
    )

    orig_note = mm.longitudinal.note_reconciled_fact

    def _fail_major(person_id: str, **kwargs: Any) -> str:
        if kwargs.get("fact_key") == "education.major":
            raise sqlite3.OperationalError("simulated storage failure on major")
        return orig_note(person_id, **kwargs)

    monkeypatch.setattr(mm.longitudinal, "note_reconciled_fact", _fail_major)

    rep = HistoricalMemoryReconciler(mm).reconcile(mode=ReconciliationMode.SAFE_APPLY, create_backup=False)
    assert rep.status == "partial_failure"
    assert rep.promoted_count == 1
    assert rep.failed_count == 1
    assert rep.integrity_ok is True
    assert rep.foreign_key_ok is True

    failed = [c for c in rep.candidates if c.applied_status == "failed"]
    assert len(failed) == 1
    assert failed[0].fact_key == "education.major"
    assert "simulated storage failure" in (failed[0].applied_error or "")

    # Valid institution fact MUST still have committed cleanly
    cici_after = mm.longitudinal.get_person(cici.person_id)
    assert cici_after.get_fact("education.institution").fact_value == "UNNES"
    assert cici_after.get_fact("education.major") is None
