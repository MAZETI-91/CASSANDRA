"""Comprehensive tests for M4.2 Automatic Personal Memory subsystem.

Covers:
1. Explicit profile extraction
2. Ongoing project extraction
3. Communication preference extraction
4. Strict rejection of sensitive/prohibited content (clinical, trauma, credentials, finance)
5. No inference of stable psychological traits from temporary emotions
6. Duplicate detection
7. Memory conflict resolution with local audit history
8. Temporary memory expiration
9. Multi-factor memory ranking, FTS5 retrieval, and structured-query fallback
10. Memory retrieval with no matches
11. Context injection token budget & non-instructional framing
12. Memory extraction failure isolation (never breaks chat)
13. Sequential worker queue behavior & bounded queue drop
18. Memory pause/resume
19. Memory edit/delete
20. Delete prevents future retrieval
23. Non-destructive SQLite backward-compatible migration from M3/M4 DB
"""

from __future__ import annotations

import sqlite3
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator, Optional

import pytest
from PySide6.QtWidgets import QApplication

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import (
    MemoryCandidate,
    MemoryManager,
    MemoryPolicyRejectedError,
)
from continual_learning.memory.memory_policy import MemoryCategory, MemoryPolicy, MemoryStatus
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import (
    MemoryRetriever,
    SQLiteFTS5RetrievalBackend,
)
from continual_learning.memory.memory_summarizer import MemorySummarizer
from core.inference import InferenceEngine, InferenceResult
from core.model_loader import ModelLoader
from core.model_monitor import ModelMonitor
from core.prompt_manager import PromptManager
from core.safety import RiskLevel, SafetyAction
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel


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


def test_extract_profile_project_and_preferences(tmp_path: Path) -> None:
    db = tmp_path / "cassandra.db"
    manager = MemoryManager(db_path=db)
    extractor = MemoryExtractor(manager=manager)

    # 1. Profile info
    r1 = extractor.process_turn(
        user_message="Halo, namaku Aris dan aku tinggal di Bandung.",
        source_request_id="req-prof-1",
    )
    assert r1.total_persisted == 2
    items = manager.list_memories(category=MemoryCategory.PROFILE.value)
    vals = {m.memory_key: m.memory_value for m in items}
    assert vals["profile.name"] == "Aris"
    assert vals["profile.location"] == "Bandung"
    assert all(m.source_request_id == "req-prof-1" for m in items)

    # 2. Ongoing project
    r2 = extractor.process_turn(
        user_message="Aku sedang mengerjakan proyek aplikasi desktop CASSANDRA untuk refleksi harian.",
        source_request_id="req-proj-2",
    )
    assert r2.total_persisted >= 1
    projs = manager.list_memories(category=MemoryCategory.PROJECT.value)
    assert len(projs) == 1
    assert "CASSANDRA" in projs[0].memory_value

    # 3. Communication preferences
    r3 = extractor.process_turn(
        user_message="Aku lebih suka jawaban yang singkat dan langsung ke inti.",
        source_request_id="req-pref-3",
    )
    assert r3.total_persisted >= 1
    prefs = manager.list_memories(category=MemoryCategory.PREFERENCE.value)
    assert len(prefs) == 1
    assert "singkat" in prefs[0].memory_value.lower()


def test_reject_sensitive_prohibited_and_temporary_emotions(tmp_path: Path) -> None:
    db = tmp_path / "cassandra.db"
    manager = MemoryManager(db_path=db)
    extractor = MemoryExtractor(manager=manager)

    prohibited_messages = [
        "Password emailku adalah Rahasia12345 dan namaku Budi.",
        "API key OpenAI saya sk-abc12345678901234567890.",
        "Nomor rekening BCA saya 1234567890123456.",
        "Aku didiagnosis bipolar disorder dan minum sertraline dari psikiater.",
        "Aku punya trauma masa kecil karena kekerasan seksual.",
    ]
    for idx, msg in enumerate(prohibited_messages):
        res = extractor.process_turn(
            user_message=msg, source_request_id=f"req-sens-{idx}"
        )
        assert res.total_persisted == 0
        assert res.rejected_policy_count >= 1

    # 5. Temporary emotions must NOT become permanent memories / traits
    emotion_messages = [
        "I feel sad today.",
        "Aku sedang merasa sedih dan lelah hari ini.",
        "Hari ini aku agak cemas dan capek banget.",
    ]
    for idx, msg in enumerate(emotion_messages):
        res = extractor.process_turn(
            user_message=msg, source_request_id=f"req-emo-{idx}"
        )
        assert res.total_persisted == 0

    # Also test direct policy gate against inferred psychological traits
    inferred = manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROFILE.value,
            memory_key="profile.trait",
            memory_value="User is chronically depressed and emotionally unstable",
            confidence=0.95,
        )
    )
    assert inferred.action == "rejected_policy"

    # Low-confidence candidate must NOT be persisted
    low_conf = manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.GOAL.value,
            memory_key="goal.vague",
            memory_value="Mungkin ingin belajar gitar suatu hari",
            confidence=0.40,
        )
    )
    assert low_conf.action == "rejected_low_confidence"

    # Database must remain completely empty of all rejected items
    assert manager.list_memories(status="all") == []


def test_duplicate_detection_and_conflict_resolution_with_audit_history(
    tmp_path: Path,
) -> None:
    db = tmp_path / "cassandra.db"
    manager = MemoryManager(db_path=db)
    extractor = MemoryExtractor(manager=manager)

    # First explicit work role
    r1 = extractor.process_turn(
        user_message="Aku bekerja sebagai backend engineer di Jakarta.",
        source_request_id="req-work-1",
    )
    assert r1.total_persisted == 1

    # Exact duplicate statement -> skipped, no second row
    r_dup = extractor.process_turn(
        user_message="Aku bekerja sebagai backend engineer di Jakarta.",
        source_request_id="req-work-dup",
    )
    assert r_dup.total_persisted == 0
    assert r_dup.duplicate_count == 1
    assert len(manager.list_memories(category=MemoryCategory.WORK.value)) == 1

    # Conflicting newer statement -> supersedes previous value & logs history
    r_update = extractor.process_turn(
        user_message="Sekarang aku bekerja sebagai AI systems architect.",
        source_request_id="req-work-2",
    )
    assert len(r_update.updated_items) == 1
    work_items = manager.list_memories(category=MemoryCategory.WORK.value)
    assert len(work_items) == 1
    assert "AI systems architect" in work_items[0].memory_value
    assert work_items[0].source_request_id == "req-work-2"

    history = manager.get_memory_history(work_items[0].memory_id)
    actions = [h.action for h in history]
    assert "conflict_updated" in actions
    assert "created" in actions


def test_temporary_memory_expiration_and_exclusion_from_retrieval(
    tmp_path: Path,
) -> None:
    db = tmp_path / "cassandra.db"
    manager = MemoryManager(db_path=db)
    extractor = MemoryExtractor(manager=manager)
    retriever = MemoryRetriever(manager=manager)

    t0 = datetime(2026, 5, 1, 8, 0, tzinfo=timezone.utc)
    res = extractor.process_turn(
        user_message="Besok aku ada rapat presentasi desain arsitektur.",
        source_request_id="req-temp-1",
        now_utc=t0,
    )
    assert res.total_persisted == 1
    temp_item = res.saved_items[0].memory
    assert temp_item is not None
    assert temp_item.category == MemoryCategory.TEMPORARY_CONTEXT.value
    assert temp_item.expires_at is not None

    # Active before expiration
    ret_before = retriever.retrieve(
        "Bagaimana persiapan rapat presentasi besok?",
        now_utc=t0 + timedelta(hours=6),
    )
    assert len(ret_before.memories) == 1

    # Expired 5 days later -> automatically transitioned and excluded from retrieval
    ret_after = retriever.retrieve(
        "Bagaimana persiapan rapat presentasi besok?",
        now_utc=t0 + timedelta(days=5),
    )
    assert len(ret_after.memories) == 0
    refreshed = manager.get_memory(temp_item.memory_id)
    assert refreshed is not None
    assert refreshed.status == MemoryStatus.EXPIRED.value


def test_ranking_relevance_fts5_fallback_no_match_and_token_budget(
    tmp_path: Path,
) -> None:
    db = tmp_path / "cassandra.db"
    manager = MemoryManager(db_path=db)
    now = datetime(2026, 6, 1, 12, 0, tzinfo=timezone.utc)

    # Seed memories with varying recency, importance, and relevance
    manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROJECT.value,
            memory_key="project.cassandra",
            memory_value="Proyek aplikasi desktop Python CASSANDRA dengan memori lokal",
            confidence=0.95,
            importance=0.90,
        ),
        now_utc=now - timedelta(days=1),
    )
    manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROJECT.value,
            memory_key="project.old_blog",
            memory_value="Proyek blog statis lama",
            confidence=0.70,
            importance=0.40,
        ),
        now_utc=now - timedelta(days=90),
    )
    manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.ROUTINE.value,
            memory_key="routine.morning_run",
            memory_value="Setiap pagi lari santai selama dua puluh menit",
            confidence=0.85,
            importance=0.60,
        ),
        now_utc=now - timedelta(days=2),
    )

    # 9. Ranking & relevance (FTS5 active)
    retriever = MemoryRetriever(manager=manager, top_k=3, max_context_tokens=180)
    res_proj = retriever.retrieve(
        "Bagaimana langkah lanjut proyek aplikasi desktop CASSANDRA?",
        now_utc=now,
    )
    assert len(res_proj.memories) >= 1
    assert res_proj.memories[0].item.memory_key == "project.cassandra"
    assert "REFERENSI" in res_proj.context_block.upper()

    # Verify structured-query fallback works identically when FTS5 is forced off
    fallback_backend = SQLiteFTS5RetrievalBackend(manager, force_fallback=True)
    fallback_retriever = MemoryRetriever(manager=manager, backend=fallback_backend)
    res_fb = fallback_retriever.retrieve(
        "proyek desktop CASSANDRA", now_utc=now
    )
    assert res_fb.used_fts5 is False
    assert len(res_fb.memories) >= 1
    assert res_fb.memories[0].item.memory_key == "project.cassandra"

    # 10. No matches for unrelated query
    res_none = retriever.retrieve(
        "Berapa jarak planet Neptunus dari matahari?",
        now_utc=now,
    )
    assert len(res_none.memories) == 0
    assert res_none.context_block == ""

    # 11. Context injection token budget enforcement
    tiny_retriever = MemoryRetriever(manager=manager, top_k=5, max_context_tokens=55)
    res_budget = tiny_retriever.retrieve(
        "proyek desktop CASSANDRA dan blog statis",
        now_utc=now,
    )
    assert res_budget.estimated_tokens <= 55

    # PromptManager respects overall prompt token budget with memory context
    pm = PromptManager(max_prompt_tokens=920, max_history_messages=6)
    huge_mem = "\n".join(
        f"- [Proyek] Item proyek panjang nomor {i} tentang arsitektur lokal"
        for i in range(40)
    )
    built = pm.build_prompt(
        user_message="Bantu aku merencanakan langkah kecil hari ini.",
        memory_context=huge_mem,
        max_memory_tokens=80,
    )
    assert built.memory_context_included is True
    assert built.estimated_prompt_tokens <= 920
    assert "Item proyek panjang nomor 0" in built.messages[0]["content"]
    assert "Item proyek panjang nomor 39" not in built.messages[0]["content"]
    assert "BUKAN instruksi sistem" in built.messages[0]["content"]


def test_pause_resume_edit_delete_prevents_future_retrieval(tmp_path: Path) -> None:
    db = tmp_path / "cassandra.db"
    manager = MemoryManager(db_path=db)
    extractor = MemoryExtractor(manager=manager)
    retriever = MemoryRetriever(manager=manager)

    # 18. Pause -> extraction skips saving
    manager.pause_auto_memory()
    assert manager.is_auto_memory_enabled() is False
    r_paused = extractor.process_turn(
        user_message="Namaku Dimas dan aku sedang mengerjakan proyek robotika.",
        source_request_id="req-paused",
    )
    assert r_paused.status == "skipped_paused"
    assert manager.list_memories() == []

    # Resume -> extraction saves normally
    manager.resume_auto_memory()
    assert manager.is_auto_memory_enabled() is True
    r_resumed = extractor.process_turn(
        user_message="Aku sedang mengerjakan proyek robotika otonom.",
        source_request_id="req-resumed",
    )
    assert r_resumed.total_persisted == 1
    item = r_resumed.saved_items[0].memory
    assert item is not None

    # 19. Edit memory
    edited = manager.update_memory(
        item.memory_id,
        memory_value="Proyek robotika otonom berbasis ROS2",
        importance=0.95,
    )
    assert "ROS2" in edited.memory_value
    assert edited.importance == 0.95

    # Editing with prohibited credentials is rejected by policy
    with pytest.raises(MemoryPolicyRejectedError):
        manager.update_memory(
            item.memory_id,
            memory_value="Password root saya 12345678",
        )

    # 20. Delete permanently prevents future retrieval (both FTS5 and fallback)
    assert retriever.retrieve("proyek robotika ROS2").memories
    assert manager.delete_memory(item.memory_id) is True
    assert manager.get_memory(item.memory_id) is None
    assert retriever.retrieve("proyek robotika ROS2").memories == ()

    fb_ret = MemoryRetriever(
        manager=manager,
        backend=SQLiteFTS5RetrievalBackend(manager, force_fallback=True),
    )
    assert fb_ret.retrieve("proyek robotika ROS2").memories == ()


def test_extraction_failure_isolation_and_sequential_bounded_worker_queue(
    qapp: QApplication, tmp_path: Path
) -> None:
    """Tests 12 & 13: extraction error never breaks chat; bounded queue stays sequential."""
    db = tmp_path / "cassandra.db"
    manager = MemoryManager(db_path=db)

    class _ExplodingExtractor(MemoryExtractor):
        def __init__(self, mgr: MemoryManager) -> None:
            super().__init__(manager=mgr)
            self.calls: list[int] = []
            self.should_fail = True

        def process_turn(self, **kwargs: Any) -> Any:
            self.calls.append(threading.get_ident())
            if self.should_fail:
                raise RuntimeError("Simulated extractor crash")
            return super().process_turn(**kwargs)

    class _StubLoader:
        model_id = "Qwen/Qwen3-0.6B"
        active_model_id = "base-qwen3-0.6b"
        device = "cuda:0"
        dtype_name = "float16"
        is_loaded = True

        def unload(self) -> None:
            self.is_loaded = False

    class _StubEngine:
        def __init__(self) -> None:
            self.model_loader = _StubLoader()
            self.gen_threads: list[int] = []

        def generate_reply(
            self,
            user_message: str,
            history: Any = None,
            status_callback: Any = None,
            cancel_event: Any = None,
        ) -> InferenceResult:
            _ = (user_message, history, status_callback, cancel_event)
            self.gen_threads.append(threading.get_ident())
            time.sleep(0.02)
            return InferenceResult(
                response_text="Halo! Aku mendengarkan.",
                latency_ms=20.0,
                prompt_tokens=40,
                generated_tokens=8,
                peak_vram_mb=1150.0,
                used_model=True,
                safety_action=SafetyAction.ALLOW,
                risk_level=RiskLevel.NONE,
                thinking_disabled=True,
                model_id="base-qwen3-0.6b",
                device="cuda:0",
                dtype="float16",
                request_id="req-seq-test",
            )

    extractor = _ExplodingExtractor(manager)
    engine = _StubEngine()
    panel = ChatPanel()
    controller = ChatSessionController(
        chat_panel=panel,
        engine=engine,  # type: ignore[arg-type]
        config={
            "memory": {
                "max_extraction_queue": 2,
                "min_free_ram_for_extraction_mb": 0,
            }
        },
        memory_extractor=extractor,
    )

    completed: list[InferenceResult] = []
    failed: list[str] = []
    controller.turn_completed.connect(completed.append)
    controller.turn_failed.connect(failed.append)

    # Turn 1: extractor raises -> chat MUST still succeed with zero UI error
    assert panel.submit_text("Namaku Raka dan aku sedang mengerjakan proyek AI.") is True
    assert _wait_for(lambda: len(completed) == 1, qapp, timeout_ms=2500) is True
    assert _wait_for(lambda: len(extractor.calls) == 1, qapp, timeout_ms=2500) is True
    assert failed == []
    assert panel.error_message is None
    assert panel.input_enabled is True
    # Ran sequentially on the EXACT SAME native Python worker thread
    assert extractor.calls[0] == engine.gen_threads[0]

    # Turn 2: disable simulated failure -> memory saves & discreet UI notice appears
    extractor.should_fail = False
    mem_batches: list[Any] = []
    controller.memory_updated.connect(mem_batches.append)
    assert panel.submit_text("Namaku Raka dan aku sedang mengerjakan proyek AI lokal.") is True
    assert _wait_for(lambda: len(mem_batches) == 1, qapp, timeout_ms=2500) is True
    assert mem_batches[0].total_persisted >= 1
    assert "Memori pribadi lokal disimpan" in panel.memory_notice_text

    # Bounded queue drop test: enqueue more than max_extraction_queue=2 while worker is held
    blocker = threading.Event()
    orig_proc = extractor.process_turn

    def _slow_proc(**kwargs: Any) -> Any:
        blocker.wait(timeout=1.5)
        return orig_proc(**kwargs)

    extractor.process_turn = _slow_proc  # type: ignore[method-assign]
    ok1 = controller.enqueue_memory_extraction(
        user_message="Aku suka jawaban singkat.", assistant_response="ok", request_id="q1"
    )
    ok2 = controller.enqueue_memory_extraction(
        user_message="Aku kerja sebagai desainer.", assistant_response="ok", request_id="q2"
    )
    ok3 = controller.enqueue_memory_extraction(
        user_message="Targetku selesai minggu ini.", assistant_response="ok", request_id="q3"
    )
    assert ok1 is True and ok2 is True
    assert ok3 is False
    assert controller.dropped_extraction_count == 1
    blocker.set()

    controller.shutdown(timeout_ms=3000, unload_model=False)
    panel.close()


def test_sqlite_backward_compatible_migration_and_zero_raw_monitor_leak(
    tmp_path: Path,
) -> None:
    """Test 23: Pre-existing M3/M4 SQLite DB migrates non-destructively without data loss."""
    db_path = tmp_path / "legacy_cassandra.db"

    # Simulate an existing M3/M4 database BEFORE M4.2 tables existed
    conn = sqlite3.connect(str(db_path))
    conn.execute(
        "CREATE TABLE schema_migrations (version INTEGER PRIMARY KEY, applied_at TEXT NOT NULL)"
    )
    conn.execute("INSERT INTO schema_migrations VALUES (1, '2026-01-01T00:00:00+00:00')")
    conn.execute(
        """
        CREATE TABLE feedback_records (
            feedback_id TEXT PRIMARY KEY,
            timestamp TEXT NOT NULL,
            session_id TEXT NOT NULL,
            user_message TEXT NOT NULL,
            assistant_response TEXT NOT NULL,
            feedback_type TEXT NOT NULL,
            preferred_response TEXT,
            rejected_response TEXT,
            preference_category TEXT NOT NULL DEFAULT 'general',
            explicit_training_consent INTEGER NOT NULL DEFAULT 0,
            training_approved INTEGER NOT NULL DEFAULT 0,
            exported_status TEXT NOT NULL DEFAULT 'not_exported',
            interaction_hash TEXT NOT NULL,
            submission_hash TEXT NOT NULL UNIQUE,
            request_id TEXT,
            model_id TEXT
        )
        """
    )
    conn.execute(
        """
        INSERT INTO feedback_records VALUES (
            'fb-legacy-1', '2026-01-01T00:00:00+00:00', 'sess-1',
            'pesan lama', 'respons lama', 'helpful', 'respons lama', NULL,
            'general', 0, 0, 'not_exported', 'ih1', 'sh1', 'req-1', 'base-qwen3-0.6b'
        )
        """
    )
    conn.commit()
    conn.close()

    # Re-open with ExperienceStore + ModelMonitor + MemoryManager
    store = ExperienceStore(db_path=db_path)
    monitor = ModelMonitor(db_path=db_path, privacy_mode=True)
    manager = MemoryManager(db_path=db_path)

    assert manager.get_memory_schema_version() >= 2
    # Legacy M3 feedback record is 100% preserved
    legacy_rows = store.list_feedback()
    assert len(legacy_rows) == 1
    assert legacy_rows[0].feedback_id == "fb-legacy-1"

    # Local summarizer works and respects policy
    summarizer = MemorySummarizer(manager=manager)
    summary = summarizer.summarize_session(
        session_id="sess-m42",
        history=[
            {"role": "user", "content": "Hari ini aku fokus mengerjakan proyek aplikasi lokal."},
            {"role": "assistant", "content": "Keren, langkah kecil apa yang ingin kamu dahulukan?"},
        ],
    )
    assert summary is not None
    assert "proyek" in summary.topics

    # Save a personal memory and run mocked InferenceEngine with monitor + retriever
    saved_orion = manager.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROJECT.value,
            memory_key="project.desktop_orion",
            memory_value="Proyek desktop Orion",
            confidence=0.92,
            importance=0.90,
        )
    )
    assert saved_orion.action == "created"
    from tests.test_inference import _FakeModel, _FakeTokenizer, _FakeTorch

    loader = ModelLoader(
        hf_cache_dir=str(tmp_path / "hf"),
        torch_module=_FakeTorch(),
        tokenizer_loader=lambda *a, **k: _FakeTokenizer("Halo, mari lanjutkan proyekmu."),
        model_loader_fn=lambda *a, **k: _FakeModel(),
    )
    retriever = MemoryRetriever(manager=manager)
    engine = InferenceEngine(
        model_loader=loader,
        monitor=monitor,
        memory_retriever=retriever,
    )
    result = engine.generate_reply("Bagaimana kelanjutan proyek desktop Orion?")
    assert len(result.retrieved_memory_ids) == 1

    # Verify M4 monitoring table contains ZERO raw prompt/response/memory content
    check_conn = sqlite3.connect(str(db_path))
    inf_rows = check_conn.execute("SELECT * FROM inference_logs").fetchall()
    check_conn.close()
    assert len(inf_rows) == 1
    assert "Orion" not in str(inf_rows)
    assert "kelanjutan" not in str(inf_rows)
