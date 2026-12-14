"""Tests for CASSANDRA M5.3 Selective Rust Core Integration & Fallback Backend.

Covers:
- Pure-Python reference lexical scorer (`lexical_overlap_score_fields`, `score_candidates_batch`)
- Empty inputs, large inputs, Unicode/Indonesian text, duplicates, equal scores, invalid inputs
- Configurable backend modes (`python`, `rust`, `auto`) and explicit error handling
- Diagnostics exposure and non-silent fallback behavior
- Integration with `SQLiteFTS5RetrievalBackend` and `MemoryRetriever`
- Production DB safety (isolated temp DBs only)
"""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from continual_learning.memory.lexical_scorer import (
    lexical_overlap_score_fields,
    score_candidates_batch,
)
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory
from continual_learning.memory.memory_retriever import (
    MemoryRetriever,
    SQLiteFTS5RetrievalBackend,
    extract_query_tokens,
)
from core.rust_memory_backend import (
    RustBackendUnavailableError,
    RustMemoryScoringBackend,
    get_memory_backend_diagnostics,
)


class TestLexicalScorerReference:
    def test_empty_query_and_empty_batch(self) -> None:
        assert lexical_overlap_score_fields([], "project", "p.1", "Proyek Rust") == 0.0
        assert score_candidates_batch([], [], [], [], [], []) == []
        assert score_candidates_batch(["proyek"], ["project"], [], [], [], []) == []

    def test_indonesian_and_unicode_exact_and_prefix(self) -> None:
        score = lexical_overlap_score_fields(
            ["proyek", "skripsi", "kampus"],
            "education",
            "education.thesis",
            "Menyusun skripsiku di kampus tercinta ☕",
        )
        # kampus exact (1.0) + skripsi prefix of skripsiku (0.65) = 1.65 / 3.0 = 0.55
        assert score == 0.55

        unicode_score = lexical_overlap_score_fields(
            ["kopi", "pagi"],
            "routine",
            "routine.café",
            "Minum kopi ☕ setiap pagi di kafe!",
        )
        assert unicode_score == 1.0

    def test_duplicate_tokens_and_equal_scores_preserve_input_order(self) -> None:
        scores = score_candidates_batch(
            ["proyek", "python"],
            ["project"],
            ["project", "project", "work"],
            ["p.a", "p.b", "w.a"],
            ["Proyek Python lokal", "Proyek Python lokal", "Rapat harian"],
            [-1.0, -1.0, -1.0],
        )
        assert scores == [1.0, 1.0, 0.0]

    def test_fts5_existing_score_and_category_boost(self) -> None:
        scores = score_candidates_batch(
            ["proyek", "rust"],
            ["project"],
            ["project", "work", "routine"],
            ["p.1", "w.1", "r.1"],
            ["Proyek Rust lokal", "Rapat tim harian", "Olahraga pagi"],
            [0.80, -1.0, 0.60],
        )
        assert scores == [1.0, 0.0, 0.6]

    def test_mismatched_lengths_raise_value_error(self) -> None:
        with pytest.raises(ValueError, match="equal length"):
            score_candidates_batch(
                ["proyek"],
                ["project"],
                ["project"],
                [],
                ["Proyek Rust"],
                [-1.0],
            )

    def test_large_batch_determinism(self) -> None:
        n = 1500
        cats = ["project" if i % 2 == 0 else "work" for i in range(n)]
        keys = [f"k.{i}" for i in range(n)]
        vals = [f"Proyek analitik lokal varian {i}" for i in range(n)]
        existing = [0.7 if i % 10 == 0 else -1.0 for i in range(n)]
        out1 = score_candidates_batch(["proyek", "analitik"], ["project"], cats, keys, vals, existing)
        out2 = score_candidates_batch(["proyek", "analitik"], ["project"], cats, keys, vals, existing)
        assert len(out1) == n
        assert out1 == out2


class TestRustMemoryBackendSelection:
    def test_python_mode_always_selects_python(self) -> None:
        backend = RustMemoryScoringBackend(mode="python")
        assert backend.active_backend == "python"
        assert not backend.using_rust
        diag = backend.get_diagnostics()
        assert diag.configured_mode == "python"
        assert diag.active_backend == "python"
        assert diag.load_error is None

    def test_invalid_mode_raises_value_error(self) -> None:
        with pytest.raises(ValueError, match="Invalid rust_backend_mode"):
            RustMemoryScoringBackend(mode="invalid_mode")

    def test_rust_mode_fails_explicitly_when_unavailable(self) -> None:
        with pytest.raises(RustBackendUnavailableError, match="unavailable"):
            RustMemoryScoringBackend(
                mode="rust",
                force_rust_import_error="ImportError: simulated Smart App Control block",
            )

    def test_auto_mode_falls_back_with_visible_diagnostic_error(self) -> None:
        backend = RustMemoryScoringBackend(
            mode="auto",
            force_rust_import_error="OSError: [WinError 4551] Application Control policy blocked",
        )
        assert backend.active_backend == "python"
        assert not backend.using_rust
        diag = backend.get_diagnostics()
        assert diag.configured_mode == "auto"
        assert diag.rust_available is False
        assert "4551" in (diag.load_error or "")
        # Fallback still scores accurately
        assert backend.lexical_overlap_score_fields(["proyek"], "project", "p.1", "Proyek Rust") == 1.0

    def test_rust_and_auto_modes_accept_healthy_native_module(self) -> None:
        healthy_stub = SimpleNamespace(
            __file__="<fake_native.pyd>",
            lexical_overlap_score_fields=lexical_overlap_score_fields,
            score_candidates_batch=score_candidates_batch,
        )
        for mode in ("rust", "auto"):
            backend = RustMemoryScoringBackend(mode=mode, rust_module_override=healthy_stub)
            assert backend.active_backend == "rust"
            assert backend.using_rust
            diag = backend.get_diagnostics()
            assert diag.self_check_passed is True
            assert diag.load_error is None
            assert backend.score_candidates_batch(
                ["proyek"], ["project"], ["project"], ["p.1"], ["Proyek Rust"], [-1.0]
            ) == [1.0]

    def test_rust_self_check_mismatch_is_caught(self) -> None:
        buggy_stub = SimpleNamespace(
            __file__="<buggy_native.pyd>",
            lexical_overlap_score_fields=lambda *args: 0.1234,
            score_candidates_batch=lambda *args: [0.1234],
        )
        with pytest.raises(RustBackendUnavailableError, match="self-check"):
            RustMemoryScoringBackend(mode="rust", rust_module_override=buggy_stub)

        auto_backend = RustMemoryScoringBackend(mode="auto", rust_module_override=buggy_stub)
        assert auto_backend.active_backend == "python"
        assert auto_backend.get_diagnostics().self_check_passed is False
        assert "mismatch" in (auto_backend.get_diagnostics().load_error or "")

    def test_diagnostics_helper_returns_structured_dict(self) -> None:
        diag = get_memory_backend_diagnostics()
        assert set(diag.keys()) >= {
            "configured_mode",
            "active_backend",
            "rust_available",
            "self_check_passed",
            "load_error",
        }


class TestMemoryRetrieverBatchIntegration:
    def test_retriever_uses_batch_scoring_with_parity(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m53_retriever_test.db"
        mgr = MemoryManager(db_path=db_path)
        mgr.save_candidate(
            MemoryCandidate(
                category=MemoryCategory.PROJECT.value,
                memory_key="project.cassandra",
                memory_value="Sedang mengintegrasikan modul Rust PyO3 untuk pencarian memori lokal",
                confidence=0.92,
                importance=0.85,
            )
        )
        mgr.save_candidate(
            MemoryCandidate(
                category=MemoryCategory.ROUTINE.value,
                memory_key="routine.morning",
                memory_value="Minum kopi hitam dan olahraga ringan setiap pagi",
                confidence=0.90,
                importance=0.60,
            )
        )

        py_backend = RustMemoryScoringBackend(mode="python")
        stub_rust = RustMemoryScoringBackend(
            mode="rust",
            rust_module_override=SimpleNamespace(
                __file__="<parity_stub.pyd>",
                lexical_overlap_score_fields=lexical_overlap_score_fields,
                score_candidates_batch=score_candidates_batch,
            ),
        )

        now_dt = datetime(2026, 12, 10, 12, 0, 0, tzinfo=timezone.utc)
        r_py = MemoryRetriever(mgr, backend=SQLiteFTS5RetrievalBackend(mgr, scoring_backend=py_backend))
        r_rs = MemoryRetriever(mgr, backend=SQLiteFTS5RetrievalBackend(mgr, scoring_backend=stub_rust))

        res_py = r_py.retrieve("Gimana perkembangan proyek Rust PyO3 lokal?", now_utc=now_dt, record_access=False)
        res_rs = r_rs.retrieve("Gimana perkembangan proyek Rust PyO3 lokal?", now_utc=now_dt, record_access=False)

        assert res_py.memory_ids == res_rs.memory_ids
        assert len(res_py.memories) >= 1
        assert res_py.memories[0].item.memory_key == "project.cassandra"
        assert res_py.context_block == res_rs.context_block
        assert extract_query_tokens("proyek rust") == ["proyek", "rust"]

    def test_production_database_remains_intact_if_present(self) -> None:
        prod_db = Path(__file__).resolve().parent.parent / "data" / "cassandra.db"
        if not prod_db.exists():
            pytest.skip("Production database not present in this checkout.")
        conn = sqlite3.connect(f"file:{prod_db}?mode=ro", uri=True)
        try:
            row = conn.execute("PRAGMA integrity_check").fetchone()
            assert row is not None and row[0] == "ok"
        finally:
            conn.close()
