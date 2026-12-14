"""Cross-session episodic memory reliability & monitoring tests (M5.3.2).

Uses ONLY synthetic identities and synthetic stories in isolated temporary
SQLite databases. Never touches production ``data/cassandra.db``.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from continual_learning.memory.memory_extractor import (
    MemoryExtractor,
    detect_explicit_story_forget_intent,
    detect_explicit_story_save_intent,
)
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    SETTING_AUTO_MEMORY_ENABLED,
    MemoryManager,
)
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.rust_memory_backend import get_memory_backend_diagnostics


class TestExplicitSaveIntentDetection:
    @pytest.mark.parametrize(
        "utterance",
        [
            "Ingat cerita ini.",
            "Simpan cerita penting ini.",
            "Aku ingin kamu mengingat hal ini.",
            "Tolong simpan ini agar bisa kita lanjutkan nanti.",
            "Ingat ya, aku pernah mengalami hal seperti ini.",
            "Kita lanjutkan pembahasan ini di sesi berikutnya.",
            "Ini penting buatku, jangan sampai lupa.",
            "Tolong simpan ya biar nanti kita bisa lanjut bahas lagi.",
            "Simpan dulu ya ke memori, nanti kita bahas lagi.",
            "Diingat ya, besok kita lanjut ngobrol lagi soal ini.",
            "Jangan lupa ya, simpan obrolan ini.",
            "Save dulu ya cerita tadi.",
        ],
    )
    def test_recognizes_explicit_story_save_phrases(self, utterance: str) -> None:
        assert detect_explicit_story_save_intent(utterance) is True

    def test_casual_message_is_not_explicit_save(self) -> None:
        assert detect_explicit_story_save_intent("Halo, apa kabar hari ini?") is False
        assert detect_explicit_story_save_intent("Hari ini cuacanya lumayan cerah.") is False

    def test_forget_intent_detected(self) -> None:
        assert detect_explicit_story_forget_intent("Lupakan cerita soal keraguanku") == "keraguanku"
        assert detect_explicit_story_forget_intent("Hapus cerita kemarin tentang presentasi") == "presentasi"


class TestCrossSessionEpisodicRecall:
    def test_session_a_explicit_save_and_session_b_continuation_recall(self, tmp_path: Path) -> None:
        """Core M5.3.2 scenario: Session A multi-turn explicit save -> fresh Session B recall."""
        db_path = tmp_path / "m532_cross_session.db"

        # --- SESSION A ---
        mgr_a = MemoryManager(db_path=db_path)
        assert mgr_a.get_memory_schema_version() == CURRENT_MEMORY_SCHEMA_VERSION
        extractor_a = MemoryExtractor(mgr_a)

        turn1 = "Aku sebenarnya sering ragu sama kemampuan diriku sendiri akhir-akhir ini."
        turn2 = "Tolong simpan cerita penting ini agar bisa kita lanjutkan di sesi berikutnya."

        # Turn 2 explicitly requests saving the story shared in Turn 1
        batch = extractor_a.process_turn(
            user_message=turn2,
            source_request_id="sess_a_req_2",
            recent_user_messages=[turn1],
        )
        assert batch.explicit_save_requested is True
        assert batch.explicit_save_committed is True
        assert batch.write_state == "committed"
        assert batch.explicit_save_topic == "personal_self_doubt"
        assert batch.episodes_saved == 1
        assert batch.threads_updated == 1

        # Verify write-state lifecycle audit trail in SQLite
        events = mgr_a.list_write_events(limit=5)
        assert len(events) >= 1
        latest_ev = events[0]
        assert latest_ev["state"] == "committed"
        assert latest_ev["state_history"] == [
            "received",
            "extracting",
            "policy_checked",
            "saving",
            "committed",
        ]

        # Idempotency: re-processing the same turn does NOT duplicate the episode
        batch_retry = extractor_a.process_turn(
            user_message=turn2,
            source_request_id="sess_a_req_2",
            recent_user_messages=[turn1],
        )
        assert batch_retry.episodes_saved == 0
        assert len(mgr_a.longitudinal.list_episodes(status="active")) == 1

        # --- SESSION B (Fresh MemoryManager + MemoryRetriever, ZERO Session A history) ---
        mgr_b = MemoryManager(db_path=db_path)
        retriever_b = MemoryRetriever(mgr_b)
        now_b = datetime(2026, 12, 12, 9, 0, 0, tzinfo=timezone.utc)

        continuation_queries = [
            "Aku mau lanjut cerita yang kemarin.",
            "Ingat nggak soal keraguanku?",
            "Kita lanjut bahas masalah yang pernah aku ceritain.",
        ]
        for q in continuation_queries:
            res = retriever_b.retrieve(q, now_utc=now_b, record_access=False, history=[])
            assert len(res.retrieved_episodes) >= 1, f"Failed to retrieve episode for query: {q}"
            assert "ragu" in res.context_block.lower(), f"Missing grounded story summary for query: {q}"
            assert len(res.retrieved_threads) >= 1, f"Failed to retrieve ongoing thread for query: {q}"

    def test_explicit_save_honored_even_when_auto_memory_paused(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m532_paused.db"
        mgr = MemoryManager(db_path=db_path)
        mgr.set_setting(SETTING_AUTO_MEMORY_ENABLED, "false")
        extractor = MemoryExtractor(mgr)

        batch = extractor.process_turn(
            user_message="Ingat cerita ini: aku merasa ragu untuk mengambil proyek baru bulan depan.",
            source_request_id="req_paused_1",
        )
        assert batch.explicit_save_committed is True
        assert batch.write_state == "committed"
        assert len(mgr.longitudinal.list_episodes(status="active")) == 1

    def test_explicit_save_still_rejects_credentials_with_visible_audit(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m532_policy.db"
        mgr = MemoryManager(db_path=db_path)
        extractor = MemoryExtractor(mgr)

        batch = extractor.process_turn(
            user_message="Tolong simpan cerita ini: password akun emailku adalah Rahasia12345!",
            source_request_id="req_cred_1",
        )
        assert batch.explicit_save_committed is False
        assert batch.write_state == "policy_rejected"
        assert len(mgr.longitudinal.list_episodes(status="non_deleted")) == 0
        events = mgr.list_write_events(state="policy_rejected", limit=5)
        assert len(events) == 1
        assert events[0]["reason_code"] == "prohibited_credentials"

    def test_friend_story_correction_resolution_and_forget(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m532_lifecycle.db"
        mgr = MemoryManager(db_path=db_path)
        extractor = MemoryExtractor(mgr)

        # Save story about a synthetic friend
        extractor.process_turn(
            user_message="Temanku namanya Bima.",
            source_request_id="req_f1",
        )
        b_save = extractor.process_turn(
            user_message="Ingat cerita ini: kemarin aku sempat salah paham dengan Bima soal pembagian tugas proyek.",
            source_request_id="req_f2",
        )
        assert b_save.explicit_save_committed is True
        eps = mgr.longitudinal.list_episodes(status="active")
        assert len(eps) == 1
        assert "Bima" in eps[0].people_names

        # Correction
        extractor.process_turn(
            user_message="Bukan soal pembagian tugas proyek, sebenarnya soal jadwal latihan presentasi.",
            source_request_id="req_f3",
        )
        eps_corr = mgr.longitudinal.list_episodes(status="active")
        assert "jadwal latihan presentasi" in eps_corr[0].summary.lower()

        # Resolution
        extractor.process_turn(
            user_message="Masalah sama Bima sudah selesai, kami sudah baikan.",
            source_request_id="req_f4",
        )
        assert len(mgr.longitudinal.list_threads(status="ongoing")) == 0
        assert len(mgr.longitudinal.list_threads(status="resolved")) == 1

        # New story + explicit forget
        extractor.process_turn(
            user_message="Simpan cerita penting ini: aku sempat ragu memilih topik riset semester depan.",
            source_request_id="req_f5",
        )
        assert len(mgr.longitudinal.list_episodes(status="active")) == 1

        b_forget = extractor.process_turn(
            user_message="Tolong lupakan cerita soal topik riset semester depan.",
            source_request_id="req_f6",
        )
        assert b_forget.write_state == "committed"
        assert len(mgr.longitudinal.list_episodes(status="active")) == 0

    def test_multiple_ongoing_topics_triggers_clarification_instead_of_guessing(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m532_multi_thread.db"
        mgr = MemoryManager(db_path=db_path)
        extractor = MemoryExtractor(mgr)

        extractor.process_turn(
            user_message="Ingat cerita ini: aku sering ragu dengan kemampuan presentasiku.",
            source_request_id="req_m1",
        )
        extractor.process_turn(
            user_message="Simpan cerita penting ini: aku lagi dilema mengambil keputusan besar soal karier.",
            source_request_id="req_m2",
        )
        assert len(mgr.longitudinal.list_threads(status="ongoing")) == 2

        retriever = MemoryRetriever(mgr)
        res = retriever.retrieve("Aku mau lanjut cerita yang kemarin.", record_access=False)
        assert res.ambiguous_entity is True
        assert res.clarification_hint is not None
        assert "Mana yang ingin kamu lanjutkan" in res.clarification_hint

    def test_empty_db_continuation_injects_honesty_guard(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m532_empty.db"
        mgr = MemoryManager(db_path=db_path)
        retriever = MemoryRetriever(mgr)
        res = retriever.retrieve("Aku mau lanjut cerita yang kemarin.", record_access=False)
        assert len(res.retrieved_episodes) == 0
        assert "Tidak ditemukan cerita/episode tersimpan" in res.context_block

    def test_rust_backend_remains_active_in_auto_mode(self) -> None:
        diag = get_memory_backend_diagnostics()
        assert diag["configured_mode"] == "auto"
        assert diag["active_backend"] == "rust"
        assert diag["self_check_passed"] is True


class TestMemoryMonitoringUIVisibility:
    def test_monitoring_dialog_displays_committed_episode_thread_and_write_audit(self, tmp_path: Path) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from desktop.ui.memory_dialog import MemoryManagementDialog

        app = QApplication.instance() or QApplication([])
        _ = app

        db_path = tmp_path / "m532_ui.db"
        mgr = MemoryManager(db_path=db_path)
        extractor = MemoryExtractor(mgr)
        extractor.process_turn(
            user_message="Simpan cerita penting ini: aku sering ragu sama kemampuan diriku sendiri.",
            source_request_id="req_ui_1",
        )
        extractor.process_turn(
            user_message="Simpan cerita ini: password bankku 99887766.",
            source_request_id="req_ui_2",
        )

        dlg = MemoryManagementDialog(mgr)
        assert dlg._episodes_table.rowCount() == 1
        assert dlg._episodes_table.item(0, 1).text() == "personal_self_doubt"
        assert dlg._episodes_table.item(0, 4).text() != "-"  # linked thread title
        assert dlg._episodes_table.item(0, 6).text() == "committed"
        assert dlg._write_events_table.rowCount() >= 2

        # Search filter works on Tab 3
        dlg._episodes_search.setText("tidak_ada_di_sini")
        assert dlg._episodes_table.rowCount() == 0
        dlg._episodes_search.setText("ragu")
        assert dlg._episodes_table.rowCount() == 1
        dlg.close()
