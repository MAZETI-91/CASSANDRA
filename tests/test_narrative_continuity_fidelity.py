"""Narrative continuity, story fidelity, and revision history tests (M5.3.4).

Covers all 8 synthetic story categories, structured 6-section context reconstruction,
session-to-session story evolution (A -> B -> C), unrelated-conversation non-intrusion,
revision history on UI edits, and Rust backend compatibility.
"""

from __future__ import annotations

import os
from datetime import datetime, timezone
from pathlib import Path

import pytest

from continual_learning.memory.memory_extractor import (
    MemoryExtractor,
    detect_story_development_intent,
)
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    MemoryManager,
)
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.narrative_context import (
    build_structured_narrative_context,
    extract_narrative_structure,
)
from core.rust_memory_backend import get_memory_backend_diagnostics


_EIGHT_STORY_SCENARIOS = [
    (
        "self_doubt",
        "Ingat cerita ini: aku akhir-akhir ini sering ragu sama kemampuan diriku sendiri saat memimpin proyek tim.",
        "ragu",
        "Ingat nggak soal keraguanku kemarin?",
    ),
    (
        "academic",
        "Simpan cerita penting ini: presentasiku di kelas minggu ini gagal karena persiapan slide kurang matang.",
        "presentasi",
        "Kita lanjut pembahasan sebelumnya soal presentasi.",
    ),
    (
        "career",
        "Tolong simpan ini agar bisa kita lanjutkan nanti: aku sedang bingung memilih rencana kerja antara riset atau industri.",
        "rencana kerja",
        "Aku mau cerita lagi tentang masalah rencana kerja kemarin.",
    ),
    (
        "friendship",
        "Ingat cerita ini: kemarin aku sempat salah paham dengan temanku Raka soal pembagian tugas.",
        "salah paham",
        "Kita lanjut bahas masalah salah paham sama Raka kemarin.",
    ),
    (
        "relationship",
        "Simpan cerita ini: aku sempat kecewa sama pasanganku karena kami kurang komunikasi minggu ini.",
        "komunikasi",
        "Aku mau lanjut cerita kemarin soal komunikasi.",
    ),
    (
        "family",
        "Tolong simpan cerita ini: acara keluarga di rumah orang tuaku akhir pekan ini terasa cukup melelahkan.",
        "keluarga",
        "Ingat nggak cerita acara keluarga kemarin?",
    ),
    (
        "achievement",
        "Ingat ya: hari ini aku akhirnya berhasil lulus sidang proposal dengan lancar.",
        "sidang",
        "Ingat nggak soal sidang proposal kemarin?",
    ),
    (
        "ongoing_decision",
        "Simpan cerita penting ini: aku lagi dilema mengambil keputusan besar apakah mau pindah kota tahun depan.",
        "pindah kota",
        "Aku mau lanjut bahas dilema pindah kota kemarin.",
    ),
]


class TestNarrativeStructureAndFidelity:
    @pytest.mark.parametrize("name,story,expected_fact,recall_query", _EIGHT_STORY_SCENARIOS)
    def test_eight_story_categories_extract_persist_retrieve_and_reconstruct(
        self,
        tmp_path: Path,
        name: str,
        story: str,
        expected_fact: str,
        recall_query: str,
    ) -> None:
        db_path = tmp_path / f"m534_{name}.db"
        mgr = MemoryManager(db_path=db_path)
        assert mgr.get_memory_schema_version() == CURRENT_MEMORY_SCHEMA_VERSION
        extractor = MemoryExtractor(mgr)

        batch = extractor.process_turn(user_message=story, source_request_id=f"req_{name}")
        assert batch.explicit_save_committed is True

        eps = mgr.longitudinal.list_episodes(status="active")
        assert len(eps) == 1
        ep = eps[0]
        assert expected_fact in ep.summary.lower()
        assert len(ep.key_facts) >= 1
        assert len(ep.chronology) >= 1
        assert "diriku" not in ep.summary.lower()  # perspective normalized

        # Fresh session retrieval
        mgr2 = MemoryManager(db_path=db_path)
        ret2 = MemoryRetriever(mgr2)
        res = ret2.retrieve(recall_query, record_access=False, history=[])
        assert len(res.retrieved_episodes) >= 1
        assert "CONFIRMED_USER_FACTS:" in res.context_block
        assert "PREVIOUS_DISCUSSION:" in res.context_block
        assert "UNKNOWN_INFORMATION" in res.context_block
        assert expected_fact in res.context_block.lower()

    def test_unknown_fields_remain_unknown(self) -> None:
        payload = extract_narrative_structure("Hari ini ada rapat evaluasi proyek di kantor.")
        assert payload.user_perspective is None
        assert payload.user_concerns is None
        assert len(payload.key_facts) >= 1

    def test_unrelated_casual_message_does_not_force_old_story(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m534_unrelated.db"
        mgr = MemoryManager(db_path=db_path)
        extractor = MemoryExtractor(mgr)
        extractor.process_turn(
            user_message="Simpan cerita penting ini: aku lagi dilema mengambil keputusan besar pindah kota.",
            source_request_id="req_u1",
        )
        ret = MemoryRetriever(mgr)
        res = ret.retrieve("Halo, rekomendasi kopi enak apa ya?", record_access=False)
        assert len(res.retrieved_episodes) == 0
        assert "CONFIRMED_USER_FACTS:" not in res.context_block


class TestSessionToSessionEvolutionAndRevisions:
    def test_session_a_b_c_evolution_preserves_history_and_updates_latest_development(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "m534_abc.db"

        # Session A: initial story + explicit save (consolidated into 1 episode!)
        mgr_a = MemoryManager(db_path=db_path)
        ext_a = MemoryExtractor(mgr_a)
        t1 = "Aku akhir-akhir ini sering ragu sama kemampuan diriku sendiri saat memimpin proyek riset."
        ext_a.process_turn(user_message=t1, source_request_id="req_a1")
        t2 = "Tolong simpan ya biar nanti kita bisa lanjut bahas lagi."
        b_a2 = ext_a.process_turn(
            user_message=t2,
            source_request_id="req_a2",
            recent_user_messages=[t1],
        )
        assert b_a2.explicit_save_committed is True
        # Consolidated into 1 episode (no duplicate!)
        eps_a = mgr_a.longitudinal.list_episodes(status="active")
        assert len(eps_a) == 1
        ep_id = eps_a[0].episode_id
        assert "ragu" in (eps_a[0].background_context or eps_a[0].summary).lower()

        # Session B/C: new development reported across sessions
        mgr_c = MemoryManager(db_path=db_path)
        ext_c = MemoryExtractor(mgr_c)
        dev_msg = "Ada perkembangan baru soal yang kemarin: aku sudah diskusi dengan mentor dan ruang lingkup proyeknya bisa dibagi bertahap."
        assert detect_story_development_intent(dev_msg) is True
        ext_c.process_turn(user_message=dev_msg, source_request_id="req_c1")

        # Verify SAME episode evolved with preserved background + chronology + latest_development
        eps_c = mgr_c.longitudinal.list_episodes(status="active")
        assert len(eps_c) == 1
        evolved = eps_c[0]
        assert evolved.episode_id == ep_id
        assert "ragu" in (evolved.background_context or "").lower()
        assert "mentor" in (evolved.latest_development or "").lower()
        assert len(evolved.chronology) >= 2

        # Verify versioned revision history
        revs = mgr_c.longitudinal.list_episode_revisions(ep_id)
        assert len(revs) >= 2
        assert revs[0].change_type == "session_development"

        # Session D: fresh retrieval includes BOTH background & latest development!
        mgr_d = MemoryManager(db_path=db_path)
        ret_d = MemoryRetriever(mgr_d)
        res_d = ret_d.retrieve("Aku mau lanjut cerita kemarin.", record_access=False)
        assert len(res_d.retrieved_episodes) == 1
        assert "PREVIOUS_DISCUSSION:" in res_d.context_block
        assert "LATEST_DEVELOPMENT:" in res_d.context_block
        assert "mentor" in res_d.context_block.lower()
        assert "ragu" in res_d.context_block.lower()

    def test_unrelated_stories_are_not_merged(self, tmp_path: Path) -> None:
        db_path = tmp_path / "m534_no_merge.db"
        mgr = MemoryManager(db_path=db_path)
        ext = MemoryExtractor(mgr)
        ext.process_turn(
            user_message="Ingat cerita ini: aku sering ragu dengan kemampuan presentasiku.",
            source_request_id="req_nm1",
        )
        ext.process_turn(
            user_message="Simpan cerita penting ini: acara keluarga di rumah orang tuaku cukup melelahkan.",
            source_request_id="req_nm2",
        )
        eps = mgr.longitudinal.list_episodes(status="active")
        assert len(eps) == 2
        assert {e.topic for e in eps} == {"personal_self_doubt", "family_event"}


class TestNarrativeInspectorAndRustCompatibility:
    def test_cerita_penting_inspector_shows_structured_fields_and_revisions(
        self, tmp_path: Path
    ) -> None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        from PySide6.QtWidgets import QApplication
        from desktop.ui.memory_dialog import MemoryManagementDialog

        _ = QApplication.instance() or QApplication([])
        db_path = tmp_path / "m534_ui.db"
        mgr = MemoryManager(db_path=db_path)
        ext = MemoryExtractor(mgr)
        ext.process_turn(
            user_message="Simpan cerita penting ini: aku sering ragu dengan kemampuan presentasiku di proyek besar.",
            source_request_id="req_ui1",
        )
        ep = mgr.longitudinal.list_episodes(status="active")[0]
        mgr.longitudinal.update_episode(
            ep.episode_id,
            summary="Pengguna sering ragu dengan kemampuan presentasinya saat menghadapi proyek besar (dikoreksi).",
        )

        dlg = MemoryManagementDialog(mgr)
        dlg._episodes_table.selectRow(0)
        dlg._on_episode_selected()
        inspector_text = dlg._episodes_inspector.toPlainText()
        assert "Fakta Utama:" in inspector_text
        assert "Kronologi:" in inspector_text
        assert "Riwayat Revisi:" in inspector_text
        assert "v2 (user_edit" in inspector_text
        dlg.close()

    def test_rust_backend_still_active(self) -> None:
        diag = get_memory_backend_diagnostics()
        assert diag["configured_mode"] == "auto"
        assert diag["active_backend"] == "rust"
        assert diag["self_check_passed"] is True
