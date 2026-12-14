"""M6.2 Hybrid Personal Memory RAG tests (FTS5 + Vector + RRF + Subject Isolation + Revalidation)."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Optional, Sequence

import pytest

from continual_learning.memory.hybrid_memory_backend import HybridPersonalMemoryBackend
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory, MemoryStatus
from continual_learning.memory.memory_retriever import MemoryRetriever
from continual_learning.memory.name_provenance import InfoSource
from rag.embedding_client import EmbeddingMemoryGuardError
from rag.knowledge_ingestor import sync_personal_memories_to_rag_index
from rag.rrf import reciprocal_rank_fusion
from rag.vector_store import RagIndexStore


class SemanticTopicStubEmbedder:
    """Deterministic local embedder mapping Indonesian paraphrases onto stable semantic axes."""

    model_id = "stub-embeddinggemma-300m-q8"
    dims = 8

    # Semantic concept axes so zero-lexical-overlap paraphrases share cosine similarity > 0.9
    _AXES: tuple[tuple[str, ...], ...] = (
        ("udinus", "universitas", "kampus", "kuliah", "institusi", "almamater", "tempat belajar"),
        ("informatika", "jurusan", "prodi", "major", "ilmu komputer"),
        ("bengkel", "koding", "magang", "asisten", "hibah", "praktik kerja", "aktivitas luar kelas"),
        ("cici", "cinta", "pacar", "pasangan", "unnes", "kesehatan masyarakat"),
        ("kopi", "kafein", "espresso", "minuman pagi", "seduh"),
        ("fraktur", "dislokasi", "operasi", "medis", "sakit", "cedera"),
        ("skripsi", "riset", "proyek", "cassandra", "tugas akhir"),
        ("semarang", "domisili", "tinggal", "kota"),
    )

    def __init__(self, *, raise_ram_guard: bool = False) -> None:
        self.raise_ram_guard = raise_ram_guard
        self.query_calls = 0

    def _vec(self, text: str) -> list[float]:
        low = (text or "").lower()
        v = [0.02] * self.dims
        for idx, kws in enumerate(self._AXES):
            for kw in kws:
                if kw in low:
                    v[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [round(x / norm, 6) for x in v]

    @property
    def dimensions(self) -> int:
        return self.dims

    @property
    def is_loaded(self) -> bool:
        return True

    def embed_queries(self, queries: Sequence[str], *, task: str = "") -> list[list[float]]:
        _ = task
        self.query_calls += 1
        if self.raise_ram_guard:
            raise EmbeddingMemoryGuardError("RAM tersedia rendah (simulated guard)")
        return [self._vec(q) for q in queries]

    def unload(self) -> None:
        return None

    def diagnostics(self) -> dict[str, object]:
        return {"model_id": self.model_id, "dims": self.dims}

    def embed_documents(
        self,
        texts: Sequence[str],
        *,
        titles: Optional[Sequence[Optional[str]]] = None,
    ) -> list[list[float]]:
        out: list[list[float]] = []
        for i, txt in enumerate(texts):
            t = titles[i] if titles and i < len(titles) and titles[i] else ""
            out.append(self._vec(f"{t} {txt}"))
        return out


def _seed_owner_and_cici(mgr: MemoryManager) -> dict[str, str]:
    mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PROFILE.value,
            memory_key="profile.preferred_name",
            memory_value="Aris",
            confidence=0.98,
            importance=0.9,
        )
    )
    edu_inst = mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.EDUCATION.value,
            memory_key="education.institution",
            memory_value="UDINUS Semarang",
            confidence=0.95,
            importance=0.9,
        )
    )
    mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.EDUCATION.value,
            memory_key="education.major",
            memory_value="Teknik Informatika",
            confidence=0.95,
            importance=0.9,
        )
    )
    mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.EDUCATION.value,
            memory_key="education.current_semester",
            memory_value="Semester 5",
            confidence=0.95,
            importance=0.9,
        )
    )
    intern = mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.EXPERIENCE.value,
            memory_key="experience.internship.program",
            memory_value="Bengkel Koding",
            detail="Magang internal kampus sebagai asisten mengajar dosen dan proyek hibah",
            confidence=0.95,
            importance=0.9,
        )
    )
    coffee = mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.PREFERENCE.value,
            memory_key="preference.favorite_drink",
            memory_value="Kopi tubruk tanpa gula setiap pagi",
            confidence=0.92,
            importance=0.85,
        )
    )

    # Register Cici (partner) with her own distinct Person Facts
    cici, _ = mgr.longitudinal.upsert_person(
        canonical_name="Cinta Dina Puspita",
        aliases=["Cici"],
        preferred_reference="Cici",
        relationship_to_user="partner",
    )
    mgr.longitudinal.note_reconciled_fact(
        cici.person_id,
        text="Kuliah di UNNES",
        topic="education.institution",
        fact_key="education.institution",
        fact_value="UNNES",
        source=InfoSource.OWNER_STATEMENT,
    )
    mgr.longitudinal.note_reconciled_fact(
        cici.person_id,
        text="Mengambil program studi Kesehatan Masyarakat",
        topic="education.major",
        fact_key="education.major",
        fact_value="Kesehatan Masyarakat",
        source=InfoSource.OWNER_STATEMENT,
    )

    # Sensitive medical episode for owner (must NOT appear on education queries!)
    med_ep, _ = mgr.longitudinal.record_episode(
        topic="pemulihan_medis",
        summary="Aris pernah mengalami fraktur dan dislokasi bahu serta menjalani pemulihan medis.",
        people_ids=[],
        extraction_provenance="explicit_user_save",
    )

    return {
        "edu_inst_id": edu_inst.memory.memory_id,
        "intern_id": intern.memory.memory_id,
        "coffee_id": coffee.memory.memory_id,
        "cici_id": cici.person_id,
        "med_ep_id": med_ep.episode_id,
    }


def test_rrf_fuses_dual_channel_items_deterministically() -> None:
    fused = reciprocal_rank_fusion(
        {
            "fts5": [("a", 0.9, "A"), ("b", 0.7, "B"), ("c", 0.5, "C")],
            "vector": [("b", 0.92, "B"), ("d", 0.85, "D"), ("a", 0.60, "A")],
        },
        weights={"fts5": 1.15, "vector": 1.0},
        k=60,
    )
    # Both 'a' and 'b' appear in both channels and must outrank single-channel 'c' and 'd'
    top2 = {fused[0].item_id, fused[1].item_id}
    assert top2 == {"a", "b"}
    assert set(fused[0].channels) == {"fts5", "vector"}
    assert fused[0].normalized_score > fused[2].normalized_score


def test_m62_paraphrase_recall_and_rrf_via_rag_index(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "cassandra.db")
    store = RagIndexStore(db_path=tmp_path / "rag_index.db", backend_mode="auto")
    emb = SemanticTopicStubEmbedder()
    ids = _seed_owner_and_cici(mgr)

    sync_res = sync_personal_memories_to_rag_index(mgr, store, emb)
    assert sync_res["indexed"] >= 6

    retriever = MemoryRetriever(mgr, rag_store=store, embedding_backend=emb)
    # Zero lexical overlap with "Kopi tubruk tanpa gula setiap pagi", only semantic paraphrase "minuman pagi kafein"
    res = retriever.retrieve("Apa minuman pagi berkafein kesukaanku?")
    assert res.used_vector is True
    assert ids["coffee_id"] in res.memory_ids
    assert "Kopi tubruk" in res.context_block


def test_m62_strict_subject_isolation_cici_vs_aris_and_attribute_precision(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "cassandra.db")
    store = RagIndexStore(db_path=tmp_path / "rag_index.db", backend_mode="auto")
    emb = SemanticTopicStubEmbedder()
    _seed_owner_and_cici(mgr)
    sync_personal_memories_to_rag_index(mgr, store, emb)

    retriever = MemoryRetriever(mgr, rag_store=store, embedding_backend=emb)

    # 1. Attribute-specific owner query: ONLY education.institution, NO medical/internship leakage
    edu_res = retriever.retrieve("Aku kuliah di mana?")
    assert "UDINUS Semarang" in edu_res.context_block
    assert "Bengkel Koding" not in edu_res.context_block
    assert "fraktur" not in edu_res.context_block.lower()
    assert "dislokasi" not in edu_res.context_block.lower()

    # 2. Person-centric query about Cici: ZERO Aris facts (no UDINUS, no Bengkel Koding, no Semester 5)
    cici_res = retriever.retrieve("Apa yang kamu tahu tentang Cici?")
    assert "UNNES" in cici_res.context_block
    assert "Kesehatan Masyarakat" in cici_res.context_block
    assert "UDINUS" not in cici_res.context_block
    assert "Bengkel Koding" not in cici_res.context_block
    assert "Semester 5" not in cici_res.context_block


def test_m62_live_revalidation_rejects_deleted_and_expired_stale_vectors(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "cassandra.db")
    store = RagIndexStore(db_path=tmp_path / "rag_index.db", backend_mode="auto")
    emb = SemanticTopicStubEmbedder()
    ids = _seed_owner_and_cici(mgr)

    # Add a temporary memory with short expiry
    past_exp = (datetime.now(timezone.utc) - timedelta(hours=2)).isoformat()
    mgr.save_candidate(
        MemoryCandidate(
            category=MemoryCategory.TEMPORARY_CONTEXT.value,
            memory_key="temp.coffee_meeting",
            memory_value="Ngopi bareng klien espresso kemarin",
            confidence=0.9,
            importance=0.7,
            expires_at=past_exp,
        )
    )
    sync_personal_memories_to_rag_index(mgr, store, emb)

    # Delete coffee preference directly in cassandra.db WITHOUT touching rag_index.db (simulating stale vector!)
    mgr.delete_memory(ids["coffee_id"])

    backend = HybridPersonalMemoryBackend(mgr, rag_store=store, embedding_backend=emb)
    retriever = MemoryRetriever(mgr, backend=backend)

    res = retriever.retrieve("Apa minuman pagi kafein favoritku?")
    assert ids["coffee_id"] not in res.memory_ids
    assert "Kopi tubruk" not in res.context_block
    assert backend.last_stats.vector_dropped_stale_count >= 1
    assert backend.last_stats.vector_pruned_count >= 1


def test_m62_ram_guard_graceful_fallback_to_fts5(tmp_path: Path) -> None:
    mgr = MemoryManager(db_path=tmp_path / "cassandra.db")
    store = RagIndexStore(db_path=tmp_path / "rag_index.db", backend_mode="auto")
    emb = SemanticTopicStubEmbedder()
    _seed_owner_and_cici(mgr)
    sync_personal_memories_to_rag_index(mgr, store, emb)

    # Trigger RAM guard on subsequent query embedding
    emb.raise_ram_guard = True
    backend = HybridPersonalMemoryBackend(mgr, rag_store=store, embedding_backend=emb)
    retriever = MemoryRetriever(mgr, backend=backend)

    res = retriever.retrieve("Aku kuliah di mana?")
    assert "UDINUS Semarang" in res.context_block
    assert res.used_vector is False
    assert backend.last_stats.fallback_reason is not None
    assert backend.last_stats.fallback_reason.startswith("ram_guard:")


def test_m62_rebuilding_or_deleting_rag_index_never_affects_cassandra_db(tmp_path: Path) -> None:
    db_path = tmp_path / "cassandra.db"
    rag_path = tmp_path / "rag_index.db"
    mgr = MemoryManager(db_path=db_path)
    store = RagIndexStore(db_path=rag_path, backend_mode="auto")
    emb = SemanticTopicStubEmbedder()
    _seed_owner_and_cici(mgr)
    sync_personal_memories_to_rag_index(mgr, store, emb)

    before_count = len(mgr.list_memories(status="active", limit=100))
    # Clear & rebuild derived index
    store.clear_all_embeddings()
    assert store.stats()["total_vectors"] == 0
    # Canonical cassandra.db must be 100% untouched
    assert len(mgr.list_memories(status="active", limit=100)) == before_count
    # Re-sync rebuilds seamlessly
    resync = sync_personal_memories_to_rag_index(mgr, store, emb)
    assert resync["indexed"] >= 6
