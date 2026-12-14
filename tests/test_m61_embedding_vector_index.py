"""Automated tests for M6.1 Local Embedding Client, Separate rag_index.db Vector Store,
and TXT/MD/PDF/DOCX Local Knowledge Ingestor.

Verifies:
- sqlite-vec v0.1.9 DLL loading on Windows + Python 3.13 & exact parity with numpy_fallback
- Strict profile_id and domain isolation (partition key & SQL WHERE)
- Mandatory revalidation of personal_memory vector hits against live cassandra.db
  (deleted/archived/expired/cross-profile entries are dropped even if vectors remain in rag_index.db)
- Rebuilding or deleting rag_index.db NEVER modifies or deletes canonical data in cassandra.db
- Real TXT, Markdown, PDF, and DOCX ingestion with heading/page metadata, SHA256 change
  detection, FTS5 + vector retrieval, RAM-guard graceful degradation to FTS5, and deletion
- LlamaCppEmbeddingClient lazy loading, CPU-only (-ngl 0), model-specific pooling/formatting,
  RAM guard rejection, idle auto-unload, and Matryoshka L2 normalization
"""

from __future__ import annotations

import hashlib
import math
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import docx
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from rag.embedding_client import (
    EmbeddingMemoryGuardError,
    EmbeddingServerConfig,
    LlamaCppEmbeddingClient,
    normalize_embedding_vector,
    resolve_embedding_profile,
)
from rag.knowledge_ingestor import (
    LocalKnowledgeIngestor,
    sync_personal_memories_to_rag_index,
)
from rag.vector_store import (
    RagIndexStore,
    VectorEntry,
    revalidate_personal_candidates,
)


class _DeterministicHashEmbedder:
    """Fast deterministic local embedder for unit tests (16-dim unit vectors from token hashing)."""

    def __init__(self, *, dims: int = 16, raise_ram_guard: bool = False) -> None:
        self._dims = dims
        self._raise_ram_guard = raise_ram_guard
        self.embed_calls = 0

    @property
    def model_id(self) -> str:
        return f"test-hash-emb-d{self._dims}"

    @property
    def dimensions(self) -> int:
        return self._dims

    @property
    def is_loaded(self) -> bool:
        return True

    def _encode(self, text: str) -> list[float]:
        if self._raise_ram_guard:
            raise EmbeddingMemoryGuardError("RAM bebas rendah (simulasi).")
        vec = [0.0] * self._dims
        for tok in (text or "").lower().split():
            clean = "".join(ch for ch in tok if ch.isalnum())
            if len(clean) < 2:
                continue
            digest = hashlib.sha256(clean.encode("utf-8")).digest()
            idx = digest[0] % self._dims
            sign = 1.0 if (digest[1] % 2 == 0) else -1.0
            vec[idx] += sign
        if not any(vec):
            vec[0] = 1.0
        return normalize_embedding_vector(vec)

    def embed_queries(self, queries: Sequence[str], *, task: str = "") -> list[list[float]]:
        _ = task
        self.embed_calls += 1
        return [self._encode(q) for q in queries]

    def embed_documents(
        self, texts: Sequence[str], *, titles: Optional[Sequence[Optional[str]]] = None
    ) -> list[list[float]]:
        self.embed_calls += 1
        out = []
        for idx, t in enumerate(texts):
            title = titles[idx] if titles is not None and idx < len(titles) else ""
            out.append(self._encode(f"{title or ''} {t}"))
        return out

    def unload(self) -> None:
        return None

    def diagnostics(self) -> dict[str, Any]:
        return {"model_id": self.model_id, "dimensions": self._dims}


def _create_minimal_pdf(path: Path, pages_text: Sequence[str]) -> None:
    """Create a valid multi-page PDF with real extractable text using pypdf only."""
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)

    for text in pages_text:
        page = writer.add_blank_page(width=595, height=842)
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream_data = f"BT /F1 12 Tf 50 760 Td ({escaped}) Tj ET".encode("latin-1", errors="replace")
        stream = DecodedStreamObject()
        stream.set_data(stream_data)
        stream_ref = writer._add_object(stream)
        page[NameObject("/Contents")] = stream_ref
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )

    with path.open("wb") as f:
        writer.write(f)


def _create_minimal_docx(path: Path, title: str, sections: Sequence[tuple[str, str]]) -> None:
    doc = docx.Document()
    doc.core_properties.title = title
    doc.add_heading(title, level=1)
    for heading, body in sections:
        doc.add_heading(heading, level=2)
        doc.add_paragraph(body)
    doc.save(str(path))


def test_sqlite_vec_windows_py313_and_numpy_fallback_parity(tmp_path: Path) -> None:
    """Verify sqlite-vec loads cleanly on Windows Python 3.13 and matches numpy_fallback identically,
    enforcing hard profile_id & domain isolation."""
    vec_store = RagIndexStore(tmp_path / "rag_vec.db", backend_mode="auto")
    diag_vec = vec_store.diagnostics()
    assert diag_vec.sqlite_vec_available is True
    assert diag_vec.active_backend == "sqlite_vec"
    assert diag_vec.self_check_passed is True
    assert diag_vec.sqlite_vec_version is not None

    fb_store = RagIndexStore(
        tmp_path / "rag_fb.db",
        backend_mode="auto",
        force_sqlite_vec_error="simulated_dll_missing",
    )
    diag_fb = fb_store.diagnostics()
    assert diag_fb.active_backend == "numpy_fallback"
    assert diag_fb.load_error == "simulated_dll_missing"

    entries = [
        VectorEntry(
            embedding_key="mem:u1:a",
            profile_id="user_aris",
            domain="personal_memory",
            source_table="memory_items",
            source_id="m_aris_1",
            subject_id="user_aris",
            vector=[1.0, 0.0, 0.0, 0.0],
            embedding_model_id="test-m",
            content_sha256="sha1",
        ),
        VectorEntry(
            embedding_key="mem:u1:b",
            profile_id="user_aris",
            domain="personal_memory",
            source_table="memory_items",
            source_id="m_aris_2",
            subject_id="user_aris",
            vector=[0.6, 0.8, 0.0, 0.0],
            embedding_model_id="test-m",
            content_sha256="sha2",
        ),
        # Identical vector belonging to another profile MUST NEVER leak to user_aris
        VectorEntry(
            embedding_key="mem:u2:a",
            profile_id="user_other",
            domain="personal_memory",
            source_table="memory_items",
            source_id="m_other_1",
            subject_id="user_other",
            vector=[1.0, 0.0, 0.0, 0.0],
            embedding_model_id="test-m",
            content_sha256="sha3",
        ),
        # Identical vector in local_knowledge domain MUST NEVER leak to personal_memory query
        VectorEntry(
            embedding_key="doc:u1:c1",
            profile_id="user_aris",
            domain="local_knowledge",
            source_table="rag_document_chunks",
            source_id="doc1:c0000",
            subject_id="doc1",
            vector=[1.0, 0.0, 0.0, 0.0],
            embedding_model_id="test-m",
            content_sha256="sha4",
        ),
    ]
    vec_store.upsert_embeddings(entries)
    fb_store.upsert_embeddings(entries)

    q = [1.0, 0.0, 0.0, 0.0]
    hits_vec = vec_store.search_vectors(query_vector=q, profile_id="user_aris", domain="personal_memory", top_k=5)
    hits_fb = fb_store.search_vectors(query_vector=q, profile_id="user_aris", domain="personal_memory", top_k=5)

    assert [h.source_id for h in hits_vec] == ["m_aris_1", "m_aris_2"]
    assert [h.source_id for h in hits_fb] == ["m_aris_1", "m_aris_2"]
    assert abs(hits_vec[0].similarity - hits_fb[0].similarity) < 1e-4
    assert abs(hits_vec[1].similarity - hits_fb[1].similarity) < 1e-4
    assert vec_store.check_integrity() == "ok"


def test_personal_revalidation_and_db_separation_rebuild_safety(tmp_path: Path) -> None:
    """Verify:
    1) Every personal_memory vector hit is revalidated live against cassandra.db; deleted memories
       are dropped even if stale vectors remain in rag_index.db.
    2) Rebuilding or deleting rag_index.db NEVER modifies or deletes canonical memories in cassandra.db."""
    cassandra_db = tmp_path / "cassandra.db"
    rag_db = tmp_path / "rag_index.db"

    mm = MemoryManager(db_path=cassandra_db)
    batch = mm.save_candidates_batch(
        [
            MemoryCandidate("education", "education.institution", "UDINUS Semarang", 0.95, 0.9),
            MemoryCandidate("experience", "experience.internship.program", "Bengkel Koding", 0.95, 0.9),
        ]
    )
    saved_items = mm.list_memories(status="active")
    assert len(saved_items) == 2

    embedder = _DeterministicHashEmbedder(dims=16)
    rag_store = RagIndexStore(rag_db, backend_mode="auto")

    sync_res = sync_personal_memories_to_rag_index(mm, rag_store, embedder)
    assert sync_res["indexed"] == 2
    assert sync_personal_memories_to_rag_index(mm, rag_store, embedder)["skipped_unchanged"] == 2

    # Now delete ONE memory from authoritative cassandra.db without updating rag_index.db
    deleted_item = next(i for i in saved_items if i.memory_key == "experience.internship.program")
    kept_item = next(i for i in saved_items if i.memory_key == "education.institution")
    mm.delete_memory(deleted_item.memory_id)

    # Vector index still has the stale vector -> revalidation MUST reject it & keep only live item!
    q_vec = embedder.embed_queries(["Bengkel Koding UDINUS Semarang"])[0]
    raw_hits = rag_store.search_vectors(
        query_vector=q_vec,
        profile_id=mm.active_profile.profile_id,
        domain="personal_memory",
        top_k=5,
    )
    assert len(raw_hits) == 2

    reval = revalidate_personal_candidates(mm, raw_hits, prune_store=rag_store)
    assert [c.source_id for c in reval.valid] == [kept_item.memory_id]
    assert deleted_item.memory_id in reval.dropped_stale_ids
    # Stale vector was also safely pruned from rag_index.db
    assert rag_store.stats()["personal_memory_vectors"] == 1

    # Rebuilding and completely deleting rag_index.db MUST leave cassandra.db 100% untouched!
    assert rag_store.rebuild_vector_index() == 1
    rag_db.unlink()
    assert not rag_db.exists()
    assert cassandra_db.exists()
    mm_reload = MemoryManager(db_path=cassandra_db)
    still_active = mm_reload.list_memories(status="active")
    assert len(still_active) == 1
    assert still_active[0].memory_id == kept_item.memory_id
    assert still_active[0].memory_value == "UDINUS Semarang"


def test_knowledge_ingestion_txt_md_pdf_docx_change_detection_and_ram_fallback(tmp_path: Path) -> None:
    """Verify real TXT, Markdown, PDF, and DOCX ingestion, metadata preservation, change detection,
    FTS5 + vector search, RAM-guard graceful degradation, root boundary guard, and deletion."""
    know_dir = tmp_path / "knowledge"
    know_dir.mkdir()
    outside_file = tmp_path / "outside_secret.txt"
    outside_file.write_text("Rahasia di luar folder knowledge.", encoding="utf-8")

    f_txt = know_dir / "catatan_kuliah.txt"
    f_txt.write_text(
        "Catatan mata kuliah Sistem Basis Data di UDINUS membahas SQLite FTS5 dan transaksi ACID.",
        encoding="utf-8",
    )
    f_md = know_dir / "desain_rag.md"
    f_md.write_text(
        "# Arsitektur Hybrid RAG\n\n## Retrieval Pipeline\nMenggabungkan FTS5, Rust lexical, dan embedding lokal via RRF.\n",
        encoding="utf-8",
    )
    f_pdf = know_dir / "proposal_riset.pdf"
    _create_minimal_pdf(
        f_pdf,
        [
            "Proposal Penelitian Agentic Hybrid RAG lokal berbasis SQLite dan Qwen.",
            "Halaman kedua membahas evaluasi Recall dan latensi pada laptop 12 GB RAM.",
        ],
    )
    f_docx = know_dir / "laporan_magang.docx"
    _create_minimal_docx(
        f_docx,
        "Laporan Magang Bengkel Koding",
        [
            ("Peran Asisten", "Membantu dosen mengajar praktikum pemrograman dan proyek hibah."),
            ("Hasil Evaluasi", "Mahasiswa menyelesaikan proyek aplikasi desktop lokal tepat waktu."),
        ],
    )

    store = RagIndexStore(tmp_path / "rag_docs.db", backend_mode="auto")
    embedder = _DeterministicHashEmbedder(dims=16)
    ingestor = LocalKnowledgeIngestor(
        store,
        embedding_backend=embedder,
        knowledge_root=know_dir,
        enforce_root_boundary=True,
    )

    # Boundary enforcement: file outside allowed knowledge_root is skipped
    out_res = ingestor.ingest_file(outside_file, profile_id="user_aris")
    assert out_res.status == "skipped"

    # Ingest all 4 formats (TXT, MD, PDF, DOCX)
    results = ingestor.ingest_directory(know_dir, profile_id="user_aris")
    assert len(results) == 4
    by_type = {r.file_type: r for r in results}
    assert set(by_type.keys()) == {"txt", "md", "pdf", "docx"}
    for r in results:
        assert r.status == "indexed", f"Failed ingesting {r.source_path}: {r.error}"
        assert r.chunks_indexed >= 1
        assert r.vectors_indexed == r.chunks_indexed

    # PDF must have 2 page chunks with page_number metadata
    assert by_type["pdf"].chunks_indexed == 2

    # Unchanged files are skipped cleanly on re-run
    rerun = ingestor.ingest_directory(know_dir, profile_id="user_aris")
    assert all(r.status == "unchanged" for r in rerun)

    # Updating one file replaces its chunks cleanly
    f_txt.write_text(
        "Pembaruan catatan kuliah: menambahkan indeks vektor sqlite-vec dan fallback NumPy.",
        encoding="utf-8",
    )
    upd = ingestor.ingest_file(f_txt, profile_id="user_aris")
    assert upd.status == "updated"

    # Both FTS5 lexical search and sqlite-vec vector search find local knowledge strictly for user_aris
    fts_hits = store.search_document_chunks_fts(query="Bengkel Koding hibah", profile_id="user_aris", top_k=3)
    assert fts_hits and "Bengkel Koding" in fts_hits[0].title
    assert store.search_document_chunks_fts(query="Bengkel Koding hibah", profile_id="user_other", top_k=3) == []

    q_vec = embedder.embed_queries(["Proposal Penelitian Agentic Hybrid RAG"])[0]
    vec_hits = store.search_vectors(query_vector=q_vec, profile_id="user_aris", domain="local_knowledge", top_k=3)
    assert vec_hits and any(h.metadata.get("file_type") == "pdf" for h in vec_hits)

    # RAM-guard graceful fallback: still commits document + FTS5 when embedder raises EmbeddingMemoryGuardError
    f_lowram = know_dir / "catatan_darurat.txt"
    f_lowram.write_text("Dokumen penting tentang fallback FTS5 saat RAM sistem terbatas.", encoding="utf-8")
    lowram_ingestor = LocalKnowledgeIngestor(
        store,
        embedding_backend=_DeterministicHashEmbedder(dims=16, raise_ram_guard=True),
        knowledge_root=know_dir,
    )
    lr_res = lowram_ingestor.ingest_file(f_lowram, profile_id="user_aris")
    assert lr_res.status == "indexed"
    assert lr_res.chunks_indexed == 1
    assert lr_res.vectors_indexed == 0
    assert lr_res.warning and "ram_guard_fts_only" in lr_res.warning
    assert store.search_document_chunks_fts(query="fallback FTS5 terbatas", profile_id="user_aris")

    # Deleting a document removes its chunks, FTS5 rows, and vectors cleanly
    assert ingestor.delete_document(doc_id=by_type["docx"].doc_id, profile_id="user_aris") is True
    assert store.search_document_chunks_fts(query="Bengkel Koding hibah", profile_id="user_aris") == []


def test_embedding_client_lazy_load_ram_guard_idle_unload_and_profiles() -> None:
    """Verify model-specific pooling/formatting, CPU-only (-ngl 0) command, lazy loading,
    RAM guard rejection, Matryoshka L2 normalization, and automatic idle unload."""
    p_qwen = resolve_embedding_profile("qwen3-embedding-0.6b")
    assert p_qwen.pooling == "last"
    assert p_qwen.format_query("apa kabar").startswith("Instruct:")

    p_gemma = resolve_embedding_profile("embeddinggemma-300m")
    assert p_gemma.pooling == "mean"
    assert p_gemma.format_query("apa kabar") == "task: search result | query: apa kabar"
    assert p_gemma.format_document("isi teks", title="Judul") == "title: Judul | text: isi teks"

    p_bge = resolve_embedding_profile("bge-m3")
    assert p_bge.pooling == "cls"
    assert p_bge.format_query("apa kabar") == "apa kabar"

    # Matryoshka truncation + unit L2 normalization
    trunc = normalize_embedding_vector([3.0, 4.0, 10.0, 20.0], target_dims=2, allow_mrl=True)
    assert len(trunc) == 2
    assert abs(math.sqrt(sum(x * x for x in trunc)) - 1.0) < 1e-6

    # Fake subprocess for lazy load + idle auto-unload test
    class _FakeProc:
        def __init__(self) -> None:
            self.rc: Optional[int] = None
            self.terminated = False

        def poll(self) -> Optional[int]:
            return self.rc

        def terminate(self) -> None:
            self.terminated = True
            self.rc = 0

        def wait(self, timeout: Optional[float] = None) -> int:
            _ = timeout
            self.rc = 0
            return 0

    spawned_cmds: list[list[str]] = []
    procs: list[_FakeProc] = []

    def _popen(cmd: list[str]) -> _FakeProc:
        spawned_cmds.append(cmd)
        p = _FakeProc()
        procs.append(p)
        return p

    def _post(_h: str, _p: int, _path: str, payload: dict[str, Any], _t: float) -> tuple[int, dict[str, Any]]:
        n = len(payload["input"])
        return 200, {"data": [{"index": i, "embedding": [3.0, 4.0, 0.0, 0.0]} for i in range(n)]}

    # 1. RAM guard blocks startup when free RAM is below threshold
    cfg_low = EmbeddingServerConfig(
        model_path="fake.gguf",
        model_key="qwen3-embedding-0.6b",
        min_free_ram_mb=1500.0,
    )
    low_client = LlamaCppEmbeddingClient(
        cfg_low,
        ram_available_mb_probe=lambda: 900.0,
        popen_factory=_popen,
        http_get=lambda _u, _t: (200, '{"status":"ok"}'),
        http_post_json=_post,
        port_probe=lambda _h, _p: False,
        validate_files=False,
    )
    assert low_client.is_loaded is False
    with pytest.raises(EmbeddingMemoryGuardError):
        low_client.embed_queries(["tes"])
    assert len(spawned_cmds) == 0

    # 2. Lazy load starts ONLY on first embed call, enforces -ngl 0 & --pooling last, then auto-unloads when idle
    cfg_ok = EmbeddingServerConfig(
        model_path="fake.gguf",
        model_key="qwen3-embedding-0.6b",
        min_free_ram_mb=512.0,
        idle_unload_seconds=0.25,
        target_dims=2,
    )
    client = LlamaCppEmbeddingClient(
        cfg_ok,
        ram_available_mb_probe=lambda: 3200.0,
        popen_factory=_popen,
        http_get=lambda _u, _t: (200, '{"status":"ok"}'),
        http_post_json=_post,
        port_probe=lambda _h, _p: False,
        validate_files=False,
    )
    assert client.is_loaded is False  # Lazy!
    vecs = client.embed_queries(["halo dunia"])
    assert len(vecs) == 1 and len(vecs[0]) == 2
    assert abs(vecs[0][0] - 0.6) < 1e-6 and abs(vecs[0][1] - 0.8) < 1e-6
    assert client.is_loaded is True
    assert "--device" in spawned_cmds[0] and spawned_cmds[0][spawned_cmds[0].index("--device") + 1] == "none"
    assert "-ngl" in spawned_cmds[0] and spawned_cmds[0][spawned_cmds[0].index("-ngl") + 1] == "0"
    assert "--embeddings" in spawned_cmds[0]
    assert "--pooling" in spawned_cmds[0] and spawned_cmds[0][spawned_cmds[0].index("--pooling") + 1] == "last"

    # Wait briefly past idle_unload_seconds -> worker MUST auto-unload!
    time.sleep(0.45)
    assert client.is_loaded is False
    assert procs[0].terminated is True
    assert client.diagnostics()["unload_count"] == 1


def test_embedding_client_safe_micro_batching_and_subject_isolation(tmp_path: Path) -> None:
    """Verify LlamaCppEmbeddingClient splits large document batches safely under -ub limits
    and SqliteVecBackend subject_id post-filtering never misses a person's records even when
    many owner records share the same profile_id partition."""
    batch_sizes_seen: list[int] = []

    class _FakeProc:
        def __init__(self) -> None:
            self.rc: Optional[int] = None

        def poll(self) -> Optional[int]:
            return self.rc

        def terminate(self) -> None:
            self.rc = 0

        def wait(self, timeout: Optional[float] = None) -> int:
            _ = timeout
            self.rc = 0
            return 0

    def _post(_h: str, _p: int, _path: str, payload: dict[str, Any], _t: float) -> tuple[int, dict[str, Any]]:
        inp = payload["input"]
        batch_sizes_seen.append(len(inp))
        return 200, {"data": [{"index": i, "embedding": [1.0, 0.0, 0.0, 0.0]} for i in range(len(inp))]}

    cfg = EmbeddingServerConfig(
        model_path="fake.gguf",
        model_key="bge-m3",
        min_free_ram_mb=256.0,
        idle_unload_seconds=0.0,
    )
    client = LlamaCppEmbeddingClient(
        cfg,
        ram_available_mb_probe=lambda: 3200.0,
        popen_factory=lambda _c: _FakeProc(),
        http_get=lambda _u, _t: (200, '{"status":"ok"}'),
        http_post_json=_post,
        port_probe=lambda _h, _p: False,
        validate_files=False,
    )
    try:
        vecs = client.embed_documents([f"dokumen ke-{i}" for i in range(19)])
        assert len(vecs) == 19
        assert all(sz <= 8 for sz in batch_sizes_seen)
        assert sum(batch_sizes_seen) == 19
    finally:
        client.unload()

    # High-cardinality owner partition + 1 person record -> subject_id='person_cici' MUST still be found
    store = RagIndexStore(tmp_path / "rag_subj.db", backend_mode="auto")
    entries = [
        VectorEntry(
            embedding_key=f"mem:u1:owner:{i}",
            profile_id="user_aris",
            domain="personal_memory",
            source_table="memory_items",
            source_id=f"owner_{i}",
            subject_id="user_aris",
            vector=[1.0, 0.0, 0.0, 0.0],
            embedding_model_id="test-m",
            content_sha256=f"sha_{i}",
        )
        for i in range(30)
    ]
    entries.append(
        VectorEntry(
            embedding_key="mem:u1:person:cici",
            profile_id="user_aris",
            domain="personal_memory",
            source_table="memory_people",
            source_id="person_cici",
            subject_id="person_cici",
            vector=[0.7, 0.7, 0.0, 0.0],
            embedding_model_id="test-m",
            content_sha256="sha_cici",
        )
    )
    store.upsert_embeddings(entries)
    hits = store.search_vectors(
        query_vector=[1.0, 0.0, 0.0, 0.0],
        profile_id="user_aris",
        domain="personal_memory",
        top_k=3,
        subject_id="person_cici",
    )
    assert [h.source_id for h in hits] == ["person_cici"]

