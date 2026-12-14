"""Rebuildable local vector & document index stored separately in data/rag_index.db (M6.1).

Architectural invariants (Approved Decisions D1 & Additional Requirements 1, 3):
- `data/cassandra.db` remains the sole authoritative personal-memory system of record.
- `data/rag_index.db` stores derived, rebuildable local document chunks, FTS5 chunk index,
  embedding BLOBs, and vector retrieval index (`sqlite-vec` `vec0` with fallback).
- Zero cross-database foreign keys; deleting or rebuilding `data/rag_index.db` NEVER
  modifies or deletes canonical personal memories in `data/cassandra.db`.
- Hard ownership isolation: every embedding and document chunk carries `profile_id` and
  `domain` (`personal_memory` | `local_knowledge`), enforced via `sqlite-vec` `partition key`
  and SQL `WHERE profile_id = ? AND domain = ?`.
- Every retrieved `personal_memory` vector hit MUST be revalidated against live
  `data/cassandra.db` via `revalidate_personal_candidates()` before context assembly.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import struct
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator, Literal, Optional, Protocol, Sequence, runtime_checkable

import numpy as np

logger = logging.getLogger(__name__)

RAG_INDEX_SCHEMA_VERSION = 2
VALID_DOMAINS: frozenset[str] = frozenset({"personal_memory", "local_knowledge"})
VALID_VISUAL_ASSET_TYPES: frozenset[str] = frozenset({"image", "pdf_page", "docx_image", "video_frame"})
VectorBackendMode = Literal["auto", "sqlite_vec", "numpy_fallback"]
VALID_VECTOR_MODES: frozenset[str] = frozenset({"auto", "sqlite_vec", "numpy_fallback"})


_RAG_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "yang", "dan", "atau", "di", "ke", "dari", "untuk", "dengan", "pada", "dalam",
        "ini", "itu", "ada", "aku", "saya", "kamu", "kita", "mereka", "dia", "milikku",
        "apa", "bagaimana", "kenapa", "kapan", "dimana", "siapa", "apakah", "berapa",
        "bisa", "boleh", "mau", "ingin", "sedang", "lagi", "sudah", "belum", "saja",
        "tapi", "karena", "jadi", "kalau", "jika", "tolong", "coba", "cari", "carikan",
        "jelaskan", "ringkas", "rangkum", "tentang", "mengenai", "menurut", "berdasarkan",
        "dokumen", "dokumenku", "file", "fileku", "berkas", "pdf", "docx", "gambar",
        "diagram", "video", "bagian", "mana", "halaman", "hal", "page", "the", "and",
        "for", "with", "that", "this", "what", "how", "about", "from", "into",
    }
)


def _extract_fts_tokens(query: str) -> list[str]:
    import re

    raw = re.findall(r"[A-Za-z0-9]{2,}", (query or "").lower())
    filtered = [t for t in raw if t not in _RAG_FTS_STOPWORDS]
    chosen = filtered if filtered else raw
    dedup: list[str] = []
    for t in chosen:
        if t not in dedup:
            dedup.append(t)
    return dedup[:12]


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def pack_float32_vector(vec: Sequence[float]) -> bytes:
    """Serialize float vector into compact little-endian float32 bytes (compatible with sqlite-vec)."""
    arr = np.asarray(vec, dtype=np.float32)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError("Vector must be a non-empty 1D float sequence.")
    return arr.tobytes()


def unpack_float32_vector(blob: bytes) -> np.ndarray:
    """Deserialize little-endian float32 bytes into a 1D numpy float32 array."""
    return np.frombuffer(blob, dtype=np.float32)


@dataclass(frozen=True)
class VectorEntry:
    """One derived embedding record stored in data/rag_index.db."""

    embedding_key: str
    profile_id: str
    domain: str  # "personal_memory" | "local_knowledge"
    source_table: str
    source_id: str
    vector: Sequence[float]
    embedding_model_id: str
    content_sha256: str
    subject_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class VectorSearchHit:
    """One vector similarity search hit returned from RagIndexStore."""

    embedding_key: str
    profile_id: str
    domain: str
    source_table: str
    source_id: str
    subject_id: str
    similarity: float  # Cosine similarity in [-1, 1] (higher is better)
    distance: float    # Cosine distance = 1 - similarity
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ChunkSearchHit:
    """One lexical (FTS5) document chunk hit from rag_document_chunks_fts."""

    chunk_id: str
    doc_id: str
    profile_id: str
    title: str
    source_path: str
    heading: Optional[str]
    page_number: Optional[int]
    text: str
    bm25_score: float


@dataclass(frozen=True)
class VisualAssetRecord:
    """One derived visual asset record (image, PDF visual page, DOCX image, or video frame)."""

    asset_id: str
    doc_id: str
    profile_id: str
    asset_type: str  # "image" | "pdf_page" | "docx_image" | "video_frame"
    source_path: str
    title: str
    frame_path: str
    description: str
    content_sha256: str
    page_number: Optional[int] = None
    timestamp_sec: Optional[float] = None
    metadata: dict[str, Any] = field(default_factory=dict)
    score: float = 0.0


@dataclass(frozen=True)
class LocalKnowledgeHit:
    """Unified hybrid local knowledge retrieval hit (text chunk or visual asset)."""

    hit_id: str
    source_type: str  # "chunk" | "visual_asset"
    doc_id: str
    profile_id: str
    title: str
    source_path: str
    text: str
    score: float
    channels: tuple[str, ...] = ()
    heading: Optional[str] = None
    page_number: Optional[int] = None
    timestamp_sec: Optional[float] = None
    asset_type: Optional[str] = None
    frame_path: Optional[str] = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RevalidatedPersonalCandidate:
    """Personal-memory vector hit verified live against authoritative data/cassandra.db."""

    hit: VectorSearchHit
    source_table: str
    source_id: str
    live_record: Any
    canonical_text: str


@dataclass(frozen=True)
class RevalidationResult:
    """Result of revalidating personal-memory vector hits against data/cassandra.db."""

    valid: tuple[RevalidatedPersonalCandidate, ...]
    dropped_stale_ids: tuple[str, ...]
    dropped_reasons: dict[str, str]


@dataclass(frozen=True)
class VectorBackendDiagnostics:
    """Observable diagnostics for the vector index backend."""

    configured_mode: str
    active_backend: str  # "sqlite_vec" | "numpy_fallback"
    sqlite_vec_available: bool
    sqlite_vec_version: Optional[str]
    self_check_passed: bool
    load_error: Optional[str]
    db_path: str
    embedding_model_id: Optional[str]
    embedding_dims: Optional[int]

    def to_dict(self) -> dict[str, Any]:
        return {
            "configured_mode": self.configured_mode,
            "active_backend": self.active_backend,
            "sqlite_vec_available": self.sqlite_vec_available,
            "sqlite_vec_version": self.sqlite_vec_version,
            "self_check_passed": self.self_check_passed,
            "load_error": self.load_error,
            "db_path": self.db_path,
            "embedding_model_id": self.embedding_model_id,
            "embedding_dims": self.embedding_dims,
        }


@runtime_checkable
class VectorIndexBackend(Protocol):
    """Abstract vector retrieval index interface (allows sqlite-vec, NumPy/Rust, or future usearch)."""

    @property
    def backend_name(self) -> str: ...

    def ensure_index(self, conn: sqlite3.Connection, dims: int) -> None: ...

    def upsert_row(
        self,
        conn: sqlite3.Connection,
        *,
        vec_rowid: int,
        entry: VectorEntry,
        vector_blob: bytes,
    ) -> None: ...

    def delete_row(self, conn: sqlite3.Connection, *, vec_rowid: int) -> None: ...

    def search(
        self,
        conn: sqlite3.Connection,
        *,
        query_vector: Sequence[float],
        profile_id: str,
        domain: str,
        top_k: int,
        subject_id: Optional[str] = None,
    ) -> list[VectorSearchHit]: ...

    def rebuild_from_embeddings(self, conn: sqlite3.Connection, dims: int) -> int: ...


def _try_load_sqlite_vec(conn: sqlite3.Connection) -> tuple[bool, Optional[str], Optional[str]]:
    """Attempt to load sqlite-vec extension cleanly on a SQLite connection."""
    try:
        import sqlite_vec  # type: ignore[import-untyped]
    except Exception as exc:
        return False, None, f"import_error:{type(exc).__name__}:{exc}"

    if not hasattr(conn, "enable_load_extension"):
        return False, None, "sqlite3_enable_load_extension_unsupported"

    try:
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        ver = str(conn.execute("SELECT vec_version()").fetchone()[0])
        return True, ver, None
    except Exception as exc:
        return False, None, f"load_error:{type(exc).__name__}:{exc}"


def _run_sqlite_vec_self_check() -> tuple[bool, Optional[str], Optional[str]]:
    """Verify sqlite-vec loads and supports partitioned cosine KNN on this Windows/Python runtime."""
    conn = sqlite3.connect(":memory:")
    try:
        ok, ver, err = _try_load_sqlite_vec(conn)
        if not ok:
            return False, None, err
        conn.execute(
            """
            CREATE VIRTUAL TABLE _vec_check USING vec0(
                profile_id TEXT partition key,
                domain TEXT partition key,
                embedding float[4] distance_metric=cosine,
                +source_id TEXT
            )
            """
        )
        v1 = pack_float32_vector([1.0, 0.0, 0.0, 0.0])
        v2 = pack_float32_vector([1.0, 0.0, 0.0, 0.0])
        conn.execute(
            "INSERT INTO _vec_check(rowid, profile_id, domain, embedding, source_id) VALUES (1, ?, ?, ?, ?)",
            ("p_a", "personal_memory", v1, "s1"),
        )
        conn.execute(
            "INSERT INTO _vec_check(rowid, profile_id, domain, embedding, source_id) VALUES (2, ?, ?, ?, ?)",
            ("p_b", "personal_memory", v2, "s2"),
        )
        rows = conn.execute(
            "SELECT rowid, source_id, distance FROM _vec_check "
            "WHERE embedding MATCH ? AND k = 5 AND profile_id = ? AND domain = ?",
            (v1, "p_a", "personal_memory"),
        ).fetchall()
        if len(rows) != 1 or rows[0][1] != "s1":
            return False, ver, f"partition_self_check_failed:{rows}"
        return True, ver, None
    except Exception as exc:
        return False, None, f"self_check_error:{type(exc).__name__}:{exc}"
    finally:
        conn.close()


class SqliteVecBackend:
    """Primary vector index backed by sqlite-vec `vec0` with hard profile_id & domain partitions."""

    backend_name = "sqlite_vec"

    def ensure_index(self, conn: sqlite3.Connection, dims: int) -> None:
        if dims <= 0:
            raise ValueError("Embedding dimensions must be positive.")
        row = conn.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name='rag_vec_index'"
        ).fetchone()
        if row is not None and f"float[{int(dims)}]" in str(row[0]):
            return
        if row is not None:
            conn.execute("DROP TABLE IF EXISTS rag_vec_index")
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE rag_vec_index USING vec0(
                profile_id TEXT partition key,
                domain TEXT partition key,
                embedding float[{int(dims)}] distance_metric=cosine,
                +embedding_key TEXT,
                +source_table TEXT,
                +source_id TEXT,
                +subject_id TEXT
            )
            """
        )

    def upsert_row(
        self,
        conn: sqlite3.Connection,
        *,
        vec_rowid: int,
        entry: VectorEntry,
        vector_blob: bytes,
    ) -> None:
        self.ensure_index(conn, len(entry.vector))
        conn.execute("DELETE FROM rag_vec_index WHERE rowid = ?", (int(vec_rowid),))
        conn.execute(
            """
            INSERT INTO rag_vec_index(
                rowid, profile_id, domain, embedding,
                embedding_key, source_table, source_id, subject_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                int(vec_rowid),
                entry.profile_id,
                entry.domain,
                vector_blob,
                entry.embedding_key,
                entry.source_table,
                entry.source_id,
                entry.subject_id or "",
            ),
        )

    def delete_row(self, conn: sqlite3.Connection, *, vec_rowid: int) -> None:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rag_vec_index'"
        ).fetchone()
        if exists:
            conn.execute("DELETE FROM rag_vec_index WHERE rowid = ?", (int(vec_rowid),))

    def search(
        self,
        conn: sqlite3.Connection,
        *,
        query_vector: Sequence[float],
        profile_id: str,
        domain: str,
        top_k: int,
        subject_id: Optional[str] = None,
    ) -> list[VectorSearchHit]:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='rag_vec_index'"
        ).fetchone()
        if not exists:
            return []

        k_limit = max(1, int(top_k))
        # Fetch enough partition candidates when post-filtering by subject_id (auxiliary column)
        if subject_id is not None:
            part_count_row = conn.execute(
                "SELECT COUNT(*) FROM rag_embeddings WHERE profile_id = ? AND domain = ?",
                (profile_id, domain),
            ).fetchone()
            part_total = int(part_count_row[0]) if part_count_row else k_limit
            fetch_k = max(k_limit, min(part_total, max(k_limit * 10, 256)))
        else:
            fetch_k = k_limit
        q_blob = pack_float32_vector(query_vector)
        rows = conn.execute(
            """
            SELECT rowid, embedding_key, source_table, source_id, subject_id, distance
            FROM rag_vec_index
            WHERE embedding MATCH ?
              AND k = ?
              AND profile_id = ?
              AND domain = ?
            ORDER BY distance ASC
            """,
            (q_blob, fetch_k, profile_id, domain),
        ).fetchall()

        if not rows:
            return []

        rowids = [int(r[0]) for r in rows]
        marks = ",".join("?" for _ in rowids)
        meta_rows = conn.execute(
            f"SELECT vec_rowid, metadata_json FROM rag_embeddings WHERE vec_rowid IN ({marks})",
            tuple(rowids),
        ).fetchall()
        meta_map: dict[int, dict[str, Any]] = {}
        for mr in meta_rows:
            try:
                meta_map[int(mr[0])] = json.loads(str(mr[1] or "{}"))
            except ValueError:
                meta_map[int(mr[0])] = {}

        hits: list[VectorSearchHit] = []
        for r in rows:
            rid = int(r[0])
            subj = str(r[4] or "")
            if subject_id is not None and subj != subject_id:
                continue
            dist = float(r[5])
            sim = round(1.0 - dist, 6)
            hits.append(
                VectorSearchHit(
                    embedding_key=str(r[1]),
                    profile_id=profile_id,
                    domain=domain,
                    source_table=str(r[2]),
                    source_id=str(r[3]),
                    subject_id=subj,
                    similarity=sim,
                    distance=round(dist, 6),
                    metadata=meta_map.get(rid, {}),
                )
            )
            if len(hits) >= k_limit:
                break
        return hits

    def rebuild_from_embeddings(self, conn: sqlite3.Connection, dims: int) -> int:
        conn.execute("DROP TABLE IF EXISTS rag_vec_index")
        self.ensure_index(conn, dims)
        rows = conn.execute(
            """
            SELECT vec_rowid, profile_id, domain, vector_blob,
                   embedding_key, source_table, source_id, subject_id
            FROM rag_embeddings
            WHERE dims = ?
            ORDER BY vec_rowid ASC
            """,
            (int(dims),),
        ).fetchall()
        for r in rows:
            conn.execute(
                """
                INSERT INTO rag_vec_index(
                    rowid, profile_id, domain, embedding,
                    embedding_key, source_table, source_id, subject_id
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (int(r[0]), r[1], r[2], r[3], r[4], r[5], r[6], r[7] or ""),
            )
        return len(rows)


class NumpyCosineBackend:
    """Zero-extension fallback vector backend using SQL pre-filtering + vectorized NumPy cosine."""

    backend_name = "numpy_fallback"

    def ensure_index(self, conn: sqlite3.Connection, dims: int) -> None:
        _ = (conn, dims)

    def upsert_row(
        self,
        conn: sqlite3.Connection,
        *,
        vec_rowid: int,
        entry: VectorEntry,
        vector_blob: bytes,
    ) -> None:
        _ = (conn, vec_rowid, entry, vector_blob)

    def delete_row(self, conn: sqlite3.Connection, *, vec_rowid: int) -> None:
        _ = (conn, vec_rowid)

    def search(
        self,
        conn: sqlite3.Connection,
        *,
        query_vector: Sequence[float],
        profile_id: str,
        domain: str,
        top_k: int,
        subject_id: Optional[str] = None,
    ) -> list[VectorSearchHit]:
        q = np.asarray(query_vector, dtype=np.float32)
        q_norm = float(np.linalg.norm(q))
        if q.ndim != 1 or q.size == 0 or q_norm <= 1e-12:
            return []
        q = q / q_norm

        sql = (
            "SELECT embedding_key, source_table, source_id, subject_id, vector_blob, metadata_json "
            "FROM rag_embeddings WHERE profile_id = ? AND domain = ? AND dims = ?"
        )
        params: list[Any] = [profile_id, domain, int(q.size)]
        if subject_id is not None:
            sql += " AND subject_id = ?"
            params.append(subject_id)

        rows = conn.execute(sql, tuple(params)).fetchall()
        if not rows:
            return []

        mat = np.vstack([unpack_float32_vector(r[4]) for r in rows])
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms <= 1e-12, 1.0, norms)
        sims = (mat / norms) @ q

        k_limit = min(max(1, int(top_k)), len(rows))
        top_idx = np.argsort(-sims)[:k_limit]
        hits: list[VectorSearchHit] = []
        for i in top_idx:
            r = rows[int(i)]
            sim = float(sims[int(i)])
            try:
                meta = json.loads(str(r[5] or "{}"))
            except ValueError:
                meta = {}
            hits.append(
                VectorSearchHit(
                    embedding_key=str(r[0]),
                    profile_id=profile_id,
                    domain=domain,
                    source_table=str(r[1]),
                    source_id=str(r[2]),
                    subject_id=str(r[3] or ""),
                    similarity=round(sim, 6),
                    distance=round(1.0 - sim, 6),
                    metadata=meta,
                )
            )
        return hits

    def rebuild_from_embeddings(self, conn: sqlite3.Connection, dims: int) -> int:
        row = conn.execute(
            "SELECT COUNT(*) FROM rag_embeddings WHERE dims = ?", (int(dims),)
        ).fetchone()
        return int(row[0]) if row else 0


class RagIndexStore:
    """Manages data/rag_index.db completely separate from authoritative data/cassandra.db."""

    def __init__(
        self,
        db_path: Path | str = Path("data") / "rag_index.db",
        *,
        backend_mode: VectorBackendMode = "auto",
        force_sqlite_vec_error: Optional[str] = None,
    ) -> None:
        raw_mode = str(backend_mode).strip().lower()
        if raw_mode not in VALID_VECTOR_MODES:
            raise ValueError(f"Invalid backend_mode {backend_mode!r}. Expected auto|sqlite_vec|numpy_fallback.")

        self._db_path = Path(db_path)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._configured_mode: str = raw_mode
        self._sqlite_vec_available: bool = False
        self._sqlite_vec_version: Optional[str] = None
        self._self_check_passed: bool = False
        self._load_error: Optional[str] = None
        self._backend: VectorIndexBackend = NumpyCosineBackend()

        if raw_mode != "numpy_fallback":
            if force_sqlite_vec_error is not None:
                ok, ver, err = False, None, force_sqlite_vec_error
            else:
                ok, ver, err = _run_sqlite_vec_self_check()
            self._sqlite_vec_available = ok
            self._sqlite_vec_version = ver
            self._self_check_passed = ok
            self._load_error = err
            if ok:
                self._backend = SqliteVecBackend()
            elif raw_mode == "sqlite_vec":
                raise RuntimeError(
                    f"sqlite-vec backend required (mode='sqlite_vec') but unavailable: {err}"
                )
            else:
                logger.warning(
                    "sqlite-vec unavailable (%s); RagIndexStore using numpy_fallback.", err
                )

        self._init_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    @property
    def backend(self) -> VectorIndexBackend:
        return self._backend

    @property
    def active_backend_name(self) -> str:
        return self._backend.backend_name

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA busy_timeout = 10000;")
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA journal_mode = WAL;")
            if self._backend.backend_name == "sqlite_vec":
                ok, _ver, err = _try_load_sqlite_vec(conn)
                if not ok:
                    raise RuntimeError(f"Failed loading sqlite-vec on connection: {err}")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._transaction() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO rag_schema_meta (key, value) VALUES ('schema_version', ?)",
                (str(RAG_INDEX_SCHEMA_VERSION),),
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_documents (
                    doc_id TEXT PRIMARY KEY,
                    profile_id TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    file_type TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    file_mtime REAL NOT NULL,
                    byte_size INTEGER NOT NULL,
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'active',
                    indexed_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_documents_profile ON rag_documents(profile_id, status)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_document_chunks (
                    chunk_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES rag_documents(doc_id) ON DELETE CASCADE,
                    profile_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    heading TEXT,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_chunks_doc ON rag_document_chunks(doc_id, chunk_index)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_chunks_profile ON rag_document_chunks(profile_id)"
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS rag_document_chunks_fts USING fts5(
                    chunk_id UNINDEXED,
                    doc_id UNINDEXED,
                    profile_id UNINDEXED,
                    title,
                    heading,
                    text
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_embeddings (
                    vec_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    embedding_key TEXT NOT NULL UNIQUE,
                    profile_id TEXT NOT NULL,
                    domain TEXT NOT NULL CHECK(domain IN ('personal_memory', 'local_knowledge')),
                    source_table TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    subject_id TEXT NOT NULL DEFAULT '',
                    embedding_model_id TEXT NOT NULL,
                    dims INTEGER NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    vector_blob BLOB NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_emb_profile_domain "
                "ON rag_embeddings(profile_id, domain, source_table, source_id)"
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS rag_visual_assets (
                    asset_id TEXT PRIMARY KEY,
                    doc_id TEXT NOT NULL REFERENCES rag_documents(doc_id) ON DELETE CASCADE,
                    profile_id TEXT NOT NULL,
                    asset_type TEXT NOT NULL CHECK(asset_type IN ('image', 'pdf_page', 'docx_image', 'video_frame')),
                    source_path TEXT NOT NULL,
                    title TEXT NOT NULL,
                    page_number INTEGER,
                    timestamp_sec REAL,
                    frame_path TEXT NOT NULL,
                    description TEXT NOT NULL,
                    content_sha256 TEXT NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_visual_doc ON rag_visual_assets(doc_id, asset_type, page_number, timestamp_sec)"
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_rag_visual_profile ON rag_visual_assets(profile_id, asset_type)"
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS rag_visual_assets_fts USING fts5(
                    asset_id UNINDEXED,
                    doc_id UNINDEXED,
                    profile_id UNINDEXED,
                    asset_type UNINDEXED,
                    title,
                    description
                )
                """
            )

    def get_meta(self, key: str) -> Optional[str]:
        with self._transaction() as conn:
            row = conn.execute(
                "SELECT value FROM rag_schema_meta WHERE key = ?", (key,)
            ).fetchone()
            return str(row["value"]) if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._transaction() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO rag_schema_meta (key, value) VALUES (?, ?)",
                (key, value),
            )

    def upsert_embeddings(self, entries: Sequence[VectorEntry]) -> int:
        """Atomically upsert derived vectors into rag_embeddings and active vector index."""
        if not entries:
            return 0
        now = _utc_now_iso()
        with self._transaction() as conn:
            for entry in entries:
                if entry.domain not in VALID_DOMAINS:
                    raise ValueError(f"Unsupported RAG domain: {entry.domain!r}")
                if not entry.profile_id:
                    raise ValueError("profile_id is strictly required for every vector entry.")
                blob = pack_float32_vector(entry.vector)
                dims = len(entry.vector)
                meta_json = json.dumps(entry.metadata or {}, ensure_ascii=False)

                existing = conn.execute(
                    "SELECT vec_rowid, content_sha256, embedding_model_id, dims "
                    "FROM rag_embeddings WHERE embedding_key = ?",
                    (entry.embedding_key,),
                ).fetchone()

                if existing is not None:
                    vec_rowid = int(existing["vec_rowid"])
                    conn.execute(
                        """
                        UPDATE rag_embeddings
                        SET profile_id = ?, domain = ?, source_table = ?, source_id = ?,
                            subject_id = ?, embedding_model_id = ?, dims = ?, content_sha256 = ?,
                            vector_blob = ?, metadata_json = ?, updated_at = ?
                        WHERE vec_rowid = ?
                        """,
                        (
                            entry.profile_id,
                            entry.domain,
                            entry.source_table,
                            entry.source_id,
                            entry.subject_id or "",
                            entry.embedding_model_id,
                            dims,
                            entry.content_sha256,
                            blob,
                            meta_json,
                            now,
                            vec_rowid,
                        ),
                    )
                else:
                    cur = conn.execute(
                        """
                        INSERT INTO rag_embeddings (
                            embedding_key, profile_id, domain, source_table, source_id,
                            subject_id, embedding_model_id, dims, content_sha256,
                            vector_blob, metadata_json, created_at, updated_at
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            entry.embedding_key,
                            entry.profile_id,
                            entry.domain,
                            entry.source_table,
                            entry.source_id,
                            entry.subject_id or "",
                            entry.embedding_model_id,
                            dims,
                            entry.content_sha256,
                            blob,
                            meta_json,
                            now,
                            now,
                        ),
                    )
                    vec_rowid = int(cur.lastrowid)

                self._backend.upsert_row(
                    conn, vec_rowid=vec_rowid, entry=entry, vector_blob=blob
                )
                conn.execute(
                    "INSERT OR REPLACE INTO rag_schema_meta (key, value) VALUES ('embedding_model_id', ?)",
                    (entry.embedding_model_id,),
                )
                conn.execute(
                    "INSERT OR REPLACE INTO rag_schema_meta (key, value) VALUES ('embedding_dims', ?)",
                    (str(dims),),
                )
        return len(entries)

    def delete_embeddings_by_source(
        self,
        *,
        profile_id: str,
        domain: str,
        source_table: str,
        source_id: str,
    ) -> int:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT vec_rowid FROM rag_embeddings
                WHERE profile_id = ? AND domain = ? AND source_table = ? AND source_id = ?
                """,
                (profile_id, domain, source_table, source_id),
            ).fetchall()
            for r in rows:
                self._backend.delete_row(conn, vec_rowid=int(r["vec_rowid"]))
            cur = conn.execute(
                """
                DELETE FROM rag_embeddings
                WHERE profile_id = ? AND domain = ? AND source_table = ? AND source_id = ?
                """,
                (profile_id, domain, source_table, source_id),
            )
            return int(cur.rowcount)

    def delete_embedding_keys(self, embedding_keys: Sequence[str]) -> int:
        if not embedding_keys:
            return 0
        with self._transaction() as conn:
            marks = ",".join("?" for _ in embedding_keys)
            rows = conn.execute(
                f"SELECT vec_rowid FROM rag_embeddings WHERE embedding_key IN ({marks})",
                tuple(embedding_keys),
            ).fetchall()
            for r in rows:
                self._backend.delete_row(conn, vec_rowid=int(r["vec_rowid"]))
            cur = conn.execute(
                f"DELETE FROM rag_embeddings WHERE embedding_key IN ({marks})",
                tuple(embedding_keys),
            )
            return int(cur.rowcount)

    def search_vectors(
        self,
        *,
        query_vector: Sequence[float],
        profile_id: str,
        domain: str,
        top_k: int = 8,
        subject_id: Optional[str] = None,
    ) -> list[VectorSearchHit]:
        """Run profile-isolated & domain-isolated cosine similarity search."""
        if domain not in VALID_DOMAINS:
            raise ValueError(f"Unsupported RAG domain: {domain!r}")
        if not profile_id:
            raise ValueError("profile_id is required for isolated vector search.")
        with self._transaction() as conn:
            return self._backend.search(
                conn,
                query_vector=query_vector,
                profile_id=profile_id,
                domain=domain,
                top_k=top_k,
                subject_id=subject_id,
            )

    def search_document_chunks_fts(
        self,
        *,
        query: str,
        profile_id: str,
        top_k: int = 8,
    ) -> list[ChunkSearchHit]:
        """Run lexical FTS5 BM25 search over local document chunks scoped strictly to profile_id."""
        tokens = _extract_fts_tokens(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens)
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT f.chunk_id, f.doc_id, f.profile_id, d.title, d.source_path,
                       c.heading, c.page_number, c.text, bm25(rag_document_chunks_fts) AS rank
                FROM rag_document_chunks_fts f
                JOIN rag_document_chunks c ON c.chunk_id = f.chunk_id
                JOIN rag_documents d ON d.doc_id = f.doc_id
                WHERE rag_document_chunks_fts MATCH ?
                  AND f.profile_id = ?
                  AND d.status = 'active'
                ORDER BY rank ASC
                LIMIT ?
                """,
                (fts_query, profile_id, max(1, int(top_k))),
            ).fetchall()
        return [
            ChunkSearchHit(
                chunk_id=str(r["chunk_id"]),
                doc_id=str(r["doc_id"]),
                profile_id=str(r["profile_id"]),
                title=str(r["title"]),
                source_path=str(r["source_path"]),
                heading=r["heading"],
                page_number=r["page_number"],
                text=str(r["text"]),
                bm25_score=float(r["rank"]),
            )
            for r in rows
        ]

    def search_visual_assets_fts(
        self,
        *,
        query: str,
        profile_id: str,
        asset_types: Optional[Sequence[str]] = None,
        top_k: int = 8,
    ) -> list[VisualAssetRecord]:
        """Run lexical FTS5 search over indexed visual descriptions (images, PDF pages, video frames)."""
        tokens = _extract_fts_tokens(query)
        if not tokens:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in tokens)
        type_clause = ""
        params: list[Any] = [fts_query, profile_id]
        if asset_types:
            clean_types = [t for t in asset_types if t in VALID_VISUAL_ASSET_TYPES]
            if clean_types:
                marks = ",".join("?" for _ in clean_types)
                type_clause = f" AND v.asset_type IN ({marks})"
                params.extend(clean_types)
        params.append(max(1, int(top_k)))

        with self._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT v.*, bm25(rag_visual_assets_fts) AS rank
                FROM rag_visual_assets_fts f
                JOIN rag_visual_assets v ON v.asset_id = f.asset_id
                JOIN rag_documents d ON d.doc_id = v.doc_id
                WHERE rag_visual_assets_fts MATCH ?
                  AND f.profile_id = ?
                  AND d.status = 'active'
                  {type_clause}
                ORDER BY rank ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()

        out: list[VisualAssetRecord] = []
        for r in rows:
            try:
                meta = json.loads(str(r["metadata_json"] or "{}"))
            except ValueError:
                meta = {}
            out.append(
                VisualAssetRecord(
                    asset_id=str(r["asset_id"]),
                    doc_id=str(r["doc_id"]),
                    profile_id=str(r["profile_id"]),
                    asset_type=str(r["asset_type"]),
                    source_path=str(r["source_path"]),
                    title=str(r["title"]),
                    frame_path=str(r["frame_path"]),
                    description=str(r["description"]),
                    content_sha256=str(r["content_sha256"]),
                    page_number=r["page_number"],
                    timestamp_sec=r["timestamp_sec"],
                    metadata=meta,
                    score=float(r["rank"]),
                )
            )
        return out

    def list_documents(self, *, profile_id: str) -> list[dict[str, Any]]:
        """List active indexed local documents/media for UI display and orchestration."""
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT d.*,
                       (SELECT COUNT(*) FROM rag_visual_assets v WHERE v.doc_id = d.doc_id) AS visual_count
                FROM rag_documents d
                WHERE d.profile_id = ? AND d.status = 'active'
                ORDER BY d.updated_at DESC
                """,
                (profile_id,),
            ).fetchall()
        return [
            {
                "doc_id": str(r["doc_id"]),
                "profile_id": str(r["profile_id"]),
                "source_path": str(r["source_path"]),
                "title": str(r["title"]),
                "file_type": str(r["file_type"]),
                "content_sha256": str(r["content_sha256"]),
                "byte_size": int(r["byte_size"]),
                "chunk_count": int(r["chunk_count"]),
                "visual_count": int(r["visual_count"]),
                "indexed_at": str(r["indexed_at"]),
                "updated_at": str(r["updated_at"]),
            }
            for r in rows
        ]

    def get_document_chunks(
        self,
        *,
        profile_id: str,
        doc_id: Optional[str] = None,
        page_number: Optional[int] = None,
        limit: int = 12,
    ) -> list[ChunkSearchHit]:
        """Fetch ordered chunks directly by doc_id and/or exact page_number."""
        clauses = ["c.profile_id = ?", "d.status = 'active'"]
        params: list[Any] = [profile_id]
        if doc_id:
            clauses.append("c.doc_id = ?")
            params.append(doc_id)
        if page_number is not None:
            clauses.append("c.page_number = ?")
            params.append(int(page_number))
        params.append(max(1, int(limit)))
        with self._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT c.chunk_id, c.doc_id, c.profile_id, d.title, d.source_path,
                       c.heading, c.page_number, c.text
                FROM rag_document_chunks c
                JOIN rag_documents d ON d.doc_id = c.doc_id
                WHERE {' AND '.join(clauses)}
                ORDER BY d.updated_at DESC, c.chunk_index ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        return [
            ChunkSearchHit(
                chunk_id=str(r["chunk_id"]),
                doc_id=str(r["doc_id"]),
                profile_id=str(r["profile_id"]),
                title=str(r["title"]),
                source_path=str(r["source_path"]),
                heading=r["heading"],
                page_number=r["page_number"],
                text=str(r["text"]),
                bm25_score=0.0,
            )
            for r in rows
        ]

    def get_visual_assets(
        self,
        *,
        profile_id: str,
        doc_id: Optional[str] = None,
        asset_types: Optional[Sequence[str]] = None,
        page_number: Optional[int] = None,
        limit: int = 20,
    ) -> list[VisualAssetRecord]:
        """Fetch indexed visual assets filtered by doc_id, asset_type, and/or exact page_number."""
        clauses = ["v.profile_id = ?", "d.status = 'active'"]
        params: list[Any] = [profile_id]
        if doc_id:
            clauses.append("v.doc_id = ?")
            params.append(doc_id)
        if asset_types:
            clean_types = [t for t in asset_types if t in VALID_VISUAL_ASSET_TYPES]
            if clean_types:
                marks = ",".join("?" for _ in clean_types)
                clauses.append(f"v.asset_type IN ({marks})")
                params.extend(clean_types)
        if page_number is not None:
            clauses.append("v.page_number = ?")
            params.append(int(page_number))
        params.append(max(1, int(limit)))
        with self._transaction() as conn:
            rows = conn.execute(
                f"""
                SELECT v.*
                FROM rag_visual_assets v
                JOIN rag_documents d ON d.doc_id = v.doc_id
                WHERE {' AND '.join(clauses)}
                ORDER BY d.updated_at DESC, COALESCE(v.page_number, 0) ASC, COALESCE(v.timestamp_sec, 0.0) ASC
                LIMIT ?
                """,
                tuple(params),
            ).fetchall()
        out: list[VisualAssetRecord] = []
        for r in rows:
            try:
                meta = json.loads(str(r["metadata_json"] or "{}"))
            except ValueError:
                meta = {}
            out.append(
                VisualAssetRecord(
                    asset_id=str(r["asset_id"]),
                    doc_id=str(r["doc_id"]),
                    profile_id=str(r["profile_id"]),
                    asset_type=str(r["asset_type"]),
                    source_path=str(r["source_path"]),
                    title=str(r["title"]),
                    frame_path=str(r["frame_path"]),
                    description=str(r["description"]),
                    content_sha256=str(r["content_sha256"]),
                    page_number=r["page_number"],
                    timestamp_sec=r["timestamp_sec"],
                    metadata=meta,
                    score=1.0,
                )
            )
        return out

    def search_local_knowledge_hybrid(
        self,
        *,
        query: str,
        profile_id: str,
        embedding_backend: Optional[Any] = None,
        top_k: int = 6,
        include_chunks: bool = True,
        include_visuals: bool = True,
        asset_types: Optional[Sequence[str]] = None,
        page_number: Optional[int] = None,
        doc_id: Optional[str] = None,
        rrf_k: int = 60,
    ) -> list[LocalKnowledgeHit]:
        """Hybrid local knowledge retrieval combining FTS5 + sqlite-vec via RRF (k=60).

        Also supports exact page_number / doc_id targeting (e.g. 'diagram di halaman 5')
        and graceful FTS5-only fallback when the embedding worker hits its RAM guard.
        """
        from rag.rrf import reciprocal_rank_fusion

        k_out = max(1, int(top_k))
        fts_ranking: list[tuple[str, float, LocalKnowledgeHit]] = []
        vec_ranking: list[tuple[str, float, LocalKnowledgeHit]] = []
        direct_hits: list[LocalKnowledgeHit] = []

        # 0. Direct structural hits when an exact page_number is requested (e.g. "halaman 5")
        if page_number is not None:
            if include_visuals:
                for va in self.get_visual_assets(
                    profile_id=profile_id,
                    doc_id=doc_id,
                    asset_types=asset_types,
                    page_number=page_number,
                    limit=k_out,
                ):
                    direct_hits.append(
                        LocalKnowledgeHit(
                            hit_id=f"visual:{va.asset_id}",
                            source_type="visual_asset",
                            doc_id=va.doc_id,
                            profile_id=va.profile_id,
                            title=va.title,
                            source_path=va.source_path,
                            text=va.description,
                            score=1.0,
                            channels=("direct_page",),
                            page_number=va.page_number,
                            timestamp_sec=va.timestamp_sec,
                            asset_type=va.asset_type,
                            frame_path=va.frame_path,
                            metadata=va.metadata,
                        )
                    )
            if include_chunks:
                for ch in self.get_document_chunks(
                    profile_id=profile_id,
                    doc_id=doc_id,
                    page_number=page_number,
                    limit=k_out,
                ):
                    direct_hits.append(
                        LocalKnowledgeHit(
                            hit_id=f"chunk:{ch.chunk_id}",
                            source_type="chunk",
                            doc_id=ch.doc_id,
                            profile_id=ch.profile_id,
                            title=ch.title,
                            source_path=ch.source_path,
                            text=ch.text,
                            score=0.95,
                            channels=("direct_page",),
                            heading=ch.heading,
                            page_number=ch.page_number,
                        )
                    )
            if direct_hits:
                return direct_hits[:k_out]

        # 1. FTS5 lexical channel (chunks + visual asset descriptions)
        if include_chunks:
            for ch in self.search_document_chunks_fts(
                query=query, profile_id=profile_id, top_k=max(10, k_out * 2)
            ):
                if doc_id and ch.doc_id != doc_id:
                    continue
                hit = LocalKnowledgeHit(
                    hit_id=f"chunk:{ch.chunk_id}",
                    source_type="chunk",
                    doc_id=ch.doc_id,
                    profile_id=ch.profile_id,
                    title=ch.title,
                    source_path=ch.source_path,
                    text=ch.text,
                    score=abs(ch.bm25_score),
                    channels=("fts5",),
                    heading=ch.heading,
                    page_number=ch.page_number,
                )
                fts_ranking.append((hit.hit_id, abs(ch.bm25_score), hit))

        if include_visuals:
            for va in self.search_visual_assets_fts(
                query=query,
                profile_id=profile_id,
                asset_types=asset_types,
                top_k=max(10, k_out * 2),
            ):
                if doc_id and va.doc_id != doc_id:
                    continue
                hit = LocalKnowledgeHit(
                    hit_id=f"visual:{va.asset_id}",
                    source_type="visual_asset",
                    doc_id=va.doc_id,
                    profile_id=va.profile_id,
                    title=va.title,
                    source_path=va.source_path,
                    text=va.description,
                    score=abs(va.score),
                    channels=("fts5",),
                    page_number=va.page_number,
                    timestamp_sec=va.timestamp_sec,
                    asset_type=va.asset_type,
                    frame_path=va.frame_path,
                    metadata=va.metadata,
                )
                fts_ranking.append((hit.hit_id, abs(va.score), hit))

        # 2. Vector semantic channel (EmbeddingGemma-300M -> sqlite-vec, domain='local_knowledge')
        if embedding_backend is not None:
            try:
                st = self.stats(profile_id=profile_id)
                if int(st.get("local_knowledge_vectors", 0)) > 0:
                    if hasattr(embedding_backend, "embed_queries"):
                        q_vecs = embedding_backend.embed_queries([query])
                        q_vec = q_vecs[0] if q_vecs else None
                    else:
                        q_vec = embedding_backend.embed_query(query)
                    if q_vec:
                        raw_vec_hits = self.search_vectors(
                            query_vector=q_vec,
                            profile_id=profile_id,
                            domain="local_knowledge",
                            top_k=max(14, k_out * 3),
                        )
                        # Hydrate live text/visual rows from rag_index.db
                        chunk_ids = [
                            h.source_id for h in raw_vec_hits if h.source_table == "rag_document_chunks"
                        ]
                        asset_ids = [
                            h.source_id for h in raw_vec_hits if h.source_table == "rag_visual_assets"
                        ]
                        chunk_map: dict[str, ChunkSearchHit] = {}
                        asset_map: dict[str, VisualAssetRecord] = {}
                        with self._transaction() as conn:
                            if include_chunks and chunk_ids:
                                marks = ",".join("?" for _ in chunk_ids)
                                for r in conn.execute(
                                    f"""
                                    SELECT c.chunk_id, c.doc_id, c.profile_id, d.title, d.source_path,
                                           c.heading, c.page_number, c.text
                                    FROM rag_document_chunks c
                                    JOIN rag_documents d ON d.doc_id = c.doc_id
                                    WHERE c.chunk_id IN ({marks}) AND c.profile_id = ? AND d.status = 'active'
                                    """,
                                    (*chunk_ids, profile_id),
                                ).fetchall():
                                    chunk_map[str(r["chunk_id"])] = ChunkSearchHit(
                                        chunk_id=str(r["chunk_id"]),
                                        doc_id=str(r["doc_id"]),
                                        profile_id=str(r["profile_id"]),
                                        title=str(r["title"]),
                                        source_path=str(r["source_path"]),
                                        heading=r["heading"],
                                        page_number=r["page_number"],
                                        text=str(r["text"]),
                                        bm25_score=0.0,
                                    )
                            if include_visuals and asset_ids:
                                marks = ",".join("?" for _ in asset_ids)
                                for r in conn.execute(
                                    f"""
                                    SELECT v.*
                                    FROM rag_visual_assets v
                                    JOIN rag_documents d ON d.doc_id = v.doc_id
                                    WHERE v.asset_id IN ({marks}) AND v.profile_id = ? AND d.status = 'active'
                                    """,
                                    (*asset_ids, profile_id),
                                ).fetchall():
                                    try:
                                        meta = json.loads(str(r["metadata_json"] or "{}"))
                                    except ValueError:
                                        meta = {}
                                    asset_map[str(r["asset_id"])] = VisualAssetRecord(
                                        asset_id=str(r["asset_id"]),
                                        doc_id=str(r["doc_id"]),
                                        profile_id=str(r["profile_id"]),
                                        asset_type=str(r["asset_type"]),
                                        source_path=str(r["source_path"]),
                                        title=str(r["title"]),
                                        frame_path=str(r["frame_path"]),
                                        description=str(r["description"]),
                                        content_sha256=str(r["content_sha256"]),
                                        page_number=r["page_number"],
                                        timestamp_sec=r["timestamp_sec"],
                                        metadata=meta,
                                    )

                        allowed_types = set(asset_types) if asset_types else None
                        for vh in raw_vec_hits:
                            if float(vh.similarity) < 0.25:
                                continue
                            if vh.source_table == "rag_document_chunks" and include_chunks:
                                ch = chunk_map.get(vh.source_id)
                                if ch is None or (doc_id and ch.doc_id != doc_id):
                                    continue
                                hit = LocalKnowledgeHit(
                                    hit_id=f"chunk:{ch.chunk_id}",
                                    source_type="chunk",
                                    doc_id=ch.doc_id,
                                    profile_id=ch.profile_id,
                                    title=ch.title,
                                    source_path=ch.source_path,
                                    text=ch.text,
                                    score=float(vh.similarity),
                                    channels=("vector",),
                                    heading=ch.heading,
                                    page_number=ch.page_number,
                                )
                                vec_ranking.append((hit.hit_id, float(vh.similarity), hit))
                            elif vh.source_table == "rag_visual_assets" and include_visuals:
                                va = asset_map.get(vh.source_id)
                                if va is None or (doc_id and va.doc_id != doc_id):
                                    continue
                                if allowed_types is not None and va.asset_type not in allowed_types:
                                    continue
                                hit = LocalKnowledgeHit(
                                    hit_id=f"visual:{va.asset_id}",
                                    source_type="visual_asset",
                                    doc_id=va.doc_id,
                                    profile_id=va.profile_id,
                                    title=va.title,
                                    source_path=va.source_path,
                                    text=va.description,
                                    score=float(vh.similarity),
                                    channels=("vector",),
                                    page_number=va.page_number,
                                    timestamp_sec=va.timestamp_sec,
                                    asset_type=va.asset_type,
                                    frame_path=va.frame_path,
                                    metadata=va.metadata,
                                )
                                vec_ranking.append((hit.hit_id, float(vh.similarity), hit))
            except Exception as exc:
                logger.warning("Local knowledge vector retrieval fallback to FTS5: %s", exc)

        if not fts_ranking and not vec_ranking:
            return []

        fused = reciprocal_rank_fusion(
            {"fts5": fts_ranking, "vector": vec_ranking},
            weights={"fts5": 1.0, "vector": 1.15},
            k=rrf_k,
            top_k=k_out,
        )
        results: list[LocalKnowledgeHit] = []
        for entry in fused:
            base: LocalKnowledgeHit = entry.payload
            results.append(
                LocalKnowledgeHit(
                    hit_id=base.hit_id,
                    source_type=base.source_type,
                    doc_id=base.doc_id,
                    profile_id=base.profile_id,
                    title=base.title,
                    source_path=base.source_path,
                    text=base.text,
                    score=entry.normalized_score,
                    channels=entry.channels,
                    heading=base.heading,
                    page_number=base.page_number,
                    timestamp_sec=base.timestamp_sec,
                    asset_type=base.asset_type,
                    frame_path=base.frame_path,
                    metadata=base.metadata,
                )
            )
        return results

    def rebuild_vector_index(self, *, dims: Optional[int] = None) -> int:
        """Rebuild the derived vector index cleanly from rag_embeddings BLOBs (never touches cassandra.db)."""
        with self._transaction() as conn:
            target_dims = dims
            if target_dims is None:
                meta = conn.execute(
                    "SELECT value FROM rag_schema_meta WHERE key = 'embedding_dims'"
                ).fetchone()
                if meta is not None:
                    target_dims = int(meta["value"])
                else:
                    row = conn.execute("SELECT dims FROM rag_embeddings LIMIT 1").fetchone()
                    if row is None:
                        conn.execute("DROP TABLE IF EXISTS rag_vec_index")
                        return 0
                    target_dims = int(row["dims"])
            return self._backend.rebuild_from_embeddings(conn, int(target_dims))

    def clear_all_embeddings(self) -> int:
        """Clear derived vectors only (e.g. before switching embedding models); preserves documents & cassandra.db."""
        with self._transaction() as conn:
            conn.execute("DROP TABLE IF EXISTS rag_vec_index")
            cur = conn.execute("DELETE FROM rag_embeddings")
            conn.execute(
                "DELETE FROM rag_schema_meta WHERE key IN ('embedding_model_id', 'embedding_dims')"
            )
            return int(cur.rowcount)

    def stats(self, *, profile_id: Optional[str] = None) -> dict[str, int]:
        with self._transaction() as conn:
            if profile_id:
                docs = conn.execute(
                    "SELECT COUNT(*) FROM rag_documents WHERE profile_id = ? AND status = 'active'",
                    (profile_id,),
                ).fetchone()[0]
                chunks = conn.execute(
                    "SELECT COUNT(*) FROM rag_document_chunks WHERE profile_id = ?",
                    (profile_id,),
                ).fetchone()[0]
                visuals = conn.execute(
                    "SELECT COUNT(*) FROM rag_visual_assets WHERE profile_id = ?",
                    (profile_id,),
                ).fetchone()[0]
                emb_mem = conn.execute(
                    "SELECT COUNT(*) FROM rag_embeddings WHERE profile_id = ? AND domain = 'personal_memory'",
                    (profile_id,),
                ).fetchone()[0]
                emb_doc = conn.execute(
                    "SELECT COUNT(*) FROM rag_embeddings WHERE profile_id = ? AND domain = 'local_knowledge'",
                    (profile_id,),
                ).fetchone()[0]
            else:
                docs = conn.execute("SELECT COUNT(*) FROM rag_documents WHERE status = 'active'").fetchone()[0]
                chunks = conn.execute("SELECT COUNT(*) FROM rag_document_chunks").fetchone()[0]
                visuals = conn.execute("SELECT COUNT(*) FROM rag_visual_assets").fetchone()[0]
                emb_mem = conn.execute(
                    "SELECT COUNT(*) FROM rag_embeddings WHERE domain = 'personal_memory'"
                ).fetchone()[0]
                emb_doc = conn.execute(
                    "SELECT COUNT(*) FROM rag_embeddings WHERE domain = 'local_knowledge'"
                ).fetchone()[0]
        return {
            "documents": int(docs),
            "chunks": int(chunks),
            "visual_assets": int(visuals),
            "personal_memory_vectors": int(emb_mem),
            "local_knowledge_vectors": int(emb_doc),
            "total_vectors": int(emb_mem) + int(emb_doc),
        }

    def check_integrity(self) -> str:
        with self._transaction() as conn:
            return str(conn.execute("PRAGMA integrity_check").fetchone()[0])

    def diagnostics(self) -> VectorBackendDiagnostics:
        model_id = self.get_meta("embedding_model_id")
        dims_raw = self.get_meta("embedding_dims")
        dims = int(dims_raw) if dims_raw and dims_raw.isdigit() else None
        return VectorBackendDiagnostics(
            configured_mode=self._configured_mode,
            active_backend=self._backend.backend_name,
            sqlite_vec_available=self._sqlite_vec_available,
            sqlite_vec_version=self._sqlite_vec_version,
            self_check_passed=self._self_check_passed,
            load_error=self._load_error,
            db_path=str(self._db_path),
            embedding_model_id=model_id,
            embedding_dims=dims,
        )


def revalidate_personal_candidates(
    memory_manager: Any,
    hits: Sequence[VectorSearchHit],
    *,
    now_utc: Optional[datetime] = None,
    prune_store: Optional[RagIndexStore] = None,
) -> RevalidationResult:
    """Revalidate EVERY personal_memory vector hit live against authoritative data/cassandra.db.

    Guarantees:
    - Deleted, archived, superseded, expired, or cross-profile memories are NEVER returned,
      even if stale vectors still exist in `data/rag_index.db`.
    - Returned text always reflects the latest canonical value in `data/cassandra.db`.
    - Optionally prunes confirmed-stale vector keys from `rag_index.db` without touching `cassandra.db`.
    """
    now = now_utc or datetime.now(timezone.utc)
    active_profile = getattr(memory_manager, "active_profile", None)
    active_pid = str(getattr(active_profile, "profile_id", "") or "")
    if not active_pid:
        return RevalidationResult(valid=(), dropped_stale_ids=(), dropped_reasons={})

    valid: list[RevalidatedPersonalCandidate] = []
    dropped_ids: list[str] = []
    dropped_reasons: dict[str, str] = {}
    stale_keys_to_prune: list[str] = []

    def _is_not_expired(expires_at: Optional[str]) -> bool:
        if not expires_at:
            return True
        try:
            dt = datetime.fromisoformat(str(expires_at).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return dt > now
        except ValueError:
            return True

    # Build fast in-profile lookup maps directly from live cassandra.db
    active_items_by_id = {
        item.memory_id: item
        for item in memory_manager.list_memories(status="active", limit=1000)
        if _is_not_expired(item.expires_at)
    }
    longitudinal = getattr(memory_manager, "longitudinal", None)
    active_people_by_id = (
        {p.person_id: p for p in longitudinal.list_people(status="active", limit=500)}
        if longitudinal is not None
        else {}
    )
    active_episodes_by_id = (
        {
            ep.episode_id: ep
            for ep in longitudinal.list_episodes(limit=500)
            if getattr(ep, "status", "active") != "deleted"
        }
        if longitudinal is not None
        else {}
    )
    active_threads_by_id = (
        {
            th.thread_id: th
            for th in longitudinal.list_threads(limit=500)
            if getattr(th, "status", "ongoing") in ("ongoing", "active")
        }
        if longitudinal is not None
        else {}
    )

    for hit in hits:
        if hit.domain != "personal_memory":
            dropped_ids.append(hit.source_id)
            dropped_reasons[hit.source_id] = "non_personal_domain"
            continue
        if hit.profile_id != active_pid:
            dropped_ids.append(hit.source_id)
            dropped_reasons[hit.source_id] = "profile_mismatch"
            continue

        tbl = hit.source_table
        sid = hit.source_id
        if tbl == "memory_items":
            item = active_items_by_id.get(sid)
            if item is None:
                dropped_ids.append(sid)
                dropped_reasons[sid] = "missing_or_inactive_in_cassandra_db"
                stale_keys_to_prune.append(hit.embedding_key)
                continue
            valid.append(
                RevalidatedPersonalCandidate(
                    hit=hit,
                    source_table=tbl,
                    source_id=sid,
                    live_record=item,
                    canonical_text=f"{item.memory_key}: {item.memory_value}",
                )
            )
        elif tbl == "memory_people":
            person = active_people_by_id.get(sid)
            if person is None:
                dropped_ids.append(sid)
                dropped_reasons[sid] = "missing_or_inactive_person_in_cassandra_db"
                stale_keys_to_prune.append(hit.embedding_key)
                continue
            valid.append(
                RevalidatedPersonalCandidate(
                    hit=hit,
                    source_table=tbl,
                    source_id=sid,
                    live_record=person,
                    canonical_text=f"{person.canonical_name} ({person.effective_reference}): {person.relationship_to_user}",
                )
            )
        elif tbl == "memory_episodes":
            ep = active_episodes_by_id.get(sid)
            if ep is None:
                dropped_ids.append(sid)
                dropped_reasons[sid] = "missing_or_deleted_episode_in_cassandra_db"
                stale_keys_to_prune.append(hit.embedding_key)
                continue
            valid.append(
                RevalidatedPersonalCandidate(
                    hit=hit,
                    source_table=tbl,
                    source_id=sid,
                    live_record=ep,
                    canonical_text=str(getattr(ep, "summary", "")),
                )
            )
        elif tbl == "memory_threads":
            th = active_threads_by_id.get(sid)
            if th is None:
                dropped_ids.append(sid)
                dropped_reasons[sid] = "missing_or_closed_thread_in_cassandra_db"
                stale_keys_to_prune.append(hit.embedding_key)
                continue
            valid.append(
                RevalidatedPersonalCandidate(
                    hit=hit,
                    source_table=tbl,
                    source_id=sid,
                    live_record=th,
                    canonical_text=f"{th.title}: {th.last_known_context}",
                )
            )
        else:
            dropped_ids.append(sid)
            dropped_reasons[sid] = f"unsupported_source_table:{tbl}"

    if prune_store is not None and stale_keys_to_prune:
        try:
            prune_store.delete_embedding_keys(stale_keys_to_prune)
        except Exception as exc:
            logger.debug("Optional stale vector pruning skipped: %s", exc)

    return RevalidationResult(
        valid=tuple(valid),
        dropped_stale_ids=tuple(dropped_ids),
        dropped_reasons=dropped_reasons,
    )
