"""Isolated SQLite + sqlite-vec benchmark index for M6.1.1 (experiments/embeddinggemma2/benchmark_index.db).

Strictly separate from production data/cassandra.db and data/rag_index.db.
Stores all required provenance metadata:
- model_id, model_revision, modality, embedding_dimension, normalization,
  source_id, content_hash, created_at.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import sqlite_vec


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _pack(vec: Sequence[float]) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


class BenchmarkVectorIndex:
    """Isolated sqlite-vec index supporting multi-modality and MRL dimension benchmarking."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.enable_load_extension(True)
        try:
            sqlite_vec.load(conn)
        finally:
            conn.enable_load_extension(False)
        return conn

    def _init_schema(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS benchmark_vectors (
                    vec_rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    namespace TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    model_revision TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    embedding_dimension INTEGER NOT NULL,
                    normalization TEXT NOT NULL,
                    source_id TEXT NOT NULL,
                    content_hash TEXT NOT NULL,
                    vector_blob BLOB NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    created_at TEXT NOT NULL,
                    UNIQUE(namespace, model_id, modality, embedding_dimension, source_id)
                )
                """
            )
            conn.commit()
        finally:
            conn.close()

    def _vec_table_name(self, dims: int) -> str:
        return f"bench_vec_d{int(dims)}"

    def _ensure_vec_table(self, conn: sqlite3.Connection, dims: int) -> str:
        tbl = self._vec_table_name(dims)
        conn.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {tbl} USING vec0(
                namespace TEXT partition key,
                model_id TEXT partition key,
                modality TEXT partition key,
                embedding float[{int(dims)}] distance_metric=cosine,
                +source_id TEXT
            )
            """
        )
        return tbl

    def upsert(
        self,
        *,
        namespace: str,
        model_id: str,
        model_revision: str,
        modality: str,
        source_id: str,
        content_hash: str,
        vector: Sequence[float],
        normalization: str = "l2",
        metadata: Optional[dict[str, Any]] = None,
    ) -> int:
        dims = len(vector)
        blob = _pack(vector)
        now = _utc_now()
        meta_json = json.dumps(metadata or {}, ensure_ascii=False)
        conn = self._connect()
        try:
            tbl = self._ensure_vec_table(conn, dims)
            existing = conn.execute(
                "SELECT vec_rowid FROM benchmark_vectors "
                "WHERE namespace = ? AND model_id = ? AND modality = ? "
                "AND embedding_dimension = ? AND source_id = ?",
                (namespace, model_id, modality, dims, source_id),
            ).fetchone()
            if existing is not None:
                rid = int(existing["vec_rowid"])
                conn.execute(
                    "UPDATE benchmark_vectors SET model_revision = ?, normalization = ?, "
                    "content_hash = ?, vector_blob = ?, metadata_json = ?, created_at = ? "
                    "WHERE vec_rowid = ?",
                    (model_revision, normalization, content_hash, blob, meta_json, now, rid),
                )
                conn.execute(f"DELETE FROM {tbl} WHERE rowid = ?", (rid,))
            else:
                cur = conn.execute(
                    """
                    INSERT INTO benchmark_vectors (
                        namespace, model_id, model_revision, modality,
                        embedding_dimension, normalization, source_id, content_hash,
                        vector_blob, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        namespace,
                        model_id,
                        model_revision,
                        modality,
                        dims,
                        normalization,
                        source_id,
                        content_hash,
                        blob,
                        meta_json,
                        now,
                    ),
                )
                rid = int(cur.lastrowid)

            conn.execute(
                f"INSERT INTO {tbl}(rowid, namespace, model_id, modality, embedding, source_id) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (rid, namespace, model_id, modality, blob, source_id),
            )
            conn.commit()
            return rid
        finally:
            conn.close()

    def search(
        self,
        *,
        namespace: str,
        model_id: str,
        modality: str,
        query_vector: Sequence[float],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        dims = len(query_vector)
        tbl = self._vec_table_name(dims)
        blob = _pack(query_vector)
        conn = self._connect()
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?", (tbl,)
            ).fetchone()
            if not exists:
                return []
            rows = conn.execute(
                f"""
                SELECT rowid, source_id, distance
                FROM {tbl}
                WHERE embedding MATCH ?
                  AND k = ?
                  AND namespace = ?
                  AND model_id = ?
                  AND modality = ?
                ORDER BY distance ASC
                """,
                (blob, max(1, int(top_k)), namespace, model_id, modality),
            ).fetchall()
            if not rows:
                return []
            rids = [int(r["rowid"]) for r in rows]
            marks = ",".join("?" for _ in rids)
            meta_rows = conn.execute(
                f"SELECT vec_rowid, metadata_json, content_hash, model_revision "
                f"FROM benchmark_vectors WHERE vec_rowid IN ({marks})",
                tuple(rids),
            ).fetchall()
            meta_map = {int(r["vec_rowid"]): r for r in meta_rows}
            out = []
            for r in rows:
                rid = int(r["rowid"])
                dist = float(r["distance"])
                m = meta_map.get(rid)
                out.append(
                    {
                        "source_id": str(r["source_id"]),
                        "similarity": round(1.0 - dist, 6),
                        "distance": round(dist, 6),
                        "metadata": json.loads(m["metadata_json"]) if m else {},
                        "content_hash": m["content_hash"] if m else "",
                        "model_revision": m["model_revision"] if m else "",
                    }
                )
            return out
        finally:
            conn.close()

    def summary(self) -> dict[str, Any]:
        conn = self._connect()
        try:
            ic = conn.execute("PRAGMA integrity_check").fetchone()[0]
            rows = conn.execute(
                "SELECT namespace, model_id, modality, embedding_dimension, COUNT(*) AS cnt "
                "FROM benchmark_vectors GROUP BY namespace, model_id, modality, embedding_dimension"
            ).fetchall()
            return {
                "db_path": str(self.db_path),
                "integrity_check": ic,
                "partitions": [dict(r) for r in rows],
            }
        finally:
            conn.close()
