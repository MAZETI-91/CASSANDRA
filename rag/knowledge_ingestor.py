"""Local Knowledge Base ingestion pipeline (TXT, Markdown, PDF, DOCX) for data/rag_index.db (M6.1).

Approved Decisions D1 & D6:
- Ingests ONLY explicitly selected local files/folders (default root: `data/knowledge/`).
- Supports `.txt`, `.md` / `.markdown`, `.pdf`, and `.docx`.
- Extracts stable document identity (`doc_id`, `content_sha256`), heading/page metadata,
  and structure-aware chunks (~300-400 tokens, ~15% overlap).
- Persists chunks + FTS5 + optional derived embeddings atomically into `data/rag_index.db`
  without ever modifying `data/cassandra.db`.
- Gracefully degrades to FTS5-only indexing if the local embedding worker hits its RAM guard.
"""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional, Sequence

from rag.embedding_client import EmbeddingBackend, EmbeddingMemoryGuardError
from rag.vector_store import RagIndexStore, VectorEntry

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".txt", ".md", ".markdown", ".pdf", ".docx"})
_MD_HEADING_RE = re.compile(r"^\s{0,3}(#{1,6})\s+(.+?)\s*#*\s*$")
_WS_COLLAPSE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def _estimate_tokens(text: str) -> int:
    return max(1, (len(text or "") + 2) // 3)


@dataclass(frozen=True)
class ParsedSection:
    """One logical section or page extracted from a local document."""

    text: str
    heading: Optional[str] = None
    page_number: Optional[int] = None


@dataclass(frozen=True)
class DocumentChunk:
    """One normalized chunk ready for FTS5 + vector indexing in data/rag_index.db."""

    chunk_id: str
    doc_id: str
    profile_id: str
    chunk_index: int
    heading: Optional[str]
    page_number: Optional[int]
    text: str
    token_estimate: int
    content_sha256: str


@dataclass(frozen=True)
class IngestionResult:
    """Outcome of ingesting one local file into data/rag_index.db."""

    doc_id: str
    source_path: str
    title: str
    file_type: str
    status: str  # "indexed" | "updated" | "unchanged" | "skipped" | "error"
    chunks_indexed: int = 0
    vectors_indexed: int = 0
    warning: Optional[str] = None
    error: Optional[str] = None


def parse_local_document(path: Path) -> tuple[str, list[ParsedSection]]:
    """Parse TXT, Markdown, PDF, or DOCX into (title, sections) with heading/page metadata."""
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported document format: {ext}")

    default_title = path.stem.replace("_", " ").replace("-", " ").strip() or path.name

    if ext == ".txt":
        raw = _read_text_with_fallback(path)
        cleaned = _normalize_doc_text(raw)
        return default_title, ([ParsedSection(text=cleaned)] if cleaned else [])

    if ext in (".md", ".markdown"):
        raw = _read_text_with_fallback(path)
        title = default_title
        sections: list[ParsedSection] = []
        current_heading: Optional[str] = None
        buf: list[str] = []

        def _flush() -> None:
            joined = _normalize_doc_text("\n".join(buf))
            if joined:
                sections.append(ParsedSection(text=joined, heading=current_heading))
            buf.clear()

        for line in raw.splitlines():
            m = _MD_HEADING_RE.match(line)
            if m:
                _flush()
                level = len(m.group(1))
                hd = m.group(2).strip()
                if level == 1 and title == default_title and hd:
                    title = hd
                current_heading = hd
            else:
                buf.append(line)
        _flush()
        return title, sections

    if ext == ".pdf":
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        meta_title = ""
        try:
            if reader.metadata and reader.metadata.title:
                meta_title = str(reader.metadata.title).strip()
        except Exception:
            meta_title = ""
        title = meta_title or default_title
        sections = []
        for page_idx, page in enumerate(reader.pages, start=1):
            page_txt = _normalize_doc_text(page.extract_text() or "")
            if page_txt:
                sections.append(
                    ParsedSection(
                        text=page_txt,
                        heading=f"Halaman {page_idx}",
                        page_number=page_idx,
                    )
                )
        return title, sections

    if ext == ".docx":
        import docx  # python-docx

        document = docx.Document(str(path))
        core_title = (getattr(document.core_properties, "title", "") or "").strip()
        title = core_title or default_title
        sections = []
        current_heading = None
        buf = []

        def _flush_docx() -> None:
            joined = _normalize_doc_text("\n".join(buf))
            if joined:
                sections.append(ParsedSection(text=joined, heading=current_heading))
            buf.clear()

        for para in document.paragraphs:
            txt = (para.text or "").strip()
            if not txt:
                continue
            style_name = str(getattr(para.style, "name", "") or "").lower()
            if style_name.startswith("heading") or style_name == "title":
                _flush_docx()
                if style_name in ("title", "heading 1") and title == default_title:
                    title = txt
                current_heading = txt
            else:
                buf.append(txt)

        # Also extract non-empty table rows cleanly
        for tbl in document.tables:
            row_lines: list[str] = []
            for row in tbl.rows:
                cells = [c.text.strip() for c in row.cells if c.text and c.text.strip()]
                if cells:
                    row_lines.append(" | ".join(cells))
            if row_lines:
                buf.append("\n".join(row_lines))

        _flush_docx()
        return title, sections

    return default_title, []


def _read_text_with_fallback(path: Path) -> str:
    raw_bytes = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "cp1252"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _normalize_doc_text(text: str) -> str:
    normalized = (text or "").replace("\r\n", "\n").replace("\r", "\n")
    lines = [_WS_COLLAPSE_RE.sub(" ", ln).strip() for ln in normalized.split("\n")]
    return _MULTI_NL_RE.sub("\n\n", "\n".join(lines)).strip()


def chunk_sections(
    sections: Sequence[ParsedSection],
    *,
    doc_id: str,
    profile_id: str,
    target_chars: int = 1050,
    overlap_chars: int = 160,
) -> list[DocumentChunk]:
    """Split parsed document sections into overlapping structure-aware chunks."""
    max_len = max(200, int(target_chars))
    overlap = max(0, min(int(overlap_chars), max_len // 3))
    chunks: list[DocumentChunk] = []
    chunk_idx = 0

    for sec in sections:
        text = (sec.text or "").strip()
        if not text:
            continue

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        units: list[str] = []
        for para in paragraphs:
            if len(para) <= max_len:
                units.append(para)
            else:
                # Split oversized paragraph on sentence boundaries
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", para) if s.strip()]
                for s in sents:
                    if len(s) <= max_len:
                        units.append(s)
                    else:
                        # Hard word-safe split for run-on text
                        start = 0
                        while start < len(s):
                            end = min(len(s), start + max_len)
                            if end < len(s):
                                sp = s.rfind(" ", start, end)
                                if sp > start + max_len // 2:
                                    end = sp
                            units.append(s[start:end].strip())
                            start = end

        current_parts: list[str] = []
        current_len = 0

        def _emit(body: str) -> None:
            nonlocal chunk_idx
            clean_body = body.strip()
            if not clean_body:
                return
            cid = f"{doc_id}:c{chunk_idx:04d}"
            chunks.append(
                DocumentChunk(
                    chunk_id=cid,
                    doc_id=doc_id,
                    profile_id=profile_id,
                    chunk_index=chunk_idx,
                    heading=sec.heading,
                    page_number=sec.page_number,
                    text=clean_body,
                    token_estimate=_estimate_tokens(clean_body),
                    content_sha256=_sha256_text(clean_body),
                )
            )
            chunk_idx += 1

        for unit in units:
            if current_parts and (current_len + len(unit) + 2) > max_len:
                full_text = "\n\n".join(current_parts)
                _emit(full_text)
                if overlap > 0 and len(full_text) > overlap:
                    tail = full_text[-overlap:].lstrip()
                    # Align overlap to word boundary
                    sp = tail.find(" ")
                    tail = tail[sp + 1 :].strip() if 0 < sp < 30 else tail
                    current_parts = [tail, unit] if tail else [unit]
                    current_len = sum(len(p) for p in current_parts) + 2
                else:
                    current_parts = [unit]
                    current_len = len(unit)
            else:
                current_parts.append(unit)
                current_len += len(unit) + 2

        if current_parts:
            _emit("\n\n".join(current_parts))

    return chunks


class LocalKnowledgeIngestor:
    """Ingests explicitly selected local TXT/MD/PDF/DOCX documents into data/rag_index.db."""

    def __init__(
        self,
        store: RagIndexStore,
        *,
        embedding_backend: Optional[EmbeddingBackend] = None,
        knowledge_root: Path | str = Path("data") / "knowledge",
        allowed_roots: Optional[Sequence[Path | str]] = None,
        enforce_root_boundary: bool = True,
        target_chunk_chars: int = 1050,
        overlap_chars: int = 160,
        embed_batch_size: int = 16,
    ) -> None:
        self._store = store
        self._embedding = embedding_backend
        self._knowledge_root = Path(knowledge_root).resolve()
        roots = [self._knowledge_root]
        for r in allowed_roots or ():
            rp = Path(r).resolve()
            if rp not in roots:
                roots.append(rp)
        self._allowed_roots = tuple(roots)
        self._enforce_root_boundary = bool(enforce_root_boundary)
        self._target_chunk_chars = int(target_chunk_chars)
        self._overlap_chars = int(overlap_chars)
        self._embed_batch_size = max(1, int(embed_batch_size))

    def _is_within_allowed_roots(self, resolved: Path) -> bool:
        for root in self._allowed_roots:
            try:
                resolved.relative_to(root)
                return True
            except ValueError:
                continue
        return False

    def _canonical_rel_path(self, resolved: Path) -> str:
        for root in self._allowed_roots:
            try:
                return str(resolved.relative_to(root)).replace("\\", "/")
            except ValueError:
                continue
        return str(resolved).replace("\\", "/")

    def make_doc_id(self, profile_id: str, file_path: Path) -> str:
        rel = self._canonical_rel_path(file_path.resolve())
        return hashlib.sha256(f"{profile_id}::{rel.lower()}".encode("utf-8")).hexdigest()[:24]

    def ingest_file(
        self,
        file_path: Path | str,
        *,
        profile_id: str,
        force_reindex: bool = False,
    ) -> IngestionResult:
        """Ingest or update one explicitly selected file into rag_index.db."""
        resolved = Path(file_path).resolve()
        rel_path = self._canonical_rel_path(resolved)
        ext = resolved.suffix.lower()
        doc_id = self.make_doc_id(profile_id, resolved)

        if not resolved.is_file():
            return IngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=resolved.stem,
                file_type=ext.lstrip("."),
                status="error",
                error=f"File tidak ditemukan: {resolved}",
            )
        if self._enforce_root_boundary and not self._is_within_allowed_roots(resolved):
            return IngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=resolved.stem,
                file_type=ext.lstrip("."),
                status="skipped",
                warning="File berada di luar folder knowledge base yang diizinkan owner.",
            )
        if ext not in SUPPORTED_EXTENSIONS:
            return IngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=resolved.stem,
                file_type=ext.lstrip("."),
                status="skipped",
                warning=f"Format tidak didukung: {ext}",
            )

        raw_bytes = resolved.read_bytes()
        content_sha = _sha256_bytes(raw_bytes)
        stat = resolved.stat()

        # Change detection: skip unchanged documents cleanly
        with self._store._transaction() as conn:
            existing = conn.execute(
                "SELECT content_sha256, title, chunk_count FROM rag_documents "
                "WHERE doc_id = ? AND profile_id = ? AND status = 'active'",
                (doc_id, profile_id),
            ).fetchone()
            if existing is not None and not force_reindex and str(existing["content_sha256"]) == content_sha:
                return IngestionResult(
                    doc_id=doc_id,
                    source_path=rel_path,
                    title=str(existing["title"]),
                    file_type=ext.lstrip("."),
                    status="unchanged",
                    chunks_indexed=int(existing["chunk_count"]),
                )

        try:
            title, sections = parse_local_document(resolved)
        except Exception as exc:
            return IngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=resolved.stem,
                file_type=ext.lstrip("."),
                status="error",
                error=f"Gagal mem-parsing dokumen ({type(exc).__name__}): {exc}",
            )

        chunks = chunk_sections(
            sections,
            doc_id=doc_id,
            profile_id=profile_id,
            target_chars=self._target_chunk_chars,
            overlap_chars=self._overlap_chars,
        )
        now = _utc_now_iso()
        was_update = existing is not None

        # Atomic per-document SQLite update (rag_documents + rag_document_chunks + FTS5)
        with self._store._transaction() as conn:
            # Remove old FTS + chunks + vectors for this doc_id
            old_chunk_rows = conn.execute(
                "SELECT chunk_id FROM rag_document_chunks WHERE doc_id = ?", (doc_id,)
            ).fetchall()
            old_chunk_ids = [str(r["chunk_id"]) for r in old_chunk_rows]
            conn.execute("DELETE FROM rag_document_chunks_fts WHERE doc_id = ?", (doc_id,))
            conn.execute("DELETE FROM rag_document_chunks WHERE doc_id = ?", (doc_id,))
            if old_chunk_ids:
                marks = ",".join("?" for _ in old_chunk_ids)
                vec_rows = conn.execute(
                    f"SELECT vec_rowid FROM rag_embeddings WHERE domain = 'local_knowledge' "
                    f"AND source_table = 'rag_document_chunks' AND source_id IN ({marks})",
                    tuple(old_chunk_ids),
                ).fetchall()
                for vr in vec_rows:
                    self._store.backend.delete_row(conn, vec_rowid=int(vr["vec_rowid"]))
                conn.execute(
                    f"DELETE FROM rag_embeddings WHERE domain = 'local_knowledge' "
                    f"AND source_table = 'rag_document_chunks' AND source_id IN ({marks})",
                    tuple(old_chunk_ids),
                )

            conn.execute(
                """
                INSERT OR REPLACE INTO rag_documents (
                    doc_id, profile_id, source_path, title, file_type,
                    content_sha256, file_mtime, byte_size, chunk_count,
                    status, indexed_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
                """,
                (
                    doc_id,
                    profile_id,
                    rel_path,
                    title,
                    ext.lstrip("."),
                    content_sha,
                    float(stat.st_mtime),
                    int(stat.st_size),
                    len(chunks),
                    now,
                    now,
                ),
            )
            for ch in chunks:
                conn.execute(
                    """
                    INSERT INTO rag_document_chunks (
                        chunk_id, doc_id, profile_id, chunk_index, heading,
                        page_number, text, token_estimate, content_sha256, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.profile_id,
                        ch.chunk_index,
                        ch.heading,
                        ch.page_number,
                        ch.text,
                        ch.token_estimate,
                        ch.content_sha256,
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO rag_document_chunks_fts (
                        chunk_id, doc_id, profile_id, title, heading, text
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        ch.chunk_id,
                        ch.doc_id,
                        ch.profile_id,
                        title,
                        ch.heading or "",
                        ch.text,
                    ),
                )

        vectors_indexed = 0
        warning: Optional[str] = None
        if self._embedding is not None and chunks:
            try:
                entries: list[VectorEntry] = []
                for start in range(0, len(chunks), self._embed_batch_size):
                    batch = chunks[start : start + self._embed_batch_size]
                    vecs = self._embedding.embed_documents(
                        [c.text for c in batch],
                        titles=[
                            f"{title} — {c.heading}" if c.heading else title
                            for c in batch
                        ],
                    )
                    for ch, vec in zip(batch, vecs):
                        entries.append(
                            VectorEntry(
                                embedding_key=f"doc:{ch.chunk_id}",
                                profile_id=profile_id,
                                domain="local_knowledge",
                                source_table="rag_document_chunks",
                                source_id=ch.chunk_id,
                                subject_id=ch.doc_id,
                                vector=vec,
                                embedding_model_id=self._embedding.model_id,
                                content_sha256=ch.content_sha256,
                                metadata={
                                    "doc_id": ch.doc_id,
                                    "title": title,
                                    "source_path": rel_path,
                                    "file_type": ext.lstrip("."),
                                    "heading": ch.heading,
                                    "page_number": ch.page_number,
                                    "chunk_index": ch.chunk_index,
                                },
                            )
                        )
                vectors_indexed = self._store.upsert_embeddings(entries)
            except EmbeddingMemoryGuardError as exc:
                warning = f"ram_guard_fts_only:{exc}"
                logger.warning("Document '%s' indexed with FTS5 only due to RAM guard: %s", title, exc)

        return IngestionResult(
            doc_id=doc_id,
            source_path=rel_path,
            title=title,
            file_type=ext.lstrip("."),
            status="updated" if was_update else "indexed",
            chunks_indexed=len(chunks),
            vectors_indexed=vectors_indexed,
            warning=warning,
        )

    def ingest_directory(
        self,
        directory: Path | str,
        *,
        profile_id: str,
        recursive: bool = True,
        force_reindex: bool = False,
    ) -> list[IngestionResult]:
        root = Path(directory).resolve()
        if not root.is_dir():
            return []
        files = sorted(root.rglob("*") if recursive else root.glob("*"))
        results: list[IngestionResult] = []
        for f in files:
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS:
                results.append(
                    self.ingest_file(f, profile_id=profile_id, force_reindex=force_reindex)
                )
        return results

    def delete_document(self, *, doc_id: str, profile_id: str) -> bool:
        """Delete one document, its chunks, FTS5 entries, and vectors cleanly from rag_index.db."""
        with self._store._transaction() as conn:
            chunk_rows = conn.execute(
                "SELECT chunk_id FROM rag_document_chunks WHERE doc_id = ? AND profile_id = ?",
                (doc_id, profile_id),
            ).fetchall()
            chunk_ids = [str(r["chunk_id"]) for r in chunk_rows]
            conn.execute(
                "DELETE FROM rag_document_chunks_fts WHERE doc_id = ? AND profile_id = ?",
                (doc_id, profile_id),
            )
            if chunk_ids:
                marks = ",".join("?" for _ in chunk_ids)
                vec_rows = conn.execute(
                    f"SELECT vec_rowid FROM rag_embeddings WHERE profile_id = ? "
                    f"AND domain = 'local_knowledge' AND source_table = 'rag_document_chunks' "
                    f"AND source_id IN ({marks})",
                    (profile_id, *chunk_ids),
                ).fetchall()
                for vr in vec_rows:
                    self._store.backend.delete_row(conn, vec_rowid=int(vr["vec_rowid"]))
                conn.execute(
                    f"DELETE FROM rag_embeddings WHERE profile_id = ? "
                    f"AND domain = 'local_knowledge' AND source_table = 'rag_document_chunks' "
                    f"AND source_id IN ({marks})",
                    (profile_id, *chunk_ids),
                )
            cur = conn.execute(
                "DELETE FROM rag_documents WHERE doc_id = ? AND profile_id = ?",
                (doc_id, profile_id),
            )
            return int(cur.rowcount) > 0


def sync_personal_memories_to_rag_index(
    memory_manager: Any,
    store: RagIndexStore,
    embedding_backend: EmbeddingBackend,
    *,
    batch_size: int = 16,
) -> dict[str, int]:
    """Read-only sync of active personal memories from cassandra.db into derived rag_index.db.

    NEVER writes to or modifies data/cassandra.db. Sensitive records (e.g. DPAPI addresses)
    are deliberately excluded from vector indexing.
    """
    profile_id = str(getattr(getattr(memory_manager, "active_profile", None), "profile_id", "") or "")
    if not profile_id:
        raise ValueError("Active profile is required to sync personal memory vectors.")

    to_embed: list[tuple[str, str, str, str, str, str, dict[str, Any]]] = []
    # Tuple: (embedding_key, source_table, source_id, subject_id, title, text, metadata)

    for item in memory_manager.list_memories(status="active", limit=1000):
        detail = f" ({item.detail})" if getattr(item, "detail", None) else ""
        text = f"{item.category} | {item.memory_key}: {item.memory_value}{detail}"
        to_embed.append(
            (
                f"mem:{profile_id}:item:{item.memory_id}",
                "memory_items",
                item.memory_id,
                profile_id,
                item.memory_key,
                text,
                {"category": item.category, "memory_key": item.memory_key},
            )
        )

    longitudinal = getattr(memory_manager, "longitudinal", None)
    if longitudinal is not None:
        for person in longitudinal.list_people(status="active", limit=500):
            aliases = ", ".join(person.all_names)
            facts_text = "; ".join(
                f"{getattr(f, 'fact_key', '')}: {getattr(f, 'fact_value', '') or getattr(f, 'text', '')}"
                for f in getattr(person, "facts", ())
            )
            text = (
                f"Orang: {person.canonical_name} (panggilan: {person.effective_reference}, alias: {aliases}), "
                f"hubungan: {person.relationship_to_user}. Fakta: {facts_text}"
            )
            to_embed.append(
                (
                    f"mem:{profile_id}:person:{person.person_id}",
                    "memory_people",
                    person.person_id,
                    person.person_id,
                    person.canonical_name,
                    text,
                    {"canonical_name": person.canonical_name, "relationship": person.relationship_to_user},
                )
            )
        for ep in longitudinal.list_episodes(limit=500):
            if getattr(ep, "status", "active") == "deleted":
                continue
            persp = str(getattr(ep, "user_perspective", "") or "")
            text = f"{ep.topic}: {ep.summary}" + (f" | {persp}" if persp else "")
            subj = ep.people_ids[0] if getattr(ep, "people_ids", ()) else profile_id
            to_embed.append(
                (
                    f"mem:{profile_id}:episode:{ep.episode_id}",
                    "memory_episodes",
                    ep.episode_id,
                    subj,
                    ep.topic,
                    text,
                    {"topic": ep.topic, "people_ids": list(getattr(ep, "people_ids", ()))},
                )
            )

    if not to_embed:
        return {"indexed": 0, "skipped_unchanged": 0}

    # Check existing hashes so unchanged records are not re-embedded
    with store._transaction() as conn:
        existing_hashes = {
            str(r["embedding_key"]): (str(r["content_sha256"]), str(r["embedding_model_id"]))
            for r in conn.execute(
                "SELECT embedding_key, content_sha256, embedding_model_id "
                "FROM rag_embeddings WHERE profile_id = ? AND domain = 'personal_memory'",
                (profile_id,),
            ).fetchall()
        }

    pending = []
    skipped = 0
    for row in to_embed:
        ekey, _st, _sid, _subj, _title, text, _meta = row
        sha = _sha256_text(text)
        prev = existing_hashes.get(ekey)
        if prev is not None and prev == (sha, embedding_backend.model_id):
            skipped += 1
        else:
            pending.append((*row, sha))

    entries: list[VectorEntry] = []
    for start in range(0, len(pending), max(1, int(batch_size))):
        chunk_rows = pending[start : start + max(1, int(batch_size))]
        vecs = embedding_backend.embed_documents(
            [r[5] for r in chunk_rows],
            titles=[r[4] for r in chunk_rows],
        )
        for r, vec in zip(chunk_rows, vecs):
            ekey, st, sid, subj, _title, _text, meta, sha = r
            entries.append(
                VectorEntry(
                    embedding_key=ekey,
                    profile_id=profile_id,
                    domain="personal_memory",
                    source_table=st,
                    source_id=sid,
                    subject_id=subj,
                    vector=vec,
                    embedding_model_id=embedding_backend.model_id,
                    content_sha256=sha,
                    metadata=meta,
                )
            )

    indexed = store.upsert_embeddings(entries)
    return {"indexed": indexed, "skipped_unchanged": skipped}
