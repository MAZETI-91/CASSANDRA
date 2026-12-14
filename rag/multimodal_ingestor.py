"""M6.3 Local Multimodal Knowledge Base Ingestion (TXT, MD, PDF, DOCX, Image, Video).

Architecture invariants (Owner-approved):
- Operates ONLY on explicitly selected files/folders (default root: `data/knowledge/`).
- Uses ONE production Vision LLM (`Qwen3.5-4B Q4_K_M` + `mmproj`) via `QwenVisionService`
  to produce grounded visual descriptions for standalone images, PDF visual pages,
  DOCX embedded images, and sampled video frames.
- Uses `EmbeddingGemma-300M Q8_0` (CPU-only) to embed both text chunks and grounded
  visual descriptions into `data/rag_index.db` (`domain="local_knowledge"`).
- STRICT VOICE GATE: Video ingestion extracts VISUAL FRAMES ONLY via PyAV (bundled FFmpeg).
  Audio streams are NEVER decoded, transcribed, or indexed; metadata explicitly records
  `{"audio_analyzed": false, "visual_only": true}`.
- Never writes to or modifies authoritative `data/cassandra.db`.
- Graceful fallback: if Qwen Vision is unavailable, text documents still index cleanly
  and images/videos record safe metadata without crashing; if EmbeddingGemma hits RAM
  guard, FTS5 indexing still succeeds cleanly.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import shutil
import threading
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
from PIL import Image

from core.vision_client import (
    DEFAULT_GROUNDED_IMAGE_PROMPT,
    DEFAULT_PDF_PAGE_PROMPT,
    DEFAULT_VIDEO_FRAME_PROMPT,
    QwenVisionService,
    VisionUnavailableError,
)
from rag.embedding_client import EmbeddingBackend, EmbeddingMemoryGuardError
from rag.knowledge_ingestor import (
    SUPPORTED_EXTENSIONS as TEXT_EXTENSIONS,
    IngestionResult,
    LocalKnowledgeIngestor,
)
from rag.vector_store import RagIndexStore, VectorEntry

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp", ".bmp"})
VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".webm", ".mov", ".avi"})
ALL_MULTIMODAL_EXTENSIONS: frozenset[str] = TEXT_EXTENSIONS | IMAGE_EXTENSIONS | VIDEO_EXTENSIONS


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def format_timestamp_mmss(seconds: float) -> str:
    total = max(0, int(round(float(seconds))))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    if hours > 0:
        return f"{hours:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


@dataclass(frozen=True)
class SampledVideoFrame:
    """One scene-aware sampled video frame saved locally for visual analysis & retrieval."""

    frame_index: int
    timestamp_sec: float
    timestamp_label: str
    frame_path: Path
    scene_diff_score: float


@dataclass(frozen=True)
class MultimodalIngestionResult:
    """Rich outcome of ingesting one text, document, image, or video file."""

    doc_id: str
    source_path: str
    title: str
    file_type: str
    status: str  # "indexed" | "updated" | "unchanged" | "skipped" | "error"
    chunks_indexed: int = 0
    visual_assets_indexed: int = 0
    vectors_indexed: int = 0
    warning: Optional[str] = None
    error: Optional[str] = None


def extract_video_frames_adaptive(
    video_path: Path,
    output_dir: Path,
    *,
    max_frames: int = 8,
    min_interval_sec: float = 0.75,
    scene_diff_threshold: float = 0.11,
    max_edge: int = 768,
    jpeg_quality: int = 85,
) -> tuple[list[SampledVideoFrame], dict[str, Any]]:
    """Extract scene-aware representative video frames using PyAV (strictly visual-only, NO audio).

    Returns `(sampled_frames, video_metadata)`.
    """
    import av  # PyAV with bundled FFmpeg

    output_dir.mkdir(parents=True, exist_ok=True)
    cap_frames = max(1, min(16, int(max_frames)))
    min_gap = max(0.25, float(min_interval_sec))
    diff_thresh = max(0.02, float(scene_diff_threshold))

    sampled: list[SampledVideoFrame] = []
    meta: dict[str, Any] = {
        "audio_analyzed": False,
        "visual_only": True,
        "duration_sec": 0.0,
        "width": 0,
        "height": 0,
        "fps": 0.0,
    }

    container = av.open(str(video_path))
    try:
        video_streams = [s for s in container.streams if s.type == "video"]
        if not video_streams:
            raise ValueError(f"Video tidak memiliki stream visual: {video_path.name}")
        vstream = video_streams[0]
        cctx = getattr(vstream, "codec_context", None)
        if cctx is not None:
            cctx.thread_type = "AUTO"
        else:
            vstream.thread_type = "AUTO"

        duration_sec = 0.0
        if container.duration is not None:
            duration_sec = float(container.duration) / float(av.time_base)
        elif vstream.duration is not None and vstream.time_base is not None:
            duration_sec = float(vstream.duration * vstream.time_base)
        fps = float(vstream.average_rate) if vstream.average_rate else 24.0
        meta["duration_sec"] = round(duration_sec, 3)
        meta["width"] = int(getattr(cctx, "width", 0) or 0)
        meta["height"] = int(getattr(cctx, "height", 0) or 0)
        meta["fps"] = round(fps, 2)

        # Compute baseline periodic interval so long videos cover start-to-end within max_frames
        periodic_gap = max(min_gap, (duration_sec / float(max(2, cap_frames))) if duration_sec > 0 else min_gap)

        candidates: list[tuple[float, float, Image.Image]] = []
        last_checked_ts = -999.0
        last_kept_ts = -999.0
        prev_thumb: Optional[np.ndarray] = None
        frame_counter = 0

        for frame in container.decode(video=0):
            frame_counter += 1
            if frame.time is not None:
                ts = float(frame.time)
            else:
                ts = float(frame_counter - 1) / max(1.0, fps)

            # Throttle decoding comparison checks to keep CPU usage light
            if ts - last_checked_ts < min(0.35, min_gap * 0.5) and candidates:
                continue
            last_checked_ts = ts

            pil_img = frame.to_image()
            thumb = np.asarray(
                pil_img.convert("L").resize((64, 64), Image.Resampling.BILINEAR),
                dtype=np.float32,
            ) / 255.0

            if prev_thumb is None:
                diff = 1.0
            else:
                diff = float(np.mean(np.abs(thumb - prev_thumb)))

            is_first = len(candidates) == 0
            is_scene_change = diff >= diff_thresh and (ts - last_kept_ts) >= min_gap
            is_periodic = (ts - last_kept_ts) >= periodic_gap

            if is_first or is_scene_change or is_periodic:
                candidates.append((ts, diff, pil_img))
                prev_thumb = thumb
                last_kept_ts = ts

        # If adaptive sampling collected more than cap_frames, keep first, last, and top scene-change peaks
        if len(candidates) > cap_frames:
            first_c = candidates[0]
            last_c = candidates[-1]
            middle = candidates[1:-1]
            middle_sorted = sorted(middle, key=lambda c: c[1], reverse=True)[: max(0, cap_frames - 2)]
            selected = sorted([first_c, *middle_sorted, last_c], key=lambda c: c[0])
        else:
            selected = candidates

        for idx, (ts, diff_score, img) in enumerate(selected):
            w, h = img.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                img = img.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            ms_tag = int(round(ts * 1000.0))
            out_path = output_dir / f"frame_{idx:02d}_{ms_tag}ms.jpg"
            img.convert("RGB").save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
            sampled.append(
                SampledVideoFrame(
                    frame_index=idx,
                    timestamp_sec=round(ts, 2),
                    timestamp_label=format_timestamp_mmss(ts),
                    frame_path=out_path,
                    scene_diff_score=round(diff_score, 4),
                )
            )
    finally:
        container.close()

    meta["sampled_frame_count"] = len(sampled)
    return sampled, meta


def render_pdf_visual_pages(
    pdf_path: Path,
    output_dir: Path,
    *,
    max_visual_pages: int = 8,
    sparse_text_threshold: int = 120,
    render_scale: float = 1.5,
    max_edge: int = 1024,
    jpeg_quality: int = 85,
) -> list[tuple[int, Path, str]]:
    """Selectively render PDF pages containing images/diagrams or sparse text via pypdfium2.

    Returns list of `(page_number_1based, rendered_jpg_path, reason)`.
    """
    from pypdf import PdfReader
    import pypdfium2 as pdfium

    reader = PdfReader(str(pdf_path))
    candidate_pages: list[tuple[int, str]] = []
    for idx, page in enumerate(reader.pages, start=1):
        has_images = False
        try:
            has_images = len(page.images) > 0
        except Exception:
            has_images = False
        txt = (page.extract_text() or "").strip()
        low_txt = txt.lower()
        has_visual_caption = any(
            kw in low_txt
            for kw in ("diagram", "gambar", "figure", "fig.", "topologi", "topology", "bagan", "arsitektur", "chart", "grafik")
        )
        if has_images:
            candidate_pages.append((idx, "embedded_image"))
        elif len(txt) < sparse_text_threshold:
            candidate_pages.append((idx, "sparse_text_visual_page"))
        elif has_visual_caption:
            candidate_pages.append((idx, "visual_caption_reference"))

    if not candidate_pages:
        return []

    output_dir.mkdir(parents=True, exist_ok=True)
    selected = candidate_pages[: max(1, int(max_visual_pages))]
    rendered: list[tuple[int, Path, str]] = []

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for page_num, reason in selected:
            if page_num < 1 or page_num > len(pdf_doc):
                continue
            page = pdf_doc[page_num - 1]
            bitmap = page.render(scale=render_scale)
            pil_img = bitmap.to_pil().convert("RGB")
            w, h = pil_img.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                pil_img = pil_img.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            out_path = output_dir / f"pdf_page_{page_num:03d}.jpg"
            pil_img.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
            rendered.append((page_num, out_path, reason))
    finally:
        pdf_doc.close()

    return rendered


def extract_docx_embedded_images(
    docx_path: Path,
    output_dir: Path,
    *,
    max_images: int = 8,
    max_edge: int = 1024,
    jpeg_quality: int = 85,
) -> list[tuple[int, Path]]:
    """Extract embedded images from a DOCX package into local JPEG cache files."""
    import docx

    document = docx.Document(str(docx_path))
    extracted: list[tuple[int, Path]] = []
    seen_hashes: set[str] = set()

    for rel in document.part.rels.values():
        if len(extracted) >= max(1, int(max_images)):
            break
        if "image" not in str(getattr(rel, "reltype", "")).lower():
            continue
        part = getattr(rel, "target_part", None)
        blob = getattr(part, "blob", None)
        if not blob:
            continue
        sha = _sha256_bytes(blob)
        if sha in seen_hashes:
            continue
        seen_hashes.add(sha)
        try:
            pil_img = Image.open(io.BytesIO(blob))
            if pil_img.mode in ("RGBA", "LA") or (
                pil_img.mode == "P" and "transparency" in pil_img.info
            ):
                rgba = pil_img.convert("RGBA")
                bg = Image.new("RGB", rgba.size, (255, 255, 255))
                bg.paste(rgba, mask=rgba.split()[3])
                rgb = bg
            else:
                rgb = pil_img.convert("RGB")
            w, h = rgb.size
            if max(w, h) > max_edge:
                scale = max_edge / float(max(w, h))
                rgb = rgb.resize(
                    (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
                    Image.Resampling.LANCZOS,
                )
            output_dir.mkdir(parents=True, exist_ok=True)
            idx = len(extracted) + 1
            out_path = output_dir / f"docx_image_{idx:02d}.jpg"
            rgb.save(out_path, format="JPEG", quality=jpeg_quality, optimize=True)
            extracted.append((idx, out_path))
        except Exception as exc:
            logger.debug("Skipping undecodable DOCX embedded image: %s", exc)

    return extracted


class MultimodalKnowledgeIngestor:
    """Unified local ingestor for TXT, MD, PDF (+visual pages), DOCX (+images), Images, and Videos."""

    def __init__(
        self,
        store: RagIndexStore,
        *,
        embedding_backend: Optional[EmbeddingBackend] = None,
        vision_service: Optional[QwenVisionService] = None,
        knowledge_root: Path | str = Path("data") / "knowledge",
        assets_cache_root: Path | str = Path("data") / "rag_assets",
        allowed_roots: Optional[Sequence[Path | str]] = None,
        enforce_root_boundary: bool = True,
        max_pdf_visual_pages: int = 8,
        max_docx_images: int = 8,
        max_video_frames: int = 8,
    ) -> None:
        self._store = store
        self._embedding = embedding_backend
        self._vision = vision_service
        self._knowledge_root = Path(knowledge_root).resolve()
        self._assets_root = Path(assets_cache_root).resolve()
        self._assets_root.mkdir(parents=True, exist_ok=True)
        self._text_ingestor = LocalKnowledgeIngestor(
            store,
            embedding_backend=embedding_backend,
            knowledge_root=self._knowledge_root,
            allowed_roots=allowed_roots,
            enforce_root_boundary=enforce_root_boundary,
        )
        self._max_pdf_visual_pages = max(1, int(max_pdf_visual_pages))
        self._max_docx_images = max(1, int(max_docx_images))
        self._max_video_frames = max(1, int(max_video_frames))

    @property
    def knowledge_root(self) -> Path:
        return self._knowledge_root

    @property
    def assets_root(self) -> Path:
        return self._assets_root

    def _clear_visual_assets_for_doc(self, *, doc_id: str, profile_id: str) -> None:
        with self._store._transaction() as conn:
            old_rows = conn.execute(
                "SELECT asset_id FROM rag_visual_assets WHERE doc_id = ? AND profile_id = ?",
                (doc_id, profile_id),
            ).fetchall()
            old_ids = [str(r["asset_id"]) for r in old_rows]
            conn.execute(
                "DELETE FROM rag_visual_assets_fts WHERE doc_id = ? AND profile_id = ?",
                (doc_id, profile_id),
            )
            conn.execute(
                "DELETE FROM rag_visual_assets WHERE doc_id = ? AND profile_id = ?",
                (doc_id, profile_id),
            )
            if old_ids:
                marks = ",".join("?" for _ in old_ids)
                vec_rows = conn.execute(
                    f"SELECT vec_rowid FROM rag_embeddings WHERE profile_id = ? "
                    f"AND domain = 'local_knowledge' AND source_table = 'rag_visual_assets' "
                    f"AND source_id IN ({marks})",
                    (profile_id, *old_ids),
                ).fetchall()
                for vr in vec_rows:
                    self._store.backend.delete_row(conn, vec_rowid=int(vr["vec_rowid"]))
                conn.execute(
                    f"DELETE FROM rag_embeddings WHERE profile_id = ? "
                    f"AND domain = 'local_knowledge' AND source_table = 'rag_visual_assets' "
                    f"AND source_id IN ({marks})",
                    (profile_id, *old_ids),
                )

    def _persist_visual_assets(
        self,
        *,
        doc_id: str,
        profile_id: str,
        assets: Sequence[dict[str, Any]],
    ) -> tuple[int, int, Optional[str]]:
        """Persist visual asset descriptions + FTS5 + EmbeddingGemma-300M vectors."""
        if not assets:
            return 0, 0, None
        now = _utc_now_iso()
        with self._store._transaction() as conn:
            for item in assets:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rag_visual_assets (
                        asset_id, doc_id, profile_id, asset_type, source_path, title,
                        page_number, timestamp_sec, frame_path, description,
                        content_sha256, metadata_json, created_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["asset_id"],
                        doc_id,
                        profile_id,
                        item["asset_type"],
                        item["source_path"],
                        item["title"],
                        item.get("page_number"),
                        item.get("timestamp_sec"),
                        item["frame_path"],
                        item["description"],
                        item["content_sha256"],
                        json.dumps(item.get("metadata") or {}, ensure_ascii=False),
                        now,
                    ),
                )
                conn.execute(
                    """
                    INSERT INTO rag_visual_assets_fts (
                        asset_id, doc_id, profile_id, asset_type, title, description
                    ) VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (
                        item["asset_id"],
                        doc_id,
                        profile_id,
                        item["asset_type"],
                        item["title"],
                        item["description"],
                    ),
                )

        vectors_indexed = 0
        warning: Optional[str] = None
        if self._embedding is not None:
            try:
                vecs = self._embedding.embed_documents(
                    [a["description"] for a in assets],
                    titles=[a["title"] for a in assets],
                )
                entries: list[VectorEntry] = []
                for a, vec in zip(assets, vecs):
                    entries.append(
                        VectorEntry(
                            embedding_key=f"vis:{a['asset_id']}",
                            profile_id=profile_id,
                            domain="local_knowledge",
                            source_table="rag_visual_assets",
                            source_id=a["asset_id"],
                            subject_id=doc_id,
                            vector=vec,
                            embedding_model_id=self._embedding.model_id,
                            content_sha256=a["content_sha256"],
                            metadata={
                                "doc_id": doc_id,
                                "asset_type": a["asset_type"],
                                "title": a["title"],
                                "source_path": a["source_path"],
                                "page_number": a.get("page_number"),
                                "timestamp_sec": a.get("timestamp_sec"),
                                "frame_path": a["frame_path"],
                            },
                        )
                    )
                vectors_indexed = self._store.upsert_embeddings(entries)
            except EmbeddingMemoryGuardError as exc:
                warning = f"ram_guard_fts_only:{exc}"
                logger.warning("Visual assets indexed with FTS5 only due to RAM guard: %s", exc)
            except Exception as exc:
                warning = f"embedding_error:{type(exc).__name__}"
                logger.warning("Visual asset embedding skipped (%s); FTS5 remains available.", exc)

        return len(assets), vectors_indexed, warning

    def _describe_visual_safe(
        self,
        image_path: Path,
        *,
        prompt: str,
        fallback_description: str,
        cancel_event: Optional[threading.Event] = None,
        max_edge: int = 896,
    ) -> tuple[str, Optional[str]]:
        """Run Qwen3.5-4B Vision safely with honest fallback if vision is disabled/unavailable."""
        if self._vision is None or not self._vision.is_vision_configured:
            return fallback_description, "vision_not_configured"
        try:
            res = self._vision.analyze_image(
                image_path,
                prompt=prompt,
                max_edge=max_edge,
                max_new_tokens=220,
                priority="background",
                cancel_event=cancel_event,
            )
            desc = (res.description or "").strip()
            if desc:
                return desc, None
            return fallback_description, "empty_vision_description"
        except VisionUnavailableError as exc:
            return fallback_description, f"vision_unavailable:{exc}"
        except Exception as exc:
            logger.warning("Qwen Vision analysis failed for '%s': %s", image_path.name, exc)
            return fallback_description, f"vision_error:{type(exc).__name__}"

    def ingest_file(
        self,
        file_path: Path | str,
        *,
        profile_id: str,
        force_reindex: bool = False,
        enable_visual_analysis: bool = True,
        cancel_event: Optional[threading.Event] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> MultimodalIngestionResult:
        """Ingest one local file (TXT, MD, PDF, DOCX, Image, or Video) into rag_index.db."""
        resolved = Path(file_path).resolve()
        rel_path = self._text_ingestor._canonical_rel_path(resolved)
        ext = resolved.suffix.lower()
        doc_id = self._text_ingestor.make_doc_id(profile_id, resolved)
        default_title = resolved.stem.replace("_", " ").replace("-", " ").strip() or resolved.name

        if not resolved.is_file():
            return MultimodalIngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=default_title,
                file_type=ext.lstrip("."),
                status="error",
                error=f"File tidak ditemukan: {resolved}",
            )
        if self._text_ingestor._enforce_root_boundary and not self._text_ingestor._is_within_allowed_roots(resolved):
            return MultimodalIngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=default_title,
                file_type=ext.lstrip("."),
                status="skipped",
                warning="File berada di luar folder knowledge base yang diizinkan owner.",
            )
        if ext not in ALL_MULTIMODAL_EXTENSIONS:
            return MultimodalIngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=default_title,
                file_type=ext.lstrip("."),
                status="skipped",
                warning=f"Format tidak didukung: {ext}",
            )

        # --- Path A: Text / PDF / DOCX ---
        if ext in TEXT_EXTENSIONS:
            text_res: IngestionResult = self._text_ingestor.ingest_file(
                resolved, profile_id=profile_id, force_reindex=force_reindex
            )
            if text_res.status in ("error", "skipped"):
                return MultimodalIngestionResult(
                    doc_id=text_res.doc_id,
                    source_path=text_res.source_path,
                    title=text_res.title,
                    file_type=text_res.file_type,
                    status=text_res.status,
                    warning=text_res.warning,
                    error=text_res.error,
                )
            if text_res.status == "unchanged":
                with self._store._transaction() as conn:
                    vc = int(
                        conn.execute(
                            "SELECT COUNT(*) FROM rag_visual_assets WHERE doc_id = ? AND profile_id = ?",
                            (doc_id, profile_id),
                        ).fetchone()[0]
                    )
                return MultimodalIngestionResult(
                    doc_id=text_res.doc_id,
                    source_path=text_res.source_path,
                    title=text_res.title,
                    file_type=text_res.file_type,
                    status="unchanged",
                    chunks_indexed=text_res.chunks_indexed,
                    visual_assets_indexed=vc,
                    warning=text_res.warning,
                )

            # C3: Selective visual indexing for PDF pages & DOCX embedded images
            vis_count = 0
            vis_vecs = 0
            warnings = [text_res.warning] if text_res.warning else []
            if enable_visual_analysis and ext in (".pdf", ".docx"):
                self._clear_visual_assets_for_doc(doc_id=doc_id, profile_id=profile_id)
                doc_asset_dir = self._assets_root / doc_id
                if doc_asset_dir.exists():
                    shutil.rmtree(doc_asset_dir, ignore_errors=True)

                assets_payload: list[dict[str, Any]] = []
                if ext == ".pdf":
                    try:
                        rendered_pages = render_pdf_visual_pages(
                            resolved,
                            doc_asset_dir,
                            max_visual_pages=self._max_pdf_visual_pages,
                        )
                        for page_num, jpg_path, reason in rendered_pages:
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            if progress_callback:
                                progress_callback(f"Menganalisis visual {resolved.name} halaman {page_num}...")
                            fallback_desc = f"Halaman visual {page_num} dari dokumen PDF {text_res.title} ({reason})."
                            desc, w_note = self._describe_visual_safe(
                                jpg_path,
                                prompt=DEFAULT_PDF_PAGE_PROMPT,
                                fallback_description=fallback_desc,
                                cancel_event=cancel_event,
                            )
                            if w_note:
                                warnings.append(f"page_{page_num}:{w_note}")
                            assets_payload.append(
                                {
                                    "asset_id": f"{doc_id}:pdfp{page_num:03d}",
                                    "asset_type": "pdf_page",
                                    "source_path": rel_path,
                                    "title": f"{text_res.title} (Halaman {page_num})",
                                    "page_number": page_num,
                                    "timestamp_sec": None,
                                    "frame_path": str(jpg_path),
                                    "description": desc,
                                    "content_sha256": _sha256_text(desc),
                                    "metadata": {"reason": reason, "file_type": "pdf"},
                                }
                            )
                    except Exception as exc:
                        warnings.append(f"pdf_visual_error:{type(exc).__name__}")
                        logger.warning("PDF visual extraction skipped for '%s': %s", resolved.name, exc)

                elif ext == ".docx":
                    try:
                        docx_imgs = extract_docx_embedded_images(
                            resolved,
                            doc_asset_dir,
                            max_images=self._max_docx_images,
                        )
                        for img_idx, jpg_path in docx_imgs:
                            if cancel_event is not None and cancel_event.is_set():
                                break
                            if progress_callback:
                                progress_callback(f"Menganalisis gambar #{img_idx} di {resolved.name}...")
                            fallback_desc = f"Gambar tersemat #{img_idx} dalam dokumen DOCX {text_res.title}."
                            desc, w_note = self._describe_visual_safe(
                                jpg_path,
                                prompt=DEFAULT_GROUNDED_IMAGE_PROMPT,
                                fallback_description=fallback_desc,
                                cancel_event=cancel_event,
                            )
                            if w_note:
                                warnings.append(f"docx_img_{img_idx}:{w_note}")
                            assets_payload.append(
                                {
                                    "asset_id": f"{doc_id}:docxi{img_idx:02d}",
                                    "asset_type": "docx_image",
                                    "source_path": rel_path,
                                    "title": f"{text_res.title} (Gambar #{img_idx})",
                                    "page_number": None,
                                    "timestamp_sec": None,
                                    "frame_path": str(jpg_path),
                                    "description": desc,
                                    "content_sha256": _sha256_text(desc),
                                    "metadata": {"image_index": img_idx, "file_type": "docx"},
                                }
                            )
                    except Exception as exc:
                        warnings.append(f"docx_visual_error:{type(exc).__name__}")
                        logger.warning("DOCX visual extraction skipped for '%s': %s", resolved.name, exc)

                if assets_payload:
                    vis_count, vis_vecs, emb_warn = self._persist_visual_assets(
                        doc_id=doc_id, profile_id=profile_id, assets=assets_payload
                    )
                    if emb_warn:
                        warnings.append(emb_warn)

            return MultimodalIngestionResult(
                doc_id=text_res.doc_id,
                source_path=text_res.source_path,
                title=text_res.title,
                file_type=text_res.file_type,
                status=text_res.status,
                chunks_indexed=text_res.chunks_indexed,
                visual_assets_indexed=vis_count,
                vectors_indexed=text_res.vectors_indexed + vis_vecs,
                warning="; ".join(w for w in warnings if w) or None,
            )

        # --- Shared change-detection check for Standalone Images & Videos ---
        raw_bytes = resolved.read_bytes()
        content_sha = _sha256_bytes(raw_bytes)
        stat = resolved.stat()
        with self._store._transaction() as conn:
            existing = conn.execute(
                "SELECT content_sha256, title FROM rag_documents "
                "WHERE doc_id = ? AND profile_id = ? AND status = 'active'",
                (doc_id, profile_id),
            ).fetchone()
            if existing is not None and not force_reindex and str(existing["content_sha256"]) == content_sha:
                vc = int(
                    conn.execute(
                        "SELECT COUNT(*) FROM rag_visual_assets WHERE doc_id = ? AND profile_id = ?",
                        (doc_id, profile_id),
                    ).fetchone()[0]
                )
                return MultimodalIngestionResult(
                    doc_id=doc_id,
                    source_path=rel_path,
                    title=str(existing["title"]),
                    file_type=ext.lstrip("."),
                    status="unchanged",
                    visual_assets_indexed=vc,
                )

        was_update = existing is not None
        now = _utc_now_iso()
        warnings_mv: list[str] = []

        # --- Path B: Standalone Image (C2) ---
        if ext in IMAGE_EXTENSIONS:
            if progress_callback:
                progress_callback(f"Menganalisis gambar {resolved.name} dengan Qwen Vision...")
            with Image.open(resolved) as im:
                img_w, img_h = im.size
            fallback_desc = f"Gambar lokal {default_title} ({resolved.name}, {img_w}x{img_h})."
            desc, w_note = (
                self._describe_visual_safe(
                    resolved,
                    prompt=DEFAULT_GROUNDED_IMAGE_PROMPT,
                    fallback_description=fallback_desc,
                    cancel_event=cancel_event,
                )
                if enable_visual_analysis
                else (fallback_desc, "visual_analysis_disabled")
            )
            if w_note:
                warnings_mv.append(w_note)

            self._clear_visual_assets_for_doc(doc_id=doc_id, profile_id=profile_id)
            with self._store._transaction() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rag_documents (
                        doc_id, profile_id, source_path, title, file_type,
                        content_sha256, file_mtime, byte_size, chunk_count,
                        status, indexed_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'active', ?, ?)
                    """,
                    (
                        doc_id,
                        profile_id,
                        rel_path,
                        default_title,
                        ext.lstrip("."),
                        content_sha,
                        float(stat.st_mtime),
                        int(stat.st_size),
                        now,
                        now,
                    ),
                )

            vis_count, vis_vecs, emb_warn = self._persist_visual_assets(
                doc_id=doc_id,
                profile_id=profile_id,
                assets=[
                    {
                        "asset_id": f"{doc_id}:img00",
                        "asset_type": "image",
                        "source_path": rel_path,
                        "title": default_title,
                        "page_number": None,
                        "timestamp_sec": None,
                        "frame_path": str(resolved),  # Retain real path for direct Qwen Vision re-inspection!
                        "description": desc,
                        "content_sha256": content_sha,
                        "metadata": {"width": img_w, "height": img_h, "original_file": resolved.name},
                    }
                ],
            )
            if emb_warn:
                warnings_mv.append(emb_warn)

            return MultimodalIngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=default_title,
                file_type=ext.lstrip("."),
                status="updated" if was_update else "indexed",
                visual_assets_indexed=vis_count,
                vectors_indexed=vis_vecs,
                warning="; ".join(warnings_mv) or None,
            )

        # --- Path C: Local Video (C4 — Visual Frames ONLY, NO Audio/STT!) ---
        if ext in VIDEO_EXTENSIONS:
            doc_asset_dir = self._assets_root / doc_id
            if doc_asset_dir.exists():
                shutil.rmtree(doc_asset_dir, ignore_errors=True)
            if progress_callback:
                progress_callback(f"Mengekstrak frame visual dari video {resolved.name}...")
            try:
                sampled_frames, video_meta = extract_video_frames_adaptive(
                    resolved,
                    doc_asset_dir,
                    max_frames=self._max_video_frames,
                )
            except Exception as exc:
                return MultimodalIngestionResult(
                    doc_id=doc_id,
                    source_path=rel_path,
                    title=default_title,
                    file_type=ext.lstrip("."),
                    status="error",
                    error=f"Gagal mengekstrak frame video ({type(exc).__name__}): {exc}",
                )

            frame_assets: list[dict[str, Any]] = []
            for fr in sampled_frames:
                if cancel_event is not None and cancel_event.is_set():
                    break
                if progress_callback:
                    progress_callback(
                        f"Menganalisis frame {fr.frame_index + 1}/{len(sampled_frames)} ({fr.timestamp_label}) dari {resolved.name}..."
                    )
                fallback_desc = (
                    f"Frame visual video {default_title} pada waktu {fr.timestamp_label} "
                    "(hanya analisis visual; audio tidak dianalisis)."
                )
                desc, w_note = (
                    self._describe_visual_safe(
                        fr.frame_path,
                        prompt=DEFAULT_VIDEO_FRAME_PROMPT,
                        fallback_description=fallback_desc,
                        cancel_event=cancel_event,
                        max_edge=768,
                    )
                    if enable_visual_analysis
                    else (fallback_desc, "visual_analysis_disabled")
                )
                if w_note:
                    warnings_mv.append(f"frame_{fr.frame_index}:{w_note}")
                frame_assets.append(
                    {
                        "asset_id": f"{doc_id}:vf{fr.frame_index:02d}",
                        "asset_type": "video_frame",
                        "source_path": rel_path,
                        "title": f"{default_title} [{fr.timestamp_label}]",
                        "page_number": None,
                        "timestamp_sec": fr.timestamp_sec,
                        "frame_path": str(fr.frame_path),
                        "description": f"[{fr.timestamp_label}] {desc}",
                        "content_sha256": _sha256_text(f"{fr.timestamp_sec}:{desc}"),
                        "metadata": {
                            "timestamp_label": fr.timestamp_label,
                            "scene_diff_score": fr.scene_diff_score,
                            "audio_analyzed": False,
                            "visual_only": True,
                            "duration_sec": video_meta.get("duration_sec", 0.0),
                        },
                    }
                )

            self._clear_visual_assets_for_doc(doc_id=doc_id, profile_id=profile_id)
            with self._store._transaction() as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO rag_documents (
                        doc_id, profile_id, source_path, title, file_type,
                        content_sha256, file_mtime, byte_size, chunk_count,
                        status, indexed_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, 'active', ?, ?)
                    """,
                    (
                        doc_id,
                        profile_id,
                        rel_path,
                        default_title,
                        ext.lstrip("."),
                        content_sha,
                        float(stat.st_mtime),
                        int(stat.st_size),
                        now,
                        now,
                    ),
                )

            vis_count, vis_vecs, emb_warn = self._persist_visual_assets(
                doc_id=doc_id, profile_id=profile_id, assets=frame_assets
            )
            if emb_warn:
                warnings_mv.append(emb_warn)

            return MultimodalIngestionResult(
                doc_id=doc_id,
                source_path=rel_path,
                title=default_title,
                file_type=ext.lstrip("."),
                status="updated" if was_update else "indexed",
                visual_assets_indexed=vis_count,
                vectors_indexed=vis_vecs,
                warning="; ".join(warnings_mv) or None,
            )

        return MultimodalIngestionResult(
            doc_id=doc_id,
            source_path=rel_path,
            title=default_title,
            file_type=ext.lstrip("."),
            status="skipped",
            warning=f"Format tidak didukung: {ext}",
        )

    def ingest_directory(
        self,
        directory: Path | str,
        *,
        profile_id: str,
        recursive: bool = True,
        force_reindex: bool = False,
        enable_visual_analysis: bool = True,
        cancel_event: Optional[threading.Event] = None,
        progress_callback: Optional[Callable[[str], None]] = None,
    ) -> list[MultimodalIngestionResult]:
        root = Path(directory).resolve()
        if not root.is_dir():
            return []
        files = sorted(root.rglob("*") if recursive else root.glob("*"))
        results: list[MultimodalIngestionResult] = []
        for f in files:
            if cancel_event is not None and cancel_event.is_set():
                break
            if f.is_file() and f.suffix.lower() in ALL_MULTIMODAL_EXTENSIONS:
                results.append(
                    self.ingest_file(
                        f,
                        profile_id=profile_id,
                        force_reindex=force_reindex,
                        enable_visual_analysis=enable_visual_analysis,
                        cancel_event=cancel_event,
                        progress_callback=progress_callback,
                    )
                )
        return results

    def delete_document(self, *, doc_id: str, profile_id: str) -> bool:
        """Delete a document/media item, all chunks, visual assets, FTS5, vectors, and cached frames."""
        self._clear_visual_assets_for_doc(doc_id=doc_id, profile_id=profile_id)
        doc_asset_dir = self._assets_root / doc_id
        if doc_asset_dir.exists():
            shutil.rmtree(doc_asset_dir, ignore_errors=True)
        return self._text_ingestor.delete_document(doc_id=doc_id, profile_id=profile_id)
