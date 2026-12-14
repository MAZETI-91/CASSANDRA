"""M6.3 Local Multimodal Knowledge RAG automated tests (TXT, MD, PDF+Visual, DOCX+Image, Image, Video)."""

from __future__ import annotations

import io
import math
import shutil
from pathlib import Path
from typing import Optional, Sequence

import docx
from docx.shared import Inches
from PIL import Image, ImageDraw
import pytest

from core.vision_client import VisionAnalysisResult
from rag.multimodal_ingestor import (
    MultimodalKnowledgeIngestor,
    extract_video_frames_adaptive,
    render_pdf_visual_pages,
)
from rag.vector_store import RagIndexStore

REAL_VIDEO_FIXTURE = (
    Path(__file__).resolve().parent.parent
    / "experiments"
    / "embeddinggemma2"
    / "datasets"
    / "video"
    / "vid_keyboard_typing.mp4"
)


class _MultimodalStubEmbedder:
    model_id = "stub-embeddinggemma-300m-q8"
    dims = 8

    _AXES: tuple[tuple[str, ...], ...] = (
        ("topologi", "jaringan", "router", "switch", "firewall", "vlan", "server"),
        ("arsitektur", "rag", "embedding", "vector", "sqlite", "qwen"),
        ("mengetik", "keyboard", "laptop", "tangan", "komputer", "kode"),
        ("halaman", "diagram", "bagan", "skema", "gambar"),
        ("docx", "laporan", "tabel", "metrik", "evaluasi"),
        ("markdown", "catatan", "panduan", "kebijakan"),
        ("video", "frame", "detik", "cuplikan"),
        ("keamanan", "privasi", "lokal", "offline"),
    )

    @property
    def dimensions(self) -> int:
        return self.dims

    @property
    def is_loaded(self) -> bool:
        return True

    def _vec(self, text: str) -> list[float]:
        low = (text or "").lower()
        v = [0.02] * self.dims
        for idx, kws in enumerate(self._AXES):
            for kw in kws:
                if kw in low:
                    v[idx] += 1.0
        norm = math.sqrt(sum(x * x for x in v)) or 1.0
        return [round(x / norm, 6) for x in v]

    def embed_queries(self, queries: Sequence[str], *, task: str = "") -> list[list[float]]:
        _ = task
        return [self._vec(q) for q in queries]

    def embed_documents(
        self, texts: Sequence[str], *, titles: Optional[Sequence[Optional[str]]] = None
    ) -> list[list[float]]:
        out = []
        for i, t in enumerate(texts):
            hd = titles[i] if titles and i < len(titles) and titles[i] else ""
            out.append(self._vec(f"{hd} {t}"))
        return out

    def unload(self) -> None:
        return None

    def diagnostics(self) -> dict[str, object]:
        return {"model_id": self.model_id}


class _StubQwenVision:
    """Stub QwenVisionService returning deterministic grounded descriptions based on real image file."""

    is_vision_configured = True
    is_vision_active = True

    def __init__(self) -> None:
        self.calls: list[str] = []

    def analyze_image(
        self,
        image_source: Path | str,
        prompt: Optional[str] = None,
        *,
        max_edge: Optional[int] = None,
        max_new_tokens: Optional[int] = None,
        priority: str = "background",
        cancel_event: object = None,
    ) -> VisionAnalysisResult:
        _ = (prompt, max_edge, max_new_tokens, priority, cancel_event)
        p = Path(image_source)
        assert p.is_file(), f"Vision received missing image path: {p}"
        with Image.open(p) as im:
            w, h = im.size
        name = p.name.lower()
        self.calls.append(name)
        if "pdf_page_005" in name:
            desc = (
                "Diagram topologi jaringan lokal pada halaman 5: menampilkan Firewall Utama "
                "yang terhubung ke Core Switch, lalu bercabang ke VLAN Server, VLAN Lab, dan Router Kampus."
            )
        elif "docx_image" in name:
            desc = (
                "Bagan arsitektur RAG lokal menunjukkan jalur dokumen PDF/DOCX masuk ke "
                "EmbeddingGemma-300M dan disimpan pada sqlite-vec."
            )
        elif "frame_" in name:
            desc = (
                "Frame video memperlihatkan dua tangan seseorang sedang mengetik kode program "
                "pada keyboard laptop di atas meja kerja."
            )
        else:
            desc = (
                "Gambar diagram topologi jaringan komputer dengan router, switch, dan server lokal."
            )
        return VisionAnalysisResult(
            description=desc,
            source_path=str(p),
            image_sha256="stubsha",
            image_width=w,
            image_height=h,
            prompt_tokens=200,
            generated_tokens=40,
            latency_ms=12.0,
            peak_vram_mb=3695.0,
            model_id="qwen35-4b-q4-k-m",
        )


def _create_topology_diagram_image(path: Path) -> None:
    img = Image.new("RGB", (640, 400), (248, 250, 252))
    draw = ImageDraw.Draw(img)
    draw.rectangle([220, 20, 420, 80], outline=(30, 64, 175), width=3, fill=(219, 234, 254))
    draw.text((255, 42), "FIREWALL UTAMA", fill=(15, 23, 42))
    draw.rectangle([220, 150, 420, 210], outline=(15, 118, 110), width=3, fill=(204, 251, 241))
    draw.text((265, 172), "CORE SWITCH", fill=(15, 23, 42))
    draw.line([320, 80, 320, 150], fill=(51, 65, 85), width=3)
    draw.rectangle([50, 290, 230, 350], outline=(109, 40, 217), width=3, fill=(237, 233, 254))
    draw.text((90, 312), "VLAN SERVER", fill=(15, 23, 42))
    draw.rectangle([410, 290, 590, 350], outline=(180, 83, 9), width=3, fill=(254, 243, 199))
    draw.text((455, 312), "ROUTER KAMPUS", fill=(15, 23, 42))
    draw.line([280, 210, 140, 290], fill=(51, 65, 85), width=3)
    draw.line([360, 210, 500, 290], fill=(51, 65, 85), width=3)
    img.save(path, format="PNG")


def _create_five_page_pdf_with_page5_diagram(pdf_path: Path, diagram_img_path: Path) -> None:
    """Create a real 5-page PDF with text pages 1-4 and an embedded visual diagram on page 5."""
    # Render 4 clean text pages + 1 real diagram page using Pillow -> multi-page PDF,
    # OR build true text PDF via pypdf + page 5 image PDF merged!
    from pypdf import PdfReader, PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    writer = PdfWriter()
    page_texts = [
        "Halaman 1: Pendahuluan Panduan Infrastruktur Jaringan Lokal CASSANDRA.",
        "Halaman 2: Kebijakan Privasi dan Isolasi Data Lokal Tanpa Cloud.",
        "Halaman 3: Standar Enkripsi DPAPI Windows dan Audit Database SQLite.",
        "Halaman 4: Prosedur Pemeliharaan Server Lokal dan Backup Harian.",
    ]
    for txt in page_texts:
        page = writer.add_blank_page(width=612, height=792)
        font_dict = DictionaryObject(
            {
                NameObject("/Type"): NameObject("/Font"),
                NameObject("/Subtype"): NameObject("/Type1"),
                NameObject("/BaseFont"): NameObject("/Helvetica"),
            }
        )
        font_ref = writer._add_object(font_dict)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
        stream = DecodedStreamObject()
        safe_txt = txt.replace("(", "[").replace(")", "]")
        stream.set_data(f"BT /F1 14 Tf 50 720 Td ({safe_txt}) Tj ET".encode("latin-1"))
        page[NameObject("/Contents")] = writer._add_object(stream)

    # Page 5: real diagram image saved as single-page PDF and appended to page 5
    img_pdf_buf = io.BytesIO()
    with Image.open(diagram_img_path) as im:
        im.convert("RGB").save(img_pdf_buf, format="PDF", resolution=100.0)
    img_pdf_buf.seek(0)
    p5_reader = PdfReader(img_pdf_buf)
    writer.add_page(p5_reader.pages[0])

    with pdf_path.open("wb") as f:
        writer.write(f)


def test_m63_pdf_page5_diagram_docx_image_and_standalone_image(tmp_path: Path) -> None:
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir(parents=True)
    assets_dir = tmp_path / "rag_assets"
    store = RagIndexStore(tmp_path / "rag_index.db", backend_mode="auto")
    embedder = _MultimodalStubEmbedder()
    vision = _StubQwenVision()

    ingestor = MultimodalKnowledgeIngestor(
        store,
        embedding_backend=embedder,
        vision_service=vision,  # type: ignore[arg-type]
        knowledge_root=knowledge_dir,
        assets_cache_root=assets_dir,
    )

    # 1. Standalone image
    diag_path = knowledge_dir / "topologi_jaringan.png"
    _create_topology_diagram_image(diag_path)
    img_res = ingestor.ingest_file(diag_path, profile_id="user_aris")
    assert img_res.status == "indexed"
    assert img_res.visual_assets_indexed == 1
    assert img_res.vectors_indexed == 1

    # 2. Multi-page PDF with page-5 diagram
    pdf_path = knowledge_dir / "panduan_jaringan.pdf"
    _create_five_page_pdf_with_page5_diagram(pdf_path, diag_path)
    pdf_res = ingestor.ingest_file(pdf_path, profile_id="user_aris")
    assert pdf_res.status == "indexed"
    assert pdf_res.chunks_indexed >= 4
    assert pdf_res.visual_assets_indexed >= 1

    # Verify exact page-5 visual lookup returns rendered page 5 with real cached JPEG
    p5_hits = store.search_local_knowledge_hybrid(
        query="Jelaskan diagram di halaman 5",
        profile_id="user_aris",
        embedding_backend=embedder,
        page_number=5,
        top_k=4,
    )
    assert any(h.source_type == "visual_asset" and h.page_number == 5 for h in p5_hits)
    p5_vis = next(h for h in p5_hits if h.source_type == "visual_asset" and h.page_number == 5)
    assert p5_vis.frame_path and Path(p5_vis.frame_path).is_file()
    assert "Firewall Utama" in p5_vis.text

    # 3. DOCX with text, table, AND embedded image
    docx_path = knowledge_dir / "arsitektur_rag.docx"
    d = docx.Document()
    d.add_heading("Arsitektur RAG Lokal", level=1)
    d.add_paragraph("CASSANDRA menggunakan EmbeddingGemma-300M dan sqlite-vec.")
    tbl = d.add_table(rows=2, cols=2)
    tbl.cell(0, 0).text = "Komponen"
    tbl.cell(0, 1).text = "Peran"
    tbl.cell(1, 0).text = "Qwen3.5-4B"
    tbl.cell(1, 1).text = "Chat & Vision"
    d.add_picture(str(diag_path), width=Inches(3.0))
    d.save(str(docx_path))

    docx_res = ingestor.ingest_file(docx_path, profile_id="user_aris")
    assert docx_res.status == "indexed"
    assert docx_res.chunks_indexed >= 1
    assert docx_res.visual_assets_indexed == 1

    # Hybrid visual search finds topology images across PDF & standalone image
    vis_hits = store.search_local_knowledge_hybrid(
        query="Cari gambar tentang topologi jaringan dalam dokumenku",
        profile_id="user_aris",
        embedding_backend=embedder,
        include_chunks=False,
        include_visuals=True,
        top_k=5,
    )
    assert len(vis_hits) >= 2
    assert all(h.source_type == "visual_asset" for h in vis_hits)
    assert any("topologi" in h.text.lower() for h in vis_hits)

    # Change detection skips unchanged file on second ingest
    unchanged_res = ingestor.ingest_file(pdf_path, profile_id="user_aris")
    assert unchanged_res.status == "unchanged"

    # Cascade delete removes document, chunks, visual assets, vectors, and rendered files
    assert ingestor.delete_document(doc_id=pdf_res.doc_id, profile_id="user_aris") is True
    assert not (assets_dir / pdf_res.doc_id).exists()
    assert store.get_visual_assets(profile_id="user_aris", doc_id=pdf_res.doc_id) == []


def test_m63_video_adaptive_frame_extraction_and_timestamp_retrieval(tmp_path: Path) -> None:
    if not REAL_VIDEO_FIXTURE.is_file():
        pytest.skip("Real video fixture not found.")

    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir(parents=True)
    assets_dir = tmp_path / "rag_assets"
    vid_copy = knowledge_dir / "demo_mengetik.mp4"
    shutil.copy2(REAL_VIDEO_FIXTURE, vid_copy)

    store = RagIndexStore(tmp_path / "rag_index.db", backend_mode="auto")
    embedder = _MultimodalStubEmbedder()
    vision = _StubQwenVision()
    ingestor = MultimodalKnowledgeIngestor(
        store,
        embedding_backend=embedder,
        vision_service=vision,  # type: ignore[arg-type]
        knowledge_root=knowledge_dir,
        assets_cache_root=assets_dir,
        max_video_frames=6,
    )

    res = ingestor.ingest_file(vid_copy, profile_id="user_aris")
    assert res.status == "indexed"
    assert res.visual_assets_indexed >= 1
    assert res.vectors_indexed == res.visual_assets_indexed

    # Verify visual-only invariant (Voice Gate: audio NEVER analyzed!)
    frames = store.get_visual_assets(profile_id="user_aris", doc_id=res.doc_id, asset_types=("video_frame",))
    assert len(frames) >= 1
    for fr in frames:
        assert fr.timestamp_sec is not None
        assert Path(fr.frame_path).is_file()
        assert fr.metadata.get("audio_analyzed") is False
        assert fr.metadata.get("visual_only") is True

    # Query video moment via hybrid retrieval
    hits = store.search_local_knowledge_hybrid(
        query="Di bagian mana video memperlihatkan seseorang sedang mengetik?",
        profile_id="user_aris",
        embedding_backend=embedder,
        include_chunks=False,
        include_visuals=True,
        asset_types=("video_frame",),
        top_k=3,
    )
    assert len(hits) >= 1
    top = hits[0]
    assert top.asset_type == "video_frame"
    assert top.timestamp_sec is not None
    assert "mengetik" in top.text.lower()
    assert Path(top.frame_path or "").is_file()


def test_m63_rejects_files_outside_knowledge_root(tmp_path: Path) -> None:
    knowledge_dir = tmp_path / "knowledge"
    knowledge_dir.mkdir(parents=True)
    outside = tmp_path / "secret.txt"
    outside.write_text("rahasia di luar folder knowledge", encoding="utf-8")

    store = RagIndexStore(tmp_path / "rag_index.db", backend_mode="auto")
    ingestor = MultimodalKnowledgeIngestor(
        store,
        knowledge_root=knowledge_dir,
        assets_cache_root=tmp_path / "assets",
        enforce_root_boundary=True,
    )
    res = ingestor.ingest_file(outside, profile_id="user_aris")
    assert res.status == "skipped"
    assert store.stats(profile_id="user_aris")["documents"] == 0
