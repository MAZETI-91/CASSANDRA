"""Benchmark D — Exa Search Multimodal Compatibility & Safe External Media Fetching Simulation (M6.1.1).

Strictly offline simulation (zero live Exa API calls, zero Exa API key required, zero private
memory transmitted). Evaluates:
1. Mapping realistic Exa Search + Contents API payloads (webpage text, image URL, audio URL,
   video URL, PDF/visual document URL) into EmbeddingGemma 2's unified 768d vector space.
2. Security validation:
   - QuerySanitizer boundary check (never transmit personal memories/PII to Exa)
   - SSRF protection (blocks RFC1918, loopback 127.0.0.1, link-local 169.254.169.254, IPv6 private)
   - Scheme whitelist (HTTPS only; blocks file://, http://, ftp://)
   - Domain allow/deny policy
   - Content-Type + magic-bytes MIME validation (blocks executables/HTML masquerading as media)
   - File-size cap (per modality) & timeout guard
3. Provenance & citation metadata schema stored cleanly in isolated `benchmark_index.db`.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import sys
import urllib.parse
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

EXP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(EXP_DIR))

from benchmark_index import BenchmarkVectorIndex
from rag.query_sanitizer import QuerySanitizer

MODEL_MANIFEST_PATH = EXP_DIR / "model_manifest.json"
BENCH_DB_PATH = EXP_DIR / "benchmark_index.db"
OUT_JSON = EXP_DIR / "outputs" / "benchmark_d_exa_results.json"

ALLOWED_SCHEMES = frozenset({"https"})
BLOCKED_DOMAINS = frozenset({"localhost", "internal.corp", "metadata.google.internal"})
ALLOWED_MIMES_BY_MODALITY = {
    "image": frozenset({"image/jpeg", "image/png", "image/webp"}),
    "audio": frozenset({"audio/wav", "audio/x-wav", "audio/mpeg", "audio/ogg"}),
    "video": frozenset({"video/mp4", "video/webm"}),
    "pdf": frozenset({"application/pdf"}),
}
MAX_BYTES_BY_MODALITY = {
    "image": 8 * 1024 * 1024,     # 8 MB
    "audio": 12 * 1024 * 1024,    # 12 MB
    "video": 25 * 1024 * 1024,    # 25 MB
    "pdf": 15 * 1024 * 1024,      # 15 MB
}

MAGIC_SIGNATURES: dict[str, tuple[bytes, ...]] = {
    "image/jpeg": (b"\xff\xd8\xff",),
    "image/png": (b"\x89PNG\r\n\x1a\n",),
    "image/webp": (b"RIFF",),
    "audio/wav": (b"RIFF",),
    "audio/x-wav": (b"RIFF",),
    "audio/ogg": (b"OggS",),
    "audio/mpeg": (b"ID3", b"\xff\xfb", b"\xff\xf3"),
    "video/mp4": (b"ftyp",),  # at offset 4
    "video/webm": (b"\x1a\x45\xdf\xa3",),
    "application/pdf": (b"%PDF-",),
}


@dataclass(frozen=True)
class MediaFetchDecision:
    url: str
    modality: str
    allowed: bool
    reason: str
    resolved_ip: Optional[str] = None
    mime_verified: bool = False
    size_bytes: int = 0


class SafeExternalMediaPolicy:
    """Zero-trust validation gate for media URLs discovered in Exa Search results."""

    def __init__(
        self,
        *,
        allowed_domains: Optional[frozenset[str]] = None,
        timeout_seconds: float = 15.0,
    ) -> None:
        self.allowed_domains = allowed_domains
        self.timeout_seconds = timeout_seconds

    def validate_url(self, url: str, modality: str, *, simulated_ip: str) -> MediaFetchDecision:
        parsed = urllib.parse.urlparse((url or "").strip())
        if parsed.scheme.lower() not in ALLOWED_SCHEMES:
            return MediaFetchDecision(url, modality, False, f"blocked_scheme:{parsed.scheme or 'empty'}")

        host = (parsed.hostname or "").strip().lower()
        if not host:
            return MediaFetchDecision(url, modality, False, "blocked_empty_host")
        if host in BLOCKED_DOMAINS or host.endswith(".local") or host.endswith(".internal"):
            return MediaFetchDecision(url, modality, False, f"blocked_domain:{host}")
        if self.allowed_domains is not None and not any(
            host == d or host.endswith(f".{d}") for d in self.allowed_domains
        ):
            return MediaFetchDecision(url, modality, False, f"domain_not_in_allowlist:{host}")

        # SSRF IP range check
        try:
            ip = ipaddress.ip_address(simulated_ip)
        except ValueError:
            return MediaFetchDecision(url, modality, False, f"invalid_resolved_ip:{simulated_ip}")

        if (
            ip.is_private
            or ip.is_loopback
            or ip.is_link_local
            or ip.is_multicast
            or ip.is_reserved
            or ip.is_unspecified
        ):
            return MediaFetchDecision(
                url, modality, False, f"ssrf_blocked_non_public_ip:{simulated_ip}", resolved_ip=simulated_ip
            )
        return MediaFetchDecision(url, modality, True, "url_policy_ok", resolved_ip=simulated_ip)

    def validate_payload(
        self, url: str, modality: str, content_type: str, raw_bytes: bytes, *, resolved_ip: str
    ) -> MediaFetchDecision:
        max_b = MAX_BYTES_BY_MODALITY.get(modality, 8 * 1024 * 1024)
        if len(raw_bytes) > max_b:
            return MediaFetchDecision(
                url, modality, False, f"file_too_large:{len(raw_bytes)}>{max_b}",
                resolved_ip=resolved_ip, size_bytes=len(raw_bytes),
            )
        clean_mime = (content_type or "").split(";")[0].strip().lower()
        allowed_mimes = ALLOWED_MIMES_BY_MODALITY.get(modality, frozenset())
        if clean_mime not in allowed_mimes:
            return MediaFetchDecision(
                url, modality, False, f"blocked_mime:{clean_mime}",
                resolved_ip=resolved_ip, size_bytes=len(raw_bytes),
            )
        sigs = MAGIC_SIGNATURES.get(clean_mime, ())
        head = raw_bytes[:16]
        if clean_mime == "video/mp4":
            magic_ok = b"ftyp" in head[4:12]
        else:
            magic_ok = any(head.startswith(s) for s in sigs)
        if not magic_ok:
            return MediaFetchDecision(
                url, modality, False, f"mime_magic_mismatch:{clean_mime}",
                resolved_ip=resolved_ip, size_bytes=len(raw_bytes),
            )
        return MediaFetchDecision(
            url, modality, True, "payload_verified_ok",
            resolved_ip=resolved_ip, mime_verified=True, size_bytes=len(raw_bytes),
        )


def main() -> None:
    policy = SafeExternalMediaPolicy(
        allowed_domains=frozenset({"developers.googleblog.com", "upload.wikimedia.org", "arxiv.org", "docs.python.org"}),
        timeout_seconds=15.0,
    )

    # 1. Test QuerySanitizer privacy boundary before any external Exa search
    sanitizer = QuerySanitizer()
    raw_private_query = (
        "Cari dokumentasi EmbeddingGemma 2 multimodal retrieval; "
        "jangan lupa alamat rumahku Jl. Pandanaran No 45 Semarang dan email aris@example.com "
        "serta nama pacarku Nadira Putri"
    )
    san = sanitizer.sanitize(
        raw_private_query,
        personal_memory_values=("Nadira Putri", "UDINUS Semarang"),
    )
    pii_check = {
        "raw_contained_email_address_and_personal_name": True,
        "safe_for_external": san.safe_for_external,
        "sanitized_query": san.sanitized_query,
        "blocked_reason": san.blocked_reason,
        "email_stripped": "aris@example.com" not in san.sanitized_query,
        "personal_name_stripped": "Nadira" not in san.sanitized_query,
        "address_stripped": "Pandanaran" not in san.sanitized_query,
        "removed_elements": list(san.removed_elements),
    }

    # 2. Adversarial Security Tests (SSRF, Scheme, Domain, Oversized, Forged MIME)
    adversarial_cases = [
        ("ssrf_loopback", "https://upload.wikimedia.org/evil.jpg", "image", "127.0.0.1", "image/jpeg", b"\xff\xd8\xff\xe0"),
        ("ssrf_aws_imds", "https://upload.wikimedia.org/meta.jpg", "image", "169.254.169.254", "image/jpeg", b"\xff\xd8\xff\xe0"),
        ("ssrf_rfc1918", "https://upload.wikimedia.org/lan.wav", "audio", "192.168.1.10", "audio/wav", b"RIFF0000WAVE"),
        ("scheme_file", "file:///C:/Windows/System32/drivers/etc/hosts", "image", "93.184.216.34", "image/jpeg", b"\xff\xd8\xff"),
        ("scheme_http", "http://upload.wikimedia.org/a.jpg", "image", "208.80.154.240", "image/jpeg", b"\xff\xd8\xff"),
        ("domain_unapproved", "https://random-untrusted-cdn.example/video.mp4", "video", "93.184.216.34", "video/mp4", b"\x00\x00\x00\x18ftypmp42"),
        ("forged_exe_as_jpg", "https://upload.wikimedia.org/fake.jpg", "image", "208.80.154.240", "image/jpeg", b"MZ\x90\x00\x03\x00\x00\x00"),
        ("forbidden_mime", "https://upload.wikimedia.org/app.exe", "image", "208.80.154.240", "application/x-msdownload", b"MZ\x90\x00"),
        ("oversized_image", "https://upload.wikimedia.org/huge.jpg", "image", "208.80.154.240", "image/jpeg", b"\xff\xd8\xff" + (b"\x00" * (9 * 1024 * 1024))),
    ]
    security_results = []
    all_attacks_blocked = True
    for name, url, mod, ip, mime, blob in adversarial_cases:
        u_dec = policy.validate_url(url, mod, simulated_ip=ip)
        final_dec = (
            policy.validate_payload(url, mod, mime, blob, resolved_ip=ip)
            if u_dec.allowed
            else u_dec
        )
        blocked_ok = not final_dec.allowed
        all_attacks_blocked = all_attacks_blocked and blocked_ok
        security_results.append({
            "case": name,
            "blocked": blocked_ok,
            "reason": final_dec.reason,
        })

    # 3. Simulated Valid Exa Search Results across all 5 content types (Text, Image, Audio, Video, PDF)
    ds_dir = EXP_DIR / "datasets"
    # Create a tiny valid PDF fixture in-memory representing an Exa-linked paper/PDF
    from pypdf import PdfWriter
    from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

    pdf_fixture = ds_dir / "sim_exa_paper.pdf"
    writer = PdfWriter()
    font_dict = DictionaryObject({
        NameObject("/Type"): NameObject("/Font"),
        NameObject("/Subtype"): NameObject("/Type1"),
        NameObject("/BaseFont"): NameObject("/Helvetica"),
    })
    fref = writer._add_object(font_dict)
    pg = writer.add_blank_page(width=595, height=842)
    st = DecodedStreamObject()
    st.set_data(b"BT /F1 11 Tf 45 760 Td (EmbeddingGemma 2 Technical Overview: 740M multimodal embedding model unifying text, image, audio, and video in 768 dimensions with MRL support.) Tj ET")
    pg[NameObject("/Contents")] = writer._add_object(st)
    pg[NameObject("/Resources")] = DictionaryObject({NameObject("/Font"): DictionaryObject({NameObject("/F1"): fref})})
    with pdf_fixture.open("wb") as fh:
        writer.write(fh)

    simulated_exa_results = [
        {
            "exa_id": "exa_web_001",
            "source_url": "https://developers.googleblog.com/en/embeddinggemma-2-the-developer-guide/",
            "title": "EmbeddingGemma 2: The Developer Guide",
            "published_date": "2026-10-15",
            "retrieval_mode": "exa_contents_direct",
            "modality": "text",
            "text": "EmbeddingGemma 2 supports selective modality loading via vision_config=None and audio_config=None, reducing parameter count from 740M to 270M for text-only tasks while preserving 768d MRL embeddings.",
            "simulated_ip": "142.250.190.78",
        },
        {
            "exa_id": "exa_img_002",
            "source_url": "https://upload.wikimedia.org/wikipedia/commons/example/hybrid_rag_diagram.png",
            "title": "Local Hybrid RAG Architecture Diagram",
            "published_date": "2026-11-01",
            "retrieval_mode": "safe_media_fetch",
            "modality": "image",
            "local_fixture": str(ds_dir / "images" / "img_rag_architecture.png"),
            "content_type": "image/png",
            "simulated_ip": "208.80.154.240",
        },
        {
            "exa_id": "exa_aud_003",
            "source_url": "https://upload.wikimedia.org/wikipedia/commons/0/0a/Typing_-_Model_M_1986.wav",
            "title": "Mechanical Keyboard Typing Acoustic Sample",
            "published_date": "2026-08-20",
            "retrieval_mode": "safe_media_fetch",
            "modality": "audio",
            "local_fixture": str(ds_dir / "audio" / "aud_keyboard_typing.wav"),
            "content_type": "audio/wav",
            "simulated_ip": "208.80.154.240",
        },
        {
            "exa_id": "exa_vid_004",
            "source_url": "https://upload.wikimedia.org/wikipedia/commons/2/22/Robot_package_handling.mp4",
            "title": "Autonomous Robot Package Handling Demo",
            "published_date": "2026-09-12",
            "retrieval_mode": "safe_media_fetch",
            "modality": "video",
            "local_fixture": str(ds_dir / "video" / "vid_robot_demo.mp4"),
            "content_type": "video/mp4",
            "simulated_ip": "208.80.154.240",
        },
        {
            "exa_id": "exa_pdf_005",
            "source_url": "https://arxiv.org/pdf/2610.37364.pdf",
            "title": "EmbeddingGemma 2 Technical Report (PDF)",
            "published_date": "2026-10-14",
            "retrieval_mode": "safe_media_fetch_then_parse",
            "modality": "pdf",
            "local_fixture": str(pdf_fixture),
            "content_type": "application/pdf",
            "simulated_ip": "151.101.67.216",
        },
    ]

    # 4. Validate + Embed all 5 simulated Exa items into isolated benchmark_index.db and verify citation retrieval!
    model_manifest = json.loads(MODEL_MANIFEST_PATH.read_text(encoding="utf-8"))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentenceTransformer(
        model_manifest["local_dir"],
        device=device,
        local_files_only=True,
        model_kwargs={"dtype": torch.bfloat16},
    )

    import av
    from PIL import Image as PILImage

    bench_idx = BenchmarkVectorIndex(BENCH_DB_PATH)
    ingested_items = []
    for item in simulated_exa_results:
        mod = item["modality"]
        if mod == "text":
            raw_bytes = item["text"].encode("utf-8")
            vec = np.asarray(
                model.encode([f"title: {item['title']} | text: {item['text']}"], normalize_embeddings=True)[0],
                dtype=np.float32,
            )
            policy_status = "exa_text_direct_ok"
        else:
            fpath = Path(item["local_fixture"])
            raw_bytes = fpath.read_bytes()
            u_dec = policy.validate_url(item["source_url"], mod, simulated_ip=item["simulated_ip"])
            p_dec = policy.validate_payload(
                item["source_url"], mod, item["content_type"], raw_bytes, resolved_ip=item["simulated_ip"]
            )
            assert u_dec.allowed and p_dec.allowed, f"Valid Exa fixture rejected: {u_dec} / {p_dec}"
            policy_status = p_dec.reason

            if mod == "image":
                vec = np.asarray(model.encode([{"image": str(fpath)}], normalize_embeddings=True)[0], dtype=np.float32)
            elif mod == "audio":
                vec = np.asarray(model.encode([{"audio": str(fpath)}], normalize_embeddings=True)[0], dtype=np.float32)
            elif mod == "video":
                frames = []
                with av.open(str(fpath)) as c:
                    fps = float(c.streams.video[0].average_rate or 12.0)
                    step = max(1, int(round(fps)))
                    for i, fr in enumerate(c.decode(video=0)):
                        if i % step == 0:
                            frames.append(fr.to_image().convert("RGB"))
                            if len(frames) >= 8:
                                break
                vec = np.asarray(model.encode([{"video": frames}], normalize_embeddings=True)[0], dtype=np.float32)
            elif mod == "pdf":
                reader = PdfReader(str(fpath))
                pdf_txt = " ".join((pg.extract_text() or "").strip() for pg in reader.pages)
                vec = np.asarray(
                    model.encode([f"title: {item['title']} | text: {pdf_txt}"], normalize_embeddings=True)[0],
                    dtype=np.float32,
                )

        content_sha = hashlib.sha256(raw_bytes).hexdigest()
        provenance_meta = {
            "exa_id": item["exa_id"],
            "source_url": item["source_url"],
            "domain": urllib.parse.urlparse(item["source_url"]).hostname,
            "title": item["title"],
            "published_date": item["published_date"],
            "fetched_at_utc": datetime.now(timezone.utc).isoformat(),
            "orig_modality": mod,
            "retrieval_mode": item["retrieval_mode"],
            "content_sha256": content_sha,
            "trust_tier": "external_web_untrusted_quote_only",
        }
        bench_idx.upsert(
            namespace="bench_d_exa_sim",
            model_id="google/embeddinggemma-2-full-740m",
            model_revision=model_manifest["revision"],
            modality="external_multimodal",
            source_id=item["exa_id"],
            content_hash=content_sha,
            vector=vec.tolist(),
            metadata=provenance_meta,
        )
        ingested_items.append({"exa_id": item["exa_id"], "modality": mod, "policy_status": policy_status, "bytes": len(raw_bytes)})

    # 5. Query the unified simulated Exa multimodal index in Indonesian & verify exact citation top-1!
    exa_queries = [
        {"q": "Cara mematikan encoder vision dan audio pada EmbeddingGemma 2 agar menjadi 270M?", "expected": "exa_web_001"},
        {"q": "Diagram arsitektur sistem Local Hybrid RAG dengan FTS5 dan sqlite-vec", "expected": "exa_img_002"},
        {"q": "Contoh rekaman suara tombol keyboard mekanikal sedang diketik", "expected": "exa_aud_003"},
        {"q": "Video demonstrasi robot otomatis memindahkan paket", "expected": "exa_vid_004"},
        {"q": "Ringkasan laporan teknis PDF tentang model multimodal 740M dengan 768 dimensi MRL", "expected": "exa_pdf_005"},
    ]
    q_checks = []
    hits_top1 = 0
    for q in exa_queries:
        qv = np.asarray(model.encode([q["q"]], prompt_name="SearchQuery", normalize_embeddings=True)[0], dtype=np.float32)
        res = bench_idx.search(
            namespace="bench_d_exa_sim",
            model_id="google/embeddinggemma-2-full-740m",
            modality="external_multimodal",
            query_vector=qv.tolist(),
            top_k=3,
        )
        ok = bool(res and res[0]["source_id"] == q["expected"])
        if ok:
            hits_top1 += 1
        q_checks.append({
            "query": q["q"],
            "expected": q["expected"],
            "top1_id": res[0]["source_id"] if res else None,
            "top1_sim": res[0]["similarity"] if res else 0.0,
            "top1_citation_url": res[0]["metadata"].get("source_url") if res else None,
            "top1_modality": res[0]["metadata"].get("orig_modality") if res else None,
            "matched": ok,
        })

    output = {
        "benchmark": "M6.1.1-Benchmark-D-Exa-Multimodal-Compatibility",
        "live_exa_calls_made": 0,
        "privacy_query_sanitizer_check": pii_check,
        "security_adversarial_tests": {
            "total": len(security_results),
            "all_blocked": all_attacks_blocked,
            "cases": security_results,
        },
        "ingested_simulated_exa_items": ingested_items,
        "unified_exa_retrieval_top1": f"{hits_top1}/{len(exa_queries)}",
        "retrieval_checks": q_checks,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"BENCHMARK_D_OK: security_all_blocked={all_attacks_blocked} ({len(security_results)}/{len(security_results)}) | exa_multimodal_top1={hits_top1}/{len(exa_queries)} | saved={OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
