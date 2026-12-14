"""Reproducible M6.1 Empirical Embedding Benchmark (v3 — Hard-Negative ID & Mixed ID-EN) for CASSANDRA.

Evaluates all 3 shortlisted local GGUF embedding models on identical challenging Indonesian
and mixed Indonesian-English datasets using CASSANDRA's actual signed `llama-server.exe`
in strictly CPU-only mode (`--device none -ngl 0`, `CUDA_VISIBLE_DEVICES=""`) + `sqlite-vec`:

Shortlisted models:
1. EmbeddingGemma-300M  (Q8_0, --pooling mean, task/title prompt template)
2. Qwen3-Embedding-0.6B (Q8_0, --pooling last, Instruct query prefix)
3. BGE-M3               (Q8_0, --pooling cls, raw text)

Dataset domains (100% synthetic — zero private production data):
- Personal Memory Retrieval: 25 synthetic memories with realistic hard negatives (multiple
  campuses/people/roles/routines/hardware/preferences), 20 queries across paraphrase,
  colloquial_id, hard_negative, mixed_iden, and exact.
- Local Knowledge Document Retrieval: 8 synthetic documents (2 TXT, 2 MD, 2 PDF, 2 DOCX)
  with overlapping technical & campus domains, 20 queries across the same 5 categories.

Metrics captured per model:
- GGUF size, SHA256, native dims, L2 norm check, actual llama-server output validity
- CPU worker peak RSS (MiB), system RAM before/during/after unload, GPU VRAM delta (0 MiB proof!)
- Startup + first query latency, P50 & P95 query latency (ms), batch throughput (docs/sec)
- Recall@1, Recall@3, Recall@5, MRR, NDCG@5, and average top1-vs-top2 separation margin
- Overall + Personal + Document + 5 query-kind breakdowns + FTS5 lexical baseline + MRL-512d eval
- Real-vector sqlite-vec vs numpy_fallback parity & idle auto-unload verification
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import sqlite3
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import docx
import psutil
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from rag.embedding_client import (
    EmbeddingServerConfig,
    LlamaCppEmbeddingClient,
    normalize_embedding_vector,
)
from rag.knowledge_ingestor import LocalKnowledgeIngestor
from rag.vector_store import RagIndexStore, VectorEntry, unpack_float32_vector

MANIFEST_PATH = PROJECT_ROOT / "models" / "gguf" / "embeddings" / "manifest.json"
OUT_JSON = PROJECT_ROOT / "data" / "evaluations" / "m61_embedding_benchmark_results.json"

# ---------------------------------------------------------------------------
# 25 Synthetic Personal Memories with Realistic Hard Negatives (ZERO real data)
# ---------------------------------------------------------------------------

SYNTHETIC_MEMORIES: list[dict[str, str]] = [
    # Education & multiple people (hard negatives on campus / major!)
    {
        "id": "mem_owner_univ",
        "title": "owner.education.institution",
        "text": "Pengguna utama berkuliah S1 di Universitas Dian Nuswantoro (UDINUS) Semarang.",
    },
    {
        "id": "mem_owner_major",
        "title": "owner.education.major",
        "text": "Program studi pengguna utama adalah Teknik Informatika, saat ini semester 5 peminatan sistem cerdas.",
    },
    {
        "id": "mem_partner_profile",
        "title": "person.partner.nadira",
        "text": "Pasangan pengguna bernama Nadira Putri dengan panggilan sayang Nadi, mahasiswi Kesehatan Masyarakat di UNNES.",
    },
    {
        "id": "mem_partner_volunteer",
        "title": "person.partner.activity",
        "text": "Nadira (Nadi) aktif menjadi relawan penyuluhan gizi balita di Puskesmas Gunungpati setiap akhir bulan.",
    },
    {
        "id": "mem_friend_dimas",
        "title": "person.friend.dimas",
        "text": "Sahabat dekat pengguna bernama Dimas Saputra kuliah Teknik Elektro di UNDIP dan sering jadi rekan tim lomba robotika.",
    },
    {
        "id": "mem_cousin_tania",
        "title": "person.family.tania",
        "text": "Sepupu pengguna bernama Tania Rahma berkuliah Psikologi di UGM Yogyakarta dan sedang menyusun penelitian konseling remaja.",
    },
    {
        "id": "mem_sibling_raka",
        "title": "person.family.raka",
        "text": "Kakak laki-laki pengguna bernama Raka Pratama bekerja penuh waktu sebagai arsitek jaringan dan keamanan server di Jakarta.",
    },
    # Work, internship & projects (hard negatives on roles!)
    {
        "id": "mem_owner_intern",
        "title": "owner.experience.internship",
        "text": "Pengguna mengikuti magang internal kampus di Bengkel Koding sebagai asisten mengajar dosen praktikum sekaligus mengembangkan proyek riset hibah.",
    },
    {
        "id": "mem_owner_freelance",
        "title": "owner.experience.freelance",
        "text": "Semester lalu pengguna sempat mengerjakan proyek lepas perbaikan bug tampilan dashboard inventaris UMKM lokal memakai React.",
    },
    {
        "id": "mem_owner_thesis",
        "title": "owner.goal.thesis",
        "text": "Target akademik tahun depan pengguna adalah menuntaskan proposal skripsi tentang arsitektur Agentic Hybrid RAG lokal yang efisien.",
    },
    {
        "id": "mem_owner_career",
        "title": "owner.goal.career",
        "text": "Cita-cita karier setelah lulus sarjana adalah menjadi insinyur sistem AI lokal-first yang fokus pada privasi pengguna dan performa perangkat edge.",
    },
    # Beverages, food, music (hard negatives on drinks & study habits!)
    {
        "id": "mem_hobby_coffee",
        "title": "owner.preference.coffee",
        "text": "Pengguna gemar menyeduh kopi pour-over V60 biji Gayo Aceh sambil memutar musik jazz instrumental saat begadang coding larut malam.",
    },
    {
        "id": "mem_drink_matcha",
        "title": "owner.preference.afternoon_drink",
        "text": "Saat belajar siang hari di perpustakaan kampus, pengguna lebih memilih es matcha latte rendah gula daripada kopi agar lambung tetap nyaman.",
    },
    {
        "id": "mem_food_allergy",
        "title": "owner.health.dietary",
        "text": "Pengguna menghindari makanan berbahan udang dan kerang karena pernah memicu reaksi gatal alergi ringan.",
    },
    # Sports & health (hard negatives across 3 sports + injury!)
    {
        "id": "mem_sport_jogging",
        "title": "owner.routine.jogging",
        "text": "Rutinitas kebugaran mandiri pengguna adalah lari pagi santai sejauh 5 kilometer setiap hari Sabtu di Taman Indonesia Kaya.",
    },
    {
        "id": "mem_sport_futsal",
        "title": "owner.routine.futsal",
        "text": "Setiap Rabu malam pengguna bermain futsal bersama teman-teman asisten laboratorium di lapangan indoor dekat kampus.",
    },
    {
        "id": "mem_sport_badminton",
        "title": "owner.routine.badminton",
        "text": "Saat pulang ke rumah keluarga pada hari Minggu, pengguna sesekali main bulu tangkis ganda melawan kakaknya.",
    },
    {
        "id": "mem_health_ankle",
        "title": "owner.episode.injury",
        "text": "Dua bulan lalu pergelangan kaki kanan pengguna sempat terkilir ringan waktu bermain futsal sehingga harus istirahat kompres es selama sepuluh hari.",
    },
    # Hardware & dev environment (hard negatives across 4 hardware notes!)
    {
        "id": "mem_hw_laptop",
        "title": "owner.hardware.laptop",
        "text": "Laptop utama pengguna dibekali RAM 12 GB dan GPU NVIDIA RTX 3050 6 GB VRAM sehingga pemakaian memori AI lokal wajib dijaga ketat.",
    },
    {
        "id": "mem_hw_ssd",
        "title": "owner.hardware.storage",
        "text": "Pengguna menyimpan arsip dataset eksperimen besar dan salinan bobot model lama di SSD eksternal NVMe 1 TB terenkripsi.",
    },
    {
        "id": "mem_hw_keyboard",
        "title": "owner.hardware.peripheral",
        "text": "Untuk mengetik kode malam hari tanpa mengganggu penghuni kos, pengguna memakai keyboard mekanikal switch tactile senyap.",
    },
    {
        "id": "mem_hw_linux",
        "title": "owner.hardware.os_lab",
        "text": "Selain Windows 11 untuk pengembangan utama, pengguna menyiapkan partisi Ubuntu dual-boot khusus untuk simulasi jaringan Docker.",
    },
    # Communication preferences & schedule (hard negatives on style!)
    {
        "id": "mem_pref_listen",
        "title": "owner.preference.communication_empathy",
        "text": "Saat sedang curhat masalah pribadi, pengguna ingin asisten mendengarkan terlebih dulu dengan gaya santai aku-kamu sebelum terburu-buru memberi saran.",
    },
    {
        "id": "mem_pref_concise",
        "title": "owner.preference.response_length",
        "text": "Untuk pertanyaan faktual sederhana atau sapaan ringan, pengguna lebih suka jawaban singkat satu sampai dua kalimat tanpa basa-basi panjang.",
    },
    {
        "id": "mem_schedule_focus",
        "title": "owner.routine.deep_work",
        "text": "Jam fokus produktif utama pengguna untuk membaca jurnal dan menulis kode adalah malam hari pukul 20.00 sampai 23.30 WIB.",
    },
]

PERSONAL_QUERIES: list[dict[str, Any]] = [
    # Paraphrase (4)
    {"q": "Kegiatan di luar jadwal perkuliahan reguler yang dilakukan pengguna di lingkungan kampus?", "expected": "mem_owner_intern", "kind": "paraphrase"},
    {"q": "Mengapa aplikasi kecerdasan buatan di perangkat pengguna tidak boleh boros ruang memori?", "expected": "mem_hw_laptop", "kind": "paraphrase"},
    {"q": "Makanan laut apa yang tidak boleh dikonsumsi pengguna demi alasan kesehatan?", "expected": "mem_food_allergy", "kind": "paraphrase"},
    {"q": "Kapan rentang waktu paling tenang dan produktif pengguna untuk riset dan pemrograman?", "expected": "mem_schedule_focus", "kind": "paraphrase"},
    # Colloquial Indonesian / slang (4)
    {"q": "Pacar pengguna yang anak kesmas siapa sih nama panggilannya?", "expected": "mem_partner_profile", "kind": "colloquial_id"},
    {"q": "Minuman andalan pas begadang ngoding biar melek apa ya?", "expected": "mem_hobby_coffee", "kind": "colloquial_id"},
    {"q": "Dulu kaki pengguna pernah cedera keseleo gara-gara apa?", "expected": "mem_health_ankle", "kind": "colloquial_id"},
    {"q": "Biar nggak berisik di kosan pas ngetik tengah malam, pengguna pakai alat apa?", "expected": "mem_hw_keyboard", "kind": "colloquial_id"},
    # Hard negative disambiguation (5)
    {"q": "Di kampus mana sepupu pengguna kuliah mengambil bidang psikologi?", "expected": "mem_cousin_tania", "kind": "hard_negative"},
    {"q": "Siapa teman dekat yang kuliah di UNDIP dan bareng ikut kompetisi robot?", "expected": "mem_friend_dimas", "kind": "hard_negative"},
    {"q": "Minuman non-kopi pilihan pengguna waktu belajar siang di perpus biar perut aman?", "expected": "mem_drink_matcha", "kind": "hard_negative"},
    {"q": "Olahraga lari pagi sendirian akhir pekan biasanya di lokasi mana?", "expected": "mem_sport_jogging", "kind": "hard_negative"},
    {"q": "Anggota keluarga yang sudah berkarier tetap di bidang jaringan komputer di ibu kota?", "expected": "mem_sibling_raka", "kind": "hard_negative"},
    # Mixed Indonesian-English (4)
    {"q": "User preference listen first before giving advice in casual Indonesian", "expected": "mem_pref_listen", "kind": "mixed_iden"},
    {"q": "Preferensi short concise response untuk pertanyaan faktual sederhana tanpa panjang lebar", "expected": "mem_pref_concise", "kind": "mixed_iden"},
    {"q": "Where are large archived model weights and experiment datasets stored externally?", "expected": "mem_hw_ssd", "kind": "mixed_iden"},
    {"q": "Post-graduation career ambition in local-first privacy AI engineering", "expected": "mem_owner_career", "kind": "mixed_iden"},
    # Exact-term (3)
    {"q": "Bengkel Koding proyek riset hibah asisten mengajar", "expected": "mem_owner_intern", "kind": "exact"},
    {"q": "Puskesmas Gunungpati penyuluhan gizi balita Nadira", "expected": "mem_partner_volunteer", "kind": "exact"},
    {"q": "Universitas Dian Nuswantoro UDINUS Semarang", "expected": "mem_owner_univ", "kind": "exact"},
]

# ---------------------------------------------------------------------------
# 20 Hard Local Knowledge Document Queries over 8 Overlapping TXT/MD/PDF/DOCX
# ---------------------------------------------------------------------------

DOCUMENT_QUERIES: list[dict[str, Any]] = [
    # Paraphrase (4)
    {"q": "Bagaimana mekanisme menyatukan peringkat pencarian kata kunci dan kemiripan makna semantik?", "expected_file": "desain_hybrid_rag.md", "kind": "paraphrase"},
    {"q": "Mengapa kunci rahasia layanan pihak ketiga tidak boleh ditulis langsung dalam teks biasa?", "expected_file": "keamanan_privasi.txt", "kind": "paraphrase"},
    {"q": "Bagaimana strategi memecah naskah panjang menjadi potongan teks beririsan tanpa merusak struktur bab?", "expected_file": "strategi_chunking_index.md", "kind": "paraphrase"},
    {"q": "Prosedur pemeriksaan keutuhan berkas basis data lokal sebelum pembaruan skema dilakukan?", "expected_file": "panduan_backup_sqlite.txt", "kind": "paraphrase"},
    # Colloquial Indonesian (4)
    {"q": "Biar laptop RAM 12 GB nggak jebol OOM pas jalanin embedding, triknya gimana?", "expected_file": "proposal_skripsi.pdf", "kind": "colloquial_id"},
    {"q": "Cara nilai kualitas jawaban model secara objektif tanpa tahu mana model A atau B?", "expected_file": "evaluasi_model_lokal.pdf", "kind": "colloquial_id"},
    {"q": "Minggu ke berapa mahasiswa praktikum wajib demo aplikasi di depan asisten?", "expected_file": "catatan_rapat_lab.docx", "kind": "colloquial_id"},
    {"q": "Syarat sebelum boleh gabungin kode pull request di proyek hibah kampus apa aja?", "expected_file": "panduan_magang_hibah.docx", "kind": "colloquial_id"},
    # Hard negative disambiguation across overlapping docs! (5)
    {"q": "Aturan agar menghapus basis data vektor turunan tidak pernah menghilangkan memori inti pengguna?", "expected_file": "strategi_chunking_index.md", "kind": "hard_negative"},
    {"q": "Langkah pencadangan snapshot atomik dan WAL checkpoint pada database SQLite?", "expected_file": "panduan_backup_sqlite.txt", "kind": "hard_negative"},
    {"q": "Metrik kebocoran atribusi antarsubjek serta kecepatan generasi token per detik saat evaluasi model?", "expected_file": "evaluasi_model_lokal.pdf", "kind": "hard_negative"},
    {"q": "Alur pencairan anggaran riset kampus dan kewajiban pengisian logbook bulanan tim hibah?", "expected_file": "panduan_magang_hibah.docx", "kind": "hard_negative"},
    {"q": "Tanggung jawab asisten lab merekap rubrik mingguan dan mengecek kebersihan repositori praktikan?", "expected_file": "catatan_rapat_lab.docx", "kind": "hard_negative"},
    # Mixed Indonesian-English (4)
    {"q": "How does lazy unloading prevent out-of-memory crashes on 12 GB RAM with RTX 3050?", "expected_file": "proposal_skripsi.pdf", "kind": "mixed_iden"},
    {"q": "What mechanism strips private memories and person names before external web search?", "expected_file": "keamanan_privasi.txt", "kind": "mixed_iden"},
    {"q": "Incremental SHA256 change detection and rebuildable derived vector index separation", "expected_file": "strategi_chunking_index.md", "kind": "mixed_iden"},
    {"q": "Blinded human evaluation protocol for measuring P50 P95 latency and cross-subject leakage", "expected_file": "evaluasi_model_lokal.pdf", "kind": "mixed_iden"},
    # Exact-term (3)
    {"q": "Reciprocal Rank Fusion RRF k=60 SQLite FTS5 Rust PyO3", "expected_file": "desain_hybrid_rag.md", "kind": "exact"},
    {"q": "Windows DPAPI CryptProtectData QuerySanitizer Exa opt-in", "expected_file": "keamanan_privasi.txt", "kind": "exact"},
    {"q": "PRAGMA wal_checkpoint TRUNCATE PRAGMA integrity_check", "expected_file": "panduan_backup_sqlite.txt", "kind": "exact"},
]


def _create_pdf(path: Path, pages: Sequence[str]) -> None:
    writer = PdfWriter()
    font_dict = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    font_ref = writer._add_object(font_dict)
    for text in pages:
        page = writer.add_blank_page(width=595, height=842)
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = DecodedStreamObject()
        stream.set_data(f"BT /F1 11 Tf 45 760 Td ({escaped}) Tj ET".encode("latin-1", errors="replace"))
        page[NameObject("/Contents")] = writer._add_object(stream)
        page[NameObject("/Resources")] = DictionaryObject(
            {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font_ref})}
        )
    with path.open("wb") as f:
        writer.write(f)


def _create_docx(path: Path, title: str, sections: Sequence[tuple[str, str]]) -> None:
    d = docx.Document()
    d.core_properties.title = title
    d.add_heading(title, level=1)
    for h, b in sections:
        d.add_heading(h, level=2)
        d.add_paragraph(b)
    d.save(str(path))


def _build_synthetic_knowledge_dir(root: Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    # 1. MD #1: Hybrid RAG Fusion
    (root / "desain_hybrid_rag.md").write_text(
        "# Desain Arsitektur Hybrid RAG Lokal\n\n"
        "## Penggabungan Sinyal Retrieval\n"
        "Sistem menggabungkan SQLite FTS5 untuk kecocokan kata tepat, skor leksikal Rust/PyO3, "
        "dan pencarian vektor semantik menggunakan Reciprocal Rank Fusion (RRF) dengan konstanta k=60. "
        "Pendekatan ini menstabilkan perbedaan skala antara BM25 dan cosine similarity tanpa pelatihan tambahan.\n\n"
        "## Isolasi Kepemilikan\n"
        "Setiap vektor dipartisi berdasarkan profile_id dan domain agar data pengguna berbeda tidak pernah bercampur.\n",
        encoding="utf-8",
    )
    # 2. MD #2: Chunking & Derived Index Separation (hard negative with MD #1!)
    (root / "strategi_chunking_index.md").write_text(
        "# Strategi Chunking dan Pemisahan Indeks Vektor\n\n"
        "## Pemecahan Struktur Dokumen\n"
        "Naskah panjang dipecah secara structure-aware mengikuti batas heading dan paragraf menjadi potongan 300-400 token "
        "dengan overlap 15 persen agar konteks kalimat di perbatasan tidak terputus.\n\n"
        "## Indeks Turunan Rebuildable & Deteksi Perubahan\n"
        "Setiap dokumen diberi sidik jari SHA256 agar re-indexing inkremental melewati file yang belum berubah. "
        "Seluruh vektor dan chunk disimpan di rag_index.db terpisah sehingga menghapus atau membangun ulang indeks vektor "
        "tidak pernah menyentuh ataupun menghapus memori personal kanonik di cassandra.db.\n",
        encoding="utf-8",
    )
    # 3. TXT #1: Security & Privacy
    (root / "keamanan_privasi.txt").write_text(
        "Kebijakan Keamanan & Privasi Pencarian Eksternal:\n"
        "API key layanan eksternal seperti Exa wajib dienkripsi di lokal memakai Windows DPAPI (CryptProtectData) "
        "dan dilarang keras disimpan dalam bentuk plaintext di source code atau konfigurasi Git. "
        "Pencarian web eksternal nonaktif secara default dan hanya boleh jalan sesudah opt-in eksplisit pemilik perangkat.\n"
        "Sebelum query dikirim ke mesin pencari publik, QuerySanitizer wajib menghapus seluruh nama orang, "
        "memori pribadi, alamat rumah, informasi kesehatan, serta riwayat percakapan privat pengguna.\n",
        encoding="utf-8",
    )
    # 4. TXT #2: SQLite Backup & Integrity (hard negative with MD #2 & TXT #1!)
    (root / "panduan_backup_sqlite.txt").write_text(
        "Panduan Pencadangan dan Integritas Database SQLite:\n"
        "Sebelum melakukan migrasi skema database lokal, jalankan PRAGMA wal_checkpoint(TRUNCATE) agar seluruh transaksi "
        "di berkas WAL tertulis rapi ke berkas database utama, lalu buat salinan snapshot atomik memakai SQLite Backup API.\n"
        "Verifikasi kesehatan berkas database wajib dilakukan menggunakan PRAGMA integrity_check yang harus menghasilkan 'ok'. "
        "Jangan pernah mereset data personal saat pembaruan aplikasi berlangsung.\n",
        encoding="utf-8",
    )
    # 5. PDF #1: Hardware Constraints & Lazy Unload
    _create_pdf(
        root / "proposal_skripsi.pdf",
        [
            "Proposal Skripsi: Optimasi Local Hybrid RAG pada Laptop RAM 12 GB dan GPU RTX 3050 6GB VRAM dengan kuantisasi Q4_K_M untuk model percakapan utama.",
            "Strategi Pengelolaan Memori: Worker embedding berjalan khusus di CPU (--device none -ngl 0) dengan lazy loading, penjaga RAM minimum, dan auto-unload otomatis saat idle untuk mencegah OOM crash.",
        ],
    )
    # 6. PDF #2: Blinded Local Model Evaluation (hard negative with PDF #1!)
    _create_pdf(
        root / "evaluasi_model_lokal.pdf",
        [
            "Protokol Evaluasi Model Bahasa Lokal: Penilaian kualitas percakapan memakai metode blinded human evaluation agar penilai tidak mengetahui identitas kandidat model A maupun model B.",
            "Metrik Pengujian Wajib: Catat latensi respons P50 dan P95, kecepatan generasi token per detik, akurasi recall memori lintas sesi, serta tingkat kebocoran atribusi antarsubjek yang harus nol.",
        ],
    )
    # 7. DOCX #1: Lab Meeting Notes
    _create_docx(
        root / "catatan_rapat_lab.docx",
        "Catatan Rapat Laboratorium Praktikum",
        [
            (
                "Jadwal Evaluasi Progres",
                "Sprint evaluasi praktikum asisten lab dijadwalkan setiap Jumat pada minggu ke-6 dan minggu ke-12. "
                "Setiap kelompok mahasiswa mempresentasikan demo modul aplikasi dan laporan pengujian di depan asisten.",
            ),
            (
                "Pembagian Tugas Asisten",
                "Asisten laboratorium bertanggung jawab memeriksa kebersihan repositori kode praktikan, membimbing debugging, "
                "serta merekap nilai rubrik mingguan untuk dosen pengampu mata kuliah.",
            ),
        ],
    )
    # 8. DOCX #2: Grant & Internship Guide (hard negative with DOCX #1!)
    _create_docx(
        root / "panduan_magang_hibah.docx",
        "Panduan Administrasi Proyek Hibah dan Standar Kode",
        [
            (
                "Administrasi Dana dan Logbook",
                "Pencairan anggaran proyek hibah riset kampus dilakukan dalam dua termin setelah proposal disetujui LPPM. "
                "Setiap anggota tim magang wajib mengisi logbook aktivitas bulanan disertai bukti progres deliverable.",
            ),
            (
                "Standar Pull Request dan Pengujian",
                "Sebelum menggabungkan kode melalui pull request ke branch pengembangan, kontributor wajib lulus seluruh "
                "unit test otomatis, melewati code review minimal satu rekan, dan memastikan tidak ada kredensial rahasia terunggah.",
            ),
        ],
    )


def _query_gpu_vram_used_mb() -> float:
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5.0,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            return round(float(res.stdout.strip().splitlines()[0]), 2)
    except Exception:
        pass
    return -1.0


def _compute_ir_metrics(ranks: Sequence[int | None]) -> dict[str, Any]:
    n = max(1, len(ranks))
    r1 = sum(1 for r in ranks if r is not None and r <= 1) / n
    r3 = sum(1 for r in ranks if r is not None and r <= 3) / n
    r5 = sum(1 for r in ranks if r is not None and r <= 5) / n
    mrr = sum((1.0 / r) for r in ranks if r is not None) / n
    ndcg5 = sum((1.0 / math.log2(r + 1)) for r in ranks if r is not None and r <= 5) / n
    return {
        "count": len(ranks),
        "recall_at_1": round(r1, 4),
        "recall_at_3": round(r3, 4),
        "recall_at_5": round(r5, 4),
        "mrr": round(mrr, 4),
        "ndcg_at_5": round(ndcg5, 4),
    }


def _benchmark_fts5_baseline(know_dir: Path) -> dict[str, Any]:
    """Measure pure SQLite FTS5 BM25 baseline on the exact same 40 queries for comparison."""
    with tempfile.TemporaryDirectory(prefix="m61_bench_fts5_") as td:
        tmp = Path(td)
        store = RagIndexStore(tmp / "rag_index.db", backend_mode="numpy_fallback")
        ingestor = LocalKnowledgeIngestor(
            store,
            embedding_backend=None,
            knowledge_root=know_dir,
            enforce_root_boundary=True,
        )
        ingestor.ingest_directory(know_dir, profile_id="bench_owner")

        mem_conn = sqlite3.connect(":memory:")
        mem_conn.execute(
            "CREATE VIRTUAL TABLE mem_fts USING fts5(mem_id UNINDEXED, title, text)"
        )
        for m in SYNTHETIC_MEMORIES:
            mem_conn.execute(
                "INSERT INTO mem_fts(mem_id, title, text) VALUES (?, ?, ?)",
                (m["id"], m["title"], m["text"]),
            )

        personal_ranks: list[int | None] = []
        doc_ranks: list[int | None] = []
        by_kind_ranks: dict[str, list[int | None]] = {
            "paraphrase": [],
            "colloquial_id": [],
            "hard_negative": [],
            "mixed_iden": [],
            "exact": [],
        }

        for item in PERSONAL_QUERIES:
            tokens = [t for t in re.findall(r"[A-Za-z0-9]{2,}", item["q"].lower())][:12]
            fts_q = " OR ".join(f'"{t}"' for t in tokens)
            rows = (
                mem_conn.execute(
                    "SELECT mem_id, bm25(mem_fts) AS r FROM mem_fts WHERE mem_fts MATCH ? ORDER BY r ASC LIMIT 5",
                    (fts_q,),
                ).fetchall()
                if fts_q
                else []
            )
            hit_ids = [str(r[0]) for r in rows]
            rank = (hit_ids.index(item["expected"]) + 1) if item["expected"] in hit_ids else None
            personal_ranks.append(rank)
            by_kind_ranks[item["kind"]].append(rank)

        for item in DOCUMENT_QUERIES:
            hits = store.search_document_chunks_fts(
                query=item["q"], profile_id="bench_owner", top_k=8
            )
            seen_files: list[str] = []
            for h in hits:
                fn = Path(h.source_path).name
                if fn and fn not in seen_files:
                    seen_files.append(fn)
            rank = (seen_files.index(item["expected_file"]) + 1) if item["expected_file"] in seen_files[:5] else None
            doc_ranks.append(rank)
            by_kind_ranks[item["kind"]].append(rank)

        mem_conn.close()
        all_ranks = [*personal_ranks, *doc_ranks]
        return {
            "baseline_name": "sqlite_fts5_lexical_only",
            "metrics_overall": _compute_ir_metrics(all_ranks),
            "metrics_personal": _compute_ir_metrics(personal_ranks),
            "metrics_documents": _compute_ir_metrics(doc_ranks),
            "metrics_by_query_kind": {k: _compute_ir_metrics(v) for k, v in by_kind_ranks.items()},
        }


def _evaluate_mrl_truncation(
    *,
    target_dims: int,
    mem_vecs: Sequence[Sequence[float]],
    doc_entries: Sequence[tuple[str, Sequence[float]]],
    personal_q_vecs: Sequence[Sequence[float]],
    doc_q_vecs: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Evaluate Matryoshka (MRL) dimension truncation without re-running inference."""
    t_mem = [
        normalize_embedding_vector(v, target_dims=target_dims, allow_mrl=True)
        for v in mem_vecs
    ]
    t_doc = [
        (fn, normalize_embedding_vector(v, target_dims=target_dims, allow_mrl=True))
        for fn, v in doc_entries
    ]
    p_ranks: list[int | None] = []
    d_ranks: list[int | None] = []
    by_kind: dict[str, list[int | None]] = {
        "paraphrase": [],
        "colloquial_id": [],
        "hard_negative": [],
        "mixed_iden": [],
        "exact": [],
    }

    for item, qv in zip(PERSONAL_QUERIES, personal_q_vecs):
        tq = normalize_embedding_vector(qv, target_dims=target_dims, allow_mrl=True)
        scored = sorted(
            (
                (sum(a * b for a, b in zip(tq, mv)), m["id"])
                for m, mv in zip(SYNTHETIC_MEMORIES, t_mem)
            ),
            reverse=True,
        )[:5]
        ids = [mid for _, mid in scored]
        rank = (ids.index(item["expected"]) + 1) if item["expected"] in ids else None
        p_ranks.append(rank)
        by_kind[item["kind"]].append(rank)

    for item, qv in zip(DOCUMENT_QUERIES, doc_q_vecs):
        tq = normalize_embedding_vector(qv, target_dims=target_dims, allow_mrl=True)
        scored = sorted(
            ((sum(a * b for a, b in zip(tq, dv)), fn) for fn, dv in t_doc),
            reverse=True,
        )[:8]
        seen: list[str] = []
        for _, fn in scored:
            if fn not in seen:
                seen.append(fn)
        rank = (seen.index(item["expected_file"]) + 1) if item["expected_file"] in seen[:5] else None
        d_ranks.append(rank)
        by_kind[item["kind"]].append(rank)

    return {
        "target_dims": target_dims,
        "metrics_overall": _compute_ir_metrics([*p_ranks, *d_ranks]),
        "metrics_personal": _compute_ir_metrics(p_ranks),
        "metrics_documents": _compute_ir_metrics(d_ranks),
        "metrics_by_query_kind": {k: _compute_ir_metrics(v) for k, v in by_kind.items()},
    }


def _benchmark_one_model(entry: dict[str, Any], *, port: int, know_dir: Path) -> dict[str, Any]:
    model_key = entry["model_key"]
    local_path = Path(entry["local_path"])
    print(f"\n=== Benchmarking {model_key} ({local_path.name}, {entry['size_mb']} MB, pooling={entry['pooling']}) ===", flush=True)

    ram_before_avail_mb = round(psutil.virtual_memory().available / (1024 * 1024), 2)
    vram_before_mb = _query_gpu_vram_used_mb()

    cfg = EmbeddingServerConfig(
        model_path=str(local_path),
        model_key=model_key,
        port=port,
        threads=6,
        min_free_ram_mb=256.0,
        idle_unload_seconds=2.5,
        startup_timeout_s=60.0,
    )
    client = LlamaCppEmbeddingClient(cfg, project_root=PROJECT_ROOT)

    with tempfile.TemporaryDirectory(prefix=f"m61_bench_{model_key}_") as td:
        tmp = Path(td)
        store = RagIndexStore(tmp / "rag_index.db", backend_mode="auto")

        # 1. Measure startup + warmup single query
        t_start = time.perf_counter()
        warm_vec = client.embed_queries(["uji koneksi embedding lokal"])[0]
        startup_plus_first_ms = round((time.perf_counter() - t_start) * 1000.0, 2)
        l2_norm = round(math.sqrt(sum(x * x for x in warm_vec)), 6)
        worker_rss_mb = 0.0
        if client._process is not None:
            try:
                worker_rss_mb = round(psutil.Process(client._process.pid).memory_info().rss / (1024 * 1024), 2)
            except Exception:
                worker_rss_mb = 0.0
        vram_during_mb = _query_gpu_vram_used_mb()
        ram_during_avail_mb = round(psutil.virtual_memory().available / (1024 * 1024), 2)

        # 2. Index 25 synthetic personal memories (batch)
        t_mem_idx = time.perf_counter()
        mem_vecs = client.embed_documents(
            [m["text"] for m in SYNTHETIC_MEMORIES],
            titles=[m["title"] for m in SYNTHETIC_MEMORIES],
        )
        mem_idx_ms = round((time.perf_counter() - t_mem_idx) * 1000.0, 2)
        store.upsert_embeddings(
            [
                VectorEntry(
                    embedding_key=f"mem:bench:{m['id']}",
                    profile_id="bench_owner",
                    domain="personal_memory",
                    source_table="memory_items",
                    source_id=m["id"],
                    subject_id="bench_owner",
                    vector=vec,
                    embedding_model_id=client.model_id,
                    content_sha256=hashlib.sha256(m["text"].encode("utf-8")).hexdigest(),
                )
                for m, vec in zip(SYNTHETIC_MEMORIES, mem_vecs)
            ]
        )

        # 3. Index 8 synthetic local documents (2 TXT, 2 MD, 2 PDF, 2 DOCX)
        ingestor = LocalKnowledgeIngestor(
            store,
            embedding_backend=client,
            knowledge_root=know_dir,
            enforce_root_boundary=True,
        )
        t_doc_idx = time.perf_counter()
        doc_results = ingestor.ingest_directory(know_dir, profile_id="bench_owner")
        doc_idx_ms = round((time.perf_counter() - t_doc_idx) * 1000.0, 2)
        total_doc_chunks = sum(r.chunks_indexed for r in doc_results)

        if client._process is not None:
            try:
                worker_rss_mb = max(
                    worker_rss_mb,
                    round(psutil.Process(client._process.pid).memory_info().rss / (1024 * 1024), 2),
                )
            except Exception:
                pass

        # 4. Evaluate 20 Personal Memory Queries + sqlite-vec vs numpy_fallback parity
        query_latencies_ms: list[float] = []
        vec_search_latencies_ms: list[float] = []
        personal_ranks: list[int | None] = []
        personal_margins: list[float] = []
        personal_details: list[dict[str, Any]] = []
        personal_q_vecs: list[list[float]] = []
        by_kind_ranks: dict[str, list[int | None]] = {
            "paraphrase": [],
            "colloquial_id": [],
            "hard_negative": [],
            "mixed_iden": [],
            "exact": [],
        }

        numpy_store = RagIndexStore(tmp / "rag_index.db", backend_mode="numpy_fallback")
        parity_max_abs_diff = 0.0
        parity_top1_matches = 0

        for item in PERSONAL_QUERIES:
            tq0 = time.perf_counter()
            q_vec = client.embed_queries([item["q"]])[0]
            query_latencies_ms.append((time.perf_counter() - tq0) * 1000.0)
            personal_q_vecs.append(q_vec)

            ts0 = time.perf_counter()
            hits = store.search_vectors(
                query_vector=q_vec,
                profile_id="bench_owner",
                domain="personal_memory",
                top_k=5,
            )
            vec_search_latencies_ms.append((time.perf_counter() - ts0) * 1000.0)

            np_hits = numpy_store.search_vectors(
                query_vector=q_vec,
                profile_id="bench_owner",
                domain="personal_memory",
                top_k=5,
            )
            if hits and np_hits and hits[0].source_id == np_hits[0].source_id:
                parity_top1_matches += 1
            for h_a, h_b in zip(hits, np_hits):
                if h_a.source_id == h_b.source_id:
                    parity_max_abs_diff = max(parity_max_abs_diff, abs(h_a.similarity - h_b.similarity))

            hit_ids = [h.source_id for h in hits]
            rank = (hit_ids.index(item["expected"]) + 1) if item["expected"] in hit_ids else None
            personal_ranks.append(rank)
            by_kind_ranks[item["kind"]].append(rank)
            if rank == 1 and len(hits) >= 2:
                personal_margins.append(hits[0].similarity - hits[1].similarity)
            personal_details.append(
                {
                    "query": item["q"],
                    "kind": item["kind"],
                    "expected": item["expected"],
                    "rank": rank,
                    "top3": [(h.source_id, round(h.similarity, 4)) for h in hits[:3]],
                }
            )

        # 5. Evaluate 20 Document Retrieval Queries
        doc_ranks: list[int | None] = []
        doc_margins: list[float] = []
        doc_details: list[dict[str, Any]] = []
        doc_q_vecs: list[list[float]] = []
        for item in DOCUMENT_QUERIES:
            tq0 = time.perf_counter()
            q_vec = client.embed_queries([item["q"]])[0]
            query_latencies_ms.append((time.perf_counter() - tq0) * 1000.0)
            doc_q_vecs.append(q_vec)

            ts0 = time.perf_counter()
            hits = store.search_vectors(
                query_vector=q_vec,
                profile_id="bench_owner",
                domain="local_knowledge",
                top_k=8,
            )
            vec_search_latencies_ms.append((time.perf_counter() - ts0) * 1000.0)

            seen_files: list[str] = []
            seen_sims: list[float] = []
            for h in hits:
                fn = Path(str(h.metadata.get("source_path", ""))).name
                if fn and fn not in seen_files:
                    seen_files.append(fn)
                    seen_sims.append(h.similarity)
            rank = (seen_files.index(item["expected_file"]) + 1) if item["expected_file"] in seen_files[:5] else None
            doc_ranks.append(rank)
            by_kind_ranks[item["kind"]].append(rank)
            if rank == 1 and len(seen_sims) >= 2:
                doc_margins.append(seen_sims[0] - seen_sims[1])
            doc_details.append(
                {
                    "query": item["q"],
                    "kind": item["kind"],
                    "expected_file": item["expected_file"],
                    "rank": rank,
                    "top3_files": list(zip(seen_files[:3], [round(s, 4) for s in seen_sims[:3]])),
                }
            )

        # 5b. Evaluate MRL 512d truncation for MRL-capable models
        mrl_512_eval: Optional[dict[str, Any]] = None
        if client.profile.supports_mrl and len(warm_vec) > 512:
            with store._transaction() as conn:
                doc_rows = conn.execute(
                    "SELECT vector_blob, metadata_json FROM rag_embeddings "
                    "WHERE profile_id = 'bench_owner' AND domain = 'local_knowledge'"
                ).fetchall()
            doc_vec_entries = [
                (
                    Path(str(json.loads(r["metadata_json"]).get("source_path", ""))).name,
                    unpack_float32_vector(r["vector_blob"]).tolist(),
                )
                for r in doc_rows
            ]
            mrl_512_eval = _evaluate_mrl_truncation(
                target_dims=512,
                mem_vecs=mem_vecs,
                doc_entries=doc_vec_entries,
                personal_q_vecs=personal_q_vecs,
                doc_q_vecs=doc_q_vecs,
            )

        # 6. Verify idle auto-unload (idle_unload_seconds=2.5)
        time.sleep(3.2)
        idle_unloaded_ok = not client.is_loaded
        if not idle_unloaded_ok:
            client.unload()
        time.sleep(0.3)
        ram_after_unload_avail_mb = round(psutil.virtual_memory().available / (1024 * 1024), 2)

        all_ranks = [*personal_ranks, *doc_ranks]
        all_margins = [*personal_margins, *doc_margins]
        sorted_lat = sorted(query_latencies_ms)
        p50 = round(statistics.median(sorted_lat), 2)
        p95 = round(sorted_lat[min(len(sorted_lat) - 1, int(len(sorted_lat) * 0.95))], 2)
        avg_vec_search_ms = round(statistics.mean(vec_search_latencies_ms), 3)
        throughput_docs_per_s = round(
            len(SYNTHETIC_MEMORIES) / max(0.001, mem_idx_ms / 1000.0), 2
        )
        avg_margin = round(statistics.mean(all_margins), 4) if all_margins else 0.0

        result = {
            "model_key": model_key,
            "repo_id": entry["repo_id"],
            "filename": entry["filename"],
            "license": entry["license"],
            "size_mb": entry["size_mb"],
            "sha256": entry["sha256"],
            "pooling": entry["pooling"],
            "observed_dims": len(warm_vec),
            "l2_norm_check": l2_norm,
            "vector_backend": store.active_backend_name,
            "sqlite_vec_version": store.diagnostics().sqlite_vec_version,
            "startup_plus_first_query_ms": startup_plus_first_ms,
            "query_latency_p50_ms": p50,
            "query_latency_p95_ms": p95,
            "sqlite_vec_search_avg_ms": avg_vec_search_ms,
            "mem_batch_25_ms": mem_idx_ms,
            "mem_batch_throughput_docs_per_s": throughput_docs_per_s,
            "doc_corpus_ingest_ms": doc_idx_ms,
            "doc_corpus_chunks": total_doc_chunks,
            "worker_rss_peak_mb": worker_rss_mb,
            "ram_before_avail_mb": ram_before_avail_mb,
            "ram_during_avail_mb": ram_during_avail_mb,
            "ram_after_unload_avail_mb": ram_after_unload_avail_mb,
            "vram_before_mb": vram_before_mb,
            "vram_during_mb": vram_during_mb,
            "vram_delta_mb": round(vram_during_mb - vram_before_mb, 2)
            if vram_before_mb >= 0 and vram_during_mb >= 0
            else None,
            "idle_auto_unload_verified": idle_unloaded_ok,
            "sqlite_vec_vs_numpy_top1_parity": f"{parity_top1_matches}/{len(PERSONAL_QUERIES)}",
            "sqlite_vec_vs_numpy_max_abs_diff": round(parity_max_abs_diff, 6),
            "avg_top1_top2_margin": avg_margin,
            "mrl_512_eval": mrl_512_eval,
            "metrics_overall": _compute_ir_metrics(all_ranks),
            "metrics_personal": _compute_ir_metrics(personal_ranks),
            "metrics_documents": _compute_ir_metrics(doc_ranks),
            "metrics_by_query_kind": {k: _compute_ir_metrics(v) for k, v in by_kind_ranks.items()},
            "personal_misses": [d for d in personal_details if d["rank"] != 1],
            "document_misses": [d for d in doc_details if d["rank"] != 1],
            "personal_details": personal_details,
            "document_details": doc_details,
        }
        print(
            f"  DONE {model_key}: dims={result['observed_dims']} norm={l2_norm} "
            f"RSS={worker_rss_mb}MiB VRAM_delta={result['vram_delta_mb']}MiB "
            f"P50={p50}ms P95={p95}ms margin={avg_margin:.4f} "
            f"Overall R@1={result['metrics_overall']['recall_at_1']:.3f} "
            f"R@3={result['metrics_overall']['recall_at_3']:.3f} "
            f"MRR={result['metrics_overall']['mrr']:.3f} "
            f"NDCG@5={result['metrics_overall']['ndcg_at_5']:.3f} "
            f"misses={len(result['personal_misses'])+len(result['document_misses'])} "
            f"auto_unload={idle_unloaded_ok}",
            flush=True,
        )
        return result


def main() -> None:
    if not MANIFEST_PATH.is_file():
        raise SystemExit(f"Missing manifest: {MANIFEST_PATH}")
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))

    with tempfile.TemporaryDirectory(prefix="m61_know_corpus_") as kd:
        know_dir = Path(kd)
        _build_synthetic_knowledge_dir(know_dir)

        fts5_baseline = _benchmark_fts5_baseline(know_dir)
        print(
            f"=== FTS5 Lexical Baseline (40 queries): Overall R@1={fts5_baseline['metrics_overall']['recall_at_1']:.3f} "
            f"R@3={fts5_baseline['metrics_overall']['recall_at_3']:.3f} "
            f"MRR={fts5_baseline['metrics_overall']['mrr']:.3f} "
            f"Colloquial R@1={fts5_baseline['metrics_by_query_kind']['colloquial_id']['recall_at_1']:.3f} "
            f"Paraphrase R@1={fts5_baseline['metrics_by_query_kind']['paraphrase']['recall_at_1']:.3f} ===",
            flush=True,
        )

        results = []
        base_port = 12360
        for idx, entry in enumerate(manifest):
            results.append(_benchmark_one_model(entry, port=base_port + idx, know_dir=know_dir))

    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    summary = {
        "benchmark_version": "m6.1-v3-hard-negatives-40q",
        "corpus_stats": {
            "personal_memories": len(SYNTHETIC_MEMORIES),
            "personal_queries": len(PERSONAL_QUERIES),
            "local_documents": 8,
            "document_queries": len(DOCUMENT_QUERIES),
            "total_queries": len(PERSONAL_QUERIES) + len(DOCUMENT_QUERIES),
        },
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_threads_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024 ** 3), 2),
        "fts5_lexical_baseline": fts5_baseline,
        "models": results,
    }
    OUT_JSON.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nBENCHMARK_SAVED: {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
