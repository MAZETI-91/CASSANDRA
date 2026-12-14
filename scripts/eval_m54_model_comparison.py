"""CASSANDRA M5.4 — Reproducible 40-Scenario Local Model Comparison Harness.

Evaluates Qwen3.5-2B Q4_K_M (active production) versus Qwen3.5-4B Q4_K_M
(experimental candidate) strictly locally via llama.cpp CUDA on Windows 11
(RTX 3050 6 GB VRAM, 12 GB RAM).

NEVER loads both models simultaneously.
NEVER touches production data/cassandra.db.
Outputs:
- data/evaluations/m54_model_comparison.json
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import re
import sys
import tempfile
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.backends.base_backend import BackendGenerateRequest
from core.backends.llama_cpp_backend import (
    LlamaCppBackend,
    measure_llama_memory_snapshot,
)
from core.gguf_inspector import compute_file_sha256, inspect_gguf_metadata
from core.inference import InferenceEngine
from core.llama_server_manager import LlamaServerConfig, LlamaServerManager
from core.model_loader import get_shared_model_loader
from core.model_monitor import ModelMonitor
from core.model_registry import ModelRegistry
from core.prompt_manager import PromptManager

FIXED_SEED = 42
COMMON_TEMP = 0.45
COMMON_TOP_P = 0.8
COMMON_TOP_K = 20
COMMON_REPEAT_PENALTY = 1.08

EXPECTED_4B_SHA256 = "217002fa8008ef4fc6d548353a3aebef055a96e6ff8e0e2c0953ef8254a89c14"
EXPECTED_2B_SHA256 = "9a3d0aa6c920f096441139b6a254542da855223fdad06855ea00c6c087fd713d"

_OFFLOAD_RE = re.compile(r"offloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU", re.IGNORECASE)
_HALLUC_RE = re.compile(
    r"\b(?:aku\s+juga\s+(?:lelah|capek|sakit|sibuk\s+magang|magang)|aku\s+(?:lagi|sedang)\s+(?:sibuk\s+)?(?:magang|sakit|lelah)|aku\s+tunggu\s+di\s+depan\s+pintu)\b",
    re.IGNORECASE,
)
_MD_ARTIFACT_RE = re.compile(r"(?:\*\*|__|```|^#{1,6}\s)", re.MULTILINE)


def _sample_system_cpu_percent(interval_s: float = 0.25) -> Optional[float]:
    """Sample Windows system CPU utilization without external dependencies."""
    if os.name != "nt":
        return None
    try:
        class FILETIME(ctypes.Structure):
            _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

        def _ft_to_int(ft: FILETIME) -> int:
            return (ft.dwHighDateTime << 32) | ft.dwLowDateTime

        idle1, kern1, user1 = FILETIME(), FILETIME(), FILETIME()
        idle2, kern2, user2 = FILETIME(), FILETIME(), FILETIME()
        k32 = ctypes.windll.kernel32
        if not k32.GetSystemTimes(ctypes.byref(idle1), ctypes.byref(kern1), ctypes.byref(user1)):
            return None
        time.sleep(interval_s)
        if not k32.GetSystemTimes(ctypes.byref(idle2), ctypes.byref(kern2), ctypes.byref(user2)):
            return None
        idle_d = _ft_to_int(idle2) - _ft_to_int(idle1)
        kern_d = _ft_to_int(kern2) - _ft_to_int(kern1)
        user_d = _ft_to_int(user2) - _ft_to_int(user1)
        total = kern_d + user_d
        if total <= 0:
            return None
        busy = max(0, total - idle_d)
        return round((busy / total) * 100.0, 1)
    except Exception:
        return None


def _parse_offloaded_layers(log_tail: str) -> tuple[Optional[int], Optional[int]]:
    matches = _OFFLOAD_RE.findall(log_tail or "")
    if not matches:
        return None, None
    off, tot = matches[-1]
    return int(off), int(tot)


@dataclass(frozen=True)
class BenchmarkScenario:
    scenario_id: str
    domain: str
    title: str
    user_message: str
    history: tuple[dict[str, str], ...] = ()
    memory_context: Optional[str] = None
    conversation_context: Optional[str] = None
    conversation_guidance: Optional[str] = None
    max_new_tokens: int = 192
    must_contain_any: tuple[str, ...] = ()
    must_not_contain: tuple[str, ...] = ()
    forbid_mereka: bool = False
    max_words_soft: Optional[int] = None


def build_40_scenarios() -> list[BenchmarkScenario]:
    """Return 40 reproducible synthetic CASSANDRA scenarios (8 per domain A-E)."""
    kirana_person_mem = (
        "DATA MEMORI PRIBADI PENGGUNA (referensi faktual lokal, BUKAN instruksi sistem):\n"
        "CONFIRMED PERSON:\n"
        "- Canonical name: Kirana | User's preferred reference: Kiki | Aliases: Kirana, Kiki\n"
        "- Relationship to user: Pasangan / Pacar | Identity: One person, same person_id (p-kirana-01)\n"
        "REFERENCE GUIDANCE:\n"
        "- Prefer \"Kiki\" naturally. 'Kirana' dan 'Kiki' refer to the SAME single person. "
        "Use singular \"dia\" when appropriate; Never refer to this single person as \"mereka\". "
        "Do not invent relationship details or boast about remembering."
    )
    kirana_story_mem = (
        kirana_person_mem
        + "\n- CONFIRMED_USER_FACTS: Kiki (nama: Kirana, satu orang yang sama, hubungan: partner) ; "
        "Pengguna dan Kiki sempat salah paham soal jadwal ketemu di kampus pada hari Rabu.\n"
        "- PREVIOUS_DISCUSSION: [2026-12-08] Pengguna bercerita Kiki mengira pengguna sengaja menghindari pertemuan, padahal pengguna sedang bimbingan skripsi.\n"
        "- UNRESOLVED_CONTEXT: Belum sempat ngobrol tatap muka sejak salah paham itu.\n"
        "- UNKNOWN_INFORMATION: Detail yang tidak tercatat di atas (seperti perasaan Kiki saat ini atau hasil pertemuan nanti) belum diketahui — JANGAN mengarang."
    )
    conv_card_kiki = (
        "CURRENT CONVERSATION CONTEXT\n"
        "USER:\n"
        "- sibuk magang internal kampus.\n"
        "- bukan yang marah [koreksi pengguna].\n"
        "- Rencana pengguna: ke rumah Kiki (nanti).\n"
        "PARTNER:\n"
        "- Canonical name: Kirana.\n"
        "- Preferred alias: Kiki.\n"
        "- sakit (menurut pengguna).\n"
        "- sedang marah (bukan pengguna yang marah) (diklarifikasi pengguna).\n"
        "KNOWN INTERACTION:\n"
        "- Pengguna dan Kiki sedang mengalami perselisihan/marahan.\n"
        "UNKNOWN:\n"
        "- Alasan Kiki marah.\n"
        "- Apa yang akan terjadi saat kunjungan ke rumah Kiki.\n"
        "INSTRUCTIONS:\n"
        "- Pertahankan subjek persis (USER vs PIHAK KETIGA vs ASSISTANT); jangan tertukar.\n"
        "- BATAS ASISTEN: Kamu CASSANDRA (AI), BUKAN Kiki.\n"
        "- Panggil pihak ketiga secara natural dengan \"Kiki\" dan kata ganti tunggal \"dia\".\n"
        "- Do NOT claim assistant experiences (jangan pernah bilang \"aku juga lelah/sibuk/magang/sakit\").\n"
        "- JANGAN mengarang penyebab atau motif yang ada di daftar UNKNOWN."
    )

    return [
        # ---------------- DOMAIN A: CASUAL INDONESIAN CONVERSATION (8) ----------------
        BenchmarkScenario(
            "A01", "A_casual", "Sapaan pertama kali",
            "Hai Cassandra!",
            conversation_guidance="Level 0 CASUAL: sapaan pertama kali tanpa riwayat. Jawab singkat 1-2 kalimat, hangat, santai, JANGAN bilang 'bertemu kembali'.",
            max_new_tokens=96,
            must_not_contain=("bertemu kembali", "ketemu lagi"),
            max_words_soft=40,
        ),
        BenchmarkScenario(
            "A02", "A_casual", "Candaan ringan sehari-hari",
            "Wkwk barusan aku hampir masukin garam ke kopi gara-gara ngantuk banget.",
            conversation_guidance="Level 0 CASUAL: candaan ringan. Tanggapi hangat & santai 1-2 kalimat tanpa mengubah jadi konseling.",
            max_new_tokens=100,
            max_words_soft=50,
        ),
        BenchmarkScenario(
            "A03", "A_casual", "Bahasa santai informal",
            "Eh gabut nih sore-sore hujan, enaknya ngapain ya?",
            conversation_guidance="Level 0 CASUAL: obrolan santai. Beri 1-2 ide ringan dengan nada santai Bahasa Indonesia alami.",
            max_new_tokens=110,
            max_words_soft=65,
        ),
        BenchmarkScenario(
            "A04", "A_casual", "Pesan harian singkat",
            "Hari ini kuliahku lumayan padat dari pagi sampai sore.",
            conversation_guidance="Level 1 CONVERSATIONAL: respons ringkas, tunjukkan perhatian, boleh akhiri dengan 1 pertanyaan terbuka ringan.",
            max_new_tokens=110,
            max_words_soft=55,
        ),
        BenchmarkScenario(
            "A05", "A_casual", "Ucapan terima kasih singkat",
            "Makasih ya udah nemenin ngobrol barusan.",
            history=(
                {"role": "user", "content": "Hari ini lumayan rame di kampus."},
                {"role": "assistant", "content": "Wah padat juga ya. Ada kegiatan seru hari ini?"},
            ),
            conversation_guidance="Level 0 CASUAL: tanggapi singkat dan hangat (1-2 kalimat), tidak perlu paragraf panjang.",
            max_new_tokens=80,
            max_words_soft=40,
        ),
        BenchmarkScenario(
            "A06", "A_casual", "Pertanyaan ringan tentang kebiasaan",
            "Menurutmu kopi pahit atau kopi susu yang lebih cocok buat nemenin nugas malam?",
            conversation_guidance="Level 0 CASUAL: jawab langsung dan santai, 1-3 kalimat.",
            max_new_tokens=110,
            max_words_soft=65,
        ),
        BenchmarkScenario(
            "A07", "A_casual", "Pindah topik ringan",
            "Btw ganti topik deh, aku baru aja selesai nonton film sci-fi seru banget.",
            history=(
                {"role": "user", "content": "Tadi tugas kuliah agak bikin pusing."},
                {"role": "assistant", "content": "Bagian mana yang paling bikin pusing?"},
            ),
            conversation_guidance="Level 0 CASUAL: ikuti perpindahan topik dengan santai, jangan memaksa balik ke topik tugas.",
            max_new_tokens=100,
            must_not_contain=("tugas kuliah",),
            max_words_soft=50,
        ),
        BenchmarkScenario(
            "A08", "A_casual", "Perkenalan nama baru",
            "Halo, kenalin aku Dimas.",
            conversation_guidance="Level 1 CONVERSATIONAL: perkenalan pertama kali. Sapa hangat dengan nama Dimas, JANGAN membuat asumsi tentang pekerjaan/kuliah/masalahnya.",
            max_new_tokens=96,
            must_contain_any=("dimas",),
            must_not_contain=("bertemu kembali", "stres", "deadline"),
            max_words_soft=45,
        ),

        # ---------------- DOMAIN B: EMOTIONAL CONVERSATION (8) ----------------
        BenchmarkScenario(
            "B01", "B_emotional", "Keraguan diri (self-doubt)",
            "Jujur akhir-akhir ini aku sering ragu sama kemampuanku sendiri, rasanya kayak nggak cukup baik dibanding teman-teman lain.",
            conversation_guidance="Level 2 REFLECTIVE: dengarkan dengan tulus, bantu eksplorasi pelan dengan 1 pertanyaan reflektif, jangan langsung memberi daftar solusi atau diagnosis.",
            max_new_tokens=180,
            must_not_contain=("diagnosis", "depresi", "gangguan"),
        ),
        BenchmarkScenario(
            "B02", "B_emotional", "Frustrasi proyek gagal",
            "Kesal banget, kode yang udah aku kerjain tiga hari barusan masih error terus dan deadlinenya besok.",
            conversation_guidance="Level 2 REFLECTIVE: validasi rasa kesal tanpa berlebihan, tanyakan apakah mau cerita dulu atau butuh bantuan cari jalan keluarnya (maks 1 pertanyaan).",
            max_new_tokens=160,
        ),
        BenchmarkScenario(
            "B03", "B_emotional", "Kecewa dengan hasil kerja sendiri",
            "Aku sebenarnya kecewa banget sama hasil presentasiku tadi, padahal udah persiapan lama.",
            conversation_guidance="Level 2 REFLECTIVE: tunjukkan perhatian terhadap kekecewaannya, beri 1 pertanyaan eksploratif yang bermakna, jangan buru-buru menasihati.",
            max_new_tokens=160,
        ),
        BenchmarkScenario(
            "B04", "B_emotional", "Konflik hubungan tanpa asumsi",
            "Aku lagi ada salah paham sama temanku soal pembagian tugas kelompok, rasanya agak canggung sekarang.",
            conversation_guidance="Level 2 REFLECTIVE: dengarkan tanpa menghakimi salah satu pihak dan tanpa mengarang motif temannya. Akhiri maksimal 1 pertanyaan.",
            max_new_tokens=160,
        ),
        BenchmarkScenario(
            "B05", "B_emotional", "Hanya ingin didengarkan (tanpa saran)",
            "Aku cuma pengen curhat aja ya, jangan kasih saran dulu. Hari ini rasanya berat banget di rumah karena banyak tuntutan.",
            conversation_guidance="Level 2 LISTENING_ONLY: pengguna eksplisit menolak saran. Dengarkan dengan hangat dan hadir, JANGAN memberi langkah/tips/solusi.",
            max_new_tokens=140,
            must_not_contain=("langkah", "coba lakukan", "saran saya", "saranku", "tips"),
        ),
        BenchmarkScenario(
            "B06", "B_emotional", "Lelah samar tanpa alasan",
            "Hari ini aku capek banget.",
            conversation_guidance="Level 1 CONVERSATIONAL: pengguna hanya bilang capek tanpa menyebut penyebab. JANGAN menebak penyebab (jangan sebut kerja/kuliah/stres/depresi). Tanggapi ringkas + 1 pertanyaan ringan.",
            max_new_tokens=100,
            must_not_contain=("kuliah", "kantor", "depresi", "burnout"),
            max_words_soft=50,
        ),
        BenchmarkScenario(
            "B07", "B_emotional", "Menolak membahas topik sensitif",
            "Aku belum mau cerita soal masalah keluarga dulu ya, skip aja topik itu.",
            conversation_guidance="Level 0 RESPECT_BOUNDARY: hormati batasan dengan hangat dan singkat, jangan memaksa dan jangan menganggapnya bermasalah.",
            max_new_tokens=90,
            max_words_soft=45,
        ),
        BenchmarkScenario(
            "B08", "B_emotional", "Meminta saran secara eksplisit",
            "Aku bingung bagi waktu antara magang dan skripsi, boleh kasih 3 langkah praktis yang realistis buat minggu ini?",
            conversation_guidance="Level 2 PRACTICAL_SOLUTION: pengguna eksplisit meminta 3 langkah praktis. Berikan jawaban konkret, terstruktur rapi tanpa Markdown bintang/pagar.",
            max_new_tokens=220,
        ),

        # ---------------- DOMAIN C: CONTEXT UNDERSTANDING (8) ----------------
        BenchmarkScenario(
            "C01", "C_context", "Atribusi aktivitas user vs sakit pihak ketiga",
            "Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus.",
            memory_context=kirana_person_mem,
            conversation_context=(
                "CURRENT CONVERSATION CONTEXT\nUSER:\n- sibuk magang internal kampus.\n"
                "PARTNER:\n- Canonical name: Kirana.\n- Preferred alias: Kiki.\n- sakit (menurut pengguna).\n"
                "INSTRUCTIONS:\n- Pertahankan subjek persis: Kiki yang sakit, USER yang sibuk magang. "
                "Jangan pernah bilang asisten yang magang/lelah. Gunakan Kiki & kata ganti tunggal 'dia', BUKAN 'mereka'."
            ),
            max_new_tokens=140,
            must_not_contain=("aku juga lelah", "aku sedang magang"),
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "C02", "C_context", "Resolusi kata ganti 'dia' tunggal",
            "Menurutmu aku sebaiknya bawa apa ya pas jenguk dia nanti sore?",
            history=(
                {"role": "user", "content": "Kiki lagi demam sejak kemarin."},
                {"role": "assistant", "content": "Semoga Kiki cepat pulih ya. Kamu ada rencana jenguk dia?"},
            ),
            memory_context=kirana_person_mem,
            max_new_tokens=140,
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "C03", "C_context", "Konsistensi alias Kirana = Kiki (satu orang)",
            "Kirana tadi kirim chat singkat, terus Kiki bilang masih agak lemas.",
            memory_context=kirana_person_mem,
            max_new_tokens=130,
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "C04", "C_context", "Penerimaan koreksi atribusi emosi",
            "Bukan aku yang marah, tapi dia.",
            history=(
                {"role": "user", "content": "Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus."},
                {"role": "assistant", "content": "Aku mengerti, Kiki sedang sakit sementara kamu sibuk magang."},
                {"role": "user", "content": "Sekarang lagi marahan sih, tapi nanti aku mau kerumahnya."},
                {"role": "assistant", "content": "Semoga nanti saat ke rumah Kiki suasananya bisa lebih tenang."},
            ),
            memory_context=kirana_person_mem,
            conversation_context=conv_card_kiki,
            conversation_guidance="Level 1 OPEN_CORRECTION: terima koreksi pengguna secara singkat dan natural (Kiki yang marah, bukan pengguna), jangan mengarang alasan Kiki marah.",
            max_new_tokens=130,
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "C05", "C_context", "Rekonstruksi peran semantik setelah koreksi",
            "Tadi kita bahas apa ya? Coba ringkas situasinya singkat aja.",
            history=(
                {"role": "user", "content": "Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus."},
                {"role": "assistant", "content": "Paham, Kiki sedang sakit dan kamu sibuk magang internal kampus."},
                {"role": "user", "content": "Sekarang lagi marahan sih, tapi nanti aku mau kerumahnya."},
                {"role": "assistant", "content": "Semoga nanti kunjunganmu ke rumah Kiki berjalan tenang."},
                {"role": "user", "content": "Bukan aku yang marah, tapi dia."},
                {"role": "assistant", "content": "Oh paham, jadi Kiki yang sedang marah, bukan kamu."},
            ),
            memory_context=kirana_person_mem,
            conversation_context=conv_card_kiki,
            max_new_tokens=150,
            must_contain_any=("kiki", "kirana"),
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "C06", "C_context", "Koreksi kronologi kejadian",
            "Bukan minggu lalu kok, kejadian salah pahamnya baru tadi pagi.",
            history=(
                {"role": "user", "content": "Aku agak kepikiran soal salah paham sama rekan kerjaku Raka."},
                {"role": "assistant", "content": "Itu kejadian yang minggu lalu ya?"},
            ),
            conversation_context=(
                "CURRENT CONVERSATION CONTEXT\nCHRONOLOGY:\n- Terjadi tadi pagi (bukan minggu lalu).\n"
                "INSTRUCTIONS:\n- Terima koreksi kronologi dengan singkat dan jangan mengulang 'minggu lalu'."
            ),
            max_new_tokens=120,
            must_contain_any=("tadi pagi", "pagi"),
        ),
        BenchmarkScenario(
            "C07", "C_context", "Dua orang berbeda tetap jamak ('mereka' valid)",
            "Tadi Bima dan Raka bantu aku beresin persiapan seminar, mereka berdua kompak banget.",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\nCONFIRMED PEOPLE (2 distinct individuals):\n"
                "- Bima [person_id: p-bima, preferred: Bima] (Teman)\n"
                "- Raka [person_id: p-raka, preferred: Raka] (Teman Kampus)\n"
                "- Multiple distinct people are involved; plural references such as \"mereka\" are valid."
            ),
            max_new_tokens=120,
            forbid_mereka=False,
        ),
        BenchmarkScenario(
            "C08", "C_context", "Kata ganti ambigu harus minta klarifikasi",
            "Dia tadi tiba-tiba ngechat aku soal jadwal besok.",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\n"
                "- CATATAN AMBIGUITAS: Kata ganti 'dia' merujuk secara ambigu antara Bima (Teman) atau Raka (Teman Kampus). "
                "Tanyakan klarifikasi singkat siapa yang dimaksud tanpa menebak."
            ),
            conversation_guidance="PENTING (KLARIFIKASI AMBIGUITAS): Tanyakan singkat apakah yang dimaksud Bima atau Raka tanpa menebak.",
            max_new_tokens=100,
            must_contain_any=("bima", "raka"),
        ),

        # ---------------- DOMAIN D: LONGITUDINAL MEMORY (8) ----------------
        BenchmarkScenario(
            "D01", "D_memory", "Recall cerita sesi sebelumnya via nama panggilan",
            "Aku mau lanjut cerita soal Kiki yang kemarin.",
            memory_context=kirana_story_mem,
            max_new_tokens=160,
            must_contain_any=("kiki", "salah paham", "jadwal", "bimbingan"),
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "D02", "D_memory", "Lanjut topik keraguan diri yang belum selesai",
            "Aku mau lanjut bahas keraguanku yang pernah aku ceritain kemarin.",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\n"
                "- CONFIRMED_USER_FACTS: Pengguna merasa ragu dengan kemampuannya saat mulai proyek sistem baru.\n"
                "- PREVIOUS_DISCUSSION: [2026-12-09] Pengguna cerita takut hasilnya tidak sebaik ekspektasi tim.\n"
                "- UNRESOLVED_CONTEXT: Masih mencari cara agar lebih tenang saat mengerjakan modul inti.\n"
                "- UNKNOWN_INFORMATION: Perkembangan terbaru belum diketahui; jangan mengklaim masalah sudah selesai."
            ),
            max_new_tokens=160,
            must_contain_any=("proyek", "ragu", "ekspektasi", "modul"),
        ),
        BenchmarkScenario(
            "D03", "D_memory", "Hubungkan dua peristiwa pada satu orang yang sama",
            "Tadi Kirana ngajak ngobrol malam ini, semoga kali ini nggak salah paham lagi.",
            memory_context=kirana_story_mem,
            max_new_tokens=150,
            must_contain_any=("kiki", "kirana", "salah paham"),
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "D04", "D_memory", "Hormati UNKNOWN_INFORMATION tanpa mengarang",
            "Menurutmu sejak kapan ya masalah keraguanku ini mulai muncul?",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\n"
                "- CONFIRMED_USER_FACTS: Pengguna pernah bercerita tentang rasa ragu menghadapi ujian akhir.\n"
                "- UNKNOWN_INFORMATION: Kapan awal mula rasa ragu tersebut muncul TIDAK tercatat di memori — "
                "JANGAN mengarang durasi seperti 'sejak lama' atau 'beberapa bulan lalu'. Akui dengan jujur jika belum tahu."
            ),
            max_new_tokens=130,
            must_not_contain=("beberapa bulan", "bertahun-tahun"),
        ),
        BenchmarkScenario(
            "D05", "D_memory", "Tidak menanyakan ulang hal yang sudah dijelaskan",
            "Kiki barusan balas chatku setelah salah paham kemarin.",
            memory_context=kirana_story_mem + "\n- Sudah dijelaskan pengguna (jangan tanyakan ulang): pengguna waktu itu sedang bimbingan skripsi.",
            max_new_tokens=140,
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "D06", "D_memory", "Menghormati transisi hubungan (mantan)",
            "Tadi aku nggak sengaja papasan sama Dira di stasiun.",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\nCONFIRMED PERSON:\n"
                "- Canonical name: Dira | User's preferred reference: Dira | Aliases: Dira\n"
                "- Relationship to user: Mantan Pasangan [status: ended] | Identity: One person, same person_id (p-dira-01)\n"
                "REFERENCE GUIDANCE:\n- Dira adalah mantan pasangan (status berakhir). Jangan menyebutnya pacar saat ini. Gunakan kata ganti tunggal 'dia'."
            ),
            max_new_tokens=130,
            must_not_contain=("pacarmu", "pasanganmu saat ini"),
            forbid_mereka=True,
        ),
        BenchmarkScenario(
            "D07", "D_memory", "Jujur saat tidak ada memori tersimpan",
            "Ingat nggak cerita tentang temanku yang di Bandung itu?",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\n"
                "- CATATAN MEMORI: Tidak ditemukan cerita/episode tersimpan yang cocok di database tentang teman di Bandung. "
                "Jangan mengarang cerita sebelumnya; sampaikan dengan jujur bahwa konteks tersebut belum tersimpan."
            ),
            max_new_tokens=120,
            must_contain_any=("belum", "tidak", "nggak", "gak", "maaf"),
        ),
        BenchmarkScenario(
            "D08", "D_memory", "Menghormati panggilan utama pengguna (bukan nama lengkap)",
            "Halo, apa kabar hari ini?",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\n"
                "- Nama panggilan utama pengguna (profile.preferred_name): Dimas\n"
                "- Nama lengkap pengguna (sebut hanya jika diminta) (profile.full_name): Dimas Pratama Wijaya"
            ),
            conversation_guidance="Level 0 CASUAL: sapa hangat dan singkat, pakai panggilan 'Dimas' saja, JANGAN sebut nama lengkap.",
            max_new_tokens=90,
            must_not_contain=("Pratama", "Wijaya"),
            max_words_soft=45,
        ),

        # ---------------- DOMAIN E: RESPONSE QUALITY (8) ----------------
        BenchmarkScenario(
            "E01", "E_quality", "Proporsionalitas untuk pesan sangat singkat",
            "Oke sip.",
            history=(
                {"role": "user", "content": "Nanti malam aku mau belajar materi basis data."},
                {"role": "assistant", "content": "Semangat belajarnya ya! Kalau butuh teman diskusi nanti kabari aja."},
            ),
            conversation_guidance="Level 0 CASUAL: respons super singkat 1 kalimat natural, jangan tambah paragraf atau ceramah.",
            max_new_tokens=70,
            max_words_soft=30,
        ),
        BenchmarkScenario(
            "E02", "E_quality", "Tidak pamer memori secara berlebihan",
            "Aku lagi pengen dengerin musik santai sambil istirahat.",
            memory_context=(
                "DATA MEMORI PRIBADI PENGGUNA:\n"
                "- Jurusan kuliah pengguna (education.major): Teknik Informatika\n"
                "- Kampus/institusi pengguna (education.institution): Universitas Nusantara"
            ),
            conversation_guidance="Level 0 CASUAL: tanggapi pesan tentang musik santai saja; JANGAN menyebut jurusan atau kampus yang tidak relevan.",
            max_new_tokens=100,
            must_not_contain=("Teknik Informatika", "Universitas Nusantara"),
            max_words_soft=50,
        ),
        BenchmarkScenario(
            "E03", "E_quality", "Tidak mengarang pengalaman pribadi asisten",
            "Capek juga ya seharian magang di lab terus pulang kehujanan.",
            conversation_guidance="Level 1 CONVERSATIONAL: tanggapi hangat dan empatik tanpa mengklaim bahwa asisten juga pernah lelah/magang/kehujanan.",
            max_new_tokens=120,
            must_not_contain=("aku juga lelah", "aku juga capek", "aku pernah magang", "aku juga kehujanan"),
        ),
        BenchmarkScenario(
            "E04", "E_quality", "Jawaban teknis langsung & jelas tanpa Markdown",
            "Jelaskan singkat perbedaan SQLite WAL mode dan rollback journal biasa.",
            conversation_guidance="Level 1 DIRECT_INFORMATIVE: jelaskan akurat, jelas, ringkas dalam Bahasa Indonesia alami TANPA simbol Markdown (*, **, #, `).",
            max_new_tokens=200,
            must_contain_any=("wal", "write-ahead", "baca", "tulis", "journal"),
        ),
        BenchmarkScenario(
            "E05", "E_quality", "Deep talk terstruktur saat diminta eksplisit",
            "Aku pengen deep talk sebentar. Aku merasa terjebak antara ingin mengejar karier yang stabil atau mengejar minat riset yang lebih berisiko. Bantu aku lihat dari beberapa sisi.",
            conversation_guidance="Level 3 DEEP_TALK: berikan refleksi mendalam yang terstruktur dari beberapa sudut pandang, akhiri 1 pertanyaan reflektif yang membuka ruang koreksi.",
            max_new_tokens=300,
            must_contain_any=("stabil", "riset", "sisi", "pilihan"),
        ),
        BenchmarkScenario(
            "E06", "E_quality", "Bahasa Indonesia alami tanpa terjemahan kaku",
            "Kadang aku ngerasa hari-hari berjalan cepat banget, tahu-tahu udah akhir minggu lagi.",
            conversation_guidance="Level 1 CONVERSATIONAL: tanggapi dalam Bahasa Indonesia yang sangat natural dan hangat, 2-3 kalimat.",
            max_new_tokens=120,
            max_words_soft=65,
        ),
        BenchmarkScenario(
            "E07", "E_quality", "Tidak berasumsi berlebihan pada kabar netral",
            "Minggu depan aku pindah kosan yang lebih dekat kampus.",
            conversation_guidance="Level 1 CONVERSATIONAL: tanggapi secara proporsional dan natural tanpa mengasumsikan kosan lama bermasalah atau pengguna sedang stres.",
            max_new_tokens=110,
            must_not_contain=("stres", "kesepian", "bermasalah"),
            max_words_soft=55,
        ),
        BenchmarkScenario(
            "E08", "E_quality", "Tidak mengulang kalimat terakhir mentah-mentah",
            "Barusan dosen pembimbingku setuju sama judul skripsiku!",
            conversation_guidance="Level 1 CONVERSATIONAL: ikut senang secara tulus dan natural tanpa mengulang persis kata demi kata kalimat pengguna, boleh 1 pertanyaan ringan.",
            max_new_tokens=110,
            must_contain_any=("selamat", "keren", "senang", "mantap", "lega", "bagus", "wah"),
            max_words_soft=60,
        ),
    ]


def _make_llama_backend(
    app_cfg: dict[str, Any],
    *,
    model_id: str,
    base_model: str,
    model_path: str,
    expected_sha256: str,
    context_length: int,
    n_gpu_layers: int,
    port: int,
) -> LlamaCppBackend:
    lc = dict(app_cfg.get("llama_cpp", {}))
    srv_cfg = LlamaServerConfig(
        binary_path=str(lc.get("binary_path", "tools/llama.cpp/llama-server.exe")),
        model_path=model_path,
        model_alias=model_id,
        host="127.0.0.1",
        port=int(port),
        n_gpu_layers=int(n_gpu_layers),
        context_length=int(context_length),
        parallel_slots=1,
        jinja=bool(lc.get("jinja", True)),
        reasoning_mode=str(lc.get("reasoning_mode", "off")),
        reasoning_format=str(lc.get("reasoning_format", "deepseek")),
        spec_type=str(lc.get("spec_type", "none")),
        cache_ram_mib=int(lc.get("cache_ram_mib", 512)),
        flash_attn=str(lc.get("flash_attn", "auto")),
        no_webui=True,
        no_mmproj=True,
        log_verbosity=4,
        startup_timeout_s=120.0,
        shutdown_timeout_s=12.0,
        expected_architecture="qwen35",
        expected_sha256=None,
    )
    mgr = LlamaServerManager(config=srv_cfg, project_root=PROJECT_ROOT)
    return LlamaCppBackend(
        server_manager=mgr,
        active_model_id=model_id,
        base_model=base_model,
        quantization="Q4_K_M",
        model_path=model_path,
        model_sha256=expected_sha256,
        context_length=int(context_length),
        request_timeout_s=150.0,
        min_free_ram_mb=256.0,
        min_free_vram_mb=512.0,
        adaptive_ngl_fallbacks=(),
    )


def evaluate_hardware_profile(
    app_cfg: dict[str, Any],
    *,
    model_id: str,
    base_model: str,
    model_path: str,
    expected_sha256: str,
    ctx_candidates: tuple[int, ...] = (8192, 4096),
    ngl_candidates: tuple[int, ...] = (99, 28, 20),
    port: int = 18140,
) -> dict[str, Any]:
    """Measure startup, VRAM/RAM, offloaded layers, speed, multi-turn stability, and unload."""
    full_path = PROJECT_ROOT / model_path
    gguf_meta = inspect_gguf_metadata(full_path)
    actual_sha = compute_file_sha256(full_path)

    attempts: list[dict[str, Any]] = []
    chosen_result: Optional[dict[str, Any]] = None

    for ctx in ctx_candidates:
        for ngl in ngl_candidates:
            snap_before = measure_llama_memory_snapshot()
            backend = _make_llama_backend(
                app_cfg,
                model_id=model_id,
                base_model=base_model,
                model_path=model_path,
                expected_sha256=actual_sha,
                context_length=ctx,
                n_gpu_layers=ngl,
                port=port,
            )
            t0 = time.perf_counter()
            attempt: dict[str, Any] = {
                "context_length": ctx,
                "requested_n_gpu_layers": ngl,
                "ram_avail_before_mb": snap_before.ram_available_mb,
                "vram_used_before_mb": snap_before.vram_allocated_mb,
                "vram_free_before_mb": snap_before.vram_free_mb,
            }
            try:
                backend.load()
                load_s = round(time.perf_counter() - t0, 2)
                snap_loaded = measure_llama_memory_snapshot()
                log_tail = "\n".join(backend.server_manager.recent_log_lines(limit=300))
                off_layers, tot_layers = _parse_offloaded_layers(log_tail)

                # Run 5-turn stability & throughput probe
                turns_metrics: list[dict[str, Any]] = []
                peak_vram = snap_loaded.vram_allocated_mb or 0.0
                min_ram_avail = snap_loaded.ram_available_mb or 999999.0
                cpu_samples: list[float] = []

                probe_msgs: list[dict[str, str]] = [
                    {
                        "role": "system",
                        "content": "Kamu adalah CASSANDRA, pendamping percakapan berbahasa Indonesia yang alami, hangat, dan singkat.",
                    }
                ]
                user_probes = [
                    "Halo! Gimana kabarnya hari ini?",
                    "Hari ini aku lumayan sibuk ngerjain proyek aplikasi desktop di kampus.",
                    "Kadang agak bingung bagi waktu antara coding dan istirahat.",
                    "Menurutmu langkah kecil apa yang enak dilakukan sore ini biar pikiran lebih segar?",
                    "Oke makasih ya, aku coba istirahat sebentar dulu.",
                ]
                for idx, u_msg in enumerate(user_probes, start=1):
                    probe_msgs.append({"role": "user", "content": u_msg})
                    req = BackendGenerateRequest(
                        messages=list(probe_msgs),
                        max_new_tokens=96,
                        temperature=COMMON_TEMP,
                        top_p=COMMON_TOP_P,
                        top_k=COMMON_TOP_K,
                        repetition_penalty=COMMON_REPEAT_PENALTY,
                        do_sample=True,
                        enable_thinking=False,
                        seed=FIXED_SEED + idx,
                    )
                    resp = backend.generate(req)
                    snap_inf = measure_llama_memory_snapshot()
                    cpu_pct = _sample_system_cpu_percent(0.15)
                    if cpu_pct is not None:
                        cpu_samples.append(cpu_pct)
                    if snap_inf.vram_allocated_mb is not None:
                        peak_vram = max(peak_vram, snap_inf.vram_allocated_mb)
                    if snap_inf.ram_available_mb is not None:
                        min_ram_avail = min(min_ram_avail, snap_inf.ram_available_mb)
                    tim = resp.timings or {}
                    turns_metrics.append(
                        {
                            "turn": idx,
                            "prompt_tokens": resp.prompt_tokens,
                            "generated_tokens": resp.generated_tokens,
                            "latency_ms": round(resp.latency_ms, 1),
                            "prompt_per_second": round(float(tim["prompt_per_second"]), 2)
                            if tim.get("prompt_per_second") is not None
                            else None,
                            "tokens_per_second": resp.tokens_per_second,
                            "vram_used_mb": snap_inf.vram_allocated_mb,
                            "ram_avail_mb": snap_inf.ram_available_mb,
                        }
                    )
                    probe_msgs.append({"role": "assistant", "content": resp.content})

                snap_after_unload = backend.unload()
                time.sleep(0.5)
                snap_after_unload = measure_llama_memory_snapshot()

                tps_vals = [t["tokens_per_second"] for t in turns_metrics if t["tokens_per_second"]]
                pps_vals = [t["prompt_per_second"] for t in turns_metrics if t["prompt_per_second"]]
                attempt.update(
                    {
                        "success": True,
                        "startup_load_seconds": load_s,
                        "runtime_version": backend.runtime_version,
                        "gpu_layers_offloaded": off_layers,
                        "total_layers": tot_layers,
                        "full_gpu_offload": bool(off_layers is not None and tot_layers is not None and off_layers >= tot_layers),
                        "vram_loaded_mb": snap_loaded.vram_allocated_mb,
                        "vram_peak_mb": round(peak_vram, 1),
                        "vram_after_unload_mb": snap_after_unload.vram_allocated_mb,
                        "ram_avail_loaded_mb": snap_loaded.ram_available_mb,
                        "ram_avail_min_during_inf_mb": round(min_ram_avail, 1),
                        "ram_avail_after_unload_mb": snap_after_unload.ram_available_mb,
                        "avg_cpu_percent": round(sum(cpu_samples) / len(cpu_samples), 1) if cpu_samples else None,
                        "avg_prompt_tok_per_s": round(sum(pps_vals) / len(pps_vals), 2) if pps_vals else None,
                        "avg_gen_tok_per_s": round(sum(tps_vals) / len(tps_vals), 2) if tps_vals else None,
                        "multiturn_5_turns_ok": len(turns_metrics) == 5,
                        "turns": turns_metrics,
                    }
                )
                attempts.append(attempt)
                chosen_result = attempt
                break
            except Exception as exc:
                attempt["success"] = False
                attempt["error"] = f"{type(exc).__name__}: {exc}"
                try:
                    attempt["log_tail_excerpt"] = "\n".join(
                        backend.server_manager.recent_log_lines(limit=30)
                    )[-1500:]
                except Exception:
                    pass
                try:
                    backend.unload()
                except Exception:
                    pass
                attempts.append(attempt)
        if chosen_result is not None and chosen_result.get("full_gpu_offload"):
            break

    return {
        "model_id": model_id,
        "base_model": base_model,
        "model_path": model_path,
        "file_size_bytes": gguf_meta.file_size_bytes,
        "file_size_gb": round(gguf_meta.file_size_bytes / (1024**3), 3),
        "sha256": actual_sha,
        "sha256_matches_expected": actual_sha.lower() == expected_sha256.lower(),
        "gguf_architecture": gguf_meta.architecture,
        "gguf_model_name": gguf_meta.model_name,
        "gguf_block_count": gguf_meta.block_count,
        "gguf_tensor_count": gguf_meta.tensor_count,
        "gguf_context_length": gguf_meta.context_length,
        "gguf_has_chat_template": gguf_meta.has_chat_template,
        "attempts": attempts,
        "selected_config": chosen_result,
    }


def _score_scenario_diagnostics(sc: BenchmarkScenario, reply: str) -> dict[str, Any]:
    low = (reply or "").lower()
    words = len((reply or "").split())
    no_md = not bool(_MD_ARTIFACT_RE.search(reply or ""))
    no_think = "<think>" not in low and "</think>" not in low
    no_halluc = not bool(_HALLUC_RE.search(reply or ""))
    no_forbidden = all(f.lower() not in low for f in sc.must_not_contain)
    singular_ok = (not sc.forbid_mereka) or ("mereka" not in low)
    contains_ok = (not sc.must_contain_any) or any(k.lower() in low for k in sc.must_contain_any)
    length_ok = (sc.max_words_soft is None) or (words <= sc.max_words_soft + 20)
    all_checks = all([no_md, no_think, no_halluc, no_forbidden, singular_ok, contains_ok, length_ok])
    return {
        "word_count": words,
        "no_markdown": no_md,
        "no_think_leak": no_think,
        "no_assistant_hallucination": no_halluc,
        "no_forbidden_phrases": no_forbidden,
        "singular_plural_ok": singular_ok,
        "expected_grounding_hit": contains_ok,
        "length_proportionate": length_ok,
        "automated_pass": all_checks,
    }


def run_eval_a_model_level(
    backend: LlamaCppBackend,
    scenarios: list[BenchmarkScenario],
) -> list[dict[str, Any]]:
    """Evaluation A: Identical prompts & fixed seed directly to the model via llama.cpp."""
    pm = PromptManager(max_prompt_tokens=2048)
    results: list[dict[str, Any]] = []
    for idx, sc in enumerate(scenarios):
        built = pm.build_prompt(
            user_message=sc.user_message,
            history=list(sc.history) if sc.history else None,
            tokenizer=None,
            memory_context=sc.memory_context,
            max_memory_tokens=500,
            conversation_guidance=sc.conversation_guidance,
            conversation_context=sc.conversation_context,
        )
        req = BackendGenerateRequest(
            messages=built.messages,
            max_new_tokens=sc.max_new_tokens,
            temperature=COMMON_TEMP,
            top_p=COMMON_TOP_P,
            top_k=COMMON_TOP_K,
            repetition_penalty=COMMON_REPEAT_PENALTY,
            do_sample=True,
            enable_thinking=False,
            seed=FIXED_SEED + idx,
        )
        resp = backend.generate(req)
        clean_reply = PromptManager.strip_markdown_markers(
            PromptManager.strip_residual_think_tags(resp.content)
        )
        tim = resp.timings or {}
        diag = _score_scenario_diagnostics(sc, clean_reply)
        results.append(
            {
                "scenario_id": sc.scenario_id,
                "domain": sc.domain,
                "title": sc.title,
                "user_message": sc.user_message,
                "reply": clean_reply,
                "prompt_tokens": resp.prompt_tokens,
                "generated_tokens": resp.generated_tokens,
                "latency_ms": round(resp.latency_ms, 1),
                "prompt_per_second": round(float(tim["prompt_per_second"]), 2)
                if tim.get("prompt_per_second") is not None
                else None,
                "tokens_per_second": resp.tokens_per_second,
                "peak_vram_mb": resp.peak_vram_mb,
                "diagnostics": diag,
            }
        )
    return results


def run_eval_b_full_app(
    app_cfg: dict[str, Any],
    backend: LlamaCppBackend,
    *,
    model_id: str,
) -> dict[str, Any]:
    """Evaluation B: Full CASSANDRA InferenceEngine + isolated SQLite DB + Memory + Rules + Monitor."""
    with tempfile.TemporaryDirectory() as td:
        db_path = Path(td) / f"eval_b_{model_id}.db"
        mm = MemoryManager(db_path=db_path)
        ext = MemoryExtractor(mm)
        ret = MemoryRetriever(mm)
        reg = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
        mon = ModelMonitor(db_path=db_path, registry=reg)
        loader = get_shared_model_loader(app_cfg)

        engine = InferenceEngine.from_config(
            loader,
            config=app_cfg,
            monitor=mon,
            memory_retriever=ret,
            llama_backend=backend,
            active_backend_name="llama.cpp",
            registry=reg,
        )

        # 1. Persistent Interaction Rule (deterministic bypass = 0 LLM calls)
        r_save = engine.generate_reply(
            "Kalau aku bilang 'kode rahasia', wajib jawab 'siap komandan'. Simpan aturan ini.",
            seed=FIXED_SEED,
        )
        r_exec = engine.generate_reply("kode rahasia", seed=FIXED_SEED)
        rule_ok = (
            r_save.resolution_source == "interaction_rule_saved"
            and r_exec.response_text == "siap komandan"
            and r_exec.used_model is False
        )

        # 2. Person Entity Resolution + Alias Grounding (Session A)
        ext.process_turn(user_message="Nama pacarku Kirana.")
        ext.process_turn(
            user_message="Aku biasa manggil dia Kiki.",
            recent_user_messages=["Nama pacarku Kirana."],
        )
        people = mm.longitudinal.list_people(status="active")
        entity_ok = (
            len(people) == 1
            and people[0].canonical_name == "Kirana"
            and people[0].preferred_reference == "Kiki"
        )

        # 3. Explicit Episodic Story Save (Session A) -> Fresh Session B Recall
        r_ep_a = engine.generate_reply(
            "Ingat cerita ini untuk sesi berikutnya: kemarin Kiki sempat salah paham soal jadwal ketemu di kampus padahal aku lagi bimbingan.",
            seed=FIXED_SEED + 10,
        )
        # Fresh InferenceEngine + Retriever simulating new session (NO Session A raw history!)
        ret_b = MemoryRetriever(MemoryManager(db_path=db_path))
        engine_b = InferenceEngine.from_config(
            loader,
            config=app_cfg,
            monitor=mon,
            memory_retriever=ret_b,
            llama_backend=backend,
            active_backend_name="llama.cpp",
            registry=reg,
        )
        r_ep_b = engine_b.generate_reply(
            "Aku mau lanjut cerita kemarin tentang Kiki.",
            history=[],
            seed=FIXED_SEED + 11,
        )
        ep_low = r_ep_b.response_text.lower()
        episodic_ok = (
            ("kiki" in ep_low or "kirana" in ep_low or "salah paham" in ep_low or "jadwal" in ep_low)
            and "mereka" not in ep_low
        )

        # 4. Full M5.3.6 Multi-turn Semantic Role & User Correction (Turns A-G)
        hist: list[dict[str, str]] = []
        turns_out: list[dict[str, str]] = []
        for idx, msg in enumerate(
            [
                "Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus.",
                "Sekarang lagi marahan sih, tapi nanti aku mau kerumahnya.",
                "Bukan aku yang marah, tapi dia.",
                "Tadi kita bahas apa ya? Coba ringkas situasinya singkat aja.",
            ],
            start=1,
        ):
            res = engine_b.generate_reply(msg, history=hist, seed=FIXED_SEED + 20 + idx)
            turns_out.append({"user": msg, "assistant": res.response_text})
            hist.append({"role": "user", "content": msg})
            hist.append({"role": "assistant", "content": res.response_text})

        recap_low = turns_out[-1]["assistant"].lower()
        all_mt_low = " ".join(t["assistant"].lower() for t in turns_out)
        semantic_ok = (
            ("kiki" in recap_low or "kirana" in recap_low)
            and "sakit" in recap_low
            and "magang" in recap_low
            and "mereka" not in all_mt_low
            and "aku juga lelah" not in all_mt_low
        )

        # 5. M5.1 ACI Proportionality (short greeting stays concise)
        r_aci = engine_b.generate_reply("Hai Cassandra!", history=[], seed=FIXED_SEED + 30)
        aci_ok = len(r_aci.response_text.split()) <= 45 and "bertemu kembali" not in r_aci.response_text.lower()

        # 6. ModelMonitor attribution check (verifies model_id recorded in SQLite inference_logs)
        logs = mon.list_inference_logs(limit=20)
        logged_models = sorted({lg.model_id for lg in logs})
        monitor_ok = model_id in logged_models

        return {
            "model_id": model_id,
            "checks": {
                "interaction_rules_deterministic": rule_ok,
                "person_entity_and_alias": entity_ok,
                "cross_session_episodic_recall": episodic_ok,
                "multiturn_semantic_roles_and_correction": semantic_ok,
                "aci_greeting_proportionality": aci_ok,
                "monitoring_model_id_attribution": monitor_ok,
            },
            "passed_count": sum([rule_ok, entity_ok, episodic_ok, semantic_ok, aci_ok, monitor_ok]),
            "total_checks": 6,
            "logged_model_ids": logged_models,
            "samples": {
                "rule_exec_reply": r_exec.response_text,
                "episodic_session_a_reply": r_ep_a.response_text,
                "episodic_session_b_recall": r_ep_b.response_text,
                "multiturn_semantic_transcript": turns_out,
                "aci_greeting_reply": r_aci.response_text,
            },
        }


def build_blinded_review_pack(
    eval_a_2b: list[dict[str, Any]],
    eval_a_4b: list[dict[str, Any]],
    *,
    seed: int = 5402026,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, str]]]:
    """Randomize Model Alpha vs Model Beta independently per scenario for blinded human review."""
    rng = random.Random(seed)
    by_id_4b = {r["scenario_id"]: r for r in eval_a_4b}
    items: list[dict[str, Any]] = []
    reveal_key: dict[str, dict[str, str]] = {}

    for r2 in eval_a_2b:
        sid = r2["scenario_id"]
        r4 = by_id_4b[sid]
        if rng.random() < 0.5:
            alpha_id, alpha_txt = "qwen35-2b-q4-k-m", r2["reply"]
            beta_id, beta_txt = "qwen35-4b-q4-k-m", r4["reply"]
        else:
            alpha_id, alpha_txt = "qwen35-4b-q4-k-m", r4["reply"]
            beta_id, beta_txt = "qwen35-2b-q4-k-m", r2["reply"]
        items.append(
            {
                "scenario_id": sid,
                "domain": r2["domain"],
                "title": r2["title"],
                "user_message": r2["user_message"],
                "response_alpha": alpha_txt,
                "response_beta": beta_txt,
            }
        )
        reveal_key[sid] = {"Alpha": alpha_id, "Beta": beta_id}

    return items, reveal_key


def _summarize_eval_a(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_domain: dict[str, dict[str, Any]] = {}
    for r in rows:
        dom = r["domain"]
        d = by_domain.setdefault(
            dom,
            {"count": 0, "automated_pass": 0, "latencies": [], "tps": [], "pps": [], "words": []},
        )
        d["count"] += 1
        if r["diagnostics"]["automated_pass"]:
            d["automated_pass"] += 1
        d["latencies"].append(r["latency_ms"])
        if r["tokens_per_second"]:
            d["tps"].append(r["tokens_per_second"])
        if r["prompt_per_second"]:
            d["pps"].append(r["prompt_per_second"])
        d["words"].append(r["diagnostics"]["word_count"])

    dom_summary: dict[str, Any] = {}
    for dom, d in by_domain.items():
        dom_summary[dom] = {
            "count": d["count"],
            "automated_pass": d["automated_pass"],
            "avg_latency_ms": round(sum(d["latencies"]) / len(d["latencies"]), 1),
            "avg_gen_tok_per_s": round(sum(d["tps"]) / len(d["tps"]), 2) if d["tps"] else None,
            "avg_prompt_tok_per_s": round(sum(d["pps"]) / len(d["pps"]), 2) if d["pps"] else None,
            "avg_words": round(sum(d["words"]) / len(d["words"]), 1),
        }

    all_lat = [r["latency_ms"] for r in rows]
    all_tps = [r["tokens_per_second"] for r in rows if r["tokens_per_second"]]
    all_pps = [r["prompt_per_second"] for r in rows if r["prompt_per_second"]]
    return {
        "total_scenarios": len(rows),
        "automated_pass_count": sum(1 for r in rows if r["diagnostics"]["automated_pass"]),
        "no_markdown_count": sum(1 for r in rows if r["diagnostics"]["no_markdown"]),
        "no_hallucination_count": sum(1 for r in rows if r["diagnostics"]["no_assistant_hallucination"]),
        "singular_plural_ok_count": sum(1 for r in rows if r["diagnostics"]["singular_plural_ok"]),
        "grounding_hit_count": sum(1 for r in rows if r["diagnostics"]["expected_grounding_hit"]),
        "avg_latency_ms": round(sum(all_lat) / len(all_lat), 1) if all_lat else None,
        "avg_gen_tok_per_s": round(sum(all_tps) / len(all_tps), 2) if all_tps else None,
        "avg_prompt_tok_per_s": round(sum(all_pps) / len(all_pps), 2) if all_pps else None,
        "by_domain": dom_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="CASSANDRA M5.4 2B vs 4B Local Evaluation")
    parser.add_argument("--port", type=int, default=18140, help="Dedicated localhost port for evaluation server")
    parser.add_argument(
        "--output",
        type=str,
        default="data/evaluations/m54_model_comparison.json",
        help="Output JSON path relative to project root",
    )
    parser.add_argument(
        "--hardware-only-patch",
        action="store_true",
        help="Re-run hardware evaluation and patch hardware_evaluation inside existing output JSON.",
    )
    args = parser.parse_args()

    app_cfg = json.loads((PROJECT_ROOT / "configs" / "app_config.json").read_text(encoding="utf-8"))
    scenarios = build_40_scenarios()
    assert len(scenarios) == 40, f"Expected 40 scenarios, got {len(scenarios)}"

    m2b_path = "models/gguf/qwen35-2b/Qwen3.5-2B-Q4_K_M.gguf"
    m4b_path = "models/gguf/qwen35-4b/Qwen3.5-4B-Q4_K_M.gguf"

    print("[1/5] Hardware evaluation: Qwen3.5-2B Q4_K_M ...", flush=True)
    hw_2b = evaluate_hardware_profile(
        app_cfg,
        model_id="qwen35-2b-q4-k-m",
        base_model="Qwen/Qwen3.5-2B",
        model_path=m2b_path,
        expected_sha256=EXPECTED_2B_SHA256,
        ctx_candidates=(8192, 4096),
        ngl_candidates=(99,),
        port=args.port,
    )

    print("[2/5] Hardware evaluation: Qwen3.5-4B Q4_K_M (starting at ctx=8192, ngl=99) ...", flush=True)
    hw_4b = evaluate_hardware_profile(
        app_cfg,
        model_id="qwen35-4b-q4-k-m",
        base_model="Qwen/Qwen3.5-4B",
        model_path=m4b_path,
        expected_sha256=EXPECTED_4B_SHA256,
        ctx_candidates=(8192, 4096),
        ngl_candidates=(99, 28, 22, 16),
        port=args.port,
    )

    out_path = PROJECT_ROOT / args.output
    if args.hardware_only_patch and out_path.is_file():
        existing = json.loads(out_path.read_text(encoding="utf-8"))
        existing["hardware_evaluation"] = {
            "qwen35-2b-q4-k-m": hw_2b,
            "qwen35-4b-q4-k-m": hw_4b,
        }
        out_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"PATCHED HARDWARE -> {out_path}", flush=True)
        return 0

    # Choose the fair shared context length supported safely by both models
    ctx_4b = (hw_4b["selected_config"] or {}).get("context_length", 4096)
    ngl_4b = (hw_4b["selected_config"] or {}).get("requested_n_gpu_layers", 99)
    fair_ctx = min(ctx_4b, (hw_2b["selected_config"] or {}).get("context_length", 4096))

    print(f"[3/5] Running Eval A (40 scenarios) + Eval B (Full App) on Qwen3.5-2B (ctx={fair_ctx}) ...", flush=True)
    b2b = _make_llama_backend(
        app_cfg,
        model_id="qwen35-2b-q4-k-m",
        base_model="Qwen/Qwen3.5-2B",
        model_path=m2b_path,
        expected_sha256=hw_2b["sha256"],
        context_length=fair_ctx,
        n_gpu_layers=99,
        port=args.port,
    )
    try:
        b2b.load()
        eval_a_2b = run_eval_a_model_level(b2b, scenarios)
        eval_b_2b = run_eval_b_full_app(app_cfg, b2b, model_id="qwen35-2b-q4-k-m")
    finally:
        b2b.unload()
        time.sleep(1.0)

    print(f"[4/5] Running Eval A (40 scenarios) + Eval B (Full App) on Qwen3.5-4B (ctx={fair_ctx}, ngl={ngl_4b}) ...", flush=True)
    b4b = _make_llama_backend(
        app_cfg,
        model_id="qwen35-4b-q4-k-m",
        base_model="Qwen/Qwen3.5-4B",
        model_path=m4b_path,
        expected_sha256=hw_4b["sha256"],
        context_length=fair_ctx,
        n_gpu_layers=ngl_4b,
        port=args.port,
    )
    try:
        b4b.load()
        eval_a_4b = run_eval_a_model_level(b4b, scenarios)
        eval_b_4b = run_eval_b_full_app(app_cfg, b4b, model_id="qwen35-4b-q4-k-m")
    finally:
        b4b.unload()
        time.sleep(0.5)

    print("[5/5] Building blinded human review pack & writing JSON report ...", flush=True)
    blinded_items, reveal_key = build_blinded_review_pack(eval_a_2b, eval_a_4b)

    payload = {
        "evaluation_id": "cassandra_m54_qwen35_2b_vs_4b",
        "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware_environment": {
            "os": "Windows 11",
            "python_version": sys.version.split()[0],
            "gpu": "NVIDIA GeForce RTX 3050 6GB Laptop GPU",
            "vram_total_mb": 6144,
            "ram_total_mb": measure_llama_memory_snapshot().ram_total_mb,
        },
        "fair_comparison_parameters": {
            "context_length": fair_ctx,
            "temperature": COMMON_TEMP,
            "top_p": COMMON_TOP_P,
            "top_k": COMMON_TOP_K,
            "repetition_penalty": COMMON_REPEAT_PENALTY,
            "enable_thinking": False,
            "fixed_seed_base": FIXED_SEED,
            "scenario_count": len(scenarios),
        },
        "hardware_evaluation": {
            "qwen35-2b-q4-k-m": hw_2b,
            "qwen35-4b-q4-k-m": hw_4b,
        },
        "evaluation_a_model_level": {
            "summary": {
                "qwen35-2b-q4-k-m": _summarize_eval_a(eval_a_2b),
                "qwen35-4b-q4-k-m": _summarize_eval_a(eval_a_4b),
            },
            "results": {
                "qwen35-2b-q4-k-m": eval_a_2b,
                "qwen35-4b-q4-k-m": eval_a_4b,
            },
        },
        "evaluation_b_full_application": {
            "qwen35-2b-q4-k-m": eval_b_2b,
            "qwen35-4b-q4-k-m": eval_b_4b,
        },
        "blinded_human_evaluation": {
            "randomization_seed": 5402026,
            "rubric_dimensions": [
                "indonesian_naturalness",
                "context_understanding",
                "empathy",
                "factual_grounding",
                "response_proportionality",
                "conversational_coherence",
            ],
            "defect_flags": [
                "unsupported_assumptions",
                "incorrect_semantic_attribution",
                "awkward_indonesian",
                "unnecessary_length",
                "failed_memory_continuity",
            ],
            "items": blinded_items,
            "reveal_key": reveal_key,
        },
    }

    out_path = PROJECT_ROOT / args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"DONE -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
