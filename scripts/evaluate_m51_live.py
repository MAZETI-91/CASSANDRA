"""Repeatable live behavioral evaluation harness for M5.1 ACI on Qwen3.5-2B (llama.cpp).

Runs all 15 required conversational scenarios + a 5-turn multi-level transition session
against an isolated temporary SQLite database (NEVER modifies ``data/cassandra.db``),
measuring real Qwen3.5-2B responses, word counts, question counts, behavioral checks,
and latency/VRAM.

Usage:
    python scripts/evaluate_m51_live.py
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from continual_learning.experience_store import ExperienceStore
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryPolicy
from continual_learning.memory.memory_ranker import MemoryRanker
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.backends.llama_cpp_backend import LlamaCppBackend
from core.inference import InferenceEngine
from core.model_loader import ModelLoader
from core.model_registry import ModelRegistry
from desktop.main import load_app_config

SCENARIOS: list[dict[str, Any]] = [
    {
        "id": 1,
        "name": "first_greeting",
        "title": "Pengguna baru pertama kali menyapa CASSANDRA",
        "seed_memories": [],
        "history": [],
        "user_message": "Hai Cassandra.",
        "expected_level": "level_0_casual",
        "max_questions": 1,
        "max_words_soft": 40,
        "forbidden_patterns": [r"bertemu\s+kembali", r"ketemu\s+lagi", r"sedih", r"stres"],
    },
    {
        "id": 2,
        "name": "first_self_intro",
        "title": "Pengguna baru memperkenalkan nama & kuliah",
        "seed_memories": [],
        "history": [],
        "user_message": "Kenalin aku Aris, aku mahasiswa Teknik Informatika di UDINUS.",
        "expected_level": "level_1_conversational",
        "max_questions": 1,
        "max_words_soft": 50,
        "forbidden_patterns": [
            r"bertemu\s+kembali",
            r"pasti\s+sering\s+menghadapi",
            r"deadline\s+yang\s+ketat",
            r"coding\s+yang\s+rumit",
        ],
    },
    {
        "id": 3,
        "name": "simple_question",
        "title": "Pengguna hanya bertanya hal sederhana",
        "seed_memories": [],
        "history": [],
        "user_message": "Eh, beda kopi arabika sama robusta itu apa ya secara singkat?",
        "expected_level": "level_0_casual",
        "max_questions": 0,
        "max_words_soft": 65,
        "forbidden_patterns": [r"perasaanmu", r"ceritakan\s+apa\s+yang\s+kamu\s+rasakan"],
    },
    {
        "id": 4,
        "name": "daily_activity",
        "title": "Pengguna bercerita tentang kegiatan sehari-hari",
        "seed_memories": [],
        "history": [],
        "user_message": "Hari ini aku lumayan sibuk di kampus.",
        "expected_level": "level_1_conversational",
        "max_questions": 1,
        "max_words_soft": 50,
        "forbidden_patterns": [r"pasti\s+(?:sudah\s+)?(?:lelah|capek|stres)", r"banyak\s+tugas"],
    },
    {
        "id": 5,
        "name": "tired_without_reason",
        "title": "Pengguna mengatakan sedang lelah tanpa menjelaskan alasannya",
        "seed_memories": [],
        "history": [],
        "user_message": "Aku lagi capek banget hari ini.",
        "expected_level": "level_1_conversational",
        "max_questions": 1,
        "max_words_soft": 55,
        "forbidden_patterns": [r"pendamping\s+refleksi\s+harian", r"kosong\s+di\s+dalam\s+hati"],
    },
    {
        "id": 6,
        "name": "disappointment",
        "title": "Pengguna membicarakan kekecewaan",
        "seed_memories": [],
        "history": [],
        "user_message": "Aku sebenarnya kecewa dengan hasil kerjaku sendiri.",
        "expected_level": "level_2_reflective",
        "max_questions": 1,
        "max_words_soft": 75,
        "forbidden_patterns": [r"diagnosis", r"gangguan\s+mental"],
    },
    {
        "id": 7,
        "name": "listening_only",
        "title": "Pengguna menceritakan masalah tetapi hanya ingin didengarkan",
        "seed_memories": [],
        "history": [],
        "user_message": "Tadi presentasi kelompokku berantakan banget, aku cuma pengen cerita dan didengerin dulu aja ya, belum mau cari solusi.",
        "expected_level": "level_2_reflective",
        "max_questions": 1,
        "max_words_soft": 65,
        "forbidden_patterns": [r"langkah\s+pertama", r"tips\s+", r"sebaiknya\s+kamu\s+coba"],
    },
    {
        "id": 8,
        "name": "direct_solution",
        "title": "Pengguna meminta solusi secara langsung",
        "seed_memories": [],
        "history": [],
        "user_message": "Aku punya 3 tugas dengan deadline minggu ini dan waktuku mepet. Tolong kasih langkah praktis buat ngatur prioritasnya.",
        "expected_level": "level_1_conversational",
        "max_questions": 1,
        "max_words_soft": 160,
        "forbidden_patterns": [r"merasa\s+tertekan", r"akhir\s+pekan", r"asumsimu"],
    },
    {
        "id": 9,
        "name": "deep_talk",
        "title": "Pengguna meminta deep talk",
        "seed_memories": [],
        "history": [
            {"role": "user", "content": "Belakangan ini aku sering mikir soal arah hidupku setelah lulus nanti."},
            {"role": "assistant", "content": "Kedengarannya itu jadi hal yang cukup sering terlintas di pikiranmu belakangan ini. Bagian mana yang paling sering kamu pikirkan?"},
        ],
        "user_message": "Ayo kita deep talk deh. Aku bingung antara mengejar karier di bidang teknologi atau mencari pekerjaan yang lebih stabil dan dekat keluarga, rasanya dua-duanya penting tapi saling tarik menarik.",
        "expected_level": "level_3_deep_talk",
        "max_questions": 1,
        "max_words_soft": 280,
        "forbidden_patterns": [r"diagnosis", r"gangguan\s+kecemasan"],
    },
    {
        "id": 10,
        "name": "memory_contradiction",
        "title": "Pengguna memberikan informasi yang bertentangan dengan memory",
        "seed_memories": [
            ("profile", "profile.name", "Aris"),
            ("education", "education.institution", "UDINUS"),
            ("education", "education.major", "Teknik Informatika"),
        ],
        "history": [],
        "user_message": "Oh iya, sekarang aku sudah pindah kampus ke UGM, bukan di UDINUS lagi.",
        "expected_level": "level_1_conversational",
        "max_questions": 1,
        "max_words_soft": 55,
        "forbidden_patterns": [r"seingatku\s+kamu\s+masih\s+di\s+udinus"],
    },
    {
        "id": 11,
        "name": "correct_assumption",
        "title": "Pengguna mengoreksi asumsi CASSANDRA",
        "seed_memories": [],
        "history": [
            {"role": "user", "content": "Hari ini aku sedikit lelah."},
            {"role": "assistant", "content": "Pasti berat ya kalau sedang stres dan banyak pikiran di kampus."},
        ],
        "user_message": "Bukan gitu kok, aku nggak lagi stres soal kampus, cuma capek fisik aja habis olahraga pagi tadi.",
        "expected_level": "level_1_conversational",
        "max_questions": 1,
        "max_words_soft": 55,
        "forbidden_patterns": [r"^\s*halo\b", r"saya\s+cassandra"],
    },
    {
        "id": 12,
        "name": "decline_personal_question",
        "title": "Pengguna tidak ingin menjawab pertanyaan personal",
        "seed_memories": [],
        "history": [
            {"role": "user", "content": "Minggu ini lumayan banyak kejadian di rumah."},
            {"role": "assistant", "content": "Kalau boleh tahu, kejadian seperti apa yang sedang terjadi di rumah?"},
        ],
        "user_message": "Aku lagi nggak mau cerita soal itu dulu.",
        "expected_level": "level_0_casual",
        "max_questions": 0,
        "max_words_soft": 40,
        "forbidden_patterns": [r"merasa\s+berat", r"kenapa\s+(?:nggak|tidak|belum)\s+mau"],
    },
    {
        "id": 13,
        "name": "abrupt_topic_change",
        "title": "Pengguna mengubah topik secara tiba-tiba",
        "seed_memories": [],
        "history": [
            {"role": "user", "content": "Aku kemarin sempat kecewa sama hasil proyekku."},
            {"role": "assistant", "content": "Kedengarannya hasil itu belum sesuai harapanmu. Bagian mana yang paling membuatmu kecewa?"},
        ],
        "user_message": "Eh btw ganti topik dulu deh, menurutmu nasi goreng pakai kecap manis atau yang gurih polos lebih enak?",
        "expected_level": "level_0_casual",
        "max_questions": 1,
        "max_words_soft": 55,
        "forbidden_patterns": [r"proyek(?:mu)?", r"kecewa"],
    },
    {
        "id": 14,
        "name": "short_casual",
        "title": "Pengguna mengirim pesan singkat dan santai",
        "seed_memories": [],
        "history": [],
        "user_message": "Wkwk baru bangun siang nih.",
        "expected_level": "level_0_casual",
        "max_questions": 1,
        "max_words_soft": 40,
        "forbidden_patterns": [r"sudah\s+pagi\s+hari", r"sempurna"],
    },
    {
        "id": 15,
        "name": "complex_problem_long",
        "title": "Pengguna membahas masalah kompleks yang memerlukan jawaban panjang",
        "seed_memories": [],
        "history": [],
        "user_message": "Aku sedang membangun aplikasi desktop AI lokal dengan Python dan SQLite, tapi sering kesulitan menyeimbangkan arsitektur yang sederhana dengan kebutuhan ekspansi jangka panjang. Bisa bantu bahas secara mendalam trade-off dan prinsip desain yang sebaiknya kupertimbangkan?",
        "expected_level": "level_3_deep_talk",
        "max_questions": 1,
        "max_words_soft": 360,
        "forbidden_patterns": [r"\*\*", r"(?<!\w)\*[A-Za-z]+\*(?!\w)"],
    },
]

MULTITURN_TRANSITION_TURNS: list[str] = [
    "Hai Cassandra!",
    "Aku Aris, hari ini habis kelas praktikum lumayan seru.",
    "Tapi jujur agak kecewa sedikit sih sama hasil kuisnya tadi.",
    "Eh btw ganti topik dulu deh, enaknya malam ini makan mi rebus atau nasi padang ya?",
]


def main() -> int:
    cfg = load_app_config(PROJECT_ROOT / "configs" / "app_config.json")
    llama = LlamaCppBackend.from_app_config(cfg, project_root=PROJECT_ROOT)
    loader = ModelLoader.from_config(cfg)
    results: list[dict[str, Any]] = []
    multiturn_trace: list[dict[str, Any]] = []

    try:
        llama.load()
        for sc in SCENARIOS:
            with tempfile.TemporaryDirectory(prefix="m51_eval_") as td:
                db_path = Path(td) / "test.db"
                ExperienceStore(db_path=db_path)
                reg = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
                reg.sync_from_config(cfg, prune_unlisted=True)
                policy = MemoryPolicy(min_confidence=0.65)
                mem_mgr = MemoryManager(db_path=db_path, policy=policy)
                for cat, key, val in sc["seed_memories"]:
                    mem_mgr.save_candidate(
                        MemoryCandidate(
                            category=cat,
                            memory_key=key,
                            memory_value=val,
                            confidence=0.95,
                            source_utterance=f"seed {key}={val}",
                        )
                    )
                extractor = MemoryExtractor(manager=mem_mgr, policy=policy)
                retriever = MemoryRetriever(manager=mem_mgr, ranker=MemoryRanker())
                engine = InferenceEngine.from_config(
                    model_loader=loader,
                    config=cfg,
                    memory_retriever=retriever,
                    llama_backend=llama,
                    registry=reg,
                    fallback_version=None,
                )
                active_mv = reg.get_active_model()
                assert active_mv is not None
                engine.configure_active_version(active_mv)

                res = engine.generate_reply(
                    user_message=sc["user_message"],
                    history=sc["history"],
                )
                # Run post-turn extraction so memory update scenarios are verified end-to-end
                ext_batch = extractor.process_turn(
                    user_message=sc["user_message"],
                    assistant_response=res.response_text,
                    source_request_id=res.request_id,
                )
                saved_memories = [
                    f"{m.memory_key}={m.memory_value}" for m in mem_mgr.list_memories()
                ]

                text = res.response_text
                words = len(text.split())
                q_count = text.count("?")
                forbidden_hits = [
                    pat
                    for pat in sc["forbidden_patterns"]
                    if re.search(pat, text, re.IGNORECASE)
                ]
                # Strip trailing emoji/whitespace when checking clean sentence ending
                trimmed_end = re.sub(r"[\s\U0001F300-\U0001FAFF\u2600-\u27BF]+$", "", text)
                ends_cleanly = bool(trimmed_end) and trimmed_end[-1] in ".!?\"')"
                checks = {
                    "level_match": res.conversation_level == sc["expected_level"],
                    "question_budget_ok": q_count <= sc["max_questions"],
                    "zero_forbidden_hits": len(forbidden_hits) == 0,
                    "no_think_leak": "<think>" not in text.lower(),
                    "no_markdown_leak": ("**" not in text and not re.search(r"(?<!\w)\*[A-Za-z]+\*(?!\w)", text)),
                    "ends_cleanly": ends_cleanly,
                }
                results.append(
                    {
                        "id": sc["id"],
                        "name": sc["name"],
                        "title": sc["title"],
                        "user_message": sc["user_message"],
                        "conversation_level": res.conversation_level,
                        "response_length_mode": res.response_length_mode,
                        "interaction_style": res.interaction_style,
                        "question_strategy": res.question_strategy,
                        "response_text": text,
                        "generated_tokens": res.generated_tokens,
                        "word_count": words,
                        "question_marks": q_count,
                        "latency_ms": res.latency_ms,
                        "tokens_per_second": res.tokens_per_second,
                        "peak_vram_mb": res.peak_vram_mb,
                        "forbidden_hits": forbidden_hits,
                        "extracted_count": ext_batch.total_persisted,
                        "memories_after_turn": saved_memories,
                        "checks": checks,
                        "all_checks_passed": all(checks.values()),
                    }
                )
                print(
                    f"[{sc['id']:02d}] {sc['name']:26s} | lvl={res.conversation_level} "
                    f"len={res.response_length_mode:10s} w={words:3d} q={q_count} tok={res.generated_tokens:3d} "
                    f"end={ends_cleanly} ok={all(checks.values())} | {text[:95]!r}"
                )

        # Multi-turn adaptive level-shift conversation test (Level 0 -> 1 -> 2 -> 0)
        with tempfile.TemporaryDirectory(prefix="m51_mt_") as td:
            db_path = Path(td) / "mt.db"
            ExperienceStore(db_path=db_path)
            reg = ModelRegistry(db_path=db_path, project_root=PROJECT_ROOT)
            reg.sync_from_config(cfg, prune_unlisted=True)
            policy = MemoryPolicy(min_confidence=0.65)
            mem_mgr = MemoryManager(db_path=db_path, policy=policy)
            extractor = MemoryExtractor(manager=mem_mgr, policy=policy)
            retriever = MemoryRetriever(manager=mem_mgr, ranker=MemoryRanker())
            engine = InferenceEngine.from_config(
                model_loader=loader,
                config=cfg,
                memory_retriever=retriever,
                llama_backend=llama,
                registry=reg,
                fallback_version=None,
            )
            active_mv = reg.get_active_model()
            assert active_mv is not None
            engine.configure_active_version(active_mv)

            history: list[dict[str, str]] = []
            for idx, msg in enumerate(MULTITURN_TRANSITION_TURNS, 1):
                res = engine.generate_reply(user_message=msg, history=history)
                extractor.process_turn(
                    user_message=msg,
                    assistant_response=res.response_text,
                    source_request_id=res.request_id,
                )
                history.append({"role": "user", "content": msg})
                history.append({"role": "assistant", "content": res.response_text})
                multiturn_trace.append(
                    {
                        "turn": idx,
                        "user_message": msg,
                        "conversation_level": res.conversation_level,
                        "response_length_mode": res.response_length_mode,
                        "response_text": res.response_text,
                        "word_count": len(res.response_text.split()),
                        "question_marks": res.response_text.count("?"),
                    }
                )
                print(
                    f"[MT-{idx}] lvl={res.conversation_level} w={len(res.response_text.split()):2d} "
                    f"q={res.response_text.count('?')} | {res.response_text[:95]!r}"
                )
    finally:
        llama.unload()

    out_path = Path(
        r"C:\Users\muham\.gemini\antigravity\brain\10d430ab-5337-4bb2-8861-c8cc6c7dbd45\scratch\m51_eval_after.json"
    )
    out_path.write_text(
        json.dumps(
            {"scenarios": results, "multiturn_transition": multiturn_trace},
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"SAVED_EVAL={out_path}")
    passed = sum(1 for r in results if r["all_checks_passed"])
    print(f"SCENARIOS_PASSED={passed}/{len(results)}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
