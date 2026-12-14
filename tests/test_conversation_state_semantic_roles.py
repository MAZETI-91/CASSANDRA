"""M5.3.6 Conversational Context & Semantic Role Intelligence Test Suite.

Covers all 12 required synthetic test cases plus the mandatory 7-step multi-turn
scenario (A-G) using synthetic identities (Kirana/Kiki, Bima, Raka) and isolated
temporary SQLite databases. Never touches production data/cassandra.db.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.conversation_depth import ConversationDepthController, UserNeed
from core.conversation_policy import sanitize_assistant_experience_hallucinations
from core.conversation_state import ConversationStateTracker


def _seed_kirana_kiki(mm: MemoryManager) -> Any:
    person, _ = mm.longitudinal.upsert_person(
        canonical_name="Kirana",
        aliases=["Kiki"],
        preferred_reference="Kiki",
        relationship_to_user="partner",
    )
    return person


def test_case_1_2_3_6_mandatory_multiturn_semantic_attribution_and_correction(tmp_path: Path) -> None:
    """Cases 1, 2, 3, 6 & Mandatory Scenario A-G: Activity vs health, mutual disagreement, alias continuity & user correction."""
    mm = MemoryManager(db_path=tmp_path / "m536_core.db")
    person = _seed_kirana_kiki(mm)
    known = mm.longitudinal.list_people(status="active")

    tracker = ConversationStateTracker()
    # Turn 1 (A): partner sick + user busy with campus internship
    tracker.process_user_turn(
        "Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus.",
        known_people=known,
    )
    st1 = tracker.to_dict()
    user_p = next(p for p in st1["participants"] if p["entity_id"] == "user")
    kiki_p = next(p for p in st1["participants"] if p["entity_id"] == person.person_id)

    assert any(
        f["attribute"] == "current_activity" and "magang internal kampus" in f["value"].lower() and f["status"] == "active"
        for f in user_p["facts"]
    )
    assert not any(f["attribute"] == "health_context" for f in user_p["facts"])
    assert any(
        f["attribute"] == "health_context" and "sakit" in f["value"].lower() and f["status"] == "active"
        for f in kiki_p["facts"]
    )
    assert not any(f["attribute"] == "current_activity" for f in kiki_p["facts"])

    # Turn 2 (B & C): mutual disagreement + plan to visit her house -> MUST NOT assume user is angry!
    tracker.process_user_turn(
        "Sekarang lagi marahan sih, tapi nanti aku mau kerumahnya.",
        known_people=known,
    )
    st2 = tracker.to_dict()
    user_p2 = next(p for p in st2["participants"] if p["entity_id"] == "user")
    assert not any(
        f["attribute"] == "current_emotional_state" and "marah" in f["value"].lower() and f["polarity"] == "affirmed"
        for f in user_p2["facts"]
    )
    assert any("ke rumah Kiki" in pl for pl in st2["user_plan"])
    assert any("marahan" in inter["description"].lower() for inter in st2["interactions"])

    # Turn 3: dual contrastive restatement preserves richer activity detail & correct roles
    tracker.process_user_turn(
        "Kiki yang sakit, aku yang sibuk magang.",
        known_people=known,
    )
    st3 = tracker.to_dict()
    user_p3 = next(p for p in st3["participants"] if p["entity_id"] == "user")
    assert any("magang internal kampus" in f["value"].lower() and f["status"] == "active" for f in user_p3["facts"])

    # Turn 4 (D & E): Explicit correction "Bukan aku yang marah, tapi dia."
    tracker.process_user_turn(
        "Bukan aku yang marah, tapi dia.",
        known_people=known,
    )
    st4 = tracker.to_dict()
    user_p4 = next(p for p in st4["participants"] if p["entity_id"] == "user")
    kiki_p4 = next(p for p in st4["participants"] if p["entity_id"] == person.person_id)

    assert any(
        f["attribute"] == "current_emotional_state" and f["polarity"] == "negated" and f["source"] == "explicit_user_correction"
        for f in user_p4["facts"]
    )
    assert any(
        f["attribute"] == "current_emotional_state"
        and "marah" in f["value"].lower()
        and f["polarity"] == "affirmed"
        and f["source"] == "explicit_user_correction"
        and f["status"] == "active"
        for f in kiki_p4["facts"]
    )
    assert any("alasan kiki marah" in u.lower() for u in st4["unknowns"])

    # Verify ConversationDepthController detects "Bukan aku yang marah, tapi dia." as a correction!
    depth_ctrl = ConversationDepthController()
    strat = depth_ctrl.decide("Bukan aku yang marah, tapi dia.")
    assert strat.user_need == UserNeed.CORRECT_ASSISTANT

    # Turn 5 (F & G): Recap query preserves grounded state & context card cleanly
    tracker.process_user_turn("Tadi kita bahas apa ya?", known_people=known)
    card = tracker.build_context_card()
    assert "CURRENT CONVERSATION CONTEXT" in card
    assert "USER:" in card
    assert "magang internal kampus" in card.lower()
    assert "ke rumah Kiki" in card
    assert "Canonical name: Kirana." in card
    assert "Preferred alias: Kiki." in card
    assert "sakit" in card.lower()
    assert "marah" in card.lower()
    assert "UNKNOWN:" in card
    assert 'Do NOT claim assistant experiences' in card


def test_case_4_5_multiple_people_and_ambiguous_pronoun_detection(tmp_path: Path) -> None:
    """Cases 4 & 5: Multiple people in one story stay separate; ambiguous 'dia' triggers clarification."""
    mm = MemoryManager(db_path=tmp_path / "m536_multi.db")
    bima, _ = mm.longitudinal.upsert_person(canonical_name="Bima", relationship_to_user="friend")
    raka, _ = mm.longitudinal.upsert_person(canonical_name="Raka", relationship_to_user="classmate")
    known = mm.longitudinal.list_people(status="active")

    tracker = ConversationStateTracker()
    tracker.process_user_turn("Bima lagi sakit, sedangkan Raka sibuk proyek kampus.", known_people=known)
    st = tracker.to_dict()
    bima_p = next(p for p in st["participants"] if p["entity_id"] == bima.person_id)
    raka_p = next(p for p in st["participants"] if p["entity_id"] == raka.person_id)
    assert any(f["attribute"] == "health_context" and "sakit" in f["value"].lower() for f in bima_p["facts"])
    assert any(f["attribute"] == "current_activity" and "proyek" in f["value"].lower() for f in raka_p["facts"])

    # Now user uses ambiguous 'dia' when BOTH Bima and Raka are active -> MUST flag ambiguity, NEVER guess!
    tracker.process_user_turn("Dia tadi kelihatan kesal banget.", known_people=known)
    assert tracker.ambiguous_pronoun_hint is not None
    assert "Bima" in tracker.ambiguous_pronoun_hint and "Raka" in tracker.ambiguous_pronoun_hint


def test_case_7_8_11_12_chronology_correction_updates_reset_and_memory_hydration(tmp_path: Path) -> None:
    """Cases 7, 8, 11 & 12: Chronology correction, resolution update, topic reset, and persistent memory hydration."""
    mm = MemoryManager(db_path=tmp_path / "m536_lifecycle.db")
    person = _seed_kirana_kiki(mm)
    ep, _ = mm.longitudinal.record_episode(
        topic="relationship_conflict",
        summary="Pengguna dan Kirana sempat salah paham soal waktu ketemu.",
        people_ids=[person.person_id],
    )
    known = mm.longitudinal.list_people(status="active")

    tracker = ConversationStateTracker()
    # Case 12: Hydrate working state from persistent memory at start of fresh session
    tracker.sync_from_conversation(
        history=[],
        current_user_message="Kiki tadi ngabarin aku lagi.",
        known_people=known,
        resolved_people=(person,),
        retrieved_episodes=(ep,),
    )
    assert "salah paham" in tracker.build_context_card().lower()

    # Case 7: Chronology correction supersedes previous timeline
    tracker.process_user_turn("Bukan kemarin, tapi baru tadi pagi dia ngabarin.", known_people=known)
    st_ch = tracker.to_dict()
    assert any("tadi pagi" in c["value"].lower() and "bukan kemarin" in c["value"].lower() for c in st_ch["chronology"])

    # Case 8: New development updates disagreement state to resolved
    tracker.process_user_turn("Sekarang lagi marahan sih.", known_people=known)
    tracker.process_user_turn("Alhamdulillah sekarang kami sudah baikan.", known_people=known)
    st_dev = tracker.to_dict()
    assert any("baikan" in i["description"].lower() for i in st_dev["interactions"])
    assert not any("sedang mengalami perselisihan" in i["description"].lower() for i in st_dev["interactions"])

    # Case 11: Topic reset clears working state WITHOUT touching SQLite persistent memory!
    tracker.process_user_turn("Ganti topik, bahas yang lain aja.", known_people=known)
    assert tracker.has_grounded_state() is False
    assert tracker.build_context_card() == ""
    # Persistent SQLite memories remain 100% untouched
    assert len(mm.longitudinal.list_people(status="active")) == 1
    assert len(mm.longitudinal.list_episodes(status="active")) == 1


def test_case_9_10_assistant_hallucination_guard_and_no_unsupported_assumptions() -> None:
    """Cases 9 & 10: Strip assistant human-experience hallucinations while keeping genuine empathy intact."""
    hallucinated = (
        "Aku mengerti situasimu sekarang. Aku juga lelah dengan magang internal kampus. "
        "Semoga obrolanmu dengan Kiki nanti berjalan tenang."
    )
    cleaned = sanitize_assistant_experience_hallucinations(hallucinated)
    assert "aku juga lelah" not in cleaned.lower()
    assert "aku mengerti situasimu sekarang" in cleaned.lower()
    assert "kiki" in cleaned.lower()

    hallucinated_2 = "Aku sedang sibuk magang juga minggu ini."
    cleaned_2 = sanitize_assistant_experience_hallucinations(hallucinated_2)
    assert "magang" not in cleaned_2.lower()
    assert len(cleaned_2) >= 10

    normal_empathy = "Aku dengerin ceritamu kok. Mau bahas bagian mana dulu?"
    assert sanitize_assistant_experience_hallucinations(normal_empathy) == normal_empathy


def test_real_desktop_multiturn_context_card_injection_end_to_end(tmp_path: Path) -> None:
    """Actual PySide6 desktop pipeline test verifying Context Card injection across Turns A-G."""
    db_path = tmp_path / "m536_desktop_e2e.db"
    project_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONPATH"] = str(project_root)

    script = f"""
import json, time
from pathlib import Path
from PySide6.QtWidgets import QApplication
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.backends.base_backend import BackendGenerateResponse
from core.inference import InferenceEngine
from core.prompt_manager import PromptManager
from core.safety import SafetyGuard
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel

class _CaptureBackend:
    is_loaded = True
    active_model_id = "qwen35-2b-test"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    backend_name = "llama.cpp"
    runtime_version = "b-test"
    model_sha256 = "0" * 64
    adapter_sha256 = None
    def __init__(self):
        self.sys_prompts = []
        self.next_reply = "Oke, aku paham."
        self.server_manager = type("_SM", (), {{"is_process_alive": False}})()
    def _memory_probe(self):
        return type("_Mem", (), {{"vram_free_mb": 4096.0, "ram_available_mb": 6144.0}})()
    def generate(self, req, **_kw):
        msgs = getattr(req, "messages", [])
        self.sys_prompts.append(msgs[0]["content"] if msgs else "")
        return BackendGenerateResponse(
            content=self.next_reply,
            prompt_tokens=80,
            generated_tokens=16,
            latency_ms=10.0,
            tokens_per_second=40.0,
            peak_vram_mb=1000.0,
            runtime_backend="llama.cpp",
            device="cuda:0",
            dtype="Q4_K_M",
            runtime_version="b-test",
            model_sha256="0" * 64,
        )
    def unload(self): pass
    def status_summary(self): return {{"backend": "llama.cpp", "loaded": True}}

app = QApplication([])
mm = MemoryManager(db_path=Path(r"{str(db_path)}"))
mm.longitudinal.upsert_person(
    canonical_name="Kirana", aliases=["Kiki"], preferred_reference="Kiki", relationship_to_user="partner"
)
ret = MemoryRetriever(mm)
backend = _CaptureBackend()
engine = InferenceEngine(
    model_loader=backend,
    llama_backend=backend,
    active_backend_name="llama.cpp",
    prompt_manager=PromptManager(),
    safety_guard=SafetyGuard(),
    memory_retriever=ret,
)
panel = ChatPanel()
panel.set_model_loaded(True, detail="qwen35-2b-test")
replies = []
_orig = panel.add_assistant_message
def _cap(t, *a, **kw):
    replies.append(str(t))
    return _orig(t, *a, **kw)
panel.add_assistant_message = _cap
ctrl = ChatSessionController(engine=engine, chat_panel=panel, config={{}})

history = []
def send(msg, reply="Baik, aku dengerin."):
    backend.next_reply = reply
    before = len(replies)
    panel.message_submitted.emit(msg, list(history))
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        app.processEvents()
        if not ctrl.is_busy and len(replies) > before:
            break
        time.sleep(0.015)
    ans = replies[-1]
    history.append({{"role": "user", "content": msg}})
    history.append({{"role": "assistant", "content": ans}})
    return ans

try:
    r1 = send(
        "Ya kan karena Kiki yang lagi sakit, akunya sibuk magang internal kampus.",
        reply="Aku juga lelah banget magang. Semoga Kiki lekas sembuh ya.",
    )
    send("Sekarang lagi marahan sih, tapi nanti aku mau kerumahnya.")
    send("Bukan aku yang marah, tapi dia.")
    send("Tadi kita bahas apa ya?")
    final_prompt = backend.sys_prompts[-1]
    state = engine.conversation_state.to_dict()
    print("RESULT_JSON:" + json.dumps({{
        "r1": r1,
        "final_prompt": final_prompt,
        "state": state,
    }}, ensure_ascii=False))
finally:
    ctrl.shutdown()
    panel.close()
    app.processEvents()
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=45,
        check=False,
    )
    assert proc.returncode == 0, f"Desktop E2E failed:\n{proc.stdout}\n{proc.stderr}"
    payload = None
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            payload = json.loads(line[len("RESULT_JSON:") :])
    assert payload is not None
    # Hallucinated "Aku juga lelah banget magang." was stripped from Turn 1 reply!
    assert "aku juga lelah" not in payload["r1"].lower()
    assert "kiki" in payload["r1"].lower()
    # Final recap prompt carries full grounded CURRENT CONVERSATION CONTEXT card!
    fp = payload["final_prompt"]
    assert "CURRENT CONVERSATION CONTEXT" in fp
    assert "magang internal kampus" in fp.lower()
    assert "ke rumah Kiki" in fp
    assert "sakit" in fp.lower()
    assert "marah" in fp.lower()
    assert "bukan yang marah" in fp.lower()
