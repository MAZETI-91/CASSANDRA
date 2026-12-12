"""Person Entity Resolution, Alias Grounding & Singular Reference Tests.

Covers all 12 required synthetic scenarios through the ACTUAL PySide6 desktop
application (ChatPanel -> ChatSessionController -> InferenceEngine ->
MemoryExtractor -> LongitudinalMemoryStore <-> MemoryManagementDialog) across
complete OS process restarts using an isolated temporary SQLite database.

Uses strictly synthetic identities (Kirana/Kiki, Rina/Rini, Bima/Raka, etc.).
Never touches production data/cassandra.db.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.conversation_policy import enforce_singular_person_reference


def _run_desktop_subprocess(db_path: Path, phase_code: str) -> dict[str, Any]:
    """Run a fresh OS Python process with real PySide6 desktop widgets against db_path."""
    project_root = Path(__file__).resolve().parent.parent
    env = dict(os.environ)
    env["QT_QPA_PLATFORM"] = "offscreen"
    env["PYTHONPATH"] = str(project_root)

    script = f"""
import json, sys, time
from pathlib import Path
from unittest.mock import patch
from PySide6.QtWidgets import QApplication, QInputDialog
from continual_learning.memory.memory_extractor import MemoryExtractor
from continual_learning.memory.memory_manager import MemoryManager
from continual_learning.memory.memory_retriever import MemoryRetriever
from core.backends.base_backend import BackendGenerateResponse
from core.inference import InferenceEngine
from core.prompt_manager import PromptManager
from core.safety import SafetyGuard
from desktop.main import ChatSessionController
from desktop.ui.chat_panel import ChatPanel
from desktop.ui.memory_dialog import MemoryManagementDialog

class _RecordingBackend:
    is_loaded = True
    active_model_id = "qwen35-2b-test"
    device = "cuda:0"
    dtype_name = "Q4_K_M"
    backend_name = "llama.cpp"
    runtime_version = "b-test"
    model_sha256 = "0" * 64
    adapter_sha256 = None

    def __init__(self):
        self.captured_prompts = []
        self.next_reply = "Baik, aku dengerin ceritamu."
        self.server_manager = type("_SM", (), {{"is_process_alive": False}})()

    def _memory_probe(self):
        return type("_Mem", (), {{"vram_free_mb": 4096.0, "ram_available_mb": 6144.0, "vram_used_mb": 1200.0, "ram_used_mb": 2048.0}})()

    def generate(self, req, **_kw):
        msgs = getattr(req, "messages", [])
        sys_msg = msgs[0]["content"] if msgs and msgs[0].get("role") == "system" else ""
        self.captured_prompts.append(sys_msg)
        return BackendGenerateResponse(
            content=self.next_reply,
            prompt_tokens=60,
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

    def unload(self):
        pass

    def status_summary(self):
        return {{"backend": "llama.cpp", "loaded": True}}

app = QApplication([])
db_path = Path(r"{str(db_path)}")
mm = MemoryManager(db_path=db_path)
ext = MemoryExtractor(mm)
ret = MemoryRetriever(mm)
backend = _RecordingBackend()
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
received_replies = []
_orig_add = panel.add_assistant_message
def _cap(text, *a, **kw):
    received_replies.append(str(text))
    return _orig_add(text, *a, **kw)
panel.add_assistant_message = _cap

controller = ChatSessionController(
    engine=engine,
    chat_panel=panel,
    config={{}},
    memory_extractor=ext,
)
dlg = MemoryManagementDialog(mm)
controller.memory_updated.connect(lambda _b: dlg.refresh_memories())
extraction_done_count = [0]
controller.memory_updated.connect(lambda _b: extraction_done_count.__setitem__(0, extraction_done_count[0] + 1))

def send(msg, *, reply_override=None, wait_memory=True):
    if reply_override is not None:
        backend.next_reply = reply_override
    before_rep = len(received_replies)
    before_ext = extraction_done_count[0]
    panel.message_submitted.emit(msg, [])
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        app.processEvents()
        if not controller.is_busy and len(received_replies) > before_rep:
            if not wait_memory or extraction_done_count[0] > before_ext:
                break
        time.sleep(0.015)
    # Flush any pending queued signals
    for _ in range(5):
        app.processEvents()
        time.sleep(0.01)
    if len(received_replies) <= before_rep:
        raise RuntimeError(f"Timeout waiting for reply to: {{msg!r}}")
    return received_replies[-1]

result = {{}}
try:
{phase_code}
finally:
    controller.shutdown()
    dlg.close()
    panel.close()
    app.processEvents()
print("RESULT_JSON:" + json.dumps(result, ensure_ascii=False))
"""
    proc = subprocess.run(
        [sys.executable, "-c", script],
        cwd=str(project_root),
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Desktop subprocess failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT_JSON:"):
            return json.loads(line[len("RESULT_JSON:") :])
    raise AssertionError(f"Missing RESULT_JSON in stdout:\n{proc.stdout}")


def test_real_desktop_person_entity_resolution_alias_and_restarts(tmp_path: Path) -> None:
    """Real multi-process PySide6 desktop test covering Cases 1–5, 7–11 across restarts."""
    db_path = tmp_path / "person_entity_desktop.db"

    # ------------------------------------------------------------------
    # PROCESS 1: Introduce Kirana (partner), introduce nickname Kiki via 'dia',
    # share a story about Kiki, and verify ONE canonical person record in DB & UI
    # ------------------------------------------------------------------
    p1 = _run_desktop_subprocess(
        db_path,
        """
    # Case 1: Introduce person using canonical name
    send("Nama pacarku Kirana.")
    # Case 2: Introduce nickname for the same person using 'dia'
    send("Aku biasa manggil dia Kiki.")
    # Share a story involving Kiki so an episodic memory links to Kirana's person_id
    send("Kemarin Kiki sempat salah paham sama aku soal jadwal ketemu di kampus, aku agak kepikiran.")

    dlg.refresh_memories()
    people = mm.longitudinal.list_people(status="active")
    eps = mm.longitudinal.list_episodes(status="active", person_id=people[0].person_id) if people else []
    ui_rows = [
        [dlg._people_table.item(r, c).text() for c in range(dlg._people_table.columnCount())]
        for r in range(dlg._people_table.rowCount())
    ]
    if ui_rows:
        dlg._people_table.selectRow(0)
        app.processEvents()
    inspector = dlg._people_inspector.toPlainText()

    result = {
        "people_count": len(people),
        "person_id": people[0].person_id if people else None,
        "canonical_name": people[0].canonical_name if people else None,
        "preferred_reference": people[0].preferred_reference if people else None,
        "aliases": list(people[0].aliases) if people else [],
        "relationship": people[0].relationship_to_user if people else None,
        "alias_provenance_keys": list(people[0].alias_provenance.keys()) if people else [],
        "linked_episodes_count": len(eps),
        "ui_rows": ui_rows,
        "inspector": inspector,
    }
""",
    )
    assert p1["people_count"] == 1
    assert p1["canonical_name"] == "Kirana"
    assert p1["preferred_reference"] == "Kiki"
    assert "Kiki" in p1["aliases"]
    assert p1["relationship"] == "partner"
    assert "Kiki" in p1["alias_provenance_keys"]
    assert p1["linked_episodes_count"] >= 1
    assert len(p1["ui_rows"]) == 1
    assert p1["ui_rows"][0][0] == "Kirana"
    assert p1["ui_rows"][0][1] == "Kiki"
    assert "Kirana" in p1["inspector"] and "Kiki" in p1["inspector"]
    canonical_pid = p1["person_id"]

    # ------------------------------------------------------------------
    # PROCESS 2 (COMPLETE DESKTOP RESTART):
    # - Case 3: Mention nickname in new session
    # - Case 4: Refer to person using 'dia'
    # - Case 5: Ask about previous story involving Kirana
    # - Case 10: Verify prompt injection has CONFIRMED PERSON + person_id + aliases + REFERENCE GUIDANCE
    # - Case 11: Verify singular reference guard fixes mistaken plural 'mereka' -> 'dia'
    # - Case 7 & 8: Correct alias & update relationship, then verify persistence across restart #2
    # ------------------------------------------------------------------
    p2 = _run_desktop_subprocess(
        db_path,
        """
    # Case 3 & 10 & 11: Mention nickname in fresh session; simulate model accidentally saying 'mereka'
    reply_nick = send(
        "Kiki tadi menghubungiku lagi.",
        reply_override="Wah, sepertinya mereka memang ingin bicara baik-baik denganmu soal kemarin.",
    )
    prompt_nick = backend.captured_prompts[-1]

    # Case 4: Refer to the person using 'dia'
    reply_dia = send(
        "Menurutmu aku harus bilang apa ke dia nanti?",
        reply_override="Kamu bisa dengarkan penjelasan mereka dulu dengan tenang.",
    )
    prompt_dia = backend.captured_prompts[-1]

    # Case 5: Ask about previous story involving canonical name
    reply_story = send(
        "Aku mau cerita lagi tentang Kirana yang kemarin.",
        reply_override="Boleh, ceritakan saja kelanjutan soal Kiki.",
    )
    prompt_story = backend.captured_prompts[-1]

    # Case 7: Correct incorrect alias via UI/store & verify persistence
    dlg.refresh_memories()
    dlg._people_table.selectRow(0)
    app.processEvents()
    p0 = mm.longitudinal.list_people(status="active")[0]
    mm.longitudinal.remove_person_alias(p0.person_id, "Kiki")
    mm.longitudinal.add_person_alias(p0.person_id, "Nana", set_as_preferred=True, source="user_correction")

    # Case 8: Update relationship via natural language transition
    send("Aku sama Kirana sudah putus.")
    updated = mm.longitudinal.get_person(p0.person_id)

    result = {
        "reply_nick": reply_nick,
        "prompt_nick": prompt_nick,
        "reply_dia": reply_dia,
        "prompt_dia": prompt_dia,
        "prompt_story": prompt_story,
        "people_count": len(mm.longitudinal.list_people(status="active")),
        "updated_aliases": list(updated.aliases),
        "updated_pref": updated.preferred_reference,
        "updated_rel": updated.relationship_to_user,
        "updated_status": updated.relationship_status,
        "history_len": len(updated.relationship_history),
    }
""",
    )
    assert p2["people_count"] == 1
    # Case 10: Prompt injection includes canonical person_id, preferred_reference, aliases, and guidance
    assert "CONFIRMED PERSON:" in p2["prompt_nick"]
    assert canonical_pid in p2["prompt_nick"]
    assert "Canonical name: Kirana" in p2["prompt_nick"]
    assert "User's preferred reference: Kiki" in p2["prompt_nick"]
    assert "REFERENCE GUIDANCE:" in p2["prompt_nick"]
    assert 'Never refer to this single person as "mereka"' in p2["prompt_nick"]
    assert "CONFIRMED PERSON:" in p2["prompt_dia"]
    assert canonical_pid in p2["prompt_dia"]
    assert "CONFIRMED PERSON:" in p2["prompt_story"]
    assert "salah paham" in p2["prompt_story"].lower()

    # Case 11: Singular reference policy corrects single-person 'mereka' -> 'dia'
    assert "mereka" not in p2["reply_nick"].lower()
    assert "dia" in p2["reply_nick"].lower()
    assert "mereka" not in p2["reply_dia"].lower()
    assert "dia" in p2["reply_dia"].lower()

    # Case 7 & 8: Alias corrected and relationship transitioned without creating duplicate person
    assert p2["updated_aliases"] == ["Nana"]
    assert p2["updated_pref"] == "Nana"
    assert p2["updated_rel"] == "ex_partner"
    assert p2["updated_status"] == "ended"
    assert p2["history_len"] >= 1

    # ------------------------------------------------------------------
    # PROCESS 3 (SECOND FULL RESTART - Case 9):
    # Verify corrected alias ('Nana') & updated relationship ('ex_partner') persist
    # ------------------------------------------------------------------
    p3 = _run_desktop_subprocess(
        db_path,
        """
    dlg.refresh_memories()
    res_nana = ret.retrieve("Nana tadi kirim pesan singkat.", record_access=False)
    ui_rows = [
        [dlg._people_table.item(r, c).text() for c in range(dlg._people_table.columnCount())]
        for r in range(dlg._people_table.rowCount())
    ]
    result = {
        "ui_rows": ui_rows,
        "resolved_count": len(res_nana.resolved_people),
        "resolved_id": res_nana.resolved_people[0].person_id if res_nana.resolved_people else None,
        "resolved_pref": res_nana.resolved_people[0].preferred_reference if res_nana.resolved_people else None,
        "resolved_rel": res_nana.resolved_people[0].relationship_to_user if res_nana.resolved_people else None,
        "context_block": res_nana.context_block,
    }
""",
    )
    assert p3["resolved_count"] == 1
    assert p3["resolved_id"] == canonical_pid
    assert p3["resolved_pref"] == "Nana"
    assert p3["resolved_rel"] == "ex_partner"
    assert p3["ui_rows"][0][0] == "Kirana"
    assert p3["ui_rows"][0][1] == "Nana"
    assert "Mantan Pasangan" in p3["ui_rows"][0][3]


def test_similar_names_no_accidental_merge_and_merge_unmerge_roundtrip(tmp_path: Path) -> None:
    """Case 6 + Section 7: Similar names stay distinct; same-name asks clarification; merge/unmerge reversible."""
    db_path = tmp_path / "similar_and_unmerge.db"
    mm = MemoryManager(db_path=db_path)
    ext = MemoryExtractor(mm)
    store = mm.longitudinal

    # Similar names Rina & Rini must NEVER merge
    ext.process_turn(user_message="Teman kampusku namanya Rina.")
    ext.process_turn(user_message="Rekan kerjaku namanya Rini.")
    people = store.list_people(status="active")
    assert len(people) == 2
    assert {p.canonical_name for p in people} == {"Rina", "Rini"}

    # Two distinct people with the SAME name (different roles/disambiguators) stay separate
    ext.process_turn(user_message="Teman kampusku namanya Nadia.")
    ext.process_turn(user_message="Rekan kerjaku namanya Nadia.")
    nadias = [p for p in store.list_people(status="active") if p.canonical_name == "Nadia"]
    assert len(nadias) == 2

    # Asking about 'Nadia' without context triggers ambiguity clarification rather than guessing
    ambig = store.resolve_person_references("Nadia tadi ngajak diskusi.")
    assert ambig.ambiguous is True
    assert len(ambig.ambiguous_candidates) == 2

    # Link an episode to Rini, merge Rini into Rina, then UNMERGE cleanly!
    rina = next(p for p in people if p.canonical_name == "Rina")
    rini = next(p for p in people if p.canonical_name == "Rini")
    ep_rini, _ = store.record_episode(
        topic="work",
        summary="Pengguna berdiskusi proyek kantor dengan Rini.",
        people_ids=[rini.person_id],
    )
    merged = store.merge_people(rina.person_id, rini.person_id)
    assert "Rini" in merged.aliases
    assert len(store.list_merged_people(primary_id=rina.person_id)) == 1
    assert any(ep.episode_id == ep_rini.episode_id for ep in store.list_episodes(person_id=rina.person_id))

    restored_rini, restored_rina = store.unmerge_person(rini.person_id)
    assert restored_rini.status == "active"
    assert restored_rini.merged_into_person_id is None
    assert "Rini" not in restored_rina.aliases
    assert any(ep.episode_id == ep_rini.episode_id for ep in store.list_episodes(person_id=rini.person_id))
    assert not any(ep.episode_id == ep_rini.episode_id for ep in store.list_episodes(person_id=rina.person_id))


def test_pair_alias_and_natural_indonesian_alias_patterns(tmp_path: Path) -> None:
    """Section 3: Recognize 'X itu aku panggil Y', 'X dan Y itu orang yang sama', and alias corrections."""
    db_path = tmp_path / "pair_alias.db"
    mm = MemoryManager(db_path=db_path)
    ext = MemoryExtractor(mm)
    store = mm.longitudinal

    ext.process_turn(user_message="Nama pacarku Laras.")
    ext.process_turn(user_message="Laras itu aku panggil Lala.")
    people = store.list_people(status="active")
    assert len(people) == 1
    assert people[0].canonical_name == "Laras"
    assert people[0].preferred_reference == "Lala"
    assert "Lala" in people[0].aliases

    # Alias correction in natural Indonesian
    ext.process_turn(user_message="Panggilan Laras bukan Lala tapi Ara.")
    updated = store.get_person(people[0].person_id)
    assert updated is not None
    assert "Lala" not in updated.aliases
    assert "Ara" in updated.aliases
    assert updated.preferred_reference == "Ara"

    # Reference via 'orang yang sama' resolves cleanly
    res = store.resolve_person_references("Orang yang sama tadi nelepon aku.")
    assert res.is_single_entity
    assert res.matched_people[0].person_id == people[0].person_id


def test_singular_vs_plural_indonesian_reference_policy(tmp_path: Path) -> None:
    """Cases 11 & 12: Fix single-person 'mereka' -> 'dia', NEVER break genuine plural 'mereka'."""
    db_path = tmp_path / "singular_plural.db"
    mm = MemoryManager(db_path=db_path)
    store = mm.longitudinal
    bima, _ = store.upsert_person(
        canonical_name="Bima",
        aliases=["Bim"],
        preferred_reference="Bim",
        relationship_to_user="partner",
    )
    raka, _ = store.upsert_person(
        canonical_name="Raka",
        relationship_to_user="friend",
    )

    # Case 11: Single confirmed person -> mistaken 'mereka' becomes 'dia'
    fixed = enforce_singular_person_reference(
        "Sepertinya mereka sedang sibuk hari ini. Mereka pasti akan menghubungimu lagi nanti.",
        resolved_people=(bima,),
        user_message="Bim belum balas pesanku dari pagi.",
    )
    assert fixed == "Sepertinya dia sedang sibuk hari ini. Dia pasti akan menghubungimu lagi nanti."

    # Case 12a: Multiple distinct resolved people -> plural 'mereka' MUST remain untouched!
    plural_multi = enforce_singular_person_reference(
        "Bima dan Raka terlihat kompak, semoga diskusi dengan mereka berjalan lancar.",
        resolved_people=(bima, raka),
        user_message="Tadi aku ketemu Bima dan Raka di kafe.",
    )
    assert "mereka" in plural_multi

    # Case 12b: User discusses a plural group ('teman-teman', 'orang tua') -> plural 'mereka' untouched!
    plural_group = enforce_singular_person_reference(
        "Wajar kalau kamu ingin mendengar pendapat mereka dulu.",
        resolved_people=(bima,),
        user_message="Teman-teman kampusku dan Bim lagi bahas rencana liburan.",
    )
    assert "mereka" in plural_group

    # Case 12c: Sentence itself has genuine plural antecedent ('orang tua') -> plural 'mereka' untouched!
    plural_sent = enforce_singular_person_reference(
        "Kalau orang tuamu belum setuju, coba dengarkan pertimbangan mereka dulu. Sementara itu, kamu bisa cerita pelan-pelan ke mereka.",
        resolved_people=(bima,),
        user_message="Bim bingung soal rencana minggu depan.",
    )
    assert "pertimbangan mereka dulu." in plural_sent
    assert "pelan-pelan ke dia." in plural_sent


@pytest.mark.parametrize(
    "text, name, nickname, relationship",
    (
        ("Aku punya teman namanya Nabila, biasanya kupanggil Bila", "Nabila", "Bila", "friend"),
        ("Aku punya teman dekat, namanya Nabila, biasa aku panggil Bila", "Nabila", "Bila", "friend"),
        ("Pacarku namanya Nabila, aku panggil Bila", "Nabila", "Bila", "partner"),
        ("Aku punya teman kuliah namanya Budi", "Budi", None, "classmate"),
        ("Aku punya kenalan namanya Budi", "Budi", None, "acquaintance"),
        ("Aku punya teman namanya Budi. Nanti aku panggil Sari", "Budi", None, "friend"),
    ),
)
def test_a_person_introduced_with_punya(
    tmp_path: Path, text: str, name: str, nickname: str | None, relationship: str
) -> None:
    manager = MemoryManager(tmp_path / "people.db")
    MemoryExtractor(manager).process_turn(
        user_message=text, assistant_response="Oke.", source_request_id="r1"
    )
    (person,) = manager.longitudinal.list_people()
    assert (person.canonical_name, person.preferred_reference, person.relationship_to_user) == (
        name, nickname, relationship,
    )
