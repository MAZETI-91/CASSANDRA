"""Acceptance & regression tests (Scenarios A–I) for restoring legacy identity,
speaker isolation, People CRUD, and Memory CRUD on the Gemma + Tauri 2 IPC stack.

Covers:
- Test A: Owner identity at startup & self-reference
- Test B: Known person recognition ("Hai Cassandra, aku Cici") without biometric claims
- Test C: Strict memory, session consolidation & privacy ("jangan bilang Aris") isolation
- Test D: Speaker switching (Aris -> Cici -> Aris) + unknown visitor + isolated prompt histories
- Test E: Identity correction & disputed-turn retraction
- Test F: Full People CRUD + alias management + confirm/separate + verification vs relationship separation
- Test G: Full Memory CRUD (add/view provenance+attribution/edit/delete) + Episodes + Rules CRUD
- Test H: Persistence across full runtime shutdown & cold restart
- Test I: Social context grounding (ActiveIdentity prompt block only uses stored facts)
"""

from __future__ import annotations

import json
import sqlite3
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Optional

import pytest

from core.inference import InferenceResult
from core.local_api_server import CassandraCoreRuntime, create_api_server
from core.identity import ActiveIdentity


def _http_json(
    url: str,
    *,
    method: str = "GET",
    token: str,
    payload: Optional[dict[str, Any]] = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        try:
            body = json.loads(raw) if raw else {}
        except Exception:
            body = {"raw": raw}
        return err.code, body


def _http_sse(
    url: str,
    *,
    token: str,
    payload: dict[str, Any],
) -> tuple[int, list[tuple[str, dict[str, Any]]]]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, method="POST")
    req.add_header("Authorization", f"Bearer {token}")
    req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw = resp.read().decode("utf-8")
        events: list[tuple[str, dict[str, Any]]] = []
        for frame in raw.split("\n\n"):
            frame = frame.strip()
            if not frame:
                continue
            ev_name = "message"
            data_lines: list[str] = []
            for line in frame.splitlines():
                if line.startswith("event:"):
                    ev_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].strip())
            if data_lines:
                events.append((ev_name, json.loads("\n".join(data_lines))))
        return resp.status, events


class _StubEngineCapture:
    """Deterministic stub for InferenceEngine.generate_reply capturing active profile, history & ActiveIdentity."""

    def __init__(self, runtime: CassandraCoreRuntime) -> None:
        self.runtime = runtime
        self.calls: list[dict[str, Any]] = []

    def install(self) -> None:
        def _fake_generate_reply(
            user_message: str,
            history: Any = None,
            status_callback: Any = None,
            cancel_event: Any = None,
            max_new_tokens: Any = None,
            seed: Any = None,
            may_ask: bool = True,
            keep_message: bool = True,
            image_paths: Any = None,
        ) -> InferenceResult:
            ctx = self.runtime.memory_manager.profile_context
            identity = ActiveIdentity.load(self.runtime.memory_manager)
            self.calls.append(
                {
                    "user_message": user_message,
                    "history": list(history or []),
                    "active_profile_id": ctx.active_profile_id,
                    "speaker_name": ctx.speaker.name if ctx.speaker else None,
                    "speaker_role": ctx.speaker.role.value if ctx.speaker else None,
                    "may_ask": may_ask,
                    "keep_message": keep_message,
                    "identity_prompt_block": identity.prompt_block if identity else "",
                    "identity_speaker_is_owner": identity.speaker.is_owner if identity else None,
                }
            )
            speaker_name = (ctx.speaker.name if ctx.speaker else None) or "teman"
            return InferenceResult(
                response_text=f"Halo {speaker_name}, aku dengar pesanmu.",
                latency_ms=12.0,
                prompt_tokens=32,
                generated_tokens=8,
                peak_vram_mb=None,
                used_model=True,
                safety_action="allow",
                risk_level="low",
                thinking_disabled=True,
                model_id="gemma4-e4b-q4-k-m-text-fullvram",
                device="cuda",
                dtype="Q4_K_M",
                post_safety_override=False,
                request_id=f"req-{uuid.uuid4().hex[:10]}",
                tokens_per_second=45.0,
            )

        self.runtime.engine.generate_reply = _fake_generate_reply  # type: ignore[method-assign]


def _make_test_stack(tmp_path: Path):
    db_path = tmp_path / "cassandra_test.db"
    rag_path = tmp_path / "rag_test.db"
    conv_path = tmp_path / "conv_test.db"
    pid_path = tmp_path / "pids.json"
    runtime = CassandraCoreRuntime(
        db_path=db_path,
        rag_db_path=rag_path,
        conv_db_path=conv_path,
        pid_registry_path=pid_path,
        skip_preload=True,
    )
    # Give owner a clear display name "Aris" (mirrors production DB)
    owner = runtime.memory_manager.profiles.get_owner()
    runtime.memory_manager.rename_profile(owner.profile_id, "Aris", actor=owner)
    runtime.owner_profile = runtime.memory_manager.profiles.get_owner()
    runtime.speaker_service.confirm_owner()

    capture = _StubEngineCapture(runtime)
    capture.install()

    token = "test-identity-restoration-token-256bit"
    server = create_api_server(runtime, token=token, host="127.0.0.1", port=0)
    _, port = server.server_address
    th = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
    th.start()
    base = f"http://127.0.0.1:{port}"
    return runtime, server, th, base, token, capture


def _teardown(runtime: CassandraCoreRuntime, server: Any, th: threading.Thread) -> None:
    server.shutdown()
    server.server_close()
    th.join(timeout=3.0)
    runtime.shutdown()


# ---------------------------------------------------------------------------
# Test A: Owner Identity
# ---------------------------------------------------------------------------


def test_a_owner_identity_at_startup_and_chat(tmp_path: Path) -> None:
    runtime, server, th, base, token, capture = _make_test_stack(tmp_path)
    try:
        st, sp = _http_json(f"{base}/v1/speaker/current", token=token)
        assert st == 200
        assert sp["is_owner"] is True
        assert sp["can_administer"] is True
        assert sp["can_open_memory"] is True
        assert sp["name"] == "Aris"
        assert sp["owner_name"] == "Aris"
        assert sp["confirm_owner_label"] == ""

        st, events = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Halo Cassandra, hari ini aku sibuk di kampus."},
        )
        assert st == 200
        done_ev = [d for ev, d in events if ev == "done"][-1]
        assert done_ev["speaker"]["is_owner"] is True
        assert done_ev["speaker"]["name"] == "Aris"
        assert len(capture.calls) == 1
        assert capture.calls[0]["active_profile_id"] == runtime.owner_profile.profile_id
        assert capture.calls[0]["identity_speaker_is_owner"] is True
    finally:
        _teardown(runtime, server, th)


# ---------------------------------------------------------------------------
# Test B + Test I: Known Person (Cici) Recognition & Social Context Grounding
# ---------------------------------------------------------------------------


def test_b_and_i_known_person_cici_recognition_and_social_grounding(tmp_path: Path) -> None:
    runtime, server, th, base, token, capture = _make_test_stack(tmp_path)
    try:
        # Owner registers Cinta (preferred: Cici, relationship: partner) + private owner memory
        st, created = _http_json(
            f"{base}/v1/people",
            method="POST",
            token=token,
            payload={
                "canonical_name": "Cinta Dina Puspita",
                "preferred_reference": "Cici",
                "aliases": ["Cici", "Cinta"],
                "relationship_to_user": "partner",
                "facts": ["Kuliah di UNNES", "Jurusan Kesehatan Masyarakat"],
            },
        )
        assert st == 201
        assert created["person"]["canonical_name"] == "Cinta Dina Puspita"

        st, _ = _http_json(
            f"{base}/v1/memory/items",
            method="POST",
            token=token,
            payload={
                "category": "profile",
                "memory_key": "profile.secret_diary_note",
                "memory_value": "Rencana kejutan ulang tahun rahasia untuk Cici",
            },
        )
        assert st == 200

        # Visitor introduces herself as Cici -> resolves against People Registry & asks confirmation
        st, ev1 = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Hai Cassandra, aku Cici"},
        )
        assert st == 200
        done1 = [d for ev, d in ev1 if ev == "done"][-1]
        reply1 = done1["message"]["content"]
        assert "Cici" in reply1
        assert done1["message"]["meta"].get("is_local_identity_reply") is True
        # No LLM call happened while identity is being clarified
        assert len(capture.calls) == 0

        # Visitor confirms she is the Cici Aris knows -> linked by SELF text claim (NEVER biometric!)
        st, ev2 = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Iya, aku Cici pacarnya Aris"},
        )
        assert st == 200
        done2 = [d for ev, d in ev2 if ev == "done"][-1]
        sp2 = done2["speaker"]
        assert sp2["is_owner"] is False
        assert sp2["owner_name"] == "Aris"  # Device owner NEVER changes!
        assert sp2["name"] == "Cici"
        assert sp2["can_administer"] is False
        assert sp2["confirm_owner_label"] == "Ini Aris"
        assert sp2["evidence"] != "biometric"

        # Now Cici sends a normal conversational message -> hits LLM with grounded ActiveIdentity
        st, ev3 = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Kamu tahu aku siapa?"},
        )
        assert st == 200
        assert len(capture.calls) >= 1
        last_call = capture.calls[-1]
        assert last_call["identity_speaker_is_owner"] is False
        assert last_call["active_profile_id"] != runtime.owner_profile.profile_id

        # Test I: ActiveIdentity prompt block contains grounded social framing & strict isolation rules,
        # never leaks Aris's private memory, and never claims biometric identity verification
        prompt_block = last_call["identity_prompt_block"]
        assert "Cici" in prompt_block
        assert "Aris" in prompt_block
        assert "Rencana kejutan ulang tahun rahasia" not in prompt_block
        assert "biometrik" not in prompt_block.lower() or "bukan" in prompt_block.lower()

        # Verify People view (when switched back to owner) shows SELF_CLAIMED_TEXT identity status, NOT OWNER_LINKED
        _http_json(f"{base}/v1/speaker/confirm_owner", method="POST", token=token, payload={})
        st, plist = _http_json(f"{base}/v1/people", token=token)
        assert st == 200
        cici_entries = [p for p in plist["people"] if "Cici" in (p["display_name"], p["preferred_reference"], *p["aliases"])]
        assert len(cici_entries) == 1
        assert cici_entries[0]["identity_verification_status"] == "SELF_CLAIMED_TEXT"
    finally:
        _teardown(runtime, server, th)


# ---------------------------------------------------------------------------
# Test C: Memory Isolation, Privacy Opt-Out & Session Consolidation Isolation
# ---------------------------------------------------------------------------


def test_c_strict_memory_and_consolidation_isolation(tmp_path: Path) -> None:
    runtime, server, th, base, token, capture = _make_test_stack(tmp_path)
    try:
        # Seed Aris's private memory + Cici contact
        _http_json(
            f"{base}/v1/memory/items",
            method="POST",
            token=token,
            payload={
                "category": "education",
                "memory_key": "education.institution",
                "memory_value": "UDINUS Semarang",
            },
        )
        _http_json(
            f"{base}/v1/people",
            method="POST",
            token=token,
            payload={
                "canonical_name": "Cinta Dina Puspita",
                "preferred_reference": "Cici",
                "relationship_to_user": "partner",
            },
        )

        # Aris sends a private turn
        _http_sse(f"{base}/v1/chat/stream", token=token, payload={"message": "Hari ini aku ngerjain proyek rahasia Bengkel Koding."})

        # Switch to Cici via natural introduction
        _http_sse(f"{base}/v1/chat/stream", token=token, payload={"message": "Hai, aku Cici"})
        _http_sse(f"{base}/v1/chat/stream", token=token, payload={"message": "Iya, Cici pacarnya Aris"})

        # Before consent: Cici CANNOT read Aris's memory OR People admin
        st, mem_blocked = _http_json(f"{base}/v1/memory/items", token=token)
        assert st == 200
        assert mem_blocked["restricted"] is True
        assert mem_blocked["items"] == []

        st, people_blocked = _http_json(f"{base}/v1/people", token=token)
        assert st == 200
        assert people_blocked["restricted"] is True
        assert people_blocked["people"] == []

        # Cici chats once (triggers consent prompt), then agrees to be remembered
        st, ev_chat = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Aku lagi capek kuliah hari ini."},
        )
        assert st == 200
        # Verify Aris's turn did NOT leak into Cici's prompt history!
        cici_call = capture.calls[-1]
        assert all("Bengkel Koding" not in h["content"] for h in cici_call["history"])

        # Cici consents to be remembered
        st, ev_consent = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Boleh, ingat aja obrolan kita"},
        )
        assert st == 200
        sp_cici = [d for ev, d in ev_consent if ev == "done"][-1]["speaker"]
        assert sp_cici["is_remembered"] is True
        assert sp_cici["can_open_memory"] is True
        assert sp_cici["can_administer"] is False
        cici_profile_id = sp_cici["active_profile_id"]
        assert cici_profile_id != runtime.owner_profile.profile_id

        # Cici stores a memory in HER OWN space via UI API
        st, add_cici = _http_json(
            f"{base}/v1/memory/items",
            method="POST",
            token=token,
            payload={
                "category": "preference",
                "memory_key": "preference.drink",
                "memory_value": "Matcha latte hangat",
            },
        )
        assert st == 200 and add_cici["action"] == "created"

        # Cici sees ONLY her own memory, NEVER Aris's UDINUS memory
        st, cici_mems = _http_json(f"{base}/v1/memory/items", token=token)
        assert st == 200 and cici_mems["restricted"] is False
        cici_vals = [m["memory_value"] for m in cici_mems["items"]]
        assert "Matcha latte hangat" in cici_vals
        assert "UDINUS Semarang" not in cici_vals

        # Cici sends a secret "jangan bilang Aris" message -> keep_message=False, not persisted
        st, ev_secret = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Jangan bilang Aris ya, aku lagi beli kado jam tangan buat dia."},
        )
        assert st == 200
        secret_call = capture.calls[-1]
        assert secret_call["keep_message"] is False

        # Consolidate session -> MUST ONLY include Aris's messages, NEVER Cici's messages!
        consol = runtime.consolidate_current_session(reason="test_isolation")
        assert consol["consolidated"] is True
        with sqlite3.connect(str(runtime.db_path)) as conn:
            rows = conn.execute(
                "SELECT summary_text FROM conversation_summaries WHERE profile_id = ?",
                (runtime.owner_profile.profile_id,),
            ).fetchall()
            joined = " ".join(r[0] for r in rows)
            assert "Bengkel Koding" in joined
            assert "kado jam tangan" not in joined
            assert "capek kuliah" not in joined

        # Switch back to Aris via device confirmation -> Aris sees ONLY Aris's memories, NOT Cici's Matcha
        st, confirmed = _http_json(f"{base}/v1/speaker/confirm_owner", method="POST", token=token, payload={})
        assert st == 200 and confirmed["speaker"]["is_owner"] is True
        st, aris_mems = _http_json(f"{base}/v1/memory/items", token=token)
        aris_vals = [m["memory_value"] for m in aris_mems["items"]]
        assert "UDINUS Semarang" in aris_vals
        assert "Matcha latte hangat" not in aris_vals
    finally:
        _teardown(runtime, server, th)


# ---------------------------------------------------------------------------
# Test D: Speaker Switching (Aris -> Cici -> Aris) & Unknown Person
# ---------------------------------------------------------------------------


def test_d_speaker_switching_and_unknown_person(tmp_path: Path) -> None:
    runtime, server, th, base, token, capture = _make_test_stack(tmp_path)
    try:
        # Aris talks
        _http_sse(f"{base}/v1/chat/stream", token=token, payload={"message": "Aku Aris lagi belajar Rust."})
        assert capture.calls[-1]["active_profile_id"] == runtime.owner_profile.profile_id

        # Unknown person "Bima" introduces himself -> first asks confirmation while locking owner data
        st, ev_bima_ask = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Halo Cassandra, aku Bima"},
        )
        assert st == 200
        done_ask = [d for ev, d in ev_bima_ask if ev == "done"][-1]
        assert done_ask["speaker"]["is_uncertain"] is True
        assert done_ask["speaker"]["can_open_memory"] is False
        assert done_ask["speaker"]["can_administer"] is False
        assert "Bima" in done_ask["message"]["content"]

        # Bima confirms -> switches cleanly to Bima as unremembered visitor (Device Owner remains Aris)
        st, ev_bima = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Iya, benar"},
        )
        assert st == 200
        sp_bima = [d for ev, d in ev_bima if ev == "done"][-1]["speaker"]
        assert sp_bima["is_owner"] is False
        assert sp_bima["owner_name"] == "Aris"
        assert sp_bima["name"] == "Bima"
        assert sp_bima["is_remembered"] is False
        assert sp_bima["can_open_memory"] is False
        assert sp_bima["can_administer"] is False

        # Bima cannot create/delete People
        st_forbid, _ = _http_json(
            f"{base}/v1/people",
            method="POST",
            token=token,
            payload={"canonical_name": "Hacker"},
        )
        assert st_forbid == 403

        # Switch back to Aris cleanly via explicit device confirmation
        st, back = _http_json(f"{base}/v1/speaker/confirm_owner", method="POST", token=token, payload={})
        assert st == 200
        assert back["speaker"]["is_owner"] is True
        assert back["speaker"]["can_administer"] is True

        # Next Aris turn keeps Aris's history and contains zero Bima messages
        _http_sse(f"{base}/v1/chat/stream", token=token, payload={"message": "Lanjut bahas Rust tadi ya."})
        aris_call = capture.calls[-1]
        assert aris_call["active_profile_id"] == runtime.owner_profile.profile_id
        assert any("belajar Rust" in h["content"] for h in aris_call["history"])
        assert all("Bima" not in h["content"] for h in aris_call["history"])
    finally:
        _teardown(runtime, server, th)


# ---------------------------------------------------------------------------
# Test E: Identity Correction & Disputed-Turn Retraction
# ---------------------------------------------------------------------------


def test_e_identity_correction_retracts_misattributed_turn(tmp_path: Path) -> None:
    runtime, server, th, base, token, capture = _make_test_stack(tmp_path)
    try:
        # Aris has an existing legitimate memory
        _http_json(
            f"{base}/v1/memory/items",
            method="POST",
            token=token,
            payload={
                "category": "education",
                "memory_key": "education.institution",
                "memory_value": "UDINUS Semarang",
            },
        )
        # Register Cici as known person
        _http_json(
            f"{base}/v1/people",
            method="POST",
            token=token,
            payload={
                "canonical_name": "Cinta Dina Puspita",
                "preferred_reference": "Cici",
                "relationship_to_user": "partner",
            },
        )

        # Turn accidentally typed by Cici while Aris was active -> extracts a fact into Aris's space
        _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Aku suka banget makan seblak pedas"},
        )
        st, mems_before = _http_json(f"{base}/v1/memory/items", token=token)
        assert st == 200
        had_seblak = any("seblak" in m["memory_value"].lower() for m in mems_before["items"])

        # Cici corrects CASSANDRA: "Bukan Aris, ini aku Cici"
        st, ev_corr = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Eh bukan, ini aku Cici"},
        )
        assert st == 200
        # Confirm she is the Cici Aris knows
        st, ev_conf = _http_sse(
            f"{base}/v1/chat/stream",
            token=token,
            payload={"message": "Iya, Cici yang pacarnya Aris"},
        )
        assert st == 200
        reply_conf = [d for ev, d in ev_conf if ev == "done"][-1]["message"]["content"]

        # If CASSANDRA asked about the disputed previous turn, confirm it was Cici's
        if had_seblak and ("tadi" in reply_conf.lower() or "sebelumnya" in reply_conf.lower() or "kamu" in reply_conf.lower()):
            st, ev_take = _http_sse(
                f"{base}/v1/chat/stream",
                token=token,
                payload={"message": "Iya, itu tadi aku"},
            )
            assert st == 200

        # Confirm back as Aris: existing legitimate memory is NEVER corrupted, and misattributed turn was retracted!
        _http_json(f"{base}/v1/speaker/confirm_owner", method="POST", token=token, payload={})
        st, mems_after = _http_json(f"{base}/v1/memory/items", token=token)
        assert st == 200
        vals_after = [m["memory_value"] for m in mems_after["items"]]
        assert "UDINUS Semarang" in vals_after
        if had_seblak:
            assert all("seblak" not in v.lower() for v in vals_after)
    finally:
        _teardown(runtime, server, th)


# ---------------------------------------------------------------------------
# Test F: People Management CRUD + Alias Management + Status Separation
# ---------------------------------------------------------------------------


def test_f_people_crud_aliases_confirm_separate_and_status_separation(tmp_path: Path) -> None:
    runtime, server, th, base, token, _capture = _make_test_stack(tmp_path)
    try:
        # 1. Create person
        st, created = _http_json(
            f"{base}/v1/people",
            method="POST",
            token=token,
            payload={
                "canonical_name": "Cinta Dina Puspita",
                "preferred_reference": "Cici",
                "aliases": ["Cici"],
                "relationship_to_user": "partner",
                "disambiguator": "UNNES",
                "facts": ["Kuliah di UNNES", "Prodi Kesehatan Masyarakat"],
            },
        )
        assert st == 201
        person = created["person"]
        pid = person["person_id"]
        assert person["canonical_name"] == "Cinta Dina Puspita"
        assert person["preferred_reference"] == "Cici"
        assert "Cici" in person["aliases"]
        # Strictly separated: relationship_status != verification_status != identity_verification_status
        assert person["relationship_status"] == "active"
        assert person["verification_status"] == "OWNER_CONFIRMED"
        assert person["identity_verification_status"] == "MENTIONED_ONLY"
        assert len(person["facts"]) >= 2

        # 2. Detail view
        st, detail = _http_json(f"{base}/v1/people/{pid}", token=token)
        assert st == 200
        assert detail["person"]["person_id"] == pid
        assert "relationship_history" in detail["person"]
        assert "visits" in detail["person"]

        # 3. Edit person
        st, edited = _http_json(
            f"{base}/v1/people/{pid}",
            method="PATCH",
            token=token,
            payload={
                "preferred_reference": "Cici Sayang",
                "disambiguator": "UNNES Kesmas",
                "facts": ["Kuliah di UNNES", "Prodi Kesehatan Masyarakat", "Suka matcha"],
            },
        )
        assert st == 200
        assert edited["person"]["preferred_reference"] == "Cici Sayang"
        assert edited["person"]["disambiguator"] == "UNNES Kesmas"
        assert any("matcha" in (f.get("text") or "").lower() for f in edited["person"]["facts"])

        # 4. Add & Remove Alias
        st, aliased = _http_json(
            f"{base}/v1/people/{pid}/aliases",
            method="POST",
            token=token,
            payload={"alias": "CintaP", "set_as_preferred": False},
        )
        assert st == 200
        assert "CintaP" in aliased["person"]["aliases"]

        st, unaliased = _http_json(
            f"{base}/v1/people/{pid}/aliases?alias={urllib.parse.quote('CintaP')}",
            method="DELETE",
            token=token,
        )
        assert st == 200
        assert "CintaP" not in unaliased["person"]["aliases"]

        # 5. Confirm / Correct relationship
        st, corrected = _http_json(
            f"{base}/v1/people/{pid}/confirm",
            method="POST",
            token=token,
            payload={"action": "correct", "relationship_to_user": "best_friend"},
        )
        assert st == 200
        assert corrected["person"]["relationship_to_user"] == "best_friend"
        assert corrected["person"]["verification_status"] in ("OWNER_CONFIRMED", "OWNER_CORRECTED")

        # 6. Deleting Device Owner MUST be rejected with 400
        st_owner_del, err_owner = _http_json(
            f"{base}/v1/people/{runtime.owner_profile.profile_id}",
            method="DELETE",
            token=token,
        )
        assert st_owner_del == 400
        assert "pemilik" in err_owner.get("message", "").lower()

        # 7. Delete non-owner person safely
        st, deleted = _http_json(f"{base}/v1/people/{pid}", method="DELETE", token=token)
        assert st == 200 and deleted["deleted"] is True

        st, after_del = _http_json(f"{base}/v1/people", token=token)
        assert all(p["person_id"] != pid for p in after_del["people"])
    finally:
        _teardown(runtime, server, th)


# ---------------------------------------------------------------------------
# Test G: Memory, Episode & Interaction Rule CRUD + Provenance/Attribution
# ---------------------------------------------------------------------------


def test_g_memory_episode_and_rule_crud_with_provenance(tmp_path: Path) -> None:
    runtime, server, th, base, token, _capture = _make_test_stack(tmp_path)
    try:
        # 1. Add memory
        st, added = _http_json(
            f"{base}/v1/memory/items",
            method="POST",
            token=token,
            payload={
                "category": "experience",
                "memory_key": "experience.internship.program",
                "memory_value": "Bengkel Koding",
                "detail": "Asisten mengajar dosen di UDINUS",
                "importance": 0.9,
            },
        )
        assert st == 200 and added["action"] == "created"
        mid = added["memory_id"]
        assert mid

        # 2. View with provenance & metadata
        st, listed = _http_json(f"{base}/v1/memory/items", token=token)
        assert st == 200 and listed["restricted"] is False
        item = next(m for m in listed["items"] if m["memory_id"] == mid)
        assert item["memory_value"] == "Bengkel Koding"
        assert item["detail"] == "Asisten mengajar dosen di UDINUS"
        assert item["source_label"]
        assert item["associated_person"] == "Aris"
        assert item["importance"] == pytest.approx(0.9, abs=0.01)

        # 3. Edit memory (PATCH /v1/memory/items/{id})
        st, updated = _http_json(
            f"{base}/v1/memory/items/{mid}",
            method="PATCH",
            token=token,
            payload={
                "memory_value": "Bengkel Koding UDINUS",
                "detail": "Asisten dosen & proyek hibah",
                "category": "experience",
            },
        )
        assert st == 200 and updated["ok"] is True
        assert updated["item"]["memory_value"] == "Bengkel Koding UDINUS"
        assert updated["item"]["detail"] == "Asisten dosen & proyek hibah"

        # 4. Delete memory
        st, deleted = _http_json(f"{base}/v1/memory/items/{mid}", method="DELETE", token=token)
        assert st == 200 and deleted["deleted"] is True

        # 5. Episodes edit & delete
        ep, _ = runtime.memory_manager.longitudinal.record_episode(
            topic="Skripsi",
            summary="Mulai menyusun bab 1 tentang CASSANDRA",
            unresolved_context="Menentukan evaluasi",
        )
        st, eps = _http_json(f"{base}/v1/memory/episodes", token=token)
        assert st == 200 and any(e["episode_id"] == ep.episode_id for e in eps["episodes"])

        st, ep_up = _http_json(
            f"{base}/v1/memory/episodes/{ep.episode_id}",
            method="PATCH",
            token=token,
            payload={"summary": "Sudah menyelesaikan bab 1 dan bab 2", "status": "resolved"},
        )
        assert st == 200 and ep_up["episode"]["status"] == "resolved"
        assert "bab 2" in ep_up["episode"]["summary"]

        st, ep_del = _http_json(
            f"{base}/v1/memory/episodes/{ep.episode_id}",
            method="DELETE",
            token=token,
        )
        assert st == 200 and ep_del["deleted"] is True

        # 6. Interaction Rules create, toggle, delete
        st, rule_res = _http_json(
            f"{base}/v1/memory/rules",
            method="POST",
            token=token,
            payload={"trigger_text": "Narutooo", "response_text": "Saskeeeh"},
        )
        assert st == 201
        rid = rule_res["rule"]["rule_id"]

        st, toggled = _http_json(
            f"{base}/v1/memory/rules/{rid}",
            method="PATCH",
            token=token,
            payload={"enabled": False},
        )
        assert st == 200 and toggled["enabled"] is False

        st, rdel = _http_json(f"{base}/v1/memory/rules/{rid}", method="DELETE", token=token)
        assert st == 200 and rdel["deleted"] is True
    finally:
        _teardown(runtime, server, th)


# ---------------------------------------------------------------------------
# Test H: Persistence Across Application Restart
# ---------------------------------------------------------------------------


def test_h_persistent_memory_and_people_across_restart(tmp_path: Path) -> None:
    db_path = tmp_path / "persist.db"
    rag_path = tmp_path / "persist_rag.db"
    conv_path = tmp_path / "persist_conv.db"
    pid_path = tmp_path / "persist_pids.json"
    token = "persist-test-token"

    # Session 1: write person + memory + rule, then shut down cleanly
    rt1 = CassandraCoreRuntime(
        db_path=db_path,
        rag_db_path=rag_path,
        conv_db_path=conv_path,
        pid_registry_path=pid_path,
        skip_preload=True,
    )
    srv1 = create_api_server(rt1, token=token, host="127.0.0.1", port=0)
    th1 = threading.Thread(target=srv1.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
    th1.start()
    base1 = f"http://127.0.0.1:{srv1.server_address[1]}"
    try:
        st1, p1 = _http_json(
            f"{base1}/v1/people",
            method="POST",
            token=token,
            payload={
                "canonical_name": "Cinta Dina Puspita",
                "preferred_reference": "Cici",
                "aliases": ["Cici", "Cinta"],
                "relationship_to_user": "partner",
                "facts": ["Kuliah di UNNES"],
            },
        )
        assert st1 == 201
        st2, m1 = _http_json(
            f"{base1}/v1/memory/items",
            method="POST",
            token=token,
            payload={
                "category": "education",
                "memory_key": "education.major",
                "memory_value": "Teknik Informatika",
            },
        )
        assert st2 == 200 and m1["action"] == "created"
        st3, _ = _http_json(
            f"{base1}/v1/memory/rules",
            method="POST",
            token=token,
            payload={"trigger_text": "hey tayo", "response_text": "aselole"},
        )
        assert st3 == 201
    finally:
        _teardown(rt1, srv1, th1)

    # Session 2: cold restart pointing at the exact same SQLite files
    rt2 = CassandraCoreRuntime(
        db_path=db_path,
        rag_db_path=rag_path,
        conv_db_path=conv_path,
        pid_registry_path=pid_path,
        skip_preload=True,
    )
    srv2 = create_api_server(rt2, token=token, host="127.0.0.1", port=0)
    th2 = threading.Thread(target=srv2.serve_forever, kwargs={"poll_interval": 0.03}, daemon=True)
    th2.start()
    base2 = f"http://127.0.0.1:{srv2.server_address[1]}"
    try:
        st, plist = _http_json(f"{base2}/v1/people", token=token)
        assert st == 200
        cici = next(p for p in plist["people"] if p["canonical_name"] == "Cinta Dina Puspita")
        assert cici["preferred_reference"] == "Cici"
        assert cici["relationship_to_user"] == "partner"
        assert any("UNNES" in (f.get("text") or "") for f in cici["facts"])

        st, mlist = _http_json(f"{base2}/v1/memory/items", token=token)
        assert st == 200
        assert any(m["memory_value"] == "Teknik Informatika" for m in mlist["items"])

        st, rlist = _http_json(f"{base2}/v1/memory/rules", token=token)
        assert st == 200
        assert any(r["trigger_text"] == "hey tayo" and r["response_text"] == "aselole" for r in rlist["rules"])
    finally:
        _teardown(rt2, srv2, th2)
