"""Unit tests for CASSANDRA authenticated local loopback IPC server & PID registry."""

from __future__ import annotations

import json
import os
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import pytest

from core.local_api_server import CassandraCoreRuntime, UIConversationStore, create_api_server
from core.process_registry import RuntimeProcessRegistry


def _http_req(
    url: str,
    *,
    method: str = "GET",
    token: str | None = None,
    payload: dict[str, Any] | None = None,
) -> tuple[int, dict[str, Any]]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"}
    if token is not None:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as err:
        raw = err.read().decode("utf-8")
        return err.code, json.loads(raw) if raw else {}


def test_runtime_process_registry_atomic_and_privacy_safe(tmp_path: Path) -> None:
    reg_path = tmp_path / "runtime_pids.json"
    reg = RuntimeProcessRegistry(registry_path=reg_path, session_id="sess-test1")
    reg.register_process("cassandra_core", os.getpid(), label="CASSANDRA Core Test")
    reg.set_model_state(
        model_id="gemma4-e4b-q4-k-m-text-fullvram",
        model_name="Gemma 4 E4B Q4_K_M — Full VRAM Text",
        residency_mode="full_vram",
        vision_enabled=False,
        ram_before_load_mb=3500.0,
        ram_after_load_mb=3100.0,
        vram_used_mb=4961.0,
    )
    reg.record_event("rag_query", "local_knowledge")
    reg.record_event("inference_completed", "41.8 tok/s")

    assert reg_path.is_file()
    data = json.loads(reg_path.read_text(encoding="utf-8"))
    assert data["session_id"] == "sess-test1"
    assert data["residency_mode"] == "full_vram"
    assert "cassandra_core" in data["processes"]
    proc = data["processes"]["cassandra_core"]
    assert proc["pid"] == os.getpid()
    assert proc["create_time_unix"] > 0
    assert proc["exe_path"]
    assert data["session_metrics"]["rag_count"] == 1
    assert data["session_metrics"]["inference_count"] == 1
    assert data["session_metrics"]["peak_vram_used_mb"] == 4961.0

    reg.mark_shutdown()
    after = json.loads(reg_path.read_text(encoding="utf-8"))
    assert after["processes"] == {}
    assert after["residency_mode"] == "unloaded"


def test_ui_conversation_store_crud(tmp_path: Path) -> None:
    store = UIConversationStore(tmp_path / "ui_conv.db")
    c = store.create_conversation()
    assert c["title"] == "Percakapan Baru"
    store.append_message(c["conversation_id"], role="user", content="Halo CASSANDRA, apa kabar?")
    store.append_message(c["conversation_id"], role="assistant", content="Halo Aris! Baik sekali.")

    fetched = store.get_conversation(c["conversation_id"])
    assert fetched is not None
    assert fetched["title"] == "Halo CASSANDRA, apa kabar?"
    assert len(fetched["messages"]) == 2
    assert store.delete_conversation(c["conversation_id"]) is True
    assert store.get_conversation(c["conversation_id"]) is None


def test_local_api_server_auth_loopback_and_endpoints(tmp_path: Path) -> None:
    runtime = CassandraCoreRuntime(
        db_path=tmp_path / "cassandra_test.db",
        rag_db_path=tmp_path / "rag_test.db",
        conv_db_path=tmp_path / "conv_test.db",
        pid_registry_path=tmp_path / "runtime_pids.json",
        skip_preload=True,
    )
    token = "test-secret-token-256bit-cassandra-ipc"

    # Non-loopback binding MUST be rejected
    with pytest.raises(ValueError):
        create_api_server(runtime, token=token, host="0.0.0.0", port=0)

    server = create_api_server(runtime, token=token, host="127.0.0.1", port=0)
    _, port = server.server_address
    base = f"http://127.0.0.1:{port}"
    th = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.05}, daemon=True)
    th.start()

    try:
        # 1. Zero unauthenticated endpoints
        for ep in ("/v1/health", "/v1/runtime/status", "/v1/memory/items", "/v1/people", "/v1/settings"):
            st, body = _http_req(f"{base}{ep}", token=None)
            assert st == 401, f"{ep} should reject missing token"
            assert body.get("error") == "unauthorized"
            st_bad, _ = _http_req(f"{base}{ep}", token="wrong-token")
            assert st_bad == 401

        # 2. Health & Runtime status + profiles
        st, health = _http_req(f"{base}/v1/health", token=token)
        assert st == 200 and health["ok"] is True

        st, rt = _http_req(f"{base}/v1/runtime/status", token=token)
        assert st == 200
        assert rt["active_model_id"]
        assert rt["audio_enabled"] is False
        assert "memory" in rt and "exa" in rt

        st, profs = _http_req(f"{base}/v1/runtime/profiles", token=token)
        assert st == 200
        assert profs["primary_model_id"] == "gemma4-e4b-q4-k-m-text-fullvram"
        assert profs["fallback_model_id"] == "qwen35-4b-q4-k-m"
        assert rt["active_model_id"] in {p["model_id"] for p in profs["profiles"]}
        assert len(profs["profiles"]) >= 3

        # 3. Conversations CRUD
        st, conv = _http_req(f"{base}/v1/conversations", method="POST", token=token, payload={"title": "Test Chat"})
        assert st == 201
        cid = conv["conversation_id"]
        st, listed = _http_req(f"{base}/v1/conversations", token=token)
        assert st == 200 and any(x["conversation_id"] == cid for x in listed["conversations"])
        st, deleted = _http_req(f"{base}/v1/conversations/{cid}", method="DELETE", token=token)
        assert st == 200 and deleted["deleted"] is True

        # 4. Memory, Episodes, Rules, People, Knowledge, Research, Settings
        st, added = _http_req(
            f"{base}/v1/memory/items",
            method="POST",
            token=token,
            payload={"category": "education", "memory_key": "education.institution", "memory_value": "UDINUS Semarang"},
        )
        assert st == 200 and added["action"] in ("created", "updated", "merged")

        st, mems = _http_req(f"{base}/v1/memory/items", token=token)
        assert st == 200 and any(m["memory_value"] == "UDINUS Semarang" for m in mems["items"])
        mid = mems["items"][0]["memory_id"]
        st, mdel = _http_req(f"{base}/v1/memory/items/{mid}", method="DELETE", token=token)
        assert st == 200 and mdel["deleted"] is True

        for ep in ("/v1/memory/episodes", "/v1/memory/rules", "/v1/people", "/v1/knowledge/documents", "/v1/research/status", "/v1/settings"):
            st, data = _http_req(f"{base}{ep}", token=token)
            assert st == 200, f"GET {ep} failed: {data}"

        # Local knowledge search endpoint works without crashing even when empty
        st, ks = _http_req(f"{base}/v1/knowledge/search", method="POST", token=token, payload={"query": "tauri"})
        assert st == 200 and "hits" in ks

        # 5. Single-session companion lifecycle: opening AI greeting + consolidation on reset
        st, sess = _http_req(f"{base}/v1/session/current", token=token)
        assert st == 200
        assert sess["session_id"].startswith("sess-")
        assert len(sess["messages"]) >= 1
        assert sess["messages"][0]["role"] == "assistant"
        assert sess["messages"][0]["meta"].get("is_greeting") is True
        assert sess["messages"][0]["content"].strip()

        # Simulate a user message in the session, then reset -> must consolidate summary into cassandra.db
        runtime.append_session_message(role="user", content="Aku hari ini lagi belajar Tauri dan Rust buat CASSANDRA.")
        st, reset_res = _http_req(f"{base}/v1/session/reset", method="POST", token=token, payload={})
        assert st == 200
        assert reset_res["previous_consolidation"]["consolidated"] is True
        assert reset_res["previous_consolidation"]["turn_count"] == 1
        assert reset_res["session"]["session_id"] != sess["session_id"]
        assert reset_res["session"]["messages"][0]["meta"].get("is_greeting") is True
        summaries = runtime.memory_manager.list_conversation_summaries(limit=5)
        assert any(s.session_id == sess["session_id"] for s in summaries)

        # Register UI PID
        st, reg_ui = _http_req(
            f"{base}/v1/runtime/register_ui",
            method="POST",
            token=token,
            payload={"pid": os.getpid(), "label": "Tauri UI Test"},
        )
        assert st == 200 and reg_ui["ok"] is True
        snap = runtime.process_registry.snapshot()
        assert "cassandra_ui" in snap["processes"]
    finally:
        runtime.shutdown()
        server.shutdown()
        server.server_close()
