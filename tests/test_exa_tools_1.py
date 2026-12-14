"""EXA-TOOLS-1 Automated Tests: exa_search, exa_get_contents, ToolPolicy, Budget, Sanitizer & UI."""

from __future__ import annotations

import os
import socket
import urllib.error
from pathlib import Path
from typing import Any

from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_manager import MemoryCandidate, MemoryManager
from continual_learning.memory.memory_policy import MemoryCategory
from core.backends.base_backend import ToolCall
from core.tool_orchestrator import ToolOrchestrator, ToolPolicy
from desktop.ui.knowledge_dialog import KnowledgeRagDialog
from rag.agentic_orchestrator import AgenticRagOrchestrator
from rag.exa_provider import (
    EXA_CONTENTS_ENDPOINT,
    EXA_SEARCH_ENDPOINT,
    ExaConfig,
    ExaSearchProvider,
)
from rag.exa_security import ExaApiKeyVault
from rag.exa_tools import ExaTurnBudget, build_exa_tool_definitions
from rag.multimodal_ingestor import MultimodalKnowledgeIngestor
from rag.vector_store import RagIndexStore


def _public_dns(_host: str, _port: int) -> list[Any]:
    return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("93.184.216.34", 443))]


def _make_provider(
    tmp_path: Path,
    *,
    enabled: bool = True,
    http_post: Any = None,
    max_requests_per_session: int = 12,
) -> ExaSearchProvider:
    vault = ExaApiKeyVault(secrets_path=tmp_path / "rag_secrets.json")
    vault.save_api_key("exa_unit_test_dummy_key_0001")
    return ExaSearchProvider(
        config=ExaConfig(
            enabled=enabled,
            max_requests_per_session=max_requests_per_session,
            max_retries=0,
        ),
        key_vault=vault,
        http_post=http_post,
        dns_resolver=_public_dns,
    )


def test_exa_search_normalized_schema_freshness_category_and_cost(tmp_path: Path) -> None:
    captured: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def fake_post(url: str, headers: dict[str, str], payload: dict[str, Any], _t: float) -> tuple[int, dict[str, Any]]:
        captured.append((url, headers, payload))
        return 200, {
            "requestId": "req_exa_101",
            "costDollars": {"total": 0.005},
            "results": [
                {
                    "id": "exa_doc_1",
                    "title": "Hybrid RAG Survey 2026",
                    "url": "https://arxiv.org/abs/2601.11111",
                    "publishedDate": "2026-01-12T00:00:00.000Z",
                    "author": "Jane Doe",
                    "highlights": ["RRF improves hybrid retrieval precision."],
                }
            ],
        }

    provider = _make_provider(tmp_path, enabled=True, http_post=fake_post)
    out = provider.exa_search(
        "Cari penelitian terbaru tentang hybrid RAG untuk Aris di UDINUS bersama Cici",
        search_type="auto",
        num_results=5,
        category="research-paper",
        include_domains=["arxiv.org"],
        freshness_hours=24,
        include_highlights=True,
        personal_memory_values=["Aris", "UDINUS", "Cici"],
    )
    assert out.ok is True
    assert len(captured) == 1
    url, headers, body = captured[0]
    assert url == EXA_SEARCH_ENDPOINT
    assert headers["x-api-key"] == "exa_unit_test_dummy_key_0001"
    assert body["type"] == "auto"
    assert body["numResults"] == 5
    assert body["category"] == "research paper"
    assert body["includeDomains"] == ["arxiv.org"]
    assert body["contents"] == {"highlights": True, "maxAgeHours": 24}
    # Zero personal memory leakage in outbound query!
    for secret in ("aris", "udinus", "cici"):
        assert secret not in body["query"].lower()

    norm = out.normalized_payload
    assert norm["status"] == "success"
    assert norm["request_id"] == "req_exa_101"
    assert norm["cost"] == 0.005
    assert len(norm["results"]) == 1
    r0 = norm["results"][0]
    assert r0["title"] == "Hybrid RAG Survey 2026"
    assert r0["url"] == "https://arxiv.org/abs/2601.11111"
    assert r0["published_date"] == "2026-01-12T00:00:00.000Z"
    assert r0["author"] == "Jane Doe"
    assert r0["highlights"] == ["RRF improves hybrid retrieval precision."]
    assert r0["score"] is None  # Never fabricated when absent from Exa response
    assert r0["source_type"] == "web"
    assert r0["crawl_freshness_hours"] == 24
    assert provider.session_estimated_cost_usd == 0.005


def test_exa_get_contents_normalized_and_ssrf_url_guard(tmp_path: Path) -> None:
    captured: list[tuple[str, dict[str, Any]]] = []

    def fake_post(url: str, _h: dict[str, str], payload: dict[str, Any], _t: float) -> tuple[int, dict[str, Any]]:
        captured.append((url, payload))
        return 200, {
            "requestId": "req_cont_202",
            "costDollars": {"total": 0.001},
            "results": [
                {
                    "id": "exa_doc_1",
                    "title": "Exa API Guide",
                    "url": "https://docs.exa.ai/reference/get-contents",
                    "highlights": ["Use maxAgeHours to control crawl freshness."],
                    "text": "Full guide text about Exa Contents endpoint.",
                    "publishedDate": None,
                }
            ],
        }

    provider = _make_provider(tmp_path, enabled=True, http_post=fake_post)

    # 1. SSRF / non-HTTPS URL blocked BEFORE any outbound request
    bad_out = provider.exa_get_contents(["https://127.0.0.1/admin"])
    assert bad_out.ok is False
    assert bad_out.external_called is False
    assert bad_out.error_code == "unsafe_url"
    assert captured == []

    # 2. > 5 URLs rejected cleanly
    too_many = provider.exa_get_contents([f"https://example.org/p{i}" for i in range(6)])
    assert too_many.ok is False
    assert too_many.external_called is False

    # 3. Valid highlights mode -> top-level payload per official Exa /contents spec
    ok_out = provider.exa_get_contents(
        ["https://docs.exa.ai/reference/get-contents"],
        content_mode="highlights",
        max_age_hours=12,
        max_characters=900,
    )
    assert ok_out.ok is True
    assert len(captured) == 1
    assert captured[0][0] == EXA_CONTENTS_ENDPOINT
    assert captured[0][1] == {
        "urls": ["https://docs.exa.ai/reference/get-contents"],
        "highlights": {"maxCharacters": 900},
        "maxAgeHours": 12,
    }
    norm = ok_out.normalized_payload
    assert norm["status"] == "success"
    assert len(norm["pages"]) == 1
    assert norm["pages"][0]["title"] == "Exa API Guide"
    assert norm["pages"][0]["highlights"] == ["Use maxAgeHours to control crawl freshness."]
    assert norm["pages"][0]["published_date"] is None


def test_tool_policy_validates_exa_schemas_and_turn_budget_caps(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_post(url: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> tuple[int, dict[str, Any]]:
        calls.append(url)
        return 200, {
            "requestId": "req_b",
            "results": [
                {
                    "id": "1",
                    "title": "T",
                    "url": "https://example.org/doc",
                    "highlights": ["Summary fact."],
                }
            ],
        }

    provider = _make_provider(tmp_path, enabled=True, http_post=fake_post)
    budget = ExaTurnBudget()
    s_tool, c_tool = build_exa_tool_definitions(
        provider,
        private_terms_supplier=lambda: (["Aris", "Cici"], []),
        turn_budget=budget,
    )
    registry = {s_tool.name: s_tool, c_tool.name: c_tool}
    policy = ToolPolicy(allowed_tool_names=("exa_search", "exa_get_contents"), max_rounds=3)

    # Reject disallowed search_type ("deep-reasoning"), num_results > 10, extra api_key arg, urls > 5
    for bad_tc in (
        ToolCall("1", "exa_search", "{}", {"query": "rag", "search_type": "deep-reasoning"}),
        ToolCall("2", "exa_search", "{}", {"query": "rag", "num_results": 25}),
        ToolCall("3", "exa_search", "{}", {"query": "rag", "api_key": "steal"}),
        ToolCall("4", "exa_get_contents", "{}", {"urls": [f"https://example.org/{i}" for i in range(6)]}),
        ToolCall("5", "exa_get_contents", "{}", {"urls": ["https://example.org/a"], "content_mode": "raw_html"}),
    ):
        ok, status, _ = policy.validate_call(bad_tc, registry)
        assert ok is False and status == "rejected_malformed"

    # Valid per-turn budget: max 2 search + max 1 contents = max 3 total
    r1 = s_tool.handler({"query": "hybrid rag evaluation"})
    r2 = s_tool.handler({"query": "sqlite-vec benchmark"})
    r3_blocked = s_tool.handler({"query": "third search blocked"})
    c1 = c_tool.handler({"urls": ["https://example.org/doc"]})
    c2_blocked = c_tool.handler({"urls": ["https://example.org/doc"]})

    assert r1["status"] == "success"
    assert r2["status"] == "success"
    assert r3_blocked["status"] == "blocked" and r3_blocked["error"] == "turn_budget_exceeded"
    assert c1["status"] == "success"
    assert c2_blocked["status"] == "blocked" and c2_blocked["error"] == "turn_budget_exceeded"
    assert len(calls) == 3  # Strictly <= 3 external calls!


def test_exa_off_blocks_both_tools_with_zero_outbound_requests(tmp_path: Path) -> None:
    calls = 0

    def fail_if_called(*_a: Any, **_kw: Any) -> tuple[int, dict[str, Any]]:
        nonlocal calls
        calls += 1
        raise AssertionError("Outbound HTTP must NEVER run when Exa is OFF!")

    provider = _make_provider(tmp_path, enabled=False, http_post=fail_if_called)
    assert provider.exa_search("latest llm benchmarks").external_called is False
    assert provider.exa_get_contents(["https://example.org/a"]).external_called is False
    assert calls == 0


def test_exa_connection_test_classifications_and_timeout(tmp_path: Path) -> None:
    # Connected
    p_ok = _make_provider(
        tmp_path,
        enabled=False,  # Works even while External Search is still OFF!
        http_post=lambda _u, _h, _p, _t: (200, {"requestId": "ping_1", "costDollars": {"total": 0.004}, "results": []}),
    )
    res_ok = p_ok.test_connection()
    assert res_ok.ok is True and res_ok.status_label == "Connected"

    # Invalid API key (401)
    p_401 = _make_provider(tmp_path, http_post=lambda *_a: (401, {"error": "Invalid API key"}))
    res_401 = p_401.test_connection()
    assert res_401.ok is False and res_401.status_label == "Invalid API key"

    # Rate limited (429)
    p_429 = _make_provider(tmp_path, http_post=lambda *_a: (429, {"error": "Rate limit exceeded"}))
    res_429 = p_429.test_connection()
    assert res_429.ok is False and res_429.status_label == "Rate limited"

    # Service unavailable (503)
    p_503 = _make_provider(tmp_path, http_post=lambda *_a: (503, {"error": "Upstream unavailable"}))
    res_503 = p_503.test_connection()
    assert res_503.ok is False and res_503.status_label == "Service unavailable"

    # Network failure / timeout
    def _raise_timeout(*_a: Any) -> tuple[int, dict[str, Any]]:
        raise TimeoutError("timed out")

    p_to = _make_provider(tmp_path, enabled=True, http_post=_raise_timeout)
    res_to = p_to.test_connection()
    assert res_to.ok is False and res_to.status_label == "Network failure"
    s_to = p_to.exa_search("latest transformer research")
    assert s_to.ok is False and s_to.error_code == "timeout"


def test_orchestrator_highlights_first_skips_unnecessary_get_contents(tmp_path: Path) -> None:
    endpoints_hit: list[str] = []

    def fake_post(url: str, _h: dict[str, str], _p: dict[str, Any], _t: float) -> tuple[int, dict[str, Any]]:
        endpoints_hit.append(url)
        if url == EXA_SEARCH_ENDPOINT:
            return 200, {
                "requestId": "req_hl",
                "results": [
                    {
                        "id": "r1",
                        "title": "Paper 1",
                        "url": "https://arxiv.org/abs/2602.00001",
                        "publishedDate": "2026-02-01",
                        "highlights": ["Sufficient highlight evidence returned directly."],
                    }
                ],
            }
        return 200, {"results": []}

    provider = _make_provider(tmp_path, enabled=True, http_post=fake_post)
    mgr = MemoryManager(db_path=tmp_path / "cassandra.db")
    mgr.save_candidate(MemoryCandidate(MemoryCategory.PROFILE.value, "profile.preferred_name", "Aris", 0.98, 0.9))
    orch = AgenticRagOrchestrator(memory_manager=mgr, exa_provider=provider)

    res = orch.orchestrate("Cari penelitian terbaru tentang hybrid RAG")
    assert res.used_external_web is True
    # Highlights were sufficient -> MUST NOT invoke /contents unnecessarily!
    assert endpoints_hit == [EXA_SEARCH_ENDPOINT]
    assert [tc.tool_name for tc in res.tool_calls] == ["exa_search"]
    assert res.citations[0]["exa_result_id"] == "r1"
    assert res.citations[0]["published_at"] == "2026-02-01"


def test_knowledge_dialog_has_test_exa_connection_and_cost_usage_ui(tmp_path: Path) -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    _ = app
    mgr = MemoryManager(db_path=tmp_path / "cassandra.db")
    store = RagIndexStore(tmp_path / "rag_index.db", backend_mode="auto")
    kdir = tmp_path / "knowledge"
    kdir.mkdir()
    ing = MultimodalKnowledgeIngestor(store, knowledge_root=kdir, assets_cache_root=tmp_path / "assets")
    provider = _make_provider(
        tmp_path,
        enabled=False,
        http_post=lambda *_a: (200, {"requestId": "ui_ping", "costDollars": {"total": 0.004}, "results": []}),
    )

    dlg = KnowledgeRagDialog(
        rag_store=store,
        ingestor=ing,
        memory_manager=mgr,
        exa_provider=provider,
    )
    assert dlg._test_exa_btn.text() == "Test Exa Connection"
    # Invoke synchronous handler output cleanly to test UI display
    ping_res = provider.test_connection()
    dlg._on_exa_test_finished(ping_res)
    assert "[Connected]" in dlg._exa_conn_result_lbl.text()
    assert "$0.0040" in dlg._exa_status_lbl.text()
    dlg.close()


def test_exa_api_key_validation_rejects_corrupted_paste_and_never_reports_network_failure(
    tmp_path: Path,
) -> None:
    import pytest

    vault = ExaApiKeyVault(secrets_path=tmp_path / "rag_secrets.json")
    # Quotes around a valid key are stripped cleanly
    vault.save_api_key('"exa_valid_uuid_like_key_12345"')
    assert vault.load_api_key() == "exa_valid_uuid_like_key_12345"
    assert vault.inspect_key_health()[0] is True

    # Accidental multi-line / non-ASCII clipboard paste MUST be rejected without overwriting existing key
    for bad in (
        "# CASSANDRA — EXA TOOL LAYER\nline two",
        "key with spaces inside",
        "x" * 300,
        "short",
    ):
        with pytest.raises(ValueError):
            vault.save_api_key(bad)
    assert vault.load_api_key() == "exa_valid_uuid_like_key_12345"

    # Simulate pre-existing corrupted key stored before validation fix
    cipher_b64, scheme = vault._vault.encrypt_text(
        "# CASSANDRA — accidental 9738 char paste\nline2",
        associated_context="exa_external_web_rag_api_key_v1",
    )
    vault._write_store(
        {
            "exa_api_key": {
                "scheme": scheme,
                "ciphertext_b64": cipher_b64,
                "updated_at": "2026-12-14T00:00:00+00:00",
                "key_fingerprint": "corrupted0",
            }
        }
    )
    assert vault.inspect_key_health()[0] is False

    outbound_called = {"n": 0}

    def fail_if_called(*_a: Any) -> tuple[int, dict[str, Any]]:
        outbound_called["n"] += 1
        return 200, {}

    provider = ExaSearchProvider(
        config=ExaConfig(enabled=True, max_retries=1),
        key_vault=vault,
        http_post=fail_if_called,
    )
    conn = provider.test_connection()
    assert conn.ok is False
    assert conn.status_code == "invalid_api_key"
    assert conn.status_label == "Invalid API key"
    assert "koneksi internet" not in conn.message.lower()
    assert outbound_called["n"] == 0

    s_out = provider.exa_search("hybrid rag", user_confirmed=True)
    assert s_out.ok is False
    assert s_out.error_code == "invalid_api_key"
    assert outbound_called["n"] == 0


def test_exa_expanded_indonesian_web_routing_and_ask_every_time_permission(
    tmp_path: Path,
) -> None:
    hits_called: list[str] = []

    def fake_post(url: str, _h: dict[str, str], payload: dict[str, Any], _t: float) -> tuple[int, dict[str, Any]]:
        hits_called.append(payload.get("query", ""))
        return 200, {
            "requestId": "req_perm",
            "costDollars": {"total": 0.007},
            "results": [
                {
                    "id": "p1",
                    "title": "Berita Terkini 2026",
                    "url": "https://example.org/news",
                    "publishedDate": "2026-12-14T00:00:00.000Z",
                    "highlights": ["Ringkasan berita hari ini."],
                }
            ],
        }

    vault = ExaApiKeyVault(secrets_path=tmp_path / "rag_secrets.json")
    vault.save_api_key("exa_unit_test_dummy_key_0002")
    provider = ExaSearchProvider(
        config=ExaConfig(enabled=True, ask_every_time=True, max_retries=0),
        key_vault=vault,
        http_post=fake_post,
        dns_resolver=_public_dns,
    )

    # 1. ask_every_time=True with DENIED callback -> zero outbound calls!
    orch_deny = AgenticRagOrchestrator(
        exa_provider=provider,
        confirmation_callback=lambda _t, _p: False,
    )
    res_deny = orch_deny.orchestrate("Berita hari ini apa?")
    assert res_deny.used_external_web is False
    assert res_deny.external_search_blocked_reason == "awaiting_explicit_user_confirmation"
    assert hits_called == []

    # 2. ask_every_time=True with APPROVED callback -> real call executes across expanded queries!
    approved_previews: list[str] = []

    def _approve(tool_name: str, preview: str) -> bool:
        approved_previews.append(f"{tool_name}:{preview}")
        return True

    orch_ok = AgenticRagOrchestrator(
        exa_provider=provider,
        confirmation_callback=_approve,
    )
    for web_q in (
        "Berita hari ini apa?",
        "Siapa presiden Indonesia sekarang?",
        "Cuaca Semarang hari ini gimana?",
        "Harga emas hari ini berapa?",
        "Cari info terbaru tentang Qwen3.5",
        "Update terbaru llama.cpp apa?",
    ):
        r = orch_ok.orchestrate(web_q)
        assert r.used_external_web is True, f"Expected external web routing for: {web_q}"
    assert len(hits_called) == 6
    assert len(approved_previews) == 6

    # 3. Casual / personal queries MUST NOT route to external web!
    hits_before = len(hits_called)
    for local_q in ("Apa kabar hari ini?", "Aku sekarang kuliah di mana?", "Kamu kenal Cici?"):
        r = orch_ok.orchestrate(local_q)
        assert r.used_external_web is False
        assert r.route in ("none", "personal_only")
    assert len(hits_called) == hits_before

    # 4. Truthful capability note reflects ON vs OFF
    assert "AKTIF" in orch_ok.external_capability_note()
    provider.set_enabled(False)
    assert "NONAKTIF" in orch_ok.external_capability_note()

