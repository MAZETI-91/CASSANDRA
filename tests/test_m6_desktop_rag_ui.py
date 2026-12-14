"""Desktop UI tests for M6 KnowledgeRagDialog, Exa active badge, and ChatPanel Vision attachment."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtWidgets import QApplication

from continual_learning.memory.memory_manager import MemoryManager
from desktop.ui.chat_panel import ChatPanel, SpeakerView
from desktop.ui.knowledge_dialog import KnowledgeRagDialog
from rag.exa_provider import ExaConfig, ExaSearchProvider
from rag.exa_security import ExaApiKeyVault
from rag.multimodal_ingestor import MultimodalKnowledgeIngestor
from rag.vector_store import RagIndexStore


def _ensure_qapp() -> QApplication:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app  # type: ignore[return-value]


def test_m6_chat_panel_rag_controls_and_image_attachment(tmp_path: Path) -> None:
    _ensure_qapp()
    panel = ChatPanel()

    # External search badge hidden by default (OFF)
    assert panel._external_web_badge.isHidden() is True
    panel.set_external_search_active(True)
    assert panel._external_web_badge.isHidden() is False
    panel.set_external_search_active(False)
    assert panel._external_web_badge.isHidden() is True

    # Guest / non-owner cannot open RAG admin dialog
    panel.show_speaker(SpeakerView(name="Tamu", may_open_memory=False, may_administer=False))
    assert panel._knowledge_button.isEnabled() is False
    panel.show_speaker(SpeakerView(name="Aris", may_open_memory=True, may_administer=True))
    assert panel._knowledge_button.isEnabled() is True

    # Direct image attachment for Qwen3.5-4B Vision
    img = tmp_path / "sample.png"
    img.write_bytes(b"\x89PNG\r\n\x1a\nfake")
    panel.attach_image_path(str(img))
    assert panel.pending_image_paths() == [str(img)]
    assert panel._attached_images_frame.isHidden() is False
    consumed = panel.consume_pending_images()
    assert consumed == [str(img)]
    assert panel.pending_image_paths() == []
    assert panel._attached_images_frame.isHidden() is True


def test_m6_knowledge_dialog_opens_and_toggles_exa_safely(tmp_path: Path) -> None:
    _ensure_qapp()
    mgr = MemoryManager(db_path=tmp_path / "cassandra.db")
    store = RagIndexStore(tmp_path / "rag_index.db", backend_mode="auto")
    kdir = tmp_path / "knowledge"
    kdir.mkdir()
    doc = kdir / "info.txt"
    doc.write_text("CASSANDRA menggunakan Qwen3.5-4B lokal.", encoding="utf-8")

    ing = MultimodalKnowledgeIngestor(
        store, knowledge_root=kdir, assets_cache_root=tmp_path / "assets"
    )
    ing.ingest_file(doc, profile_id=mgr.active_profile.profile_id)

    vault = ExaApiKeyVault(secrets_path=tmp_path / "rag_secrets.json")
    exa = ExaSearchProvider(config=ExaConfig(enabled=False), key_vault=vault)
    saved_toggles: list[tuple[bool, bool]] = []

    dlg = KnowledgeRagDialog(
        rag_store=store,
        ingestor=ing,
        memory_manager=mgr,
        exa_provider=exa,
        on_save_exa_config=lambda en, ask: saved_toggles.append((en, ask)),
    )
    assert dlg._docs_table.rowCount() == 1
    assert dlg._exa_enable_chk.isChecked() is False

    # Save encrypted DPAPI key and toggle Exa ON
    dlg._exa_key_input.setText("exa_ui_test_key_9988")
    dlg._on_save_exa_key()
    assert vault.has_api_key() is True
    assert dlg._exa_key_input.text() == ""

    dlg._exa_enable_chk.setChecked(True)
    assert exa.is_configured is True
    assert saved_toggles[-1] == (True, False)
    assert "sqlite_vec" in dlg._diag_view.toPlainText() or "numpy_fallback" in dlg._diag_view.toPlainText()
    dlg.close()
