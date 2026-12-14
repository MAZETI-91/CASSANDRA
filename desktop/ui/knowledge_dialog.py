"""Owner Knowledge Base, Multimodal RAG & Opt-In Exa External Search Dialog (M6).

Provides:
- Tab 1 (Pengetahuan Lokal): inspect, add, scan, rebuild, and delete files under `data/knowledge/`
  (TXT, MD, PDF + visual pages, DOCX + embedded images, PNG/JPG/WEBP images, MP4/MKV/WEBM videos)
  plus one-click personal-memory vector sync (`cassandra.db` -> derived `rag_index.db`).
- Tab 2 (Web Eksternal / Exa): explicit owner opt-in toggle (DEFAULT OFF), optional ask-every-time
  setting, Windows DPAPI-encrypted Exa API key management, and live session budget / privacy notice.
- Tab 3 (Diagnostik RAG): live read-only status of Qwen3.5-4B Vision (`mmproj`), EmbeddingGemma-300M
  CPU worker (0 MiB VRAM), and `data/rag_index.db` (`sqlite-vec` vs fallback).

All ingestion runs in a background Python thread so the PySide6 UI remains responsive.
"""

from __future__ import annotations

import logging
import shutil
import threading
from pathlib import Path
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from rag.exa_provider import ExaSearchProvider
from rag.knowledge_ingestor import sync_personal_memories_to_rag_index
from rag.multimodal_ingestor import ALL_MULTIMODAL_EXTENSIONS, MultimodalKnowledgeIngestor
from rag.vector_store import RagIndexStore

logger = logging.getLogger(__name__)


class KnowledgeRagDialog(QDialog):
    """Dark-mode owner dialog for Local Multimodal Knowledge RAG & Opt-In Exa settings."""

    external_search_state_changed = Signal(bool)
    _job_progress = Signal(str)
    _job_finished = Signal(bool, str)
    _exa_test_finished = Signal(object)

    def __init__(
        self,
        *,
        rag_store: RagIndexStore,
        ingestor: MultimodalKnowledgeIngestor,
        memory_manager: Any,
        embedding_backend: Optional[Any] = None,
        vision_service: Optional[Any] = None,
        exa_provider: Optional[ExaSearchProvider] = None,
        rag_orchestrator: Optional[Any] = None,
        on_save_exa_config: Optional[Callable[[bool, bool], None]] = None,
        profile_context: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._store = rag_store
        self._ingestor = ingestor
        self._memory_manager = memory_manager
        self._embedding = embedding_backend
        self._vision = vision_service
        self._exa = exa_provider
        self._rag_orchestrator = rag_orchestrator
        self._on_save_exa_config = on_save_exa_config
        self._profile_context = profile_context

        self._job_running = False
        self._cancel_event = threading.Event()

        self.setWindowTitle("CASSANDRA — Pengetahuan Lokal & Hybrid RAG")
        self.setMinimumSize(680, 500)
        self.resize(740, 540)

        self._job_progress.connect(self._on_job_progress, Qt.ConnectionType.QueuedConnection)
        self._job_finished.connect(self._on_job_finished, Qt.ConnectionType.QueuedConnection)
        self._exa_test_finished.connect(self._on_exa_test_finished, Qt.ConnectionType.QueuedConnection)

        self._build_ui()
        self._apply_styles()
        self.refresh_all()

    def _active_profile_id(self) -> str:
        prof = getattr(self._memory_manager, "active_profile", None)
        return str(getattr(prof, "profile_id", "") or "user_aris")

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(14, 12, 14, 12)
        root.setSpacing(10)

        header = QLabel("Basis Pengetahuan Lokal & Agentic Hybrid RAG", self)
        header.setObjectName("dialogTitle")
        root.addWidget(header)

        subtitle = QLabel(
            "Model utama: Qwen3.5-4B Q4_K_M (Chat + Vision) · Embedding teks: EmbeddingGemma-300M Q8_0 (CPU-only) · Index terpisah: data/rag_index.db",
            self,
        )
        subtitle.setObjectName("dialogSubtitle")
        subtitle.setWordWrap(True)
        root.addWidget(subtitle)

        self._tabs = QTabWidget(self)
        self._tabs.addTab(self._build_local_tab(), "Pengetahuan Lokal")
        self._tabs.addTab(self._build_exa_tab(), "Web Eksternal (Exa)")
        self._tabs.addTab(self._build_diagnostics_tab(), "Diagnostik RAG")
        root.addWidget(self._tabs, 1)

        # Bottom status & close row
        footer = QHBoxLayout()
        footer.setSpacing(8)
        self._progress_bar = QProgressBar(self)
        self._progress_bar.setRange(0, 0)
        self._progress_bar.setFixedWidth(110)
        self._progress_bar.setFixedHeight(8)
        self._progress_bar.setVisible(False)
        footer.addWidget(self._progress_bar)

        self._status_lbl = QLabel("Siap.", self)
        self._status_lbl.setObjectName("statusHint")
        footer.addWidget(self._status_lbl, 1)

        close_btn = QPushButton("Tutup", self)
        close_btn.setObjectName("secondaryButton")
        close_btn.clicked.connect(self.accept)
        footer.addWidget(close_btn)
        root.addLayout(footer)

    def _build_local_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        root_lbl = QLabel(
            f"Folder terkelola: {self._ingestor.knowledge_root} (TXT, MD, PDF, DOCX, Gambar, Video visual-only)",
            tab,
        )
        root_lbl.setObjectName("dialogSubtitle")
        root_lbl.setWordWrap(True)
        lay.addWidget(root_lbl)

        btn_row = QHBoxLayout()
        btn_row.setSpacing(6)
        self._add_file_btn = QPushButton("+ Tambah File...", tab)
        self._add_file_btn.setObjectName("primaryButton")
        self._add_file_btn.clicked.connect(self._on_add_files)
        btn_row.addWidget(self._add_file_btn)

        self._scan_btn = QPushButton("Pindai Folder", tab)
        self._scan_btn.setObjectName("secondaryButton")
        self._scan_btn.clicked.connect(self._on_scan_directory)
        btn_row.addWidget(self._scan_btn)

        self._sync_mem_btn = QPushButton("Sinkron Memori Personal", tab)
        self._sync_mem_btn.setObjectName("secondaryButton")
        self._sync_mem_btn.clicked.connect(self._on_sync_personal_memory)
        btn_row.addWidget(self._sync_mem_btn)

        self._rebuild_btn = QPushButton("Rebuild Index", tab)
        self._rebuild_btn.setObjectName("secondaryButton")
        self._rebuild_btn.clicked.connect(self._on_rebuild_index)
        btn_row.addWidget(self._rebuild_btn)

        self._del_btn = QPushButton("Hapus", tab)
        self._del_btn.setObjectName("dangerButton")
        self._del_btn.clicked.connect(self._on_delete_selected)
        btn_row.addWidget(self._del_btn)
        btn_row.addStretch(1)
        lay.addLayout(btn_row)

        self._docs_table = QTableWidget(0, 5, tab)
        self._docs_table.setHorizontalHeaderLabels(
            ["Judul", "Tipe", "Chunks", "Visual", "Sumber"]
        )
        self._docs_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._docs_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._docs_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._docs_table.verticalHeader().setVisible(False)
        hdr = self._docs_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        lay.addWidget(self._docs_table, 1)
        return tab

    def _build_exa_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        banner = QFrame(tab)
        banner.setObjectName("privacyBox")
        b_lay = QVBoxLayout(banner)
        b_lay.setContentsMargins(10, 8, 10, 8)
        b_txt = QLabel(
            "Kebijakan Privasi Exa External Web RAG:\n"
            "• Pencarian web eksternal NONAKTIF secara default (OFF) sampai pemilik mengaktifkannya.\n"
            "• QuerySanitizer menghapus seluruh memori personal, nama, relasi, dan dokumen lokal sebelum query dikirim.\n"
            "• Exa API Key dienkripsi lokal memakai Windows DPAPI (tidak pernah disimpan plaintext di config).",
            banner,
        )
        b_txt.setWordWrap(True)
        b_lay.addWidget(b_txt)
        lay.addWidget(banner)

        self._exa_enable_chk = QCheckBox(
            "Aktifkan Pencarian Web Eksternal (Exa REST API)", tab
        )
        self._exa_enable_chk.toggled.connect(self._on_exa_toggled)
        lay.addWidget(self._exa_enable_chk)

        self._exa_ask_chk = QCheckBox(
            "Mode ketat: minta konfirmasi sebelum setiap pencarian web eksternal", tab
        )
        self._exa_ask_chk.toggled.connect(self._on_exa_ask_toggled)
        lay.addWidget(self._exa_ask_chk)

        key_row = QHBoxLayout()
        key_row.setSpacing(8)
        self._exa_key_input = QLineEdit(tab)
        self._exa_key_input.setEchoMode(QLineEdit.EchoMode.Password)
        self._exa_key_input.setPlaceholderText("Masukkan Exa API Key (akan dienkripsi via Windows DPAPI)...")
        key_row.addWidget(self._exa_key_input, 1)

        save_key_btn = QPushButton("Simpan Key (DPAPI)", tab)
        save_key_btn.setObjectName("primaryButton")
        save_key_btn.clicked.connect(self._on_save_exa_key)
        key_row.addWidget(save_key_btn)

        clear_key_btn = QPushButton("Hapus Key", tab)
        clear_key_btn.setObjectName("dangerButton")
        clear_key_btn.clicked.connect(self._on_clear_exa_key)
        key_row.addWidget(clear_key_btn)
        lay.addLayout(key_row)

        conn_row = QHBoxLayout()
        conn_row.setSpacing(8)
        self._test_exa_btn = QPushButton("Test Exa Connection", tab)
        self._test_exa_btn.setObjectName("secondaryButton")
        self._test_exa_btn.setToolTip(
            "Uji validitas API key & konektivitas ke https://api.exa.ai dengan permintaan minimal."
        )
        self._test_exa_btn.clicked.connect(self._on_test_exa_connection)
        conn_row.addWidget(self._test_exa_btn)

        self._exa_conn_result_lbl = QLabel("Belum diuji.", tab)
        self._exa_conn_result_lbl.setObjectName("statusHint")
        self._exa_conn_result_lbl.setWordWrap(True)
        conn_row.addWidget(self._exa_conn_result_lbl, 1)
        lay.addLayout(conn_row)

        self._exa_status_lbl = QLabel("", tab)
        self._exa_status_lbl.setObjectName("dialogSubtitle")
        self._exa_status_lbl.setWordWrap(True)
        lay.addWidget(self._exa_status_lbl)

        lay.addStretch(1)
        return tab

    def _build_diagnostics_tab(self) -> QWidget:
        tab = QWidget(self)
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(10, 10, 10, 10)
        lay.setSpacing(8)

        refresh_btn = QPushButton("Segarkan Diagnostik", tab)
        refresh_btn.setObjectName("secondaryButton")
        refresh_btn.clicked.connect(self.refresh_all)
        lay.addWidget(refresh_btn, 0, Qt.AlignmentFlag.AlignLeft)

        self._diag_view = QTextEdit(tab)
        self._diag_view.setReadOnly(True)
        lay.addWidget(self._diag_view, 1)
        return tab

    def _set_job_busy(self, busy: bool, message: str = "") -> None:
        self._job_running = busy
        self._progress_bar.setVisible(busy)
        for btn in (
            self._add_file_btn,
            self._scan_btn,
            self._sync_mem_btn,
            self._rebuild_btn,
            self._del_btn,
        ):
            btn.setEnabled(not busy)
        if message:
            self._status_lbl.setText(message)

    def _run_background_job(self, label: str, fn: Callable[[], str]) -> None:
        if self._job_running:
            return
        self._cancel_event.clear()
        self._set_job_busy(True, label)

        def _worker() -> None:
            try:
                summary = fn()
                self._job_finished.emit(True, summary)
            except Exception as exc:
                logger.exception("Knowledge RAG background job failed.")
                self._job_finished.emit(False, f"Gagal: {exc}")

        threading.Thread(target=_worker, name="CassandraRagJob", daemon=True).start()

    def _on_job_progress(self, msg: str) -> None:
        self._status_lbl.setText(msg)

    def _on_job_finished(self, ok: bool, summary: str) -> None:
        self._set_job_busy(False, summary)
        self.refresh_all()
        if not ok:
            QMessageBox.warning(self, "Pengetahuan Lokal", summary)

    def _on_add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(ALL_MULTIMODAL_EXTENSIONS))
        paths, _ = QFileDialog.getOpenFileNames(
            self,
            "Pilih Dokumen, Gambar, atau Video untuk Pengetahuan Lokal",
            str(self._ingestor.knowledge_root),
            f"Supported Media ({exts});;All Files (*.*)",
        )
        if not paths:
            return

        self._ingestor.knowledge_root.mkdir(parents=True, exist_ok=True)
        pid = self._active_profile_id()

        def _job() -> str:
            indexed = 0
            unchanged = 0
            errors = 0
            for raw in paths:
                src = Path(raw).resolve()
                try:
                    src.relative_to(self._ingestor.knowledge_root)
                    target = src
                except ValueError:
                    target = self._ingestor.knowledge_root / src.name
                    shutil.copy2(src, target)
                res = self._ingestor.ingest_file(
                    target,
                    profile_id=pid,
                    cancel_event=self._cancel_event,
                    progress_callback=lambda m: self._job_progress.emit(m),
                )
                if res.status in ("indexed", "updated"):
                    indexed += 1
                elif res.status == "unchanged":
                    unchanged += 1
                elif res.status == "error":
                    errors += 1
            return f"Selesai: {indexed} diindeks, {unchanged} tidak berubah, {errors} error."

        self._run_background_job("Mengindeks file ke rag_index.db...", _job)

    def _on_scan_directory(self) -> None:
        self._ingestor.knowledge_root.mkdir(parents=True, exist_ok=True)
        pid = self._active_profile_id()

        def _job() -> str:
            results = self._ingestor.ingest_directory(
                self._ingestor.knowledge_root,
                profile_id=pid,
                cancel_event=self._cancel_event,
                progress_callback=lambda m: self._job_progress.emit(m),
            )
            idx_cnt = sum(1 for r in results if r.status in ("indexed", "updated"))
            unch_cnt = sum(1 for r in results if r.status == "unchanged")
            err_cnt = sum(1 for r in results if r.status == "error")
            return f"Pemindaian selesai: {idx_cnt} baru/diperbarui, {unch_cnt} sudah mutakhir, {err_cnt} error."

        self._run_background_job("Memindai data/knowledge/...", _job)

    def _on_sync_personal_memory(self) -> None:
        if self._embedding is None:
            QMessageBox.information(
                self,
                "Sinkron Memori Personal",
                "EmbeddingGemma-300M belum tersedia; pencarian memori personal tetap berjalan memakai FTS5 + Rust/PyO3.",
            )
            return

        active_prof = getattr(self._memory_manager, "active_profile", None)
        pid = str(getattr(active_prof, "profile_id", "") or "user_aris")

        def _job() -> str:
            from contextlib import nullcontext

            ctx = (
                self._profile_context.bound(pid, None)
                if self._profile_context is not None and hasattr(self._profile_context, "bound")
                else nullcontext()
            )
            with ctx:
                res = sync_personal_memories_to_rag_index(
                    self._memory_manager, self._store, self._embedding
                )
            return (
                f"Sinkronisasi memori personal selesai: {res['indexed']} vektor baru, "
                f"{res['skipped_unchanged']} sudah mutakhir (cassandra.db tidak diubah)."
            )

        self._run_background_job("Menyinkronkan vektor memori personal (CPU-only)...", _job)

    def _on_rebuild_index(self) -> None:
        def _job() -> str:
            count = self._store.rebuild_vector_index()
            return f"Rebuild index vektor selesai: {count} vektor dibangun ulang (cassandra.db aman)."

        self._run_background_job("Membangun ulang rag_vec_index...", _job)

    def _on_delete_selected(self) -> None:
        row = self._docs_table.currentRow()
        if row < 0:
            return
        title_item = self._docs_table.item(row, 0)
        if title_item is None:
            return
        doc_id = str(title_item.data(Qt.ItemDataRole.UserRole) or "")
        if not doc_id:
            return
        ok = self._ingestor.delete_document(doc_id=doc_id, profile_id=self._active_profile_id())
        self._status_lbl.setText(
            "Dokumen & aset turunannya dihapus dari rag_index.db." if ok else "Gagal menghapus dokumen."
        )
        self.refresh_all()

    def _on_exa_toggled(self, checked: bool) -> None:
        if self._exa is None:
            return
        self._exa.set_enabled(bool(checked))
        if self._on_save_exa_config is not None:
            self._on_save_exa_config(bool(checked), bool(self._exa.config.ask_every_time))
        self.external_search_state_changed.emit(self._exa.is_configured)
        self._refresh_exa_view()

    def _on_exa_ask_toggled(self, checked: bool) -> None:
        if self._exa is None:
            return
        self._exa.set_ask_every_time(bool(checked))
        if self._on_save_exa_config is not None:
            self._on_save_exa_config(bool(self._exa.config.enabled), bool(checked))
        self._refresh_exa_view()

    def _on_save_exa_key(self) -> None:
        if self._exa is None:
            return
        raw = self._exa_key_input.text().strip()
        if len(raw) < 8:
            QMessageBox.warning(self, "Exa API Key", "Masukkan Exa API key yang valid (minimal 8 karakter).")
            return
        try:
            self._exa.key_vault.save_api_key(raw)
            self._exa_key_input.clear()
            self._status_lbl.setText("Exa API Key berhasil dienkripsi dan disimpan lewat Windows DPAPI.")
            self.external_search_state_changed.emit(self._exa.is_configured)
            self._refresh_exa_view()
        except ValueError as exc:
            QMessageBox.warning(self, "Format Exa API Key Tidak Valid", str(exc))
        except Exception as exc:
            QMessageBox.critical(self, "DPAPI Error", f"Gagal mengenkripsi Exa API Key: {exc}")

    def _on_clear_exa_key(self) -> None:
        if self._exa is None:
            return
        self._exa.key_vault.clear_api_key()
        self._status_lbl.setText("Exa API Key dihapus dari vault DPAPI lokal.")
        if hasattr(self, "_exa_conn_result_lbl"):
            self._exa_conn_result_lbl.setText("Belum diuji.")
        self.external_search_state_changed.emit(self._exa.is_configured)
        self._refresh_exa_view()

    def _on_test_exa_connection(self) -> None:
        if self._exa is None:
            return
        if not self._exa.key_vault.has_api_key():
            self._exa_conn_result_lbl.setText("API key belum diatur — simpan key terlebih dahulu.")
            return
        self._test_exa_btn.setEnabled(False)
        self._exa_conn_result_lbl.setText("Menguji koneksi ke https://api.exa.ai...")

        def _worker() -> None:
            try:
                res = self._exa.test_connection(timeout_s=8.0)
            except Exception as exc:
                from rag.exa_provider import ExaConnectionTestResult

                res = ExaConnectionTestResult(
                    ok=False,
                    status_code="network_failure",
                    status_label="Network failure",
                    message=f"Gagal menguji koneksi ({type(exc).__name__}).",
                    latency_ms=0.0,
                )
            self._exa_test_finished.emit(res)

        threading.Thread(target=_worker, name="CassandraExaConnTest", daemon=True).start()

    def _on_exa_test_finished(self, res: object) -> None:
        self._test_exa_btn.setEnabled(True)
        label = getattr(res, "status_label", "Error")
        msg = getattr(res, "message", "")
        self._exa_conn_result_lbl.setText(f"[{label}] {msg}")
        self._status_lbl.setText(f"Test Exa Connection: {label}")
        self._refresh_exa_view()

    def _refresh_exa_view(self) -> None:
        if self._exa is None:
            self._exa_enable_chk.setEnabled(False)
            self._exa_ask_chk.setEnabled(False)
            if hasattr(self, "_test_exa_btn"):
                self._test_exa_btn.setEnabled(False)
            self._exa_status_lbl.setText("ExaSearchProvider belum terpasang.")
            return
        st = self._exa.status_summary()
        self._exa_enable_chk.blockSignals(True)
        self._exa_enable_chk.setChecked(bool(st["enabled"]))
        self._exa_enable_chk.blockSignals(False)
        self._exa_ask_chk.blockSignals(True)
        self._exa_ask_chk.setChecked(bool(st["ask_every_time"]))
        self._exa_ask_chk.blockSignals(False)
        active_str = "AKTIF (Web Exa siap dipakai)" if st["is_active"] else "NONAKTIF (100% lokal · zero outbound)"
        key_health_ok, key_health_msg = self._exa.key_vault.inspect_key_health()
        key_line = st["key_status"]
        if st["has_api_key"] and not key_health_ok:
            key_line = f"⚠ {st['key_status']} — {key_health_msg}"
        cost_val = st.get("session_estimated_cost_usd")
        cost_str = f"${cost_val:.4f}" if cost_val is not None else "Belum ada / tidak dilaporkan"
        self._exa_status_lbl.setText(
            f"Status: {active_str}\n"
            f"Status API Key: {key_line}\n"
            f"Penggunaan sesi: {st['session_requests_used']} / {st['session_requests_limit']} permintaan "
            f"(search: {st.get('session_search_calls', 0)}, contents: {st.get('session_contents_calls', 0)})\n"
            f"Estimasi biaya sesi (dari Exa): {cost_str}"
        )

    def refresh_all(self) -> None:
        pid = self._active_profile_id()
        docs = self._store.list_documents(profile_id=pid)
        self._docs_table.setRowCount(len(docs))
        for row_idx, d in enumerate(docs):
            t_item = QTableWidgetItem(str(d["title"]))
            t_item.setData(Qt.ItemDataRole.UserRole, d["doc_id"])
            self._docs_table.setItem(row_idx, 0, t_item)
            self._docs_table.setItem(row_idx, 1, QTableWidgetItem(str(d["file_type"]).upper()))
            self._docs_table.setItem(row_idx, 2, QTableWidgetItem(str(d["chunk_count"])))
            self._docs_table.setItem(row_idx, 3, QTableWidgetItem(str(d["visual_count"])))
            self._docs_table.setItem(row_idx, 4, QTableWidgetItem(str(d["source_path"])))

        self._refresh_exa_view()

        # Diagnostics view
        vdiag = self._store.diagnostics().to_dict()
        stats = self._store.stats(profile_id=pid)
        vis_diag = self._vision.status_summary() if self._vision is not None else {"vision_configured": False}
        emb_diag = self._embedding.diagnostics() if self._embedding is not None else {"status": "disabled"}
        exa_diag = self._exa.status_summary() if self._exa is not None else {"enabled": False}
        key_health = (
            self._exa.key_vault.inspect_key_health()
            if self._exa is not None
            else (False, "provider_not_attached")
        )
        last_turn_diag = (
            self._rag_orchestrator.last_turn_diagnostics
            if self._rag_orchestrator is not None and hasattr(self._rag_orchestrator, "last_turn_diagnostics")
            else {}
        )
        lines = [
            "=== VECTOR & KNOWLEDGE STORE (data/rag_index.db) ===",
            f"Backend Aktif       : {vdiag['active_backend']} (sqlite-vec={vdiag['sqlite_vec_version']})",
            f"Database Path       : {vdiag['db_path']}",
            f"Integritas SQLite   : {self._store.check_integrity()}",
            f"Dokumen Terindeks   : {stats['documents']}",
            f"Text Chunks         : {stats['chunks']}",
            f"Aset Visual/Video   : {stats['visual_assets']}",
            f"Vektor Memori Pers. : {stats['personal_memory_vectors']}",
            f"Vektor Dok. Lokal   : {stats['local_knowledge_vectors']}",
            "",
            "=== MULTIMODAL VISION ENGINE (Qwen3.5-4B) ===",
            f"Model Utama         : {vis_diag.get('model_id', 'qwen35-4b-q4-k-m')}",
            f"Vision Terkonfig    : {vis_diag.get('vision_configured')}",
            f"Vision Aktif (GPU)  : {vis_diag.get('vision_active')} (mmproj_offload={vis_diag.get('mmproj_offload')})",
            f"mmproj Path         : {vis_diag.get('mmproj_path')}",
            "",
            "=== TEXT EMBEDDING WORKER (CPU-ONLY, 0 MiB VRAM) ===",
            f"Diagnostics         : {emb_diag}",
            "",
            "=== EXTERNAL WEB SEARCH (EXA — OPT-IN DEFAULT OFF) ===",
            f"Status              : enabled={exa_diag.get('enabled')} active={exa_diag.get('is_active')} ask_every_time={exa_diag.get('ask_every_time')}",
            f"API Key Vault       : {exa_diag.get('key_status', 'N/A')} (health={key_health[0]}: {key_health[1]})",
            f"Last Turn Exa Diag  : {last_turn_diag or 'Belum ada turn di sesi ini'}",
        ]
        self._diag_view.setPlainText("\n".join(lines))

    def closeEvent(self, event: Any) -> None:
        self._cancel_event.set()
        super().closeEvent(event)

    def _apply_styles(self) -> None:
        self.setStyleSheet(
            """
            QDialog { background-color: #0F172A; color: #E2E8F0; }
            QLabel#dialogTitle { font-size: 15px; font-weight: 700; color: #F8FAFC; }
            QLabel#dialogSubtitle { font-size: 11px; color: #94A3B8; }
            QLabel#statusHint { font-size: 11px; color: #CBD5E1; }
            QFrame#privacyBox {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 8px;
            }
            QTabWidget::pane {
                border: 1px solid #1E293B;
                border-radius: 6px;
                background-color: #111C33;
            }
            QTabBar::tab {
                background-color: #1E293B;
                color: #94A3B8;
                padding: 7px 14px;
                border-top-left-radius: 6px;
                border-top-right-radius: 6px;
                margin-right: 3px;
            }
            QTabBar::tab:selected { background-color: #0284C7; color: #FFFFFF; font-weight: 600; }
            QTableWidget, QTextEdit, QLineEdit {
                background-color: #0B1220;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 6px;
                gridline-color: #1E293B;
            }
            QHeaderView::section {
                background-color: #1E293B;
                color: #CBD5E1;
                padding: 5px;
                border: none;
            }
            QPushButton#primaryButton {
                background-color: #0284C7;
                color: #FFFFFF;
                border: none;
                border-radius: 6px;
                padding: 6px 12px;
                font-weight: 600;
            }
            QPushButton#primaryButton:hover { background-color: #0369A1; }
            QPushButton#secondaryButton {
                background-color: #1E293B;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 6px;
                padding: 6px 12px;
            }
            QPushButton#secondaryButton:hover { background-color: #334155; }
            QPushButton#dangerButton {
                background-color: #7F1D1D;
                color: #FEE2E2;
                border: none;
                border-radius: 6px;
                padding: 6px 12px;
            }
            QPushButton#dangerButton:hover { background-color: #991B1B; }
            """
        )
