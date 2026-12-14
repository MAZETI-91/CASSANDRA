"""Local-only Retrieval Precision & Context Filtering Diagnostic Inspector (M5.7).

Displays recent Stage 1 -> Stage 2 retrieval diagnostic traces captured by
``MemoryRetriever`` (strictly in-memory on this device; zero network or cloud calls).
"""

from __future__ import annotations

from typing import Any, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

_DIAG_QSS = """
QDialog {
    background: #141925;
    color: #E5E9F0;
    font-family: "Segoe UI", sans-serif;
    font-size: 12px;
}
QLabel#titleLabel {
    font-size: 15px;
    font-weight: 700;
    color: #F3F6FA;
}
QLabel#mutedHint {
    font-size: 11px;
    color: #93A0B4;
}
QLabel#sectionTitle {
    font-size: 12px;
    font-weight: 600;
    color: #C7D2E5;
}
QTableWidget, QPlainTextEdit {
    background: #1B2232;
    color: #E5E9F0;
    border: 1px solid #2A354D;
    border-radius: 6px;
}
QHeaderView::section {
    background: #232C40;
    color: #C7D2E5;
    border: none;
    padding: 5px 7px;
    font-weight: 600;
}
QPushButton {
    background: #263148;
    color: #E5E9F0;
    border: 1px solid #384664;
    border-radius: 6px;
    padding: 6px 12px;
}
QPushButton:hover {
    background: #303E5B;
}
"""


def format_trace_detail_text(trace: Any) -> str:
    """Render all Section G & M5.7.4 Section 8 diagnostic trace fields cleanly."""
    req_keys = ", ".join(getattr(trace, "requested_fact_keys", ()) or ()) or "(tidak spesifik)"
    req_cats = ", ".join(getattr(trace, "requested_categories", ()) or ()) or "(otomatis)"
    person_ids = ", ".join(getattr(trace, "resolved_person_ids", ()) or ()) or "-"
    subj_scope = getattr(trace, "subject_scope", "") or "-"
    cands = getattr(trace, "retrieved_candidates", ()) or ()
    selected = getattr(trace, "selected_facts", ()) or ()
    selected_person = getattr(trace, "selected_person_facts", ()) or ()
    rejected = getattr(trace, "rejected_facts", ()) or ()
    rejected_owner = getattr(trace, "rejected_owner_facts", ()) or ()
    sens = getattr(trace, "sensitive_filter_decision", None)
    tok_before = getattr(trace, "tokens_before_filtering", 0)
    tok_after = getattr(trace, "tokens_after_filtering", 0)
    final_ctx = (getattr(trace, "final_context_block", "") or "").strip() or "(kosong)"
    final_resp = (getattr(trace, "final_response", "") or "").strip() or "(belum ada / hanya uji retrieval)"
    rel_dirs = getattr(trace, "relationship_direction", ()) or ()
    inter_hist = getattr(trace, "interaction_history_summary", ()) or ()
    conv_depth = getattr(trace, "detected_conversation_depth", "") or "-"
    resp_scope = getattr(trace, "detected_response_scope", "") or "-"
    sel_len = getattr(trace, "selected_response_length", "") or "-"
    user_override = getattr(trace, "explicit_user_override", None) or "-"
    resp_budget = getattr(trace, "response_budget", "") or "-"
    actual_len = int(getattr(trace, "actual_response_length", 0) or 0)
    q_budget = getattr(trace, "question_budget", 0)

    lines: list[str] = [
        f"Trace ID            : {getattr(trace, 'trace_id', '-')}",
        f"Request ID          : {getattr(trace, 'request_id', None) or '-'}",
        f"Jalur Resolusi      : {getattr(trace, 'resolution_path', 'context_assembly_llm')}",
        f"Query Asli          : {getattr(trace, 'original_query', '')}",
        f"Intent Terdeteksi   : {getattr(trace, 'detected_intent', '')} (scope: {getattr(trace, 'query_scope', '')})",
        f"Subject Scope       : {subj_scope}",
        f"Subjek Terdeteksi   : {getattr(trace, 'resolved_subject', '')}",
        f"Resolved Person ID  : {person_ids}",
        f"Fact Keys Diminta   : {req_keys}",
        f"Kategori Diminta    : {req_cats}",
        f"Token Konteks       : {tok_before} (sebelum filter) -> {tok_after} (sesudah filter)",
        f"Fakta Diminta Kosong: {'Ya' if getattr(trace, 'missing_requested_fact', False) else 'Tidak'}",
        "",
        "--- ADAPTIVE RESPONSE LENGTH & DEPTH (M5.7.5) ---",
        f"Conversation Depth  : {conv_depth}",
        f"Response Scope      : {resp_scope}",
        f"Selected Length     : {sel_len}",
        f"Explicit Override   : {user_override}",
        f"Response Budget     : {resp_budget}",
        f"Question Budget     : {q_budget}",
        f"Actual Length       : {actual_len} kata",
        "",
        "--- ARAH HUBUNGAN & STATUS INTERAKSI ---",
    ]
    if rel_dirs:
        for rd in rel_dirs:
            lines.append(f"  -> {rd}")
    else:
        lines.append("  (tidak ada relasi)")
    if inter_hist:
        for ih in inter_hist:
            lines.append(f"  [Knowledge/Interaction] {ih}")
    lines.append("")
    lines.append("--- KEPUTUSAN FILTER MEMORI SENSITIF ---")
    if sens is not None:
        lines.append(f"Ringkasan           : {sens.summary}")
        lines.append(
            f"Dievaluasi/Diblokir : {sens.evaluated_count} / {sens.blocked_count} | "
            f"Diizinkan: {', '.join(sens.allowed_domains) or '-'} | "
            f"Diblokir: {', '.join(sens.blocked_domains) or '-'}"
        )
    else:
        lines.append("(tidak tersedia)")

    lines.append("")
    lines.append(f"--- KANDIDAT DIAMBIL (Stage 1: {len(cands)} item) ---")
    if cands:
        for c in cands:
            tags_part = f" [sensitif: {', '.join(c.sensitivity_tags)}]" if c.sensitivity_tags else ""
            sid_part = f" [id={c.subject_id[:8]}]" if getattr(c, "subject_id", "") else ""
            lines.append(f"  * [{c.source_type}] ({c.subject}{sid_part}) {c.fact_key}: {c.summary}{tags_part}")
    else:
        lines.append("  (tidak ada kandidat)")

    lines.append("")
    lines.append(f"--- FAKTA KONTEKS TERPILIH (Stage 2: {len(selected)} item | Person Facts: {len(selected_person)}) ---")
    if selected:
        for s in selected:
            acc = f" => DITERIMA: {s.acceptance_reason}" if getattr(s, "acceptance_reason", "") else ""
            prov = (
                f" [src={s.source}, conf={s.confidence:.2f}, status={s.status}]"
                if getattr(s, "source", "")
                else ""
            )
            lines.append(f"  + [{s.source_type}] ({s.subject}) {s.fact_key}: {s.summary}{prov}{acc}")
    else:
        lines.append("  (tidak ada fakta konteks terpilih)")

    lines.append("")
    lines.append(f"--- FAKTA KONTEKS DITOLAK ({len(rejected)} item | Owner Facts Ditolak: {len(rejected_owner)}) ---")
    if rejected:
        for r in rejected:
            c = r.candidate
            lines.append(
                f"  - [{c.source_type}] ({c.subject}) {c.fact_key}: {c.summary} "
                f"=> ALASAN: {r.reason_code} ({r.reason_detail})"
            )
    else:
        lines.append("  (tidak ada kandidat yang ditolak)")

    lines.append("")
    lines.append("--- FINAL CONTEXT YANG DITERIMA QWEN ---")
    lines.append(final_ctx)

    lines.append("")
    lines.append("--- RESPONS AKHIR ---")
    lines.append(final_resp)
    return "\n".join(lines)


class RetrievalDiagnosticsDialog(QDialog):
    """Local-only inspector for M5.7 Retrieval Precision & Context Filtering traces."""

    def __init__(
        self,
        memory_retriever: Optional[Any] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._retriever = memory_retriever
        self._traces: list[Any] = []

        self.setWindowTitle("CASSANDRA — Diagnostik Retrieval & Filter Konteks (Lokal)")
        self.setMinimumSize(860, 620)
        self.setStyleSheet(_DIAG_QSS)

        self._build_ui()
        self.refresh_traces()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel("Diagnostik Retrieval, Context Assembly & Filter Sensitif (Lokal)", self)
        title.setObjectName("titleLabel")
        header.addWidget(title, 1)

        refresh_btn = QPushButton("Muat Ulang Trace", self)
        refresh_btn.clicked.connect(self.refresh_traces)
        header.addWidget(refresh_btn)
        root.addLayout(header)

        hint = QLabel(
            "Menampilkan jejak retrieval lokal pada sesi ini (query, intent, subjek, kandidat, fakta terpilih/ditolak, "
            "keputusan filter sensitif, token sebelum/sesudah filter, dan respons akhir). Tidak dikirim ke cloud.",
            self,
        )
        hint.setObjectName("mutedHint")
        hint.setWordWrap(True)
        root.addWidget(hint)

        self._summary_lbl = QLabel("", self)
        self._summary_lbl.setObjectName("sectionTitle")
        root.addWidget(self._summary_lbl)

        self._trace_table = QTableWidget(0, 6, self)
        self._trace_table.setHorizontalHeaderLabels(
            ["Waktu (UTC)", "Query Asli", "Intent / Scope", "Subjek", "Terpilih / Ditolak", "Token (Sblm -> Ssdh)"]
        )
        self._trace_table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self._trace_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._trace_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._trace_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._trace_table.setMinimumHeight(180)
        self._trace_table.itemSelectionChanged.connect(self._on_trace_selected)
        root.addWidget(self._trace_table, 1)

        detail_lbl = QLabel("Detail Trace Terpilih", self)
        detail_lbl.setObjectName("sectionTitle")
        root.addWidget(detail_lbl)

        self._detail_view = QPlainTextEdit(self)
        self._detail_view.setReadOnly(True)
        self._detail_view.setMinimumHeight(230)
        root.addWidget(self._detail_view, 2)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        close_btn = QPushButton("Tutup", self)
        close_btn.clicked.connect(self.accept)
        bottom.addWidget(close_btn)
        root.addLayout(bottom)

    def refresh_traces(self) -> None:
        traces: list[Any] = []
        if self._retriever is not None and hasattr(self._retriever, "list_diagnostic_traces"):
            try:
                traces = list(self._retriever.list_diagnostic_traces(limit=30))
            except Exception:
                traces = []
        self._traces = traces
        self._trace_table.setRowCount(len(traces))

        if not traces:
            self._summary_lbl.setText("Belum ada trace retrieval pada sesi ini.")
            self._detail_view.setPlainText(
                "Kirim pesan di ruang percakapan untuk melihat jejak Candidate Retrieval, "
                "Context Assembly, dan Sensitive Memory Filtering secara lokal di sini."
            )
            return

        self._summary_lbl.setText(f"Menampilkan {len(traces)} trace retrieval lokal terbaru.")
        for row, trace in enumerate(traces):
            ts = str(getattr(trace, "timestamp_utc", ""))[:19].replace("T", " ")
            q = str(getattr(trace, "original_query", ""))
            intent_scope = f"{getattr(trace, 'detected_intent', '')} [{getattr(trace, 'query_scope', '')}]"
            subj = str(getattr(trace, "resolved_subject", ""))
            sel_cnt = len(getattr(trace, "selected_facts", ()) or ())
            rej_cnt = len(getattr(trace, "rejected_facts", ()) or ())
            tok_txt = f"{getattr(trace, 'tokens_before_filtering', 0)} -> {getattr(trace, 'tokens_after_filtering', 0)}"
            for col, text in enumerate((ts, q, intent_scope, subj, f"{sel_cnt} / {rej_cnt}", tok_txt)):
                item = QTableWidgetItem(text)
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._trace_table.setItem(row, col, item)

        self._trace_table.selectRow(0)
        self._on_trace_selected()

    def _on_trace_selected(self) -> None:
        rows = self._trace_table.selectionModel().selectedRows()
        if not rows:
            return
        idx = rows[0].row()
        if 0 <= idx < len(self._traces):
            self._detail_view.setPlainText(format_trace_detail_text(self._traces[idx]))
