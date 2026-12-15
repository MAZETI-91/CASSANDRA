"""Dark-mode Model Monitoring & Model Switcher dialog for CASSANDRA (M4).

Displays every required metric separately (explicitly avoiding any composite
"model quality score"), supports 4 time-window filters, lets the user switch
between registered base/adapter models safely in the background, and exports
local metadata-only CSV/JSON monitoring reports.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from core.model_loader import ModelLoader, SwitchResult, measure_memory_snapshot
from core.model_monitor import ModelMonitor, MonitoringSummary, TimeFilter
from core.model_profiles import (
    ModelProfile,
    ModelProfileCatalog,
    check_profile_artifacts,
    evaluate_profile_preflight,
)
from core.model_registry import ModelRegistry, resolve_adapter_availability

logger = logging.getLogger(__name__)

_MONITOR_QSS = """
QDialog {
    background-color: #0B1120;
    color: #E2E8F0;
}
QLabel {
    color: #E2E8F0;
    font-size: 12px;
}
QLabel#titleLabel {
    color: #F8FAFC;
    font-size: 15px;
    font-weight: 700;
}
QLabel#sectionTitle {
    color: #7DD3FC;
    font-size: 12px;
    font-weight: 600;
}
QLabel#mutedHint {
    color: #94A3B8;
    font-size: 11px;
}
QLabel#metricValue {
    color: #F8FAFC;
    font-size: 14px;
    font-weight: 700;
}
QLabel#metricCaption {
    color: #94A3B8;
    font-size: 10.5px;
}
QFrame#card {
    background-color: rgba(15, 23, 42, 0.88);
    border: 1px solid rgba(71, 85, 105, 0.42);
    border-radius: 10px;
}
QFrame#noticeBox {
    background-color: rgba(30, 41, 59, 0.65);
    border: 1px solid rgba(56, 189, 248, 0.25);
    border-radius: 8px;
}
QFrame#alertBanner {
    background-color: rgba(120, 53, 15, 0.42);
    border: 1px solid rgba(251, 191, 36, 0.48);
    border-radius: 8px;
}
QLabel#alertText {
    color: #FDE68A;
    font-size: 11px;
}
QComboBox, QListWidget, QTableWidget {
    background-color: #0F172A;
    color: #F1F5F9;
    border: 1px solid rgba(71, 85, 105, 0.50);
    border-radius: 8px;
    font-size: 11.5px;
}
QHeaderView::section {
    background-color: #1E293B;
    color: #CBD5E1;
    border: none;
    padding: 5px 6px;
    font-size: 11px;
    font-weight: 600;
}
QPushButton {
    background-color: rgba(30, 41, 59, 0.85);
    color: #E2E8F0;
    border: 1px solid rgba(100, 116, 139, 0.45);
    border-radius: 8px;
    padding: 6px 11px;
    font-size: 11.5px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: rgba(51, 65, 85, 0.90);
}
QPushButton#primaryButton {
    background-color: rgba(14, 165, 233, 0.28);
    color: #E0F2FE;
    border: 1px solid rgba(56, 189, 248, 0.50);
    font-weight: 600;
}
QPushButton#primaryButton:hover {
    background-color: rgba(14, 165, 233, 0.45);
}
QPushButton:disabled {
    color: #64748B;
    background-color: rgba(30, 41, 59, 0.40);
}
"""

_TIME_FILTER_OPTIONS: tuple[tuple[str, TimeFilter], ...] = (
    ("Last 24 hours", TimeFilter.LAST_24H),
    ("Last 7 days", TimeFilter.LAST_7D),
    ("Last 30 days", TimeFilter.LAST_30D),
    ("All time", TimeFilter.ALL_TIME),
)


def _fmt_num(val: Optional[float], suffix: str = "", digits: int = 1) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}{suffix}"


class ModelMonitoringDialog(QDialog):
    """Local Alpha Model Monitoring dashboard, switcher, and metadata exporter."""

    def __init__(
        self,
        monitor: ModelMonitor,
        registry: ModelRegistry,
        model_loader: ModelLoader,
        *,
        engine: Optional[Any] = None,
        profile_catalog: Optional[ModelProfileCatalog] = None,
        on_switch_requested: Optional[Callable[[str], None]] = None,
        on_unload_requested: Optional[Callable[[], None]] = None,
        on_remember_selection_changed: Optional[Callable[[bool, Optional[str]], None]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._monitor = monitor
        self._registry = registry
        self._model_loader = model_loader
        self._engine = engine
        self._profile_catalog = profile_catalog or (
            getattr(engine, "profile_catalog", None) if engine is not None else None
        )
        self._on_switch_requested = on_switch_requested
        self._on_unload_requested = on_unload_requested
        self._on_remember_selection_changed = on_remember_selection_changed
        self._last_summary: Optional[MonitoringSummary] = None
        self._last_memory_snapshot: Optional[Any] = None

        self.setWindowTitle("CASSANDRA — Model Monitoring & Model Switcher")
        self.setMinimumSize(800, 680)
        self.setStyleSheet(_MONITOR_QSS)

        self._build_ui()
        self.refresh_dashboard()

    @property
    def last_summary(self) -> Optional[MonitoringSummary]:
        return self._last_summary

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 14, 16, 14)
        root.setSpacing(10)

        # Header + time filter
        header_row = QHBoxLayout()
        title = QLabel("Model Monitoring (Lokal · Metadata Only)", self)
        title.setObjectName("titleLabel")
        header_row.addWidget(title, 1)

        filter_lbl = QLabel("Rentang waktu:", self)
        filter_lbl.setObjectName("mutedHint")
        header_row.addWidget(filter_lbl)

        self._filter_combo = QComboBox(self)
        for label, tf in _TIME_FILTER_OPTIONS:
            self._filter_combo.addItem(label, tf.value)
        self._filter_combo.setCurrentIndex(3)  # All time default
        self._filter_combo.currentIndexChanged.connect(lambda _: self.refresh_dashboard())
        header_row.addWidget(self._filter_combo)

        self._refresh_btn = QPushButton("Muat Ulang", self)
        self._refresh_btn.clicked.connect(self.refresh_dashboard)
        header_row.addWidget(self._refresh_btn)
        root.addLayout(header_row)

        # Notification / switch alert banner (hidden until needed)
        self._alert_frame = QFrame(self)
        self._alert_frame.setObjectName("alertBanner")
        self._alert_frame.setVisible(False)
        alert_layout = QHBoxLayout(self._alert_frame)
        alert_layout.setContentsMargins(10, 7, 10, 7)
        self._alert_label = QLabel("", self._alert_frame)
        self._alert_label.setObjectName("alertText")
        self._alert_label.setWordWrap(True)
        alert_layout.addWidget(self._alert_label, 1)
        root.addWidget(self._alert_frame)

        # Active model & switcher card
        model_card = QFrame(self)
        model_card.setObjectName("card")
        mc_layout = QVBoxLayout(model_card)
        mc_layout.setContentsMargins(12, 10, 12, 10)
        mc_layout.setSpacing(7)

        mc_title = QLabel("Model Aktif & Runtime Lokal (Single-Model VRAM Guard)", model_card)
        mc_title.setObjectName("sectionTitle")
        mc_layout.addWidget(mc_title)

        self._status_badge_label = QLabel("", model_card)
        self._status_badge_label.setObjectName("sectionTitle")
        self._status_badge_label.setWordWrap(True)
        mc_layout.addWidget(self._status_badge_label)

        self._active_model_label = QLabel("", model_card)
        self._active_model_label.setWordWrap(True)
        mc_layout.addWidget(self._active_model_label)

        self._loader_status_label = QLabel("", model_card)
        self._loader_status_label.setObjectName("mutedHint")
        self._loader_status_label.setWordWrap(True)
        mc_layout.addWidget(self._loader_status_label)

        switch_row = QHBoxLayout()
        self._model_selector = QComboBox(model_card)
        self._model_selector.currentIndexChanged.connect(lambda _: self._update_selected_profile_hint())
        switch_row.addWidget(self._model_selector, 1)

        self._switch_btn = QPushButton("Ganti & Muat Model", model_card)
        self._switch_btn.setObjectName("primaryButton")
        self._switch_btn.clicked.connect(self._on_click_switch)
        switch_row.addWidget(self._switch_btn)

        self._unload_btn = QPushButton("Lepas Model (Bebaskan VRAM)", model_card)
        self._unload_btn.clicked.connect(self._on_click_unload)
        switch_row.addWidget(self._unload_btn)
        mc_layout.addLayout(switch_row)

        self._selected_profile_hint = QLabel("", model_card)
        self._selected_profile_hint.setObjectName("mutedHint")
        self._selected_profile_hint.setWordWrap(True)
        self._selected_profile_hint.setVisible(False)
        mc_layout.addWidget(self._selected_profile_hint)

        self._experimental_warn_frame = QFrame(model_card)
        self._experimental_warn_frame.setObjectName("alertBanner")
        self._experimental_warn_frame.setVisible(False)
        exp_warn_layout = QHBoxLayout(self._experimental_warn_frame)
        exp_warn_layout.setContentsMargins(9, 6, 9, 6)
        self._experimental_warn_label = QLabel("", self._experimental_warn_frame)
        self._experimental_warn_label.setObjectName("alertText")
        self._experimental_warn_label.setWordWrap(True)
        exp_warn_layout.addWidget(self._experimental_warn_label, 1)
        mc_layout.addWidget(self._experimental_warn_frame)

        self._remember_model_cb = QCheckBox(
            "Ingat pilihan model non-default saat aplikasi dibuka ulang "
            "(default: Gemma 4 E4B Full-VRAM Text setiap peluncuran baru, fallback Qwen3.5-4B)",
            model_card,
        )
        self._remember_model_cb.setVisible(self._profile_catalog is not None)
        self._remember_model_cb.toggled.connect(self._on_remember_toggled)
        mc_layout.addWidget(self._remember_model_cb)

        root.addWidget(model_card)

        # Separate metrics grid (NO composite quality score!)
        metrics_grid = QGridLayout()
        metrics_grid.setSpacing(8)

        self._lbl_total_inf = self._add_metric_card(
            metrics_grid, 0, 0, "Total Inference"
        )
        self._lbl_success_err = self._add_metric_card(
            metrics_grid, 0, 1, "Sukses / Error"
        )
        self._lbl_avg_lat = self._add_metric_card(
            metrics_grid, 0, 2, "Rata-rata Latensi"
        )
        self._lbl_avg_tps = self._add_metric_card(
            metrics_grid, 0, 3, "Rata-rata Token/dtk"
        )

        self._lbl_vram = self._add_metric_card(
            metrics_grid, 1, 0, "GPU VRAM (Alokasi / Bebas)"
        )
        self._lbl_ram = self._add_metric_card(
            metrics_grid, 1, 1, "RAM Sistem Tersedia"
        )
        self._lbl_fb_counts = self._add_metric_card(
            metrics_grid, 1, 2, "Feedback Eksplisit (+ / -)"
        )
        self._lbl_fb_pct = self._add_metric_card(
            metrics_grid, 1, 3, "% Feedback Positif (Eksplisit)"
        )

        root.addLayout(metrics_grid)

        # Explicit transparency note
        note_box = QFrame(self)
        note_box.setObjectName("noticeBox")
        note_layout = QVBoxLayout(note_box)
        note_layout.setContentsMargins(10, 6, 10, 6)
        self._fb_note_label = QLabel("", note_box)
        self._fb_note_label.setObjectName("mutedHint")
        self._fb_note_label.setWordWrap(True)
        note_layout.addWidget(self._fb_note_label)
        root.addWidget(note_box)

        # Recent inference activity table (metadata only)
        recent_lbl = QLabel("Aktivitas Inference Terakhir (Metadata Saja)", self)
        recent_lbl.setObjectName("sectionTitle")
        root.addWidget(recent_lbl)

        self._recent_table = QTableWidget(0, 7, self)
        self._recent_table.setHorizontalHeaderLabels(
            ["Waktu (UTC)", "Request ID", "Model", "Status", "Latensi", "Tok/dtk", "Device / Error"]
        )
        self._recent_table.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeMode.Stretch
        )
        self._recent_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._recent_table.setMinimumHeight(130)
        root.addWidget(self._recent_table, 1)

        # Model usage & switch history
        hist_lbl = QLabel("Riwayat Model yang Pernah Digunakan & Perpindahan Model", self)
        hist_lbl.setObjectName("sectionTitle")
        root.addWidget(hist_lbl)

        self._history_list = QListWidget(self)
        self._history_list.setMaximumHeight(110)
        root.addWidget(self._history_list)

        # Local export controls
        export_row = QHBoxLayout()
        self._btn_export_inf = QPushButton("Ekspor Inference CSV", self)
        self._btn_export_inf.clicked.connect(self._on_export_inference_csv)
        export_row.addWidget(self._btn_export_inf)

        self._btn_export_reg = QPushButton("Ekspor Model Registry JSON", self)
        self._btn_export_reg.clicked.connect(self._on_export_registry_json)
        export_row.addWidget(self._btn_export_reg)

        self._btn_export_fb = QPushButton("Ekspor Feedback Summary CSV", self)
        self._btn_export_fb.clicked.connect(self._on_export_feedback_csv)
        export_row.addWidget(self._btn_export_fb)

        self._btn_retrieval_diag = QPushButton("Diagnostik Retrieval (M5.7)", self)
        self._btn_retrieval_diag.clicked.connect(self.open_retrieval_diagnostics)
        export_row.addWidget(self._btn_retrieval_diag)

        export_row.addStretch(1)

        close_btn = QPushButton("Tutup", self)
        close_btn.clicked.connect(self.accept)
        export_row.addWidget(close_btn)
        root.addLayout(export_row)

        self._export_status_label = QLabel(
            "Ekspor monitoring hanya berisi metadata lokal (tanpa isi jurnal/chat) dan tidak diunggah otomatis.",
            self,
        )
        self._export_status_label.setObjectName("mutedHint")
        self._export_status_label.setWordWrap(True)
        self._export_status_label.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        root.addWidget(self._export_status_label)

    def _add_metric_card(
        self,
        grid: QGridLayout,
        row: int,
        col: int,
        caption: str,
    ) -> QLabel:
        card = QFrame(self)
        card.setObjectName("card")
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(10, 8, 10, 8)
        vbox.setSpacing(3)

        cap_lbl = QLabel(caption, card)
        cap_lbl.setObjectName("metricCaption")
        vbox.addWidget(cap_lbl)

        val_lbl = QLabel("—", card)
        val_lbl.setObjectName("metricValue")
        val_lbl.setWordWrap(True)
        vbox.addWidget(val_lbl)

        grid.addWidget(card, row, col)
        return val_lbl

    def current_time_filter(self) -> TimeFilter:
        raw = str(self._filter_combo.currentData() or TimeFilter.ALL_TIME.value)
        return TimeFilter(raw)

    def show_notification(self, message: str) -> None:
        cleaned = (message or "").strip()
        self._alert_label.setText(cleaned)
        self._alert_frame.setVisible(bool(cleaned))

    def set_switch_busy(self, busy: bool, status_text: str = "") -> None:
        self._switch_btn.setEnabled(not busy)
        self._unload_btn.setEnabled(not busy)
        self._model_selector.setEnabled(not busy)
        if hasattr(self, "_remember_model_cb"):
            self._remember_model_cb.setEnabled(not busy)
        if status_text:
            self.show_notification(status_text)

    def handle_switch_completed(self, result: SwitchResult) -> None:
        self.set_switch_busy(False)
        if result.success:
            tel = result.telemetry or {}
            lat = tel.get("switch_latency_ms")
            lat_suffix = f" ({lat / 1000.0:.2f} dtk)" if isinstance(lat, (int, float)) else ""
            self.show_notification(f"{result.message}{lat_suffix}")
        else:
            detail = f"{result.message}\nAlasan: {result.error}" if result.error else result.message
            self.show_notification(detail)
        self.refresh_dashboard()

    def _active_profile_from_runtime(self) -> Optional[ModelProfile]:
        if self._engine is not None and getattr(self._engine, "active_profile", None) is not None:
            return self._engine.active_profile
        if self._profile_catalog is not None:
            active_id = (
                getattr(self._engine, "active_model_id", None)
                if self._engine is not None
                else None
            )
            if active_id:
                prof = self._profile_catalog.get_profile(active_id)
                if prof is not None:
                    return prof
            return self._profile_catalog.production_profile
        return None

    def _on_remember_toggled(self, checked: bool) -> None:
        if self._profile_catalog is None:
            return
        active_prof = self._active_profile_from_runtime()
        active_id = active_prof.model_id if active_prof is not None else None
        if self._on_remember_selection_changed is not None:
            self._on_remember_selection_changed(bool(checked), active_id)
        else:
            self._profile_catalog.save_remembered_selection(
                remember=bool(checked), model_id=active_id
            )

    def _update_selected_profile_hint(self) -> None:
        if self._profile_catalog is None:
            self._selected_profile_hint.setVisible(False)
            self._experimental_warn_frame.setVisible(False)
            return
        selected_id = str(self._model_selector.currentData() or "").strip()
        prof = self._profile_catalog.get_profile(selected_id)
        if prof is None:
            self._selected_profile_hint.setVisible(False)
            self._experimental_warn_frame.setVisible(False)
            return

        avail, art_note = check_profile_artifacts(prof, project_root=self._profile_catalog.project_root)
        prov_lbl = " (provisional)" if prof.preflight_provisional else ""
        vision_lbl = (
            "Vision AKTIF (mmproj dimuat · audio tidak diaktifkan)"
            if prof.supports_vision
            else "Vision TIDAK AKTIF (Text-Only · tanpa mmproj)"
        )
        lazy_lbl = f" · --lazy-mode {prof.lazy_mode}" if prof.lazy_mode else ""
        preflight_note = ""
        if self._last_memory_snapshot is not None:
            pf = evaluate_profile_preflight(prof, self._last_memory_snapshot)
            ram_cur = f"{pf.ram_available_mb:.0f} MiB" if pf.ram_available_mb is not None else "—"
            vram_cur = f"{pf.vram_free_mb:.0f} MiB" if pf.vram_free_mb is not None else "—"
            pf_state = "SIAP" if pf.ok else "MEMORI SAAT INI DI BAWAH AMBANG (cek ulang setelah model aktif dilepas)"
            preflight_note = f"\nPreflight saat ini: RAM bebas {ram_cur}, VRAM bebas {vram_cur} -> {pf_state}"

        self._selected_profile_hint.setText(
            f"Profil dipilih: {prof.display_name} · ctx={prof.context_length}, ngl={prof.n_gpu_layers}{lazy_lbl}\n"
            f"Artefak: {art_note} · {vision_lbl}\n"
            f"Ambang preflight: RAM >= {prof.min_free_ram_mb:.0f} MiB{prov_lbl}, "
            f"VRAM >= {prof.min_free_vram_mb:.0f} MiB{prov_lbl}{preflight_note}"
        )
        self._selected_profile_hint.setVisible(True)

        active_prof = self._active_profile_from_runtime()
        warn_text = prof.experimental_warning or (
            active_prof.experimental_warning if active_prof is not None and active_prof.is_experimental else ""
        )
        if warn_text:
            self._experimental_warn_label.setText(warn_text)
            self._experimental_warn_frame.setVisible(True)
        else:
            self._experimental_warn_frame.setVisible(False)

    def refresh_dashboard(self) -> None:
        tf = self.current_time_filter()
        loader_status = (
            self._engine.runtime_status_summary()
            if self._engine is not None and hasattr(self._engine, "runtime_status_summary")
            else self._model_loader.status_summary()
        )
        active_profile = self._active_profile_from_runtime()
        if active_profile is not None:
            active_model = active_profile.to_model_version(active_status=True)
        else:
            active_model = self._registry.get_active_model()

        injected_torch = getattr(self._model_loader, "_injected_torch", None)
        if (
            injected_torch is None
            and active_model is not None
            and active_model.runtime_backend == "llama.cpp"
        ):
            from core.backends.llama_cpp_backend import measure_llama_memory_snapshot

            snap = measure_llama_memory_snapshot()
        else:
            snap = measure_memory_snapshot(
                torch_module=injected_torch,
                allow_import=False,
            )
        self._last_memory_snapshot = snap
        summary = self._monitor.get_dashboard_metrics(
            time_filter=tf,
            active_model=active_model,
            loader_state=str(loader_status.get("state", "unloaded")),
            loader_last_error=loader_status.get("last_error"),
            memory_snapshot=snap,
        )
        self._last_summary = summary

        # Active runtime badge (e.g. GEMMA 4 E4B | EXPERIMENTAL | TEXT MODE | ONLINE)
        badge_text = str(loader_status.get("status_badge") or "").strip()
        if not badge_text and active_profile is not None:
            badge_text = active_profile.format_status_badge(
                online=bool(loader_status.get("is_loaded", False)),
                vision_active=bool(loader_status.get("vision_enabled", False)),
            )
        self._status_badge_label.setText(badge_text)
        self._status_badge_label.setVisible(bool(badge_text))

        # 1 & 2. Active model & live backend/server status
        if summary.active_model is not None:
            m = summary.active_model
            backend_name = (m.runtime_backend or "transformers").strip()
            if backend_name == "llama.cpp":
                sha_short = (
                    f"SHA-256: {m.model_sha256[:12]}..."
                    if m.model_sha256
                    else "SHA-256: belum dihitung"
                )
                quant_info = m.quantization or "GGUF"
                ctx_info = f"ctx={m.context_length}" if m.context_length else "ctx=4096"
                extra_info = f"Runtime: llama.cpp ({quant_info}, {ctx_info}, {sha_short})"
                if m.model_sha256:
                    self._active_model_label.setToolTip(f"SHA-256 lengkap: {m.model_sha256}")
            elif m.adapter_path and m.adapter_sha256:
                extra_info = f"Adapter: {m.adapter_path} (SHA-256: {m.adapter_sha256[:12]}...)"
            elif m.adapter_path:
                extra_info = f"Adapter: {m.adapter_path} (file lokal belum tersedia)"
            else:
                extra_info = f"Runtime: {backend_name} · Base model tanpa adapter LoRA"
            self._active_model_label.setText(
                f"{m.display_name}  [{m.model_id}]  ·  Stage: {m.training_stage} ({m.status})\n"
                f"Base: {m.base_model}  ·  {extra_info}"
            )
        else:
            self._active_model_label.setText("Belum ada model aktif terdaftar.")

        server_detail = ""
        srv_info = loader_status.get("server")
        if isinstance(srv_info, dict):
            srv_state = "RUNNING" if srv_info.get("running") else "STOPPED"
            ngl = srv_info.get("offloaded_layers")
            tot_l = srv_info.get("total_layers")
            ngl_str = f" · GPU layers {ngl}/{tot_l}" if ngl is not None else ""
            ver_str = (
                f" · {srv_info['runtime_version']}"
                if srv_info.get("runtime_version")
                else ""
            )
            vis_str = " · Vision: ON" if srv_info.get("vision_enabled") else " · Vision: OFF"
            server_detail = (
                f"  ·  llama-server: {srv_state} "
                f"({srv_info.get('endpoint', '')}{ngl_str}{vis_str}{ver_str})"
            )

        rt_warn = loader_status.get("runtime_memory_warning")
        if rt_warn and not self._alert_frame.isVisible():
            self.show_notification(str(rt_warn))

        err_suffix = (
            f" · Error terakhir: {summary.loader_last_error}"
            if summary.loader_last_error
            else ""
        )
        self._loader_status_label.setText(
            f"Status loader: {summary.loader_state.upper()}{server_detail}  ·  "
            f"Privacy mode: {'AKTIF (metadata-only)' if summary.privacy_mode else 'NONAKTIF'}"
            f"{err_suffix}"
        )

        # Populate model selector dropdown (ProfileCatalog when available; legacy ModelRegistry otherwise)
        self._model_selector.blockSignals(True)
        prev_selected = self._model_selector.currentData()
        self._model_selector.clear()
        if self._profile_catalog is not None:
            profiles = self._profile_catalog.list_profiles()
            active_runtime_id = (
                active_profile.model_id
                if active_profile is not None
                else (active_model.model_id if active_model is not None else "")
            )
            selected_idx = 0
            for idx, prof in enumerate(profiles):
                avail, avail_note = check_profile_artifacts(
                    prof, project_root=self._profile_catalog.project_root
                )
                is_cur = prof.model_id == active_runtime_id
                marker = "[AKTIF] " if is_cur else ""
                avail_tag = "" if avail else " (file belum siap)"
                self._model_selector.addItem(
                    f"{marker}{prof.display_name} — {prof.model_id}{avail_tag}",
                    prof.model_id,
                )
                self._model_selector.setItemData(
                    idx, f"{avail_note}\n{prof.notes}", Qt.ItemDataRole.ToolTipRole
                )
                if prev_selected and prof.model_id == prev_selected:
                    selected_idx = idx
                elif not prev_selected and is_cur:
                    selected_idx = idx
            if self._model_selector.count() > 0:
                self._model_selector.setCurrentIndex(selected_idx)
            self._model_selector.blockSignals(False)
            self._switch_btn.setText("Ganti & Muat Model")

            rem_flag, _rem_id = self._profile_catalog.read_remembered_selection()
            self._remember_model_cb.blockSignals(True)
            self._remember_model_cb.setChecked(rem_flag)
            self._remember_model_cb.setVisible(True)
            self._remember_model_cb.blockSignals(False)
            self._update_selected_profile_hint()
        else:
            models = self._registry.list_models()
            selected_idx = 0
            for idx, mv in enumerate(models):
                avail, avail_note = resolve_adapter_availability(
                    mv, project_root=self._registry.project_root
                )
                marker = "[PRODUKSI · AKTIF] " if (mv.active_status and len(models) == 1) else ("[AKTIF] " if mv.active_status else "")
                backend_tag = f" [{mv.runtime_backend}]" if mv.runtime_backend == "llama.cpp" else ""
                if avail:
                    avail_tag = ""
                elif mv.runtime_backend == "llama.cpp":
                    avail_tag = " (GGUF belum ada)"
                else:
                    avail_tag = " (adapter belum ada)"
                self._model_selector.addItem(
                    f"{marker}{mv.display_name}{backend_tag} — {mv.model_id}{avail_tag}",
                    mv.model_id,
                )
                self._model_selector.setItemData(
                    idx, f"{avail_note}\n{mv.notes}", Qt.ItemDataRole.ToolTipRole
                )
                if prev_selected and mv.model_id == prev_selected:
                    selected_idx = idx
                elif not prev_selected and mv.active_status:
                    selected_idx = idx
            if self._model_selector.count() > 0:
                self._model_selector.setCurrentIndex(selected_idx)
            self._model_selector.blockSignals(False)
            self._switch_btn.setText(
                "Muat Model Aktif" if len(models) <= 1 else "Ganti & Muat Model"
            )
            self._remember_model_cb.setVisible(False)
            self._selected_profile_hint.setVisible(False)
            self._experimental_warn_frame.setVisible(False)

        # 3-6. Inference metrics (separate)
        self._lbl_total_inf.setText(str(summary.total_inferences))
        self._lbl_success_err.setText(
            f"{summary.successful_inferences} sukses / {summary.error_count} error"
        )
        self._lbl_avg_lat.setText(_fmt_num(summary.avg_latency_ms, " ms", digits=0))
        self._lbl_avg_tps.setText(_fmt_num(summary.avg_tokens_per_second, " tok/s", digits=1))

        # 7 & 8. Hardware VRAM & RAM
        if summary.cuda_available:
            self._lbl_vram.setText(
                f"{_fmt_num(summary.vram_allocated_mb, '', 0)} / "
                f"{_fmt_num(summary.vram_free_mb, ' MiB', 0)}"
            )
        else:
            self._lbl_vram.setText("CUDA tidak tersedia")

        if summary.ram_available_mb is not None and summary.ram_total_mb is not None:
            self._lbl_ram.setText(
                f"{summary.ram_available_mb / 1024.0:.2f} / "
                f"{summary.ram_total_mb / 1024.0:.2f} GB"
            )
        else:
            self._lbl_ram.setText("Tidak tersedia")

        # 9 & 10. Explicit feedback metrics with explicit denominator
        self._lbl_fb_counts.setText(
            f"+{summary.positive_feedback_count} / -{summary.negative_feedback_count}"
        )
        if summary.positive_feedback_pct is not None:
            self._lbl_fb_pct.setText(
                f"{summary.positive_feedback_pct:.1f}% "
                f"({summary.positive_feedback_count}/{summary.total_explicit_feedback_count})"
            )
        else:
            self._lbl_fb_pct.setText("Belum ada (0/0)")

        self._fb_note_label.setText(
            f"{summary.positive_feedback_note} "
            "CASSANDRA adalah pendamping refleksi non-klinis dan bukan layanan diagnosis atau terapi medis."
        )

        # 11. Recent inference table
        self._recent_table.setRowCount(0)
        if not summary.recent_inferences:
            self._recent_table.setRowCount(1)
            empty_item = QTableWidgetItem("Belum ada riwayat inference pada rentang waktu ini.")
            self._recent_table.setItem(0, 0, empty_item)
            self._recent_table.setSpan(0, 0, 1, 7)
        else:
            self._recent_table.setRowCount(len(summary.recent_inferences))
            for r_idx, rec in enumerate(summary.recent_inferences):
                self._recent_table.setItem(r_idx, 0, QTableWidgetItem(rec.timestamp[:19]))
                self._recent_table.setItem(r_idx, 1, QTableWidgetItem(rec.request_id[:8]))
                self._recent_table.setItem(r_idx, 2, QTableWidgetItem(rec.model_id))
                self._recent_table.setItem(r_idx, 3, QTableWidgetItem(rec.inference_status))
                self._recent_table.setItem(
                    r_idx, 4, QTableWidgetItem(f"{rec.latency_ms:.0f} ms")
                )
                self._recent_table.setItem(
                    r_idx,
                    5,
                    QTableWidgetItem(
                        f"{rec.tokens_per_second:.1f}"
                        if rec.tokens_per_second is not None
                        else "—"
                    ),
                )
                dev_err = (
                    f"{rec.runtime_backend} · {rec.device} ({rec.error_type})"
                    if rec.error_type
                    else f"{rec.runtime_backend} · {rec.device}"
                )
                self._recent_table.setItem(r_idx, 6, QTableWidgetItem(dev_err))

        # 12. Model usage & switch history
        self._history_list.clear()
        if not summary.model_usage_history and not summary.recent_switch_events:
            self._history_list.addItem(
                QListWidgetItem("Belum ada riwayat penggunaan atau perpindahan model.")
            )
        else:
            for u in summary.model_usage_history:
                lat_str = _fmt_num(u.avg_latency_ms, " ms", 0)
                self._history_list.addItem(
                    QListWidgetItem(
                        f"[DIPAKAI] {u.display_name} ({u.model_id}) · "
                        f"total={u.total_inferences}, sukses={u.success_count}, "
                        f"error={u.error_count}, avg_lat={lat_str}, terakhir={(u.last_used_timestamp or '—')[:19]}"
                    )
                )
            for ev in summary.recent_switch_events[:8]:
                self._history_list.addItem(
                    QListWidgetItem(
                        f"[SWITCH:{ev.status.upper()}] {ev.timestamp[:19]} · "
                        f"{ev.from_model_id or 'none'} -> {ev.to_model_id} · {ev.reason}"
                    )
                )

    def _on_click_switch(self) -> None:
        target_id = str(self._model_selector.currentData() or "").strip()
        if not target_id:
            return
        if self._on_switch_requested is not None:
            self.set_switch_busy(
                True, f"Sedang melepas model lama dan memuat '{target_id}'..."
            )
            self._on_switch_requested(target_id)
        else:
            self.show_notification("Controller penggantian model belum terhubung.")

    def _on_click_unload(self) -> None:
        if self._on_unload_requested is not None:
            self._on_unload_requested()
            self.show_notification("Permintaan melepas model (VRAM) telah dikirim.")
        else:
            self._model_loader.unload()
            self.refresh_dashboard()

    def open_retrieval_diagnostics(self) -> None:
        """Open the local-only M5.7 Retrieval Precision & Context Filtering inspector."""
        from desktop.ui.retrieval_diagnostics_dialog import RetrievalDiagnosticsDialog

        retriever = getattr(self._engine, "memory_retriever", None) if self._engine is not None else None
        dlg = RetrievalDiagnosticsDialog(memory_retriever=retriever, parent=self)
        dlg.exec()

    def _on_export_inference_csv(self) -> None:
        path = self._monitor.export_inference_metrics_csv(
            time_filter=self.current_time_filter()
        )
        self._export_status_label.setText(
            f"Inference metrics CSV diekspor (metadata saja, lokal): {path}"
        )

    def _on_export_registry_json(self) -> None:
        path = self._monitor.export_model_registry_json()
        self._export_status_label.setText(
            f"Model registry JSON diekspor (lokal): {path}"
        )

    def _on_export_feedback_csv(self) -> None:
        path = self._monitor.export_feedback_summary_csv(
            time_filter=self.current_time_filter()
        )
        self._export_status_label.setText(
            f"Feedback summary CSV diekspor (metadata saja, lokal): {path}"
        )
