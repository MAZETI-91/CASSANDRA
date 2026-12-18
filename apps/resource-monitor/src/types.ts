export interface SystemMemoryMetrics {
  ram_total_mb: number;
  ram_used_mb: number;
  ram_available_mb: number;
  ram_load_pct: number;
  commit_total_mb: number;
  commit_used_mb: number;
  commit_available_mb: number;
  commit_pct: number;
}

export interface GpuTelemetry {
  adapter_name: string;
  nvml_active: boolean;
  wddm_active: boolean;
  dedicated_vram_total_mb: number;
  dedicated_vram_used_mb: number;
  dedicated_vram_free_mb: number;
  dedicated_vram_pct: number;
  wddm_dedicated_committed_mb: number;
  wddm_dedicated_resident_mb: number;
  wddm_shared_committed_mb: number;
  wddm_shared_resident_mb: number;
  shared_gpu_limit_mb: number;
  gpu_util_pct: number | null;
  mem_util_pct: number | null;
  temperature_c: number | null;
}

export interface TrackedProcessRow {
  pid: number;
  parent_pid: number;
  name: string;
  role: string;
  label: string;
  category: "cassandra" | "monitor" | "ide" | "other_gpu";
  verified: boolean;
  exe_path: string;
  cpu_pct: number;
  working_set_mb: number;
  private_commit_mb: number;
  peak_ws_mb: number;
  gpu_vram_mb: number | null;
}

export interface CategoryTotals {
  cassandra_ram_ws_mb: number;
  cassandra_private_mb: number;
  cassandra_vram_mb: number;
  cassandra_cpu_pct: number;
  cassandra_ui_ws_mb: number;
  cassandra_core_ws_mb: number;
  llama_server_ws_mb: number;
  embedding_server_ws_mb: number;
  monitor_self_ws_mb: number;
  monitor_self_private_mb: number;
  monitor_self_cpu_pct: number;
  antigravity_ide_ws_mb: number;
  antigravity_ide_private_mb: number;
  antigravity_ide_procs: number;
}

export interface AlertItem {
  code: string;
  severity: "info" | "warning" | "critical";
  title: string;
  detail: string;
}

export interface RegistryEvent {
  ts_utc: string;
  type: string;
  detail: string;
}

export interface CassandraSessionView {
  registry_found: boolean;
  registry_path: string;
  session_id: string | null;
  launch_origin: string;
  parent_chain: string | null;
  active_model_id: string | null;
  active_model_name: string | null;
  residency_mode: string;
  vision_enabled: boolean;
  ram_before_load_mb: number | null;
  ram_after_load_mb: number | null;
  peak_vram_used_mb: number | null;
  rag_count: number;
  embedding_count: number;
  inference_count: number;
  events: RegistryEvent[];
}

export interface HistoryPoint {
  ts_unix: number;
  ts_label: string;
  ram_used_mb: number;
  ram_avail_mb: number;
  dedicated_vram_mb: number;
  shared_gpu_mb: number;
  cassandra_ws_mb: number;
  ide_ws_mb: number;
  cpu_pct: number;
  gpu_util_pct: number;
}

export interface TelemetrySnapshot {
  ts_utc: string;
  ts_unix: number;
  sample_interval_ms: number;
  system_cpu_pct: number;
  logical_cpus: number;
  memory: SystemMemoryMetrics;
  gpu: GpuTelemetry;
  totals: CategoryTotals;
  session: CassandraSessionView;
  processes: TrackedProcessRow[];
  alerts: AlertItem[];
  history_len: number;
}
