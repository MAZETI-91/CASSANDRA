import { useCallback, useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { save } from "@tauri-apps/plugin-dialog";
import {
  Activity,
  AlertTriangle,
  Cpu,
  Download,
  HardDrive,
  Layers,
  Moon,
  ShieldCheck,
  Sun,
  TerminalSquare,
} from "lucide-react";
import { LiveChart } from "./components/LiveChart";
import type { HistoryPoint, TelemetrySnapshot } from "./types";

export default function App() {
  const [theme, setTheme] = useState<"dark" | "light">(() =>
    localStorage.getItem("crm_theme") === "light" ? "light" : "dark",
  );
  const [snap, setSnap] = useState<TelemetrySnapshot | null>(null);
  const [history, setHistory] = useState<HistoryPoint[]>([]);
  const [windowSecs, setWindowSecs] = useState<60 | 300 | 1800>(60);
  const [intervalMs, setIntervalMs] = useState<number>(1000);
  const [exportMsg, setExportMsg] = useState<string | null>(null);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") root.classList.add("dark");
    else root.classList.remove("dark");
    localStorage.setItem("crm_theme", theme);
  }, [theme]);

  const poll = useCallback(async () => {
    try {
      const [s, h] = await Promise.all([
        invoke<TelemetrySnapshot>("get_snapshot"),
        invoke<HistoryPoint[]>("get_history", { windowSecs }),
      ]);
      setSnap(s);
      setHistory(h);
    } catch {
      /* retry on next tick */
    }
  }, [windowSecs]);

  useEffect(() => {
    poll();
    const timer = window.setInterval(poll, Math.max(500, intervalMs));
    return () => window.clearInterval(timer);
  }, [poll, intervalMs]);

  const handleIntervalChange = async (ms: number) => {
    setIntervalMs(ms);
    await invoke<number>("set_sampling_interval", { intervalMs: ms });
  };

  const handleExport = async (format: "csv" | "json") => {
    const filePath = await save({
      title: `Ekspor Telemetri (${format.toUpperCase()})`,
      defaultPath: `cassandra_telemetry.${format}`,
      filters: [{ name: format.toUpperCase(), extensions: [format] }],
    });
    if (!filePath) return;
    const rows = await invoke<number>("export_telemetry", { format, filePath });
    setExportMsg(`Berhasil mengekspor ${rows} sampel ke ${filePath}`);
  };

  const mem = snap?.memory;
  const gpu = snap?.gpu;
  const totals = snap?.totals;
  const sess = snap?.session;

  const originBadge =
    sess?.launch_origin === "standalone_windows"
      ? { text: "Standalone Windows", cls: "bg-emerald-500/15 text-emerald-500" }
      : sess?.launch_origin === "antigravity_terminal"
        ? { text: "Antigravity Terminal", cls: "bg-amber-500/15 text-amber-500" }
        : sess?.launch_origin === "not_running"
          ? { text: "CASSANDRA Offline", cls: "bg-slate-500/15 text-slate-400" }
          : { text: sess?.launch_origin ?? "Unknown", cls: "bg-sky-500/15 text-sky-400" };

  return (
    <div className="min-h-screen bg-slate-50 dark:bg-slate-950 text-slate-900 dark:text-slate-100 p-4 md:p-5 space-y-4">
      {/* Top Bar */}
      <header className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/80 px-4 py-3">
        <div className="flex items-center gap-3">
          <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-gradient-to-br from-emerald-500 to-teal-400 text-white shadow">
            <Activity className="h-5 w-5" />
          </div>
          <div>
            <h1 className="text-sm font-bold tracking-wide text-slate-900 dark:text-white">
              CASSANDRA Resource Monitor
            </h1>
            <p className="text-[11px] text-slate-500 dark:text-slate-400">
              Native Win32 + WDDM D3DKMT + Dynamic NVML · Non-Destructive Telemetry
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2 text-xs">
          {/* Chart window */}
          <div className="flex items-center rounded-lg border border-slate-200 dark:border-slate-800 p-0.5 bg-slate-100 dark:bg-slate-950">
            {(
              [
                [60, "60s"],
                [300, "5m"],
                [1800, "30m"],
              ] as const
            ).map(([sec, label]) => (
              <button
                key={sec}
                onClick={() => setWindowSecs(sec)}
                className={`rounded-md px-2.5 py-1 text-[11px] font-medium transition ${
                  windowSecs === sec
                    ? "bg-emerald-600 text-white"
                    : "text-slate-500 hover:text-slate-900 dark:hover:text-slate-100"
                }`}
              >
                {label}
              </button>
            ))}
          </div>

          {/* Sampling interval */}
          <select
            value={intervalMs}
            onChange={(e) => handleIntervalChange(Number(e.target.value))}
            className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-[11px]"
            title="Interval sampling"
          >
            <option value={500}>500 ms</option>
            <option value={1000}>1 detik</option>
            <option value={2000}>2 detik</option>
            <option value={5000}>5 detik</option>
          </select>

          <button
            onClick={() => handleExport("csv")}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-800 px-2.5 py-1.5 text-[11px] hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            CSV
          </button>
          <button
            onClick={() => handleExport("json")}
            className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-800 px-2.5 py-1.5 text-[11px] hover:bg-slate-100 dark:hover:bg-slate-800"
          >
            <Download className="h-3.5 w-3.5" />
            JSON
          </button>
          <button
            onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
            className="rounded-lg border border-slate-200 dark:border-slate-800 p-1.5 hover:bg-slate-100 dark:hover:bg-slate-800"
            title="Ganti tema"
          >
            {theme === "dark" ? <Sun className="h-4 w-4 text-amber-400" /> : <Moon className="h-4 w-4 text-slate-700" />}
          </button>
        </div>
      </header>

      {exportMsg && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2 text-xs text-emerald-600 dark:text-emerald-300">
          {exportMsg}
        </div>
      )}

      {/* Non-destructive Alerts */}
      {snap && snap.alerts.length > 0 && (
        <div className="space-y-2">
          {snap.alerts.map((a) => (
            <div
              key={a.code}
              className={`flex items-start gap-2.5 rounded-xl border px-3.5 py-2.5 text-xs ${
                a.severity === "critical"
                  ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-300"
                  : "border-amber-500/40 bg-amber-500/10 text-amber-700 dark:text-amber-300"
              }`}
            >
              <AlertTriangle className="h-4 w-4 shrink-0 mt-0.5" />
              <div>
                <span className="font-semibold">{a.title}: </span>
                <span>{a.detail}</span>
              </div>
            </div>
          ))}
        </div>
      )}

      {/* 6 Overview Metric Cards */}
      <section className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-3 gap-3.5">
        {/* Physical RAM */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span className="font-medium">Physical RAM (Sistem)</span>
            <span className="font-mono font-semibold text-sky-500">{mem?.ram_load_pct ?? 0}%</span>
          </div>
          <div className="text-xl font-bold font-mono">
            {mem ? `${Math.round(mem.ram_used_mb)} / ${Math.round(mem.ram_total_mb)} MiB` : "—"}
          </div>
          <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
            <div className="h-full bg-sky-500 rounded-full" style={{ width: `${mem?.ram_load_pct ?? 0}%` }} />
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            Tersedia: <strong className="font-mono text-emerald-500">{mem ? `${Math.round(mem.ram_available_mb)} MiB` : "—"}</strong>
          </div>
        </div>

        {/* Commit / Pagefile (Strictly Separate) */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span className="font-medium flex items-center gap-1.5">
              <HardDrive className="h-3.5 w-3.5 text-indigo-400" />
              Commit / Pagefile (Terpisah dari RAM)
            </span>
            <span className="font-mono font-semibold text-indigo-400">{mem?.commit_pct.toFixed(1) ?? "0"}%</span>
          </div>
          <div className="text-xl font-bold font-mono">
            {mem ? `${Math.round(mem.commit_used_mb)} / ${Math.round(mem.commit_total_mb)} MiB` : "—"}
          </div>
          <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
            <div className="h-full bg-indigo-500 rounded-full" style={{ width: `${Math.min(100, mem?.commit_pct ?? 0)}%` }} />
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400">
            CPU Sistem: <strong className="font-mono">{snap?.system_cpu_pct.toFixed(1) ?? "0.0"}%</strong> ({snap?.logical_cpus ?? "—"} logical threads)
          </div>
        </div>

        {/* Dedicated VRAM */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span className="font-medium truncate pr-2">Dedicated VRAM · {gpu?.adapter_name ?? "GPU"}</span>
            <span className="font-mono font-semibold text-emerald-500">{gpu?.dedicated_vram_pct.toFixed(1) ?? "0"}%</span>
          </div>
          <div className="text-xl font-bold font-mono">
            {gpu ? `${Math.round(gpu.dedicated_vram_used_mb)} / ${Math.round(gpu.dedicated_vram_total_mb)} MiB` : "—"}
          </div>
          <div className="h-1.5 rounded-full bg-slate-200 dark:bg-slate-800 overflow-hidden">
            <div className="h-full bg-emerald-500 rounded-full" style={{ width: `${Math.min(100, gpu?.dedicated_vram_pct ?? 0)}%` }} />
          </div>
          <div className="flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400 font-mono">
            <span>Util: {gpu?.gpu_util_pct ?? "—"}% · Temp: {gpu?.temperature_c ?? "—"}°C</span>
            <span>{gpu?.nvml_active ? "NVML+WDDM" : "WDDM"}</span>
          </div>
        </div>

        {/* Windows Shared GPU Memory (NEVER merged with Dedicated VRAM) */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span className="font-medium flex items-center gap-1.5">
              <Layers className="h-3.5 w-3.5 text-amber-400" />
              Windows Shared GPU Memory (WDDM)
            </span>
            <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] text-amber-500 font-medium">
              Bukan Dedicated VRAM
            </span>
          </div>
          <div className="text-xl font-bold font-mono">
            {gpu ? `${gpu.wddm_shared_committed_mb.toFixed(1)} MiB` : "—"}
          </div>
          <div className="text-[11px] text-slate-500 dark:text-slate-400 space-y-0.5 font-mono">
            <div>Resident: {gpu?.wddm_shared_resident_mb.toFixed(1) ?? "0.0"} MiB · WDDM Ded: {gpu?.wddm_dedicated_committed_mb.toFixed(1) ?? "0.0"} MiB</div>
            <div className="text-[10px] text-slate-400 font-sans">Batas Shared OS: {gpu ? `${Math.round(gpu.shared_gpu_limit_mb)} MiB` : "—"} (memakai RAM sistem)</div>
          </div>
        </div>

        {/* CASSANDRA Stack Total */}
        <div className="rounded-2xl border border-emerald-500/30 bg-emerald-500/5 dark:bg-emerald-950/20 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs">
            <span className="font-semibold text-emerald-600 dark:text-emerald-400 flex items-center gap-1.5">
              <Cpu className="h-3.5 w-3.5" />
              CASSANDRA Stack (Terverifikasi)
            </span>
            <span className="font-mono text-[11px] text-emerald-500">{totals?.cassandra_cpu_pct.toFixed(1) ?? "0.0"}% CPU</span>
          </div>
          <div className="text-xl font-bold font-mono">
            {totals ? `${Math.round(totals.cassandra_ram_ws_mb)} MiB RAM` : "—"}
          </div>
          <div className="grid grid-cols-2 gap-1 text-[10px] font-mono text-slate-600 dark:text-slate-300">
            <span>UI: {Math.round(totals?.cassandra_ui_ws_mb ?? 0)} MiB</span>
            <span>Core: {Math.round(totals?.cassandra_core_ws_mb ?? 0)} MiB</span>
            <span>llama: {Math.round(totals?.llama_server_ws_mb ?? 0)} MiB</span>
            <span>VRAM: {Math.round(totals?.cassandra_vram_mb ?? 0)} MiB</span>
          </div>
        </div>

        {/* Antigravity IDE vs Monitor Self (Honest Attribution) */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 space-y-2">
          <div className="flex items-center justify-between text-xs text-slate-500 dark:text-slate-400">
            <span className="font-medium flex items-center gap-1.5">
              <TerminalSquare className="h-3.5 w-3.5 text-violet-400" />
              IDE & Monitor Overhead (Terpisah)
            </span>
            <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${originBadge.cls}`}>{originBadge.text}</span>
          </div>
          <div className="text-sm font-mono space-y-1">
            <div className="flex justify-between">
              <span className="text-slate-500">Antigravity IDE ({totals?.antigravity_ide_procs ?? 0} procs)</span>
              <strong className="text-violet-500">{Math.round(totals?.antigravity_ide_ws_mb ?? 0)} MiB</strong>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-500">Resource Monitor (Self)</span>
              <strong className="text-emerald-500">
                {Math.round(totals?.monitor_self_ws_mb ?? 0)} MiB · {totals?.monitor_self_cpu_pct.toFixed(1) ?? "0.0"}% CPU
              </strong>
            </div>
          </div>
          <div className="text-[10px] text-slate-400">
            Memori Antigravity dipisahkan penuh dari CASSANDRA; mengubah parent process tidak mengecilkan model AI.
          </div>
        </div>
      </section>

      {/* Live Charts */}
      <section className="grid grid-cols-1 lg:grid-cols-3 gap-3.5">
        <LiveChart
          title="Dedicated VRAM vs Shared GPU"
          unit="MiB"
          maxY={gpu?.dedicated_vram_total_mb || 6144}
          labels={history.map((h) => h.ts_label)}
          series={[
            { label: "Dedicated", color: "#10b981", values: history.map((h) => h.dedicated_vram_mb) },
            { label: "Shared WDDM", color: "#f59e0b", values: history.map((h) => h.shared_gpu_mb) },
          ]}
        />
        <LiveChart
          title="RAM Sistem vs CASSANDRA vs IDE"
          unit="MiB"
          maxY={mem?.ram_total_mb || 12288}
          labels={history.map((h) => h.ts_label)}
          series={[
            { label: "RAM Used", color: "#38bdf8", values: history.map((h) => h.ram_used_mb) },
            { label: "CASSANDRA", color: "#10b981", values: history.map((h) => h.cassandra_ws_mb) },
            { label: "Antigravity", color: "#a78bfa", values: history.map((h) => h.ide_ws_mb) },
          ]}
        />
        <LiveChart
          title="CPU Sistem vs GPU Compute"
          unit="%"
          maxY={100}
          labels={history.map((h) => h.ts_label)}
          series={[
            { label: "CPU", color: "#60a5fa", values: history.map((h) => h.cpu_pct) },
            { label: "GPU", color: "#34d399", values: history.map((h) => h.gpu_util_pct) },
          ]}
        />
      </section>

      {/* Bottom Split: Process Breakdown + CASSANDRA Session Timeline */}
      <section className="grid grid-cols-1 xl:grid-cols-3 gap-4">
        {/* Process Table */}
        <div className="xl:col-span-2 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 overflow-hidden">
          <div className="px-4 py-3 border-b border-slate-200 dark:border-slate-800 flex items-center justify-between">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400">
              Atribusi Proses Terverifikasi ({snap?.processes.length ?? 0})
            </h2>
            <span className="text-[11px] text-slate-400">PID-Reuse Protected via Exe + CreateTime</span>
          </div>
          <div className="overflow-x-auto max-h-80 overflow-y-auto">
            <table className="w-full text-left text-xs">
              <thead className="sticky top-0 bg-slate-100 dark:bg-slate-900 text-slate-500 dark:text-slate-400">
                <tr>
                  <th className="px-3 py-2 font-medium">PID</th>
                  <th className="px-3 py-2 font-medium">Komponen</th>
                  <th className="px-3 py-2 font-medium">Grup</th>
                  <th className="px-3 py-2 font-medium text-right">CPU %</th>
                  <th className="px-3 py-2 font-medium text-right">WS (MiB)</th>
                  <th className="px-3 py-2 font-medium text-right">Private</th>
                  <th className="px-3 py-2 font-medium text-right">VRAM</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200 dark:divide-slate-800/80 font-mono text-[11px]">
                {snap?.processes.map((p) => (
                  <tr key={`${p.pid}-${p.role}`} className="hover:bg-slate-50 dark:hover:bg-slate-800/40">
                    <td className="px-3 py-2 text-slate-500">{p.pid}</td>
                    <td className="px-3 py-2 font-sans">
                      <div className="flex items-center gap-1.5 font-medium text-slate-800 dark:text-slate-100">
                        {p.verified && <ShieldCheck className="h-3 w-3 text-emerald-500 shrink-0" />}
                        <span className="truncate max-w-[230px]" title={p.exe_path}>
                          {p.label}
                        </span>
                      </div>
                    </td>
                    <td className="px-3 py-2 font-sans">
                      <span
                        className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                          p.category === "cassandra"
                            ? "bg-emerald-500/15 text-emerald-500"
                            : p.category === "monitor"
                              ? "bg-sky-500/15 text-sky-400"
                              : p.category === "ide"
                                ? "bg-violet-500/15 text-violet-400"
                                : "bg-slate-500/15 text-slate-400"
                        }`}
                      >
                        {p.category}
                      </span>
                    </td>
                    <td className="px-3 py-2 text-right">{p.cpu_pct.toFixed(1)}</td>
                    <td className="px-3 py-2 text-right font-semibold">{p.working_set_mb.toFixed(1)}</td>
                    <td className="px-3 py-2 text-right text-slate-500">{p.private_commit_mb.toFixed(1)}</td>
                    <td className="px-3 py-2 text-right text-emerald-500">
                      {p.gpu_vram_mb != null ? `${p.gpu_vram_mb.toFixed(0)}` : "—"}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        {/* Session & Event Timeline */}
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/70 p-4 flex flex-col max-h-96">
          <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-500 dark:text-slate-400 mb-3">
            Sesi & Linimasa CASSANDRA
          </h2>
          <div className="rounded-xl bg-slate-50 dark:bg-slate-950/70 border border-slate-200 dark:border-slate-800 p-3 text-[11px] space-y-1 font-mono mb-3">
            <div className="flex justify-between">
              <span className="text-slate-400">Model</span>
              <span className="truncate max-w-[180px]">{sess?.active_model_id ?? "unloaded"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Residency</span>
              <span className="text-emerald-500 uppercase">{sess?.residency_mode ?? "unloaded"}</span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">RAM Pre / Post</span>
              <span>
                {sess?.ram_before_load_mb != null ? `${Math.round(sess.ram_before_load_mb)}` : "—"} /{" "}
                {sess?.ram_after_load_mb != null ? `${Math.round(sess.ram_after_load_mb)}` : "—"} MiB
              </span>
            </div>
            <div className="flex justify-between">
              <span className="text-slate-400">Inf / RAG / Emb</span>
              <span>
                {sess?.inference_count ?? 0} / {sess?.rag_count ?? 0} / {sess?.embedding_count ?? 0}
              </span>
            </div>
          </div>

          <div className="flex-1 overflow-y-auto space-y-1.5 text-[11px]">
            {(sess?.events.length ?? 0) === 0 ? (
              <p className="text-slate-400 py-4 text-center">Menunggu event dari data/runtime_pids.json...</p>
            ) : (
              sess?.events.map((ev, i) => (
                <div
                  key={i}
                  className="rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/50 px-2.5 py-1.5"
                >
                  <div className="flex items-center justify-between text-[10px]">
                    <span className="font-semibold uppercase text-emerald-500">{ev.type}</span>
                    <span className="font-mono text-slate-400">{ev.ts_utc.slice(11, 19)}Z</span>
                  </div>
                  <div className="text-slate-600 dark:text-slate-300 mt-0.5">{ev.detail}</div>
                </div>
              ))
            )}
          </div>
        </div>
      </section>
    </div>
  );
}
