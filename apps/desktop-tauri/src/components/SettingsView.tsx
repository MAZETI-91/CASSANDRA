import { useEffect, useState } from "react";
import { Database, Moon, PowerOff, Sun } from "lucide-react";
import { coreApi } from "../api";
import type { AppSettings, RuntimeStatus } from "../types";

interface Props {
  theme: "dark" | "light";
  onToggleTheme: () => void;
  runtime: RuntimeStatus | null;
  onRefreshRuntime: () => Promise<void>;
}

export function SettingsView({ theme, onToggleTheme, runtime, onRefreshRuntime }: Props) {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const load = async () => {
    const s = await coreApi.getSettings();
    setSettings(s);
  };

  useEffect(() => {
    load();
  }, []);

  const update = async (patch: Parameters<typeof coreApi.patchSettings>[0]) => {
    await coreApi.patchSettings(patch);
    await load();
    setNotice("Pengaturan tersimpan.");
  };

  const handleUnload = async () => {
    await coreApi.unloadModels();
    await onRefreshRuntime();
    setNotice("Model AI & Embedding telah dilepas dari RAM/VRAM.");
  };

  return (
    <div className="flex h-full flex-col overflow-y-auto p-6 space-y-5 max-w-3xl">
      <div>
        <h1 className="text-lg font-semibold text-slate-900 dark:text-slate-50">Pengaturan CASSANDRA</h1>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Preferensi antarmuka, memori otomatis, manajemen runtime lokal, dan transparansi penyimpanan data.
        </p>
      </div>

      {notice && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3.5 py-2 text-xs text-emerald-600 dark:text-emerald-300">
          {notice}
        </div>
      )}

      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-5 space-y-4 text-xs">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Tampilan & Perilaku</h2>

        <div className="flex items-center justify-between">
          <div>
            <div className="font-medium text-slate-800 dark:text-slate-100">Tema Antarmuka</div>
            <div className="text-slate-400">Pilih mode gelap atau terang sesuai kenyamanan.</div>
          </div>
          <button
            onClick={onToggleTheme}
            className="inline-flex items-center gap-2 rounded-lg border border-slate-200 dark:border-slate-700 px-3 py-1.5 font-medium"
          >
            {theme === "dark" ? <Moon className="h-3.5 w-3.5 text-brand-400" /> : <Sun className="h-3.5 w-3.5 text-amber-500" />}
            {theme === "dark" ? "Dark Mode" : "Light Mode"}
          </button>
        </div>

        <div className="flex items-center justify-between pt-3 border-t border-slate-100 dark:border-slate-800">
          <div>
            <div className="font-medium text-slate-800 dark:text-slate-100">Ekstraksi Memori Personal Otomatis</div>
            <div className="text-slate-400">Izinkan CASSANDRA mengenali fakta baru dari percakapan secara bertahap.</div>
          </div>
          <button
            onClick={() => update({ auto_memory_enabled: !settings?.auto_memory_enabled })}
            className={`rounded-full px-3.5 py-1 font-semibold ${
              settings?.auto_memory_enabled ? "bg-emerald-500 text-white" : "bg-slate-200 dark:bg-slate-800 text-slate-500"
            }`}
          >
            {settings?.auto_memory_enabled ? "Aktif" : "Dijeda"}
          </button>
        </div>

        <div className="flex items-center justify-between pt-3 border-t border-slate-100 dark:border-slate-800">
          <div>
            <div className="font-medium text-slate-800 dark:text-slate-100">Sapaan Personal Adaptif</div>
            <div className="text-slate-400">Gunakan konteks memori aman saat membuka sesi baru.</div>
          </div>
          <button
            onClick={() => update({ adaptive_greeting_enabled: !settings?.adaptive_greeting_enabled })}
            className={`rounded-full px-3.5 py-1 font-semibold ${
              settings?.adaptive_greeting_enabled ? "bg-emerald-500 text-white" : "bg-slate-200 dark:bg-slate-800 text-slate-500"
            }`}
          >
            {settings?.adaptive_greeting_enabled ? "Aktif" : "Nonaktif"}
          </button>
        </div>

        <div className="flex items-center justify-between pt-3 border-t border-slate-100 dark:border-slate-800">
          <div>
            <div className="font-medium text-slate-800 dark:text-slate-100">Ingat Pilihan Model Saat Startup Berikutnya</div>
            <div className="text-slate-400">Default OFF: selalu mulai dengan Gemma 4 E4B Full-VRAM Primary.</div>
          </div>
          <button
            onClick={() => update({ remember_model_selection: !settings?.remember_model_selection })}
            className={`rounded-full px-3.5 py-1 font-semibold ${
              settings?.remember_model_selection ? "bg-brand-600 text-white" : "bg-slate-200 dark:bg-slate-800 text-slate-500"
            }`}
          >
            {settings?.remember_model_selection ? "Diingat" : "Default Primary"}
          </button>
        </div>
      </section>

      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-5 space-y-3 text-xs">
        <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">Manajemen Memori GPU & Database</h2>

        <div className="flex items-center justify-between">
          <div>
            <div className="font-medium text-slate-800 dark:text-slate-100">Lepas Model AI dari VRAM / RAM</div>
            <div className="text-slate-400">Hentikan sementara llama-server dan EmbeddingGemma tanpa menutup aplikasi.</div>
          </div>
          <button
            onClick={handleUnload}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 font-medium text-rose-500 hover:bg-rose-500/20"
          >
            <PowerOff className="h-3.5 w-3.5" />
            Unload Model
          </button>
        </div>

        <div className="pt-3 border-t border-slate-100 dark:border-slate-800 space-y-2 font-mono text-[11px] text-slate-500 dark:text-slate-400">
          <div className="flex items-center gap-2">
            <Database className="h-3.5 w-3.5 text-brand-500" />
            <span>Personal DB: {settings?.db_path ?? "—"}</span>
          </div>
          <div className="flex items-center gap-2">
            <Database className="h-3.5 w-3.5 text-emerald-500" />
            <span>RAG Index DB: {settings?.rag_db_path ?? "—"}</span>
          </div>
          <div>
            Runtime: {runtime?.runtime_backend} {runtime?.runtime_version ?? ""} · Rust Scoring:{" "}
            {runtime?.rust_memory_backend?.active_backend ?? "—"}
          </div>
        </div>
      </section>
    </div>
  );
}
