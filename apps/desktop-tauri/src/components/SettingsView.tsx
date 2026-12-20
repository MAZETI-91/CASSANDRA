import { useCallback, useEffect, useState } from "react";
import { AlertTriangle, Database, Mic, MicOff, Moon, PowerOff, RefreshCw, ShieldCheck, Sun } from "lucide-react";
import { coreApi } from "../api";
import type { AppSettings, AudioInputDevice, RuntimeStatus, WakeWordStatus } from "../types";

interface Props {
  theme: "dark" | "light";
  onToggleTheme: () => void;
  runtime: RuntimeStatus | null;
  onRefreshRuntime: () => Promise<void>;
}

const STATE_BADGE_STYLES: Record<string, string> = {
  DISABLED: "bg-slate-200 dark:bg-slate-800 text-slate-500",
  INITIALIZING: "bg-amber-500/15 text-amber-500",
  STANDBY: "bg-emerald-500/15 text-emerald-500",
  WAKE_DETECTED: "bg-amber-500/25 text-amber-500 animate-pulse",
  COOLDOWN: "bg-sky-500/15 text-sky-400",
  ERROR: "bg-rose-500/15 text-rose-500",
};

export function SettingsView({ theme, onToggleTheme, runtime, onRefreshRuntime }: Props) {
  const [settings, setSettings] = useState<AppSettings | null>(null);
  const [wakeWord, setWakeWord] = useState<WakeWordStatus | null>(runtime?.wake_word ?? null);
  const [devices, setDevices] = useState<AudioInputDevice[]>([]);
  const [wwBusy, setWwBusy] = useState(false);
  const [wwError, setWwError] = useState<string | null>(null);
  const [notice, setNotice] = useState<string | null>(null);

  const load = useCallback(async () => {
    const [s, ww, devs] = await Promise.all([
      coreApi.getSettings(),
      coreApi.wakeWordStatus().catch(() => null),
      coreApi.wakeWordDevices().catch(() => ({ devices: [] })),
    ]);
    setSettings(s);
    if (ww) setWakeWord(ww);
    setDevices(devs.devices ?? []);
  }, []);

  useEffect(() => {
    load();
  }, [load]);

  // Keep Wake Word UI synchronized with live backend polling from App.tsx
  useEffect(() => {
    if (runtime?.wake_word) {
      setWakeWord(runtime.wake_word);
    }
  }, [runtime?.wake_word]);

  const update = async (patch: Parameters<typeof coreApi.patchSettings>[0]) => {
    await coreApi.patchSettings(patch);
    await load();
    setNotice("Pengaturan tersimpan.");
  };

  const handleToggleWakeWord = async () => {
    if (wwBusy) return;
    setWwBusy(true);
    setWwError(null);
    try {
      const res = wakeWord?.enabled ? await coreApi.wakeWordDisable() : await coreApi.wakeWordEnable();
      setWakeWord(res.wake_word);
      await onRefreshRuntime();
      setNotice(res.wake_word.enabled ? "Wake Word lokal diaktifkan (CPU ONNX)." : "Wake Word dinonaktifkan & mikrofon dilepas.");
    } catch (err) {
      setWwError(err instanceof Error ? err.message : String(err));
      await onRefreshRuntime();
    } finally {
      setWwBusy(false);
    }
  };

  const handleToggleMute = async () => {
    if (wwBusy || !wakeWord) return;
    setWwBusy(true);
    setWwError(null);
    try {
      const nextMuted = wakeWord.microphone_active ? true : !wakeWord.muted;
      const res = await coreApi.wakeWordMute(nextMuted);
      setWakeWord(res.wake_word);
      await onRefreshRuntime();
      setNotice(nextMuted ? "Mikrofon dibisukan segera & handle OS dilepas." : "Mikrofon diaktifkan kembali.");
    } catch (err) {
      setWwError(err instanceof Error ? err.message : String(err));
      await onRefreshRuntime();
    } finally {
      setWwBusy(false);
    }
  };

  const handleWakeConfigPatch = async (patch: Parameters<typeof coreApi.wakeWordUpdateConfig>[0]) => {
    setWwError(null);
    try {
      const res = await coreApi.wakeWordUpdateConfig(patch);
      setWakeWord(res.wake_word);
      await onRefreshRuntime();
    } catch (err) {
      setWwError(err instanceof Error ? err.message : String(err));
      await onRefreshRuntime();
    }
  };

  const handleRefreshDevices = async () => {
    const devs = await coreApi.wakeWordDevices().catch(() => ({ devices: [] }));
    setDevices(devs.devices ?? []);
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

      <section className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-5 space-y-4 text-xs">
        <div className="flex items-center justify-between gap-2">
          <div className="flex items-center gap-2">
            <h2 className="text-xs font-semibold uppercase tracking-wider text-slate-400">
              Voice — Wake Word Lokal (Offline CPU)
            </h2>
            <span
              className={`rounded-md px-2 py-0.5 text-[10px] font-semibold ${
                STATE_BADGE_STYLES[wakeWord?.state ?? "DISABLED"] ?? STATE_BADGE_STYLES.DISABLED
              }`}
            >
              {wakeWord?.state ?? "DISABLED"}
            </span>
          </div>
          <div className="flex items-center gap-1.5">
            {wakeWord && (wakeWord.enabled || wakeWord.microphone_active || wakeWord.muted) && (
              <button
                type="button"
                disabled={wwBusy}
                onClick={handleToggleMute}
                className={`inline-flex items-center gap-1 rounded-full px-3 py-1 font-semibold transition ${
                  wakeWord.microphone_active
                    ? "bg-rose-500/15 text-rose-500 hover:bg-rose-500/25"
                    : "bg-amber-500/15 text-amber-500 hover:bg-emerald-500/20 hover:text-emerald-500"
                }`}
              >
                {wakeWord.microphone_active ? <MicOff className="h-3.5 w-3.5" /> : <Mic className="h-3.5 w-3.5" />}
                {wakeWord.microphone_active ? "Mute Mikrofon" : "Unmute"}
              </button>
            )}
            <button
              type="button"
              disabled={wwBusy}
              onClick={handleToggleWakeWord}
              className={`rounded-full px-3.5 py-1 font-semibold transition ${
                wakeWord?.enabled
                  ? "bg-emerald-500 text-white hover:bg-emerald-600"
                  : "bg-slate-200 dark:bg-slate-800 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
              }`}
            >
              {wwBusy ? "Memproses..." : wakeWord?.enabled ? "Aktif" : "Nonaktif (Default)"}
            </button>
          </div>
        </div>

        {/* Live Microphone & Placeholder Model Transparency */}
        <div className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-slate-200/80 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 px-3 py-2">
          <div className="flex items-center gap-2">
            {wakeWord?.microphone_active ? (
              <Mic className="h-3.5 w-3.5 text-emerald-500 animate-pulse" />
            ) : (
              <MicOff className="h-3.5 w-3.5 text-slate-400" />
            )}
            <span className="font-medium text-slate-700 dark:text-slate-200">
              {wakeWord?.microphone_active
                ? `Mikrofon Aktif (${wakeWord.native_samplerate ?? "—"} Hz → ${wakeWord.target_samplerate} Hz mono)`
                : wakeWord?.muted
                  ? "Mikrofon Dibisukan (Handle OS Dilepas)"
                  : "Mikrofon Nonaktif"}
            </span>
          </div>
          <span className="font-mono text-[10px] text-slate-400">
            {wakeWord?.metrics.execution_provider ?? "CPUExecutionProvider"}
            {wakeWord?.vad_enabled ? ` · Silero VAD ${wakeWord.vad_threshold.toFixed(2)}` : " · VAD OFF"} · 0 MiB VRAM
          </span>
        </div>

        {wakeWord?.is_placeholder_model && (
          <div className="flex items-start gap-2 rounded-xl border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-[11px] text-amber-700 dark:text-amber-300">
            <AlertTriangle className="h-3.5 w-3.5 mt-0.5 shrink-0" />
            <span>
              Model aktif saat ini adalah <strong>placeholder/test ({wakeWord.active_phrase})</strong>. Model kustom{" "}
              <strong>&ldquo;{wakeWord.target_phrase}&rdquo;</strong> belum divalidasi dengan rekaman manusia berizin.
            </span>
          </div>
        )}

        {(wwError || wakeWord?.last_error) && (
          <div className="rounded-xl border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-[11px] text-rose-500">
            {wwError || wakeWord?.last_error}
          </div>
        )}

        {wakeWord?.last_wake_event && (
          <div
            className={`rounded-xl border px-3 py-2 text-[11px] ${
              wakeWord.state === "WAKE_DETECTED"
                ? "border-amber-400 bg-amber-500/15 text-amber-600 dark:text-amber-300"
                : "border-emerald-500/30 bg-emerald-500/10 text-emerald-600 dark:text-emerald-300"
            }`}
          >
            <div className="font-semibold">
              Terakhir terdeteksi: &ldquo;{wakeWord.last_wake_event.active_phrase}&rdquo; (skor{" "}
              {wakeWord.last_wake_event.score.toFixed(2)} / ambang {wakeWord.last_wake_event.threshold.toFixed(2)} ·{" "}
              {wakeWord.wake_count}x)
            </div>
            <div className="text-[10px] opacity-80">
              Handoff: {wakeWord.last_wake_event.handoff_status} · Pre-roll: {wakeWord.last_wake_event.pre_roll_ms} ms ·
              Bukan autentikasi pembicara.
            </div>
          </div>
        )}

        {/* Audio Input Device Selector */}
        <div className="flex flex-col gap-1.5 pt-2 border-t border-slate-100 dark:border-slate-800">
          <div className="flex items-center justify-between">
            <label className="font-medium text-slate-800 dark:text-slate-100">Perangkat Mikrofon Input</label>
            <button
              type="button"
              onClick={handleRefreshDevices}
              className="inline-flex items-center gap-1 text-[11px] text-slate-400 hover:text-brand-500"
            >
              <RefreshCw className="h-3 w-3" />
              Muat ulang
            </button>
          </div>
          <select
            value={wakeWord?.device_index !== null && wakeWord?.device_index !== undefined ? String(wakeWord.device_index) : "default"}
            onChange={(e) => {
              const v = e.target.value;
              if (v === "default") {
                handleWakeConfigPatch({ device_index: null, device_name: null, use_default_device: true });
              } else {
                const idx = Number(v);
                const found = devices.find((d) => d.index === idx);
                handleWakeConfigPatch({ device_index: idx, device_name: found?.name ?? null, use_default_device: false });
              }
            }}
            className="rounded-lg border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-950 px-2.5 py-1.5 text-xs text-slate-800 dark:text-slate-100"
          >
            <option value="default">Default Mikrofon Windows</option>
            {devices.map((d) => (
              <option key={d.index} value={String(d.index)}>
                {d.name} ({d.hostapi} · {d.default_samplerate} Hz)
              </option>
            ))}
          </select>
        </div>

        {/* Threshold & Cooldown Controls */}
        <div className="grid grid-cols-1 sm:grid-cols-2 gap-4 pt-2 border-t border-slate-100 dark:border-slate-800">
          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-800 dark:text-slate-100">Ambang Deteksi</span>
              <span className="font-mono text-slate-500">{(wakeWord?.threshold ?? 0.5).toFixed(2)}</span>
            </div>
            <input
              type="range"
              min={0.15}
              max={0.9}
              step={0.05}
              value={wakeWord?.threshold ?? 0.5}
              onChange={(e) => handleWakeConfigPatch({ threshold: Number(e.target.value) })}
              className="w-full accent-brand-500"
            />
            <div className="text-[10px] text-slate-400">Lebih tinggi = lebih sedikit false activation.</div>
          </div>

          <div className="space-y-1">
            <div className="flex items-center justify-between">
              <span className="font-medium text-slate-800 dark:text-slate-100">Cooldown Aktivasi</span>
              <span className="font-mono text-slate-500">{(wakeWord?.cooldown_seconds ?? 2.0).toFixed(1)}s</span>
            </div>
            <input
              type="range"
              min={0.5}
              max={10.0}
              step={0.5}
              value={wakeWord?.cooldown_seconds ?? 2.0}
              onChange={(e) => handleWakeConfigPatch({ cooldown_seconds: Number(e.target.value) })}
              className="w-full accent-brand-500"
            />
            <div className="text-[10px] text-slate-400">Jeda wajib agar tidak memicu ganda.</div>
          </div>
        </div>

        {/* Built-in openWakeWord Silero VAD Filter (Wake-Word Gate Only — NOT Endpointing) */}
        <div className="space-y-2 pt-2 border-t border-slate-100 dark:border-slate-800">
          <div className="flex items-center justify-between gap-2">
            <div>
              <div className="font-medium text-slate-800 dark:text-slate-100">
                Silero VAD Bawaan openWakeWord (Filter Wake-Word · CPU)
              </div>
              <div className="text-[10px] text-slate-400">
                Menyaring noise non-suara sebelum memicu wake-word (bukan speech endpointing penuh).
              </div>
            </div>
            <button
              type="button"
              disabled={wwBusy || !wakeWord?.vad_model_available}
              onClick={() =>
                handleWakeConfigPatch({
                  vad_threshold: (wakeWord?.vad_threshold ?? 0.35) > 0 ? 0.0 : 0.35,
                })
              }
              className={`rounded-full px-3 py-1 text-[11px] font-semibold transition ${
                (wakeWord?.vad_threshold ?? 0.35) > 0
                  ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-300 hover:bg-emerald-500/25"
                  : "bg-slate-200 dark:bg-slate-800 text-slate-500"
              }`}
            >
              {(wakeWord?.vad_threshold ?? 0.35) > 0
                ? `VAD ON (${(wakeWord?.vad_threshold ?? 0.35).toFixed(2)})`
                : "VAD OFF"}
            </button>
          </div>
          <div className="flex items-center gap-3">
            <input
              type="range"
              min={0.0}
              max={0.85}
              step={0.05}
              disabled={!wakeWord?.vad_model_available}
              value={wakeWord?.vad_threshold ?? 0.35}
              onChange={(e) => handleWakeConfigPatch({ vad_threshold: Number(e.target.value) })}
              className="w-full accent-emerald-500"
            />
            <span className="font-mono text-[11px] text-slate-500 w-10 text-right">
              {(wakeWord?.vad_threshold ?? 0.35) > 0 ? (wakeWord?.vad_threshold ?? 0.35).toFixed(2) : "OFF"}
            </span>
          </div>
          {wakeWord && !wakeWord.vad_model_available && (
            <div className="text-[10px] text-amber-500">
              File lokal <code>silero_vad.onnx</code> belum ditemukan; VAD filter nonaktif.
            </div>
          )}
        </div>

        <div className="flex items-center gap-1.5 pt-2 border-t border-slate-100 dark:border-slate-800 text-[10px] text-slate-400">
          <ShieldCheck className="h-3.5 w-3.5 text-emerald-500 shrink-0" />
          <span>
            Shortcut global <strong>Ctrl+Shift+V</strong> (atau Wake Word 1x) mengaktifkan <strong>Silero VAD kontinu 5 menit</strong> di mode bubble hening—langsung bicara tanpa mengulang wake word. 100% lokal, 0 file audio ke disk.
          </span>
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
