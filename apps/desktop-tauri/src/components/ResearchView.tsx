import { useEffect, useState } from "react";
import { CheckCircle2, Globe, KeyRound, Loader2, Search, ShieldAlert } from "lucide-react";
import { coreApi } from "../api";
import type { ResearchStatus } from "../types";

export function ResearchView({ onRefreshRuntime }: { onRefreshRuntime: () => Promise<void> }) {
  const [status, setStatus] = useState<ResearchStatus | null>(null);
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [testResult, setTestResult] = useState<string | null>(null);
  const [testing, setTesting] = useState(false);

  const [query, setQuery] = useState("");
  const [searching, setSearching] = useState(false);
  const [results, setResults] = useState<Array<{ title: string; url: string; snippet?: string; highlights?: string[]; published_date?: string }>>([]);

  const load = async () => {
    const s = await coreApi.researchStatus();
    setStatus(s);
  };

  useEffect(() => {
    load();
  }, []);

  const toggleEnabled = async () => {
    if (!status) return;
    const next = await coreApi.updateResearchConfig({ enabled: !status.enabled });
    setStatus(next);
    await onRefreshRuntime();
  };

  const toggleAsk = async () => {
    if (!status) return;
    const next = await coreApi.updateResearchConfig({ ask_every_time: !status.ask_every_time });
    setStatus(next);
    await onRefreshRuntime();
  };

  const saveApiKey = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!apiKeyInput.trim()) return;
    const next = await coreApi.updateResearchConfig({ api_key: apiKeyInput.trim() });
    setStatus(next);
    setApiKeyInput("");
    setTestResult("API Key Exa disimpan terenkripsi dengan Windows DPAPI.");
    await onRefreshRuntime();
  };

  const runTest = async () => {
    setTesting(true);
    setTestResult(null);
    try {
      const r = await coreApi.testExa();
      setTestResult(`${r.status_label} (HTTP ${r.http_status ?? "—"}): ${r.message}`);
    } catch (err) {
      setTestResult(`Gagal: ${err}`);
    } finally {
      setTesting(false);
    }
  };

  const runSearch = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!query.trim()) return;
    setSearching(true);
    try {
      const r = await coreApi.exaSearch(query.trim(), 5, "auto");
      setResults(r.results ?? []);
      if (r.error) setTestResult(`Exa Search: ${r.error}`);
    } catch (err) {
      setTestResult(`Exa Search gagal: ${err}`);
    } finally {
      setSearching(false);
    }
  };

  return (
    <div className="flex h-full flex-col overflow-hidden p-6 space-y-4">
      <div>
        <h1 className="text-lg font-semibold text-slate-900 dark:text-slate-50">Exa External Web Research</h1>
        <p className="text-xs text-slate-500 dark:text-slate-400">
          Opt-in eksplisit pemilik, sanitasi query otomatis (zero PII leak), dan penyimpanan kunci terenkripsi Windows DPAPI.
        </p>
      </div>

      {/* Controls card */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-4 space-y-3 text-xs">
          <div className="flex items-center justify-between">
            <div>
              <div className="font-semibold text-slate-800 dark:text-slate-100">Aktifkan Pencarian Web Eksternal (Exa)</div>
              <div className="text-slate-400">Default OFF demi privasi; memori personal tetap 100% lokal.</div>
            </div>
            <button
              onClick={toggleEnabled}
              className={`rounded-full px-3.5 py-1.5 font-semibold transition ${
                status?.enabled
                  ? "bg-emerald-500 text-white"
                  : "bg-slate-200 dark:bg-slate-800 text-slate-600 dark:text-slate-300"
              }`}
            >
              {status?.enabled ? "ON" : "OFF"}
            </button>
          </div>

          <div className="flex items-center justify-between pt-2 border-t border-slate-100 dark:border-slate-800">
            <div>
              <div className="font-medium text-slate-800 dark:text-slate-100">Mode Konfirmasi Setiap Pencarian</div>
              <div className="text-slate-400">Tanyakan izin sebelum memanggil Exa secara otomatis dari chat.</div>
            </div>
            <button
              onClick={toggleAsk}
              className={`rounded-full px-3 py-1 font-medium transition ${
                status?.ask_every_time
                  ? "bg-brand-600 text-white"
                  : "bg-slate-200 dark:bg-slate-800 text-slate-500"
              }`}
            >
              {status?.ask_every_time ? "Aktif" : "Otomatis"}
            </button>
          </div>

          <div className="flex items-center justify-between pt-2 border-t border-slate-100 dark:border-slate-800">
            <span className="flex items-center gap-1.5">
              {status?.has_api_key ? (
                <CheckCircle2 className="h-4 w-4 text-emerald-500" />
              ) : (
                <ShieldAlert className="h-4 w-4 text-amber-500" />
              )}
              {status?.has_api_key ? "API Key tersimpan di DPAPI Vault" : "API Key belum dikonfigurasi"}
            </span>
            <button
              onClick={runTest}
              disabled={testing}
              className="inline-flex items-center gap-1.5 rounded-lg border border-brand-500/40 bg-brand-500/10 px-3 py-1.5 font-medium text-brand-600 dark:text-brand-300 hover:bg-brand-500/20"
            >
              {testing ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : <Globe className="h-3.5 w-3.5" />}
              Test Exa Connection
            </button>
          </div>
        </div>

        <form
          onSubmit={saveApiKey}
          className="rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/60 p-4 flex flex-col justify-between space-y-3 text-xs"
        >
          <div>
            <div className="flex items-center gap-1.5 font-semibold text-slate-800 dark:text-slate-100">
              <KeyRound className="h-4 w-4 text-brand-500" />
              Perbarui Exa API Key (Terenkripsi DPAPI)
            </div>
            <p className="mt-1 text-slate-400">
              Kunci tidak pernah disimpan dalam plaintext maupun dicetak ke log.
            </p>
          </div>
          <div className="flex gap-2">
            <input
              type="password"
              value={apiKeyInput}
              onChange={(e) => setApiKeyInput(e.target.value)}
              placeholder="Tempel Exa API key baru..."
              className="flex-1 rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 px-3 py-2 text-xs"
            />
            <button
              type="submit"
              className="rounded-lg bg-brand-600 px-3.5 py-2 font-medium text-white hover:bg-brand-500"
            >
              Simpan
            </button>
          </div>
        </form>
      </div>

      {testResult && (
        <div className="rounded-xl border border-sky-500/30 bg-sky-500/10 px-3.5 py-2 text-xs text-sky-700 dark:text-sky-300">
          {testResult}
        </div>
      )}

      {/* Direct Exa search sandbox */}
      <div className="flex-1 flex flex-col min-h-0 rounded-2xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/50 p-4">
        <form onSubmit={runSearch} className="flex gap-2 mb-3">
          <div className="relative flex-1">
            <Search className="absolute left-3 top-2.5 h-3.5 w-3.5 text-slate-400" />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Cari informasi publik terkini lewat Exa (cth: Tauri 2 release notes 2026)..."
              className="w-full rounded-lg border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-950 pl-8 pr-3 py-2 text-xs focus:border-brand-500 focus:outline-none"
            />
          </div>
          <button
            type="submit"
            disabled={searching || !status?.enabled}
            className="rounded-lg bg-brand-600 px-4 py-2 text-xs font-medium text-white hover:bg-brand-500 disabled:opacity-40"
          >
            {searching ? <Loader2 className="h-3.5 w-3.5 animate-spin" /> : "Cari Exa"}
          </button>
        </form>

        <div className="flex-1 overflow-y-auto space-y-2.5">
          {results.map((r, idx) => (
            <div
              key={idx}
              className="rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50/70 dark:bg-slate-950/60 p-3 text-xs space-y-1"
            >
              <div className="font-semibold text-slate-800 dark:text-slate-100">{r.title}</div>
              <div className="font-mono text-[11px] text-brand-500 break-all">{r.url}</div>
              {(r.snippet || r.highlights?.[0]) && (
                <p className="text-slate-600 dark:text-slate-300 line-clamp-3">{r.snippet || r.highlights?.[0]}</p>
              )}
            </div>
          ))}
          {results.length === 0 && (
            <p className="py-10 text-center text-xs text-slate-400">
              {status?.enabled ? "Masukkan query pencarian publik untuk menguji Exa." : "Aktifkan toggle Exa di atas untuk mencari di web."}
            </p>
          )}
        </div>
      </div>
    </div>
  );
}
