import { AlertTriangle, Cpu, RefreshCw, Sparkles } from "lucide-react";
import type { CoreBridgeStatus, RuntimeStatus } from "../types";

interface Props {
  bridge: CoreBridgeStatus | null;
  runtime: RuntimeStatus | null;
  onRetry: () => void;
  onDismiss: () => void;
}

export function StartupOverlay({ bridge, runtime, onRetry, onDismiss }: Props) {
  const startup = runtime?.startup;
  const isError = Boolean(bridge?.error || startup?.status === "error");
  const stage = startup?.stage_index ?? 0;
  const total = startup?.total_stages ?? 5;
  const pct = bridge?.connected ? Math.min(100, Math.round((stage / Math.max(total, 1)) * 100)) : 14;
  const message =
    bridge?.error ??
    startup?.error ??
    startup?.message ??
    "Menghubungkan ke CASSANDRA Core lokal...";

  return (
    <div className="absolute inset-0 z-30 flex items-center justify-center bg-slate-950/92 backdrop-blur-md p-5">
      <div className="w-full max-w-sm rounded-2xl border border-slate-800/90 bg-slate-900/95 p-6 shadow-2xl shadow-brand-950/50 text-center">
        <div className="relative mx-auto mb-5 flex h-16 w-16 items-center justify-center">
          <div className="animate-pulse-ring absolute inset-0 rounded-full border-2 border-brand-400/50 bg-brand-500/10" />
          <div className="relative flex h-12 w-12 items-center justify-center rounded-full bg-gradient-to-br from-brand-500 to-sky-400 text-white shadow-lg shadow-brand-500/30">
            <Sparkles className="h-6 w-6" />
          </div>
        </div>

        <h1 className="text-lg font-semibold tracking-wide text-slate-50">CASSANDRA</h1>
        <p className="mt-1 text-[11px] text-slate-400">Gemma 4 E4B Full-VRAM · Local Companion</p>

        <div className="mt-5 rounded-xl border border-slate-800 bg-slate-950/70 p-3.5 text-left">
          <div className="flex items-center justify-between text-xs text-slate-400">
            <span className="flex items-center gap-1.5 font-medium text-slate-300">
              <Cpu className="h-3.5 w-3.5 text-brand-400" />
              {bridge?.connected ? `Tahap ${stage} dari ${total}` : "Menyiapkan Core IPC"}
            </span>
            <span className="font-mono text-brand-400">{pct}%</span>
          </div>

          <div className="mt-2 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full rounded-full transition-all duration-500 ${
                isError ? "bg-rose-500" : "bg-gradient-to-r from-brand-500 to-sky-400"
              }`}
              style={{ width: `${Math.max(pct, 8)}%` }}
            />
          </div>

          <p className="mt-2.5 text-xs leading-relaxed text-slate-300 whitespace-pre-wrap">{message}</p>
        </div>

        {isError && (
          <div className="mt-4 flex flex-wrap items-center justify-center gap-2">
            <button
              onClick={onRetry}
              className="inline-flex items-center gap-1.5 rounded-lg bg-brand-600 px-3.5 py-2 text-xs font-medium text-white hover:bg-brand-500 transition"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              Coba Lagi
            </button>
            {bridge?.connected && (
              <button
                onClick={onDismiss}
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 px-3.5 py-2 text-xs font-medium text-slate-300 hover:bg-slate-800 transition"
              >
                <AlertTriangle className="h-3.5 w-3.5 text-amber-400" />
                Lanjut Tanpa Model
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
