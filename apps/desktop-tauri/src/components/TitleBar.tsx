import {
  CircleDot,
  Maximize2,
  Mic,
  MicOff,
  Minimize2,
  Minus,
  Pin,
  PinOff,
  Sparkles,
  X,
} from "lucide-react";
import { windowApi } from "../api";
import type { CoreBridgeStatus, RuntimeStatus, WindowMode } from "../types";

interface Props {
  mode: WindowMode;
  pinned: boolean;
  bridge: CoreBridgeStatus | null;
  runtime: RuntimeStatus | null;
  onSetMode: (mode: WindowMode) => void;
  onTogglePin: () => void;
  onToggleMicMute?: () => void;
}

export function TitleBar({ mode, pinned, bridge, runtime, onSetMode, onTogglePin, onToggleMicMute }: Props) {
  const isReady = Boolean(bridge?.connected && runtime?.startup.status === "ready");
  const ww = runtime?.wake_word;
  const micActive = Boolean(ww?.microphone_active);
  const micMuted = Boolean(ww?.muted);
  const wakeDetected = ww?.state === "WAKE_DETECTED";
  const showMicControl = Boolean(ww && (ww.enabled || micActive || micMuted || ww.state === "ERROR"));
  const badgeText = !isReady
    ? "Memuat..."
    : runtime?.vision_enabled
      ? "Vision"
      : runtime?.full_vram_resident
        ? "Full-VRAM"
        : runtime?.is_loaded
          ? "Hybrid"
          : "Standby";

  const badgeClass = !isReady
    ? "bg-amber-500/15 text-amber-500"
    : runtime?.vision_enabled
      ? "bg-violet-500/15 text-violet-400"
      : runtime?.full_vram_resident
        ? "bg-emerald-500/15 text-emerald-500"
        : "bg-sky-500/15 text-sky-400";

  return (
    <div
      onMouseDown={(e) => {
        if (e.button === 0 && (e.target as HTMLElement).closest("button") === null) {
          windowApi.startDrag().catch(() => {});
        }
      }}
      className="h-10 shrink-0 select-none flex items-center justify-between gap-2 px-3 border-b border-slate-200/80 dark:border-slate-800/90 bg-slate-100/95 dark:bg-slate-900/95 cursor-grab active:cursor-grabbing"
    >
      <div className="flex items-center gap-2 min-w-0">
        <div className="flex h-6 w-6 shrink-0 items-center justify-center rounded-lg bg-gradient-to-br from-brand-500 to-sky-400 text-white shadow-sm">
          <Sparkles className="h-3.5 w-3.5" />
        </div>
        <span className="text-xs font-bold tracking-wide text-slate-900 dark:text-slate-100">
          CASSANDRA
        </span>
        <span className={`rounded-md px-1.5 py-0.5 text-[10px] font-semibold ${badgeClass}`}>
          {badgeText}
        </span>
        {showMicControl && (
          <button
            type="button"
            onClick={onToggleMicMute}
            title={
              micActive
                ? `Mikrofon Wake Word AKTIF (${ww?.state}) — klik untuk Mute segera`
                : micMuted
                  ? "Mikrofon dibisukan — klik untuk aktifkan kembali"
                  : `Wake Word: ${ww?.state ?? "DISABLED"}`
            }
            className={`inline-flex items-center gap-1 rounded-md px-1.5 py-0.5 text-[10px] font-semibold transition ${
              wakeDetected
                ? "bg-amber-500/20 text-amber-500 animate-pulse"
                : micActive
                  ? "bg-emerald-500/15 text-emerald-500 hover:bg-rose-500/15 hover:text-rose-500"
                  : ww?.state === "ERROR"
                    ? "bg-rose-500/15 text-rose-500"
                    : "bg-slate-200 dark:bg-slate-800 text-slate-500 hover:text-emerald-500"
            }`}
          >
            {micActive ? <Mic className="h-3 w-3" /> : <MicOff className="h-3 w-3" />}
            <span>
              {wakeDetected ? "Wake!" : micActive ? "Mic ON" : micMuted ? "Muted" : ww?.state ?? "OFF"}
            </span>
          </button>
        )}
      </div>

      <div className="flex items-center gap-1">
        <button
          type="button"
          onClick={onTogglePin}
          title={pinned ? "Lepas Always-on-Top" : "Sematkan Always-on-Top"}
          className={`flex h-7 w-7 items-center justify-center rounded-lg transition ${
            pinned
              ? "bg-brand-500/20 text-brand-500 dark:text-brand-400"
              : "text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
          }`}
        >
          {pinned ? <Pin className="h-3.5 w-3.5" /> : <PinOff className="h-3.5 w-3.5" />}
        </button>

        {mode === "panel" ? (
          <button
            type="button"
            onClick={() => onSetMode("workspace")}
            title="Perlebar ke Full Workspace"
            className="flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100 transition"
          >
            <Maximize2 className="h-3.5 w-3.5" />
          </button>
        ) : (
          <button
            type="button"
            onClick={() => onSetMode("panel")}
            title="Kembali ke Floating Panel ramping"
            className="flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100 transition"
          >
            <Minimize2 className="h-3.5 w-3.5" />
          </button>
        )}

        <button
          type="button"
          onClick={() => onSetMode("bubble")}
          title="Ciutkan ke Floating Bubble"
          className="flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 hover:bg-brand-500/15 hover:text-brand-500 transition"
        >
          <CircleDot className="h-3.5 w-3.5" />
        </button>

        {mode === "workspace" && (
          <button
            type="button"
            onClick={() => windowApi.minimize().catch(() => {})}
            title="Minimize ke Taskbar"
            className="flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 hover:bg-slate-200 dark:hover:bg-slate-800 transition"
          >
            <Minus className="h-3.5 w-3.5" />
          </button>
        )}

        <button
          type="button"
          onClick={() => windowApi.close().catch(() => {})}
          title="Tutup CASSANDRA & lepas VRAM"
          className="flex h-7 w-7 items-center justify-center rounded-lg text-slate-500 hover:bg-rose-500 hover:text-white transition"
        >
          <X className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
