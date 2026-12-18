import { useRef } from "react";
import { Sparkles } from "lucide-react";
import { windowApi } from "../api";
import type { CoreBridgeStatus, RuntimeStatus } from "../types";

interface Props {
  bridge: CoreBridgeStatus | null;
  runtime: RuntimeStatus | null;
  onOpenPanel: () => void;
}

export function FloatingBubble({ bridge, runtime, onOpenPanel }: Props) {
  const dragOrigin = useRef<{ x: number; y: number; dragged: boolean } | null>(null);

  const startupStatus = runtime?.startup.status;
  const isError = Boolean(bridge?.error || startupStatus === "error");
  const isReady = Boolean(bridge?.connected && startupStatus === "ready");
  const isVision = Boolean(runtime?.vision_enabled);
  const isLoading = !isReady && !isError;

  const tooltip = isError
    ? "CASSANDRA · Perlu perhatian (klik untuk lihat detail)"
    : isLoading
      ? `CASSANDRA · ${runtime?.startup.message ?? "Menyiapkan Gemma 4 E4B Full-VRAM..."}`
      : isVision
        ? "CASSANDRA · Vision Aktif (klik buka, seret untuk pindah)"
        : "CASSANDRA · Gemma 4 E4B Full-VRAM Siap (klik buka, seret untuk pindah)";

  const handlePointerDown = (e: React.PointerEvent<HTMLButtonElement>) => {
    if (e.button !== 0) return;
    dragOrigin.current = { x: e.clientX, y: e.clientY, dragged: false };
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLButtonElement>) => {
    const o = dragOrigin.current;
    if (!o || o.dragged || (e.buttons & 1) === 0) return;
    const dx = Math.abs(e.clientX - o.x);
    const dy = Math.abs(e.clientY - o.y);
    if (dx > 4 || dy > 4) {
      o.dragged = true;
      windowApi.startDrag().catch(() => {});
    }
  };

  const handlePointerUp = () => {
    const o = dragOrigin.current;
    dragOrigin.current = null;
    if (o && !o.dragged) {
      onOpenPanel();
    }
  };

  return (
    <div className="h-screen w-screen flex items-center justify-center bg-transparent select-none overflow-hidden">
      <button
        type="button"
        title={tooltip}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerCancel={() => {
          dragOrigin.current = null;
        }}
        className="group relative flex h-16 w-16 items-center justify-center rounded-full bg-gradient-to-br from-slate-900 via-brand-800 to-sky-500 text-white shadow-[0_8px_22px_rgba(14,165,233,0.42)] ring-2 ring-sky-400/60 hover:scale-105 active:scale-95 transition-transform cursor-grab active:cursor-grabbing focus:outline-none"
      >
        {/* Animated loading ring while model preloads silently in background */}
        {isLoading && (
          <svg
            className="pointer-events-none absolute -inset-1.5 h-[76px] w-[76px] animate-spin"
            viewBox="0 0 80 80"
          >
            <circle
              cx="40"
              cy="40"
              r="36"
              fill="none"
              stroke="rgba(56, 189, 248, 0.2)"
              strokeWidth="3.5"
            />
            <path
              d="M 40 4 A 36 36 0 0 1 76 40"
              fill="none"
              stroke="#38bdf8"
              strokeWidth="3.5"
              strokeLinecap="round"
            />
          </svg>
        )}

        <div className="flex flex-col items-center justify-center">
          <Sparkles className="h-6 w-6 text-white drop-shadow" />
        </div>

        {/* Status dot */}
        <span
          className={`absolute bottom-0.5 right-0.5 h-3.5 w-3.5 rounded-full border-2 border-slate-950 ${
            isError
              ? "bg-rose-500 animate-pulse"
              : isLoading
                ? "bg-amber-400 animate-pulse"
                : isVision
                  ? "bg-violet-400"
                  : "bg-emerald-400"
          }`}
        />
      </button>
    </div>
  );
}
