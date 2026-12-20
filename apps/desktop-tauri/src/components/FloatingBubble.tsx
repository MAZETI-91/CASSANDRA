import { useEffect, useRef } from "react";
import { Loader2, Mic, Sparkles, X } from "lucide-react";
import { windowApi } from "../api";
import type { CoreBridgeStatus, RuntimeStatus, VoiceInputStatus, WindowMode } from "../types";

export interface BubbleHandsFreeState {
  voiceStatus: VoiceInputStatus | null;
  replyText: string;
  streaming: boolean;
  error: string | null;
}

interface Props {
  mode: WindowMode; // "bubble" | "bubble_chat"
  theme: "dark" | "light";
  bridge: CoreBridgeStatus | null;
  runtime: RuntimeStatus | null;
  handsFree: BubbleHandsFreeState;
  onOpenPanel: () => void;
  onCloseBubbleChat: () => void;
  onStopVoice: () => void;
}

export function FloatingBubble({
  mode,
  theme,
  bridge,
  runtime,
  handsFree,
  onOpenPanel,
  onCloseBubbleChat,
  onStopVoice,
}: Props) {
  const dragOrigin = useRef<{ x: number; y: number; dragged: boolean } | null>(null);
  const replyScrollRef = useRef<HTMLDivElement | null>(null);

  const startupStatus = runtime?.startup.status;
  const isError = Boolean(bridge?.error || startupStatus === "error");
  const isReady = Boolean(bridge?.connected && startupStatus === "ready");
  const isVision = Boolean(runtime?.vision_enabled);
  const isLoading = !isReady && !isError;
  const ww = runtime?.wake_word;
  const micActive = Boolean(ww?.microphone_active);
  const wakeDetected = ww?.state === "WAKE_DETECTED";

  const recording = Boolean(handsFree.voiceStatus?.recording);
  const speakingNow = Boolean(recording && handsFree.voiceStatus?.speech_detected);
  const vadStandby = Boolean(recording && !speakingNow);
  const transcribing = Boolean(handsFree.voiceStatus?.transcribing);
  const isChatBubble = mode === "bubble_chat";
  const isDark = theme === "dark";

  const remSec = Math.max(0, Math.round(handsFree.voiceStatus?.remaining_standby_s ?? 0));
  const remLabel = `${Math.floor(remSec / 60)}:${String(remSec % 60).padStart(2, "0")}`;

  useEffect(() => {
    if (isChatBubble && replyScrollRef.current) {
      replyScrollRef.current.scrollTop = replyScrollRef.current.scrollHeight;
    }
  }, [isChatBubble, handsFree.replyText, handsFree.error]);

  const tooltip = isError
    ? "CASSANDRA · Perlu perhatian (klik untuk lihat detail)"
    : speakingNow
      ? "CASSANDRA · Mendengarkan suaramu (klik/Ctrl+Shift+V untuk langsung kirim)"
      : vadStandby
        ? `CASSANDRA · VAD Aktif (${remLabel}) — langsung bicara! (Ctrl+Shift+V untuk stop)`
        : transcribing
          ? "CASSANDRA · Gemma 4 Audio sedang mentranskripsi..."
          : handsFree.streaming
            ? "CASSANDRA · Sedang menjawab..."
            : wakeDetected
              ? `CASSANDRA · Wake phrase terdeteksi (${ww?.active_phrase ?? ""})`
              : isLoading
                ? `CASSANDRA · ${runtime?.startup.message ?? "Menyiapkan Gemma 4 E4B Full-VRAM..."}`
                : isVision
                  ? "CASSANDRA · Vision Aktif (klik buka, seret untuk pindah)"
                  : micActive
                    ? `CASSANDRA · Wake Word Siaga (${ww?.state}) · Ctrl+Shift+V untuk VAD 5 mnt`
                    : "CASSANDRA · Klik buka panel, Ctrl+Shift+V untuk Hands-Free VAD 5 mnt";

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
      if (speakingNow) {
        onStopVoice();
      } else {
        onOpenPanel();
      }
    }
  };

  const orbButton = (
    <button
      type="button"
      title={tooltip}
      onPointerDown={handlePointerDown}
      onPointerMove={handlePointerMove}
      onPointerUp={handlePointerUp}
      onPointerCancel={() => {
        dragOrigin.current = null;
      }}
      className={`group relative flex h-16 w-16 shrink-0 items-center justify-center rounded-full bg-gradient-to-br text-white shadow-[0_8px_22px_rgba(14,165,233,0.42)] ring-2 hover:scale-105 active:scale-95 transition-transform cursor-grab active:cursor-grabbing focus:outline-none ${
        speakingNow
          ? "from-rose-700 via-rose-600 to-amber-500 ring-rose-400/85"
          : vadStandby
            ? "from-slate-900 via-teal-700 to-emerald-500 ring-emerald-400/80"
            : "from-slate-900 via-brand-800 to-sky-500 ring-sky-400/60"
      }`}
    >
      {/* Animated loading / VAD-standby / active-speech / transcribing / streaming ring */}
      {(isLoading || recording || transcribing || handsFree.streaming) && (
        <svg
          className={`pointer-events-none absolute -inset-1.5 h-[76px] w-[76px] ${
            recording ? "animate-pulse" : "animate-spin"
          }`}
          viewBox="0 0 80 80"
        >
          <circle
            cx="40"
            cy="40"
            r="36"
            fill="none"
            stroke={
              speakingNow
                ? "rgba(244, 63, 94, 0.35)"
                : vadStandby
                  ? "rgba(16, 185, 129, 0.32)"
                  : "rgba(56, 189, 248, 0.22)"
            }
            strokeWidth="3.5"
          />
          <path
            d="M 40 4 A 36 36 0 0 1 76 40"
            fill="none"
            stroke={speakingNow ? "#fb7185" : vadStandby ? "#34d399" : "#38bdf8"}
            strokeWidth="3.5"
            strokeLinecap="round"
          />
        </svg>
      )}

      <div className="flex flex-col items-center justify-center">
        {speakingNow ? (
          <Mic className="h-6 w-6 text-white drop-shadow animate-pulse" />
        ) : vadStandby ? (
          <Mic className="h-5 w-5 text-emerald-100 drop-shadow" />
        ) : transcribing ? (
          <Loader2 className="h-6 w-6 text-white drop-shadow animate-spin" />
        ) : (
          <Sparkles className="h-6 w-6 text-white drop-shadow" />
        )}
      </div>

      {/* Live microphone monitoring / wake-detected indicator badge */}
      {(micActive || wakeDetected || recording) && (
        <span
          className={`absolute top-0 right-0 flex h-5 w-5 items-center justify-center rounded-full border-2 border-slate-950 ${
            speakingNow
              ? "bg-rose-500 text-white"
              : vadStandby
                ? "bg-emerald-500 text-white animate-pulse"
                : wakeDetected
                  ? "bg-amber-400 text-slate-950 animate-ping"
                  : "bg-emerald-500 text-white"
          }`}
        >
          <Mic className="h-2.5 w-2.5" />
        </span>
      )}

      {/* Status dot */}
      <span
        className={`absolute bottom-0.5 right-0.5 h-3.5 w-3.5 rounded-full border-2 border-slate-950 ${
          isError
            ? "bg-rose-500 animate-pulse"
            : speakingNow
              ? "bg-rose-400 animate-pulse"
              : vadStandby
                ? "bg-emerald-400 animate-pulse"
                : isLoading || transcribing
                  ? "bg-amber-400 animate-pulse"
                  : isVision
                    ? "bg-violet-400"
                    : "bg-emerald-400"
        }`}
      />
    </button>
  );

  // Compact 88x88 orb (idle, listening, or transcribing — zero screen clutter!)
  if (!isChatBubble) {
    return (
      <div className="h-screen w-screen flex items-center justify-center bg-transparent select-none overflow-hidden">
        {orbButton}
      </div>
    );
  }

  // Pure Minimalist Speech Bubble: ONLY CASSANDRA's response + top-right X + Dark/Light Mode theme
  const cardColors = isDark
    ? "bg-slate-900/95 border-slate-700/85 text-slate-100 shadow-[0_12px_32px_rgba(2,6,23,0.65)]"
    : "bg-white/95 border-slate-200/95 text-slate-800 shadow-[0_12px_28px_rgba(15,23,42,0.18)]";

  const tailColors = isDark
    ? "bg-slate-900/95 border-t border-r border-slate-700/85"
    : "bg-white/95 border-t border-r border-slate-200/95";

  return (
    <div className="h-screen w-screen flex items-start justify-end gap-3 p-3 bg-transparent select-none overflow-hidden">
      {/* Clean Speech Bubble Card showing ONLY CASSANDRA's response */}
      <div
        onMouseDown={(e) => {
          if (e.button === 0 && (e.target as HTMLElement).closest("button, [data-reply-body]") === null) {
            windowApi.startDrag().catch(() => {});
          }
        }}
        className={`relative flex-1 min-w-0 max-h-[240px] flex flex-col rounded-2xl border backdrop-blur-md px-3.5 py-3 pr-9 ${cardColors}`}
      >
        {/* Speech-bubble pointer tail pointing right toward the floating orb */}
        <div className={`pointer-events-none absolute top-6 -right-2 h-3.5 w-3.5 rotate-45 ${tailColors}`} />

        {/* Single minimalist close X button at top-right */}
        <button
          type="button"
          onClick={onCloseBubbleChat}
          title="Tutup balasan"
          className={`absolute top-2 right-2 flex h-6 w-6 items-center justify-center rounded-lg transition ${
            isDark
              ? "text-slate-400 hover:bg-slate-800 hover:text-slate-100"
              : "text-slate-400 hover:bg-slate-100 hover:text-slate-800"
          }`}
        >
          <X className="h-3.5 w-3.5" />
        </button>

        {/* Response-only scrollable area */}
        <div
          data-reply-body
          ref={replyScrollRef}
          className="overflow-y-auto max-h-[212px] text-[13px] leading-relaxed select-text"
        >
          {handsFree.replyText ? (
            <div className="whitespace-pre-wrap break-words">{handsFree.replyText}</div>
          ) : handsFree.error ? (
            <div className="text-xs text-rose-500 whitespace-pre-wrap break-words">{handsFree.error}</div>
          ) : (
            <div className="flex items-center gap-1.5 py-1 opacity-70">
              <span className="h-1.5 w-1.5 rounded-full bg-current animate-bounce [animation-delay:-0.2s]" />
              <span className="h-1.5 w-1.5 rounded-full bg-current animate-bounce [animation-delay:-0.1s]" />
              <span className="h-1.5 w-1.5 rounded-full bg-current animate-bounce" />
            </div>
          )}
        </div>
      </div>

      {/* Right-aligned floating circular orb */}
      <div className="pt-0.5">{orbButton}</div>
    </div>
  );
}
