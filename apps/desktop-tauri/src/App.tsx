import { useCallback, useEffect, useRef, useState } from "react";
import {
  BookOpen,
  Brain,
  Globe,
  MessageSquare,
  Mic,
  Moon,
  Settings,
  Sun,
  Users,
} from "lucide-react";
import { coreApi, getCoreStatus, listenChatEvents, listenHandsFreeShortcut, startChatStream, windowApi } from "./api";
import { ChatView } from "./components/ChatView";
import { FloatingBubble, type BubbleHandsFreeState } from "./components/FloatingBubble";
import { KnowledgeView } from "./components/KnowledgeView";
import { MemoryView } from "./components/MemoryView";
import { PeopleView } from "./components/PeopleView";
import { ResearchView } from "./components/ResearchView";
import { SettingsView } from "./components/SettingsView";
import { StartupOverlay } from "./components/StartupOverlay";
import { TitleBar } from "./components/TitleBar";
import type { CoreBridgeStatus, NavSection, RuntimeStatus, SpeakerView, WindowMode } from "./types";

const NAV_ITEMS: Array<{ id: NavSection; label: string; icon: typeof MessageSquare }> = [
  { id: "chat", label: "Chat", icon: MessageSquare },
  { id: "memory", label: "Memory", icon: Brain },
  { id: "people", label: "People", icon: Users },
  { id: "knowledge", label: "Knowledge", icon: BookOpen },
  { id: "research", label: "Research", icon: Globe },
  { id: "settings", label: "Settings", icon: Settings },
];

export default function App() {
  const [windowMode, setWindowMode] = useState<WindowMode>("bubble");
  const [pinned, setPinned] = useState<boolean>(true);
  const [section, setSection] = useState<NavSection>("chat");
  const [theme, setTheme] = useState<"dark" | "light">(() =>
    localStorage.getItem("cassandra_theme") === "light" ? "light" : "dark",
  );
  const [bridge, setBridge] = useState<CoreBridgeStatus | null>(null);
  const [runtime, setRuntime] = useState<RuntimeStatus | null>(null);
  const [speaker, setSpeaker] = useState<SpeakerView | null>(null);
  const [confirmingOwner, setConfirmingOwner] = useState(false);
  const [dismissedOverlay, setDismissedOverlay] = useState(false);
  const [memoryRevision, setMemoryRevision] = useState(0);
  const [wakeBanner, setWakeBanner] = useState<string | null>(null);
  const [wakeVoiceTriggerId, setWakeVoiceTriggerId] = useState<number>(0);
  const [bubbleHandsFree, setBubbleHandsFree] = useState<BubbleHandsFreeState>({
    voiceStatus: null,
    replyText: "",
    streaming: false,
    error: null,
  });
  const wakeBaselineReady = useRef<boolean>(false);
  const lastSeenWakeEventId = useRef<string>("");
  const wakeBannerTimer = useRef<number | null>(null);
  const handledBubbleVoiceJobId = useRef<string>("");
  const bubbleStreamingRef = useRef<boolean>(false);
  const windowModeRef = useRef<WindowMode>("bubble");
  const handsFreeUntilRef = useRef<number>(0);
  const rearmTimerRef = useRef<number | null>(null);
  const HANDSFREE_VAD_WINDOW_MS = 5 * 60 * 1000; // 5 minutes continuous Silero VAD standby
  const bumpMemoryRevision = useCallback(() => setMemoryRevision((r) => r + 1), []);

  useEffect(() => {
    windowModeRef.current = windowMode;
  }, [windowMode]);

  useEffect(() => {
    bubbleStreamingRef.current = bubbleHandsFree.streaming;
  }, [bubbleHandsFree.streaming]);

  useEffect(() => {
    const root = document.documentElement;
    if (theme === "dark") root.classList.add("dark");
    else root.classList.remove("dark");
    localStorage.setItem("cassandra_theme", theme);
  }, [theme]);

  useEffect(() => {
    windowApi
      .getState()
      .then((s) => {
        setWindowMode(s.mode);
        setPinned(s.pinned);
      })
      .catch(() => {});
  }, []);

  const refreshRuntime = useCallback(async () => {
    try {
      const rt = await coreApi.runtimeStatus();
      setRuntime(rt);
      if (rt.speaker) setSpeaker(rt.speaker);
    } catch {
      /* core still connecting */
    }
  }, []);

  const handleConfirmOwner = useCallback(async () => {
    if (confirmingOwner) return;
    setConfirmingOwner(true);
    try {
      const res = await coreApi.confirmOwner();
      setSpeaker(res.speaker);
      bumpMemoryRevision();
      await refreshRuntime();
    } catch {
      /* handled on next refresh */
    } finally {
      setConfirmingOwner(false);
    }
  }, [confirmingOwner, refreshRuntime, bumpMemoryRevision]);

  useEffect(() => {
    let alive = true;
    const poll = async () => {
      try {
        const b = await getCoreStatus();
        if (!alive) return;
        setBridge(b);
        if (b.connected) {
          const rt = await coreApi.runtimeStatus();
          if (!alive) return;
          setRuntime(rt);
          if (rt.speaker) setSpeaker(rt.speaker);
        }
      } catch {
        /* retry on next tick */
      }
    };

    poll();
    const timer = window.setInterval(poll, 700);
    return () => {
      alive = false;
      window.clearInterval(timer);
    };
  }, []);

  const handleSetMode = useCallback(async (nextMode: WindowMode) => {
    try {
      const st = await windowApi.setMode(nextMode);
      setWindowMode(st.mode);
      setPinned(st.pinned);
    } catch {
      setWindowMode(nextMode);
    }
  }, []);

  const handleTogglePin = useCallback(async () => {
    try {
      const st = await windowApi.setPinned(!pinned);
      setPinned(st.pinned);
    } catch {
      setPinned((p) => !p);
    }
  }, [pinned]);

  const handleToggleMicMute = useCallback(async () => {
    const ww = runtime?.wake_word;
    if (!ww) return;
    try {
      if (!ww.enabled && !ww.microphone_active) {
        await coreApi.wakeWordEnable();
      } else {
        const nextMuted = ww.microphone_active ? true : !ww.muted;
        await coreApi.wakeWordMute(nextMuted);
      }
      await refreshRuntime();
    } catch {
      /* reflected in next runtime poll */
    }
  }, [runtime?.wake_word, refreshRuntime]);

  const startBubbleVoiceCapture = useCallback(
    async (refreshWindow = true) => {
      if (rearmTimerRef.current !== null) {
        window.clearTimeout(rearmTimerRef.current);
        rearmTimerRef.current = null;
      }
      if (refreshWindow) {
        handsFreeUntilRef.current = Date.now() + HANDSFREE_VAD_WINDOW_MS;
      }
      const remainingSec = Math.max(
        5,
        Math.min(300, Math.ceil((handsFreeUntilRef.current - Date.now()) / 1000)),
      );
      if (handsFreeUntilRef.current <= Date.now()) {
        handsFreeUntilRef.current = 0;
        return;
      }
      setBubbleHandsFree((prev) => ({
        ...prev,
        error: null,
      }));
      try {
        const res = await coreApi.voiceInputStart({
          mode: "auto_vad",
          silence_timeout_s: 2.2,
          no_speech_timeout_s: remainingSec,
          max_duration_s: 180.0,
          language_hint: "id",
        });
        setBubbleHandsFree((prev) => ({
          ...prev,
          voiceStatus: res.voice_input,
          error: null,
        }));
      } catch (err) {
        handsFreeUntilRef.current = 0;
        setBubbleHandsFree((prev) => ({
          ...prev,
          error: err instanceof Error ? err.message : String(err),
        }));
        if (windowModeRef.current === "bubble") {
          await handleSetMode("bubble_chat");
        }
      }
    },
    [handleSetMode],
  );

  const stopBubbleVoiceCapture = useCallback(async () => {
    try {
      const res = await coreApi.voiceInputStop(false);
      setBubbleHandsFree((prev) => ({ ...prev, voiceStatus: res.voice_input }));
    } catch (err) {
      setBubbleHandsFree((prev) => ({
        ...prev,
        error: err instanceof Error ? err.message : String(err),
      }));
    }
  }, []);

  const stopContinuousHandsFree = useCallback(async () => {
    handsFreeUntilRef.current = 0;
    if (rearmTimerRef.current !== null) {
      window.clearTimeout(rearmTimerRef.current);
      rearmTimerRef.current = null;
    }
    try {
      const res = await coreApi.voiceInputCancel();
      setBubbleHandsFree((prev) => ({ ...prev, voiceStatus: res.voice_input, error: null }));
    } catch {
      /* ignore */
    }
  }, []);

  const scheduleContinuousVadRearm = useCallback(() => {
    if (rearmTimerRef.current !== null) {
      window.clearTimeout(rearmTimerRef.current);
      rearmTimerRef.current = null;
    }
    if (handsFreeUntilRef.current <= Date.now()) {
      handsFreeUntilRef.current = 0;
      return;
    }
    rearmTimerRef.current = window.setTimeout(() => {
      rearmTimerRef.current = null;
      if (
        handsFreeUntilRef.current > Date.now() &&
        (windowModeRef.current === "bubble" || windowModeRef.current === "bubble_chat") &&
        !bubbleStreamingRef.current
      ) {
        startBubbleVoiceCapture(false);
      }
    }, 350);
  }, [startBubbleVoiceCapture]);

  const triggerHandsFreeBubbleMode = useCallback(async () => {
    // Ctrl+Shift+V: Toggle 5-minute continuous Silero VAD Hands-Free Bubble mode!
    // - From panel/workspace -> enter compact bubble + start 5-min continuous VAD.
    // - While actively speaking -> stop & send immediately (keeps 5-min session active for next turn).
    // - While silently waiting in 5-min VAD standby -> turn OFF continuous VAD & release mic cleanly.
    // - While idle in bubble -> start 5-min continuous Silero VAD immediately (no "Hey Jarvis" needed!).
    if (windowModeRef.current !== "bubble" && windowModeRef.current !== "bubble_chat") {
      await handleSetMode("bubble");
      await startBubbleVoiceCapture(true);
      await refreshRuntime();
      return;
    }
    try {
      const st = await coreApi.voiceInputStatus();
      if (st.recording && st.speech_detected) {
        await stopBubbleVoiceCapture();
        return;
      }
      if (st.recording && !st.speech_detected) {
        await stopContinuousHandsFree();
        await refreshRuntime();
        return;
      }
      if (st.transcribing || bubbleStreamingRef.current) {
        return;
      }
    } catch {
      /* continue */
    }
    if (handsFreeUntilRef.current > Date.now()) {
      await stopContinuousHandsFree();
      await refreshRuntime();
      return;
    }
    await startBubbleVoiceCapture(true);
    await refreshRuntime();
  }, [handleSetMode, startBubbleVoiceCapture, stopBubbleVoiceCapture, stopContinuousHandsFree, refreshRuntime]);

  // Listen to global Windows Ctrl+Shift+V hotkey from Rust AND in-window keydown fallback
  useEffect(() => {
    let unlisten: (() => void) | null = null;
    listenHandsFreeShortcut(() => {
      triggerHandsFreeBubbleMode();
    })
      .then((fn) => {
        unlisten = fn;
      })
      .catch(() => {});

    const onKeyDown = (e: KeyboardEvent) => {
      if (e.ctrlKey && e.shiftKey && e.key.toLowerCase() === "v") {
        e.preventDefault();
        triggerHandsFreeBubbleMode();
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => {
      if (unlisten) unlisten();
      window.removeEventListener("keydown", onKeyDown);
    };
  }, [triggerHandsFreeBubbleMode]);

  // Listen to SSE chat tokens when streaming directly inside the Hands-Free Speech Bubble
  useEffect(() => {
    if (windowMode !== "bubble" && windowMode !== "bubble_chat") return;
    let unlisten: (() => void) | null = null;
    listenChatEvents((ev) => {
      if (!bubbleStreamingRef.current) return;
      if (ev.event === "token") {
        const delta = String(ev.data.delta || "");
        if (delta) {
          if (windowModeRef.current === "bubble") {
            handleSetMode("bubble_chat");
          }
          setBubbleHandsFree((prev) => ({
            ...prev,
            replyText: prev.replyText + delta,
          }));
        }
      } else if (ev.event === "speaker" && ev.data.speaker) {
        setSpeaker(ev.data.speaker as SpeakerView);
      } else if (ev.event === "memory_write") {
        bumpMemoryRevision();
      } else if (ev.event === "done") {
        const msgObj = ev.data.message as { content?: string } | undefined;
        const finalTxt = msgObj?.content ? String(msgObj.content) : "";
        if (finalTxt && windowModeRef.current === "bubble") {
          handleSetMode("bubble_chat");
        }
        setBubbleHandsFree((prev) => ({
          ...prev,
          replyText: finalTxt || prev.replyText,
          streaming: false,
        }));
        refreshRuntime();
        // Automatically re-arm continuous 5-min Silero VAD for seamless follow-up turns!
        scheduleContinuousVadRearm();
      } else if (ev.event === "error") {
        if (windowModeRef.current === "bubble") {
          handleSetMode("bubble_chat");
        }
        setBubbleHandsFree((prev) => ({
          ...prev,
          streaming: false,
          error: String(ev.data.message || "Gagal menghasilkan jawaban."),
        }));
        scheduleContinuousVadRearm();
      }
    })
      .then((fn) => {
        unlisten = fn;
      })
      .catch(() => {});
    return () => {
      if (unlisten) unlisten();
    };
  }, [windowMode, handleSetMode, bumpMemoryRevision, refreshRuntime, scheduleContinuousVadRearm]);

  // Fast 250ms polling while Hands-Free Orb/Bubble is RECORDING or TRANSCRIBING -> opens speech bubble with ONLY CASSANDRA's response!
  useEffect(() => {
    if (windowMode !== "bubble" && windowMode !== "bubble_chat") return;
    const vs = bubbleHandsFree.voiceStatus;
    if (!vs?.recording && !vs?.transcribing) return;
    let alive = true;
    const tick = async () => {
      try {
        const st = await coreApi.voiceInputStatus();
        if (!alive) return;
        setBubbleHandsFree((prev) => ({
          ...prev,
          voiceStatus: st,
          error: st.state === "ERROR" && st.last_error ? st.last_error : prev.error,
        }));
        if (st.state === "ERROR" && st.last_error && windowModeRef.current === "bubble") {
          await handleSetMode("bubble_chat");
        }
        const res = st.last_result;
        if (!st.recording && !st.transcribing && res && res.job_id && res.job_id !== handledBubbleVoiceJobId.current) {
          handledBubbleVoiceJobId.current = res.job_id;
          await refreshRuntime();
          if (res.error) {
            setBubbleHandsFree((prev) => ({ ...prev, replyText: "", error: res.error }));
            if (windowModeRef.current === "bubble") {
              await handleSetMode("bubble_chat");
            }
            scheduleContinuousVadRearm();
          } else if (res.transcript.trim()) {
            const clean = res.transcript.trim();
            // Refresh the 5-minute continuous VAD idle window on every actual spoken turn
            if (handsFreeUntilRef.current > 0) {
              handsFreeUntilRef.current = Date.now() + HANDSFREE_VAD_WINDOW_MS;
            }
            setBubbleHandsFree((prev) => ({
              ...prev,
              replyText: "",
              streaming: true,
              error: null,
            }));
            // Pop open the clean speech bubble (shows subtle "..." until first CASSANDRA token arrives)
            if (windowModeRef.current === "bubble") {
              await handleSetMode("bubble_chat");
            }
            try {
              await startChatStream({
                message: clean,
                image_paths: [],
                auto_vision_switch: false,
                return_to_primary_after_vision: false,
              });
            } catch (err) {
              setBubbleHandsFree((prev) => ({
                ...prev,
                streaming: false,
                error: err instanceof Error ? err.message : String(err),
              }));
              scheduleContinuousVadRearm();
            }
          } else if (res.stop_reason === "no_speech") {
            // 5-minute standby window naturally expired -> stay quiet & mic released
            handsFreeUntilRef.current = 0;
          } else {
            // Brief non-speech noise -> keep listening within remaining 5-min VAD window
            scheduleContinuousVadRearm();
          }
        }
      } catch {
        /* retry next tick */
      }
    };
    const tid = window.setInterval(tick, 250);
    return () => {
      alive = false;
      window.clearInterval(tid);
    };
  }, [windowMode, bubbleHandsFree.voiceStatus?.recording, bubbleHandsFree.voiceStatus?.transcribing, handleSetMode, refreshRuntime, scheduleContinuousVadRearm]);

  // React immediately when backend emits a new WAKE_DETECTED event (never elevates identity/auth)
  useEffect(() => {
    const ww = runtime?.wake_word;
    if (!ww) return;
    const ev = ww.last_wake_event;
    if (!wakeBaselineReady.current) {
      wakeBaselineReady.current = true;
      lastSeenWakeEventId.current = ev?.event_id ?? "";
      return;
    }
    if (ev && ev.event_id && ev.event_id !== lastSeenWakeEventId.current) {
      lastSeenWakeEventId.current = ev.event_id;
      if (windowMode === "bubble" || windowMode === "bubble_chat") {
        // Wake word once opens a full 5-minute continuous Silero VAD window (no need to repeat wake word!)
        startBubbleVoiceCapture(true);
      } else {
        setWakeBanner(
          `Wake phrase terdeteksi ("${ev.active_phrase}", skor ${ev.score.toFixed(2)}) — mendengarkan input suara untuk Gemma 4 Audio...`,
        );
        setSection("chat");
        setWakeVoiceTriggerId((n) => n + 1);
        if (wakeBannerTimer.current !== null) {
          window.clearTimeout(wakeBannerTimer.current);
        }
        wakeBannerTimer.current = window.setTimeout(() => {
          setWakeBanner(null);
          wakeBannerTimer.current = null;
        }, 4500);
      }
    }
  }, [runtime?.wake_word, windowMode, startBubbleVoiceCapture]);

  useEffect(() => {
    return () => {
      if (wakeBannerTimer.current !== null) {
        window.clearTimeout(wakeBannerTimer.current);
      }
      if (rearmTimerRef.current !== null) {
        window.clearTimeout(rearmTimerRef.current);
      }
    };
  }, []);

  const handleSelectNav = useCallback(
    async (id: NavSection) => {
      setSection(id);
      if (windowMode === "panel" && id !== "chat") {
        // Management views (Memory, People, Knowledge, Research, Settings) auto-expand cleanly to Workspace
        await handleSetMode("workspace");
      }
    },
    [windowMode, handleSetMode],
  );

  const startupReady = runtime?.startup.status === "ready";
  const showOverlay = !dismissedOverlay && (!bridge?.connected || !startupReady);

  const handleRetryStartup = async () => {
    try {
      await coreApi.triggerStartup();
      await refreshRuntime();
    } catch {
      /* handled on next poll */
    }
  };

  // Mode 1 & 2: Transparent Floating Orb ("bubble") or Response-Only Speech Bubble ("bubble_chat")
  if (windowMode === "bubble" || windowMode === "bubble_chat") {
    return (
      <FloatingBubble
        mode={windowMode}
        theme={theme}
        bridge={bridge}
        runtime={runtime}
        handsFree={bubbleHandsFree}
        onOpenPanel={() => {
          stopContinuousHandsFree();
          handleSetMode("panel");
        }}
        onCloseBubbleChat={() => {
          // Dismiss reply card back to orb while keeping 5-min continuous VAD active if enabled
          setBubbleHandsFree((prev) => ({ ...prev, replyText: "", error: null }));
          handleSetMode("bubble");
        }}
        onStopVoice={stopBubbleVoiceCapture}
      />
    );
  }

  const isPanel = windowMode === "panel";

  // Mode 2 (Floating Panel 430x680) & Mode 3 (Full Workspace 1220x820)
  return (
    <div className="h-screen w-screen p-1 bg-transparent overflow-hidden">
      <div className="flex h-full w-full flex-col overflow-hidden rounded-2xl border border-slate-300/80 dark:border-slate-700/80 bg-white dark:bg-slate-950 text-slate-900 dark:text-slate-100 shadow-2xl">
        <TitleBar
          mode={windowMode}
          pinned={pinned}
          bridge={bridge}
          runtime={runtime}
          onSetMode={handleSetMode}
          onTogglePin={handleTogglePin}
          onToggleMicMute={handleToggleMicMute}
        />

        {wakeBanner && (
          <div className="shrink-0 flex items-center justify-between gap-2 bg-amber-500/15 border-b border-amber-500/30 px-3 py-1.5 text-[11px] text-amber-600 dark:text-amber-300">
            <div className="flex items-center gap-1.5 min-w-0">
              <Mic className="h-3.5 w-3.5 shrink-0 animate-pulse" />
              <span className="truncate">{wakeBanner}</span>
            </div>
            <button
              type="button"
              onClick={() => setWakeBanner(null)}
              className="text-[10px] font-semibold underline shrink-0"
            >
              Tutup
            </button>
          </div>
        )}

        <div className="relative flex flex-1 min-h-0 overflow-hidden">
          {/* Left navigation rail (Full Workspace mode) */}
          {!isPanel && (
            <nav className="w-48 shrink-0 border-r border-slate-200 dark:border-slate-800/80 bg-slate-100/70 dark:bg-slate-900/70 flex flex-col justify-between py-3 px-2.5">
              <div className="space-y-1">
                {NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  const active = section === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => handleSelectNav(item.id)}
                      className={`w-full flex items-center gap-3 rounded-xl px-3 py-2.5 text-xs font-medium transition ${
                        active
                          ? "bg-brand-600 text-white shadow-sm"
                          : "text-slate-600 dark:text-slate-400 hover:bg-slate-200/70 dark:hover:bg-slate-800/70 hover:text-slate-900 dark:hover:text-slate-100"
                      }`}
                    >
                      <Icon className="h-4 w-4 shrink-0" />
                      <span>{item.label}</span>
                    </button>
                  );
                })}
              </div>

              <div className="space-y-2 px-0.5">
                <button
                  onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
                  className="w-full flex items-center gap-2.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white/80 dark:bg-slate-950/60 px-3 py-2 text-xs text-slate-600 dark:text-slate-300 hover:border-brand-500/50 transition"
                >
                  {theme === "dark" ? (
                    <Sun className="h-3.5 w-3.5 text-amber-400" />
                  ) : (
                    <Moon className="h-3.5 w-3.5 text-brand-600" />
                  )}
                  <span>{theme === "dark" ? "Light Theme" : "Dark Theme"}</span>
                </button>

                <div className="flex items-center gap-2 rounded-xl bg-white/70 dark:bg-slate-950/60 border border-slate-200 dark:border-slate-800 px-3 py-2 text-[10px]">
                  <span
                    className={`h-2 w-2 rounded-full shrink-0 ${
                      runtime?.is_loaded ? "bg-emerald-500" : bridge?.connected ? "bg-amber-400" : "bg-slate-400"
                    }`}
                  />
                  <span className="truncate text-slate-600 dark:text-slate-300">
                    {runtime?.is_loaded
                      ? runtime.full_vram_resident
                        ? "Full-VRAM Online"
                        : "Hybrid Online"
                      : bridge?.connected
                        ? "Core Ready"
                        : "Connecting..."}
                  </span>
                </div>
              </div>
            </nav>
          )}

          {/* Active view container */}
          <main className="flex-1 min-w-0 min-h-0 overflow-hidden flex flex-col">
            <div className="flex-1 min-h-0 overflow-hidden">
              {section === "chat" && (
                <ChatView
                  runtime={runtime}
                  speaker={speaker ?? runtime?.speaker ?? null}
                  onSpeakerChange={setSpeaker}
                  onConfirmOwner={handleConfirmOwner}
                  confirmingOwner={confirmingOwner}
                  onRefreshRuntime={refreshRuntime}
                  onMemoryMutated={bumpMemoryRevision}
                  compact={isPanel}
                  wakeVoiceTriggerId={wakeVoiceTriggerId}
                />
              )}
              {section === "memory" && (
                <MemoryView
                  speaker={speaker ?? runtime?.speaker ?? null}
                  onConfirmOwner={handleConfirmOwner}
                  confirmingOwner={confirmingOwner}
                  memoryRevision={memoryRevision}
                />
              )}
              {section === "people" && (
                <PeopleView
                  speaker={speaker ?? runtime?.speaker ?? null}
                  onConfirmOwner={handleConfirmOwner}
                  confirmingOwner={confirmingOwner}
                  memoryRevision={memoryRevision}
                />
              )}
              {section === "knowledge" && <KnowledgeView />}
              {section === "research" && <ResearchView onRefreshRuntime={refreshRuntime} />}
              {section === "settings" && (
                <SettingsView
                  theme={theme}
                  onToggleTheme={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
                  runtime={runtime}
                  onRefreshRuntime={refreshRuntime}
                />
              )}
            </div>

            {/* Compact bottom quick-nav bar in Floating Panel mode */}
            {isPanel && (
              <footer className="h-10 shrink-0 border-t border-slate-200 dark:border-slate-800/90 bg-slate-50/90 dark:bg-slate-900/90 px-2 flex items-center justify-around">
                {NAV_ITEMS.map((item) => {
                  const Icon = item.icon;
                  const active = section === item.id;
                  return (
                    <button
                      key={item.id}
                      onClick={() => handleSelectNav(item.id)}
                      title={item.id === "chat" ? "Chat" : `${item.label} (buka di Full Workspace)`}
                      className={`flex items-center gap-1 rounded-lg px-2 py-1 text-[11px] font-medium transition ${
                        active
                          ? "bg-brand-600/15 text-brand-600 dark:text-brand-400"
                          : "text-slate-500 hover:bg-slate-200/70 dark:hover:bg-slate-800 hover:text-slate-900 dark:hover:text-slate-100"
                      }`}
                    >
                      <Icon className="h-3.5 w-3.5" />
                      {active && <span>{item.label}</span>}
                    </button>
                  );
                })}
                <button
                  onClick={() => setTheme((t) => (t === "dark" ? "light" : "dark"))}
                  title="Ganti Tema"
                  className="p-1.5 rounded-lg text-slate-500 hover:bg-slate-200/70 dark:hover:bg-slate-800"
                >
                  {theme === "dark" ? (
                    <Sun className="h-3.5 w-3.5 text-amber-400" />
                  ) : (
                    <Moon className="h-3.5 w-3.5 text-brand-600" />
                  )}
                </button>
              </footer>
            )}
          </main>

          {showOverlay && (
            <StartupOverlay
              bridge={bridge}
              runtime={runtime}
              onRetry={handleRetryStartup}
              onDismiss={() => setDismissedOverlay(true)}
            />
          )}
        </div>
      </div>
    </div>
  );
}
