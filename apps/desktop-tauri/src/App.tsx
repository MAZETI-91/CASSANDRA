import { useCallback, useEffect, useState } from "react";
import {
  BookOpen,
  Brain,
  Globe,
  MessageSquare,
  Moon,
  Settings,
  Sun,
  Users,
} from "lucide-react";
import { coreApi, getCoreStatus, windowApi } from "./api";
import { ChatView } from "./components/ChatView";
import { FloatingBubble } from "./components/FloatingBubble";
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
  const bumpMemoryRevision = useCallback(() => setMemoryRevision((r) => r + 1), []);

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
    const timer = window.setInterval(poll, 1200);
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

  // Mode 1: Transparent Floating Bubble (startup default!)
  if (windowMode === "bubble") {
    return (
      <FloatingBubble
        bridge={bridge}
        runtime={runtime}
        onOpenPanel={() => handleSetMode("panel")}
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
        />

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
