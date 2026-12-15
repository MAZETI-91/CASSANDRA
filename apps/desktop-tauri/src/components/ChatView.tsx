import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  BookOpen,
  Brain,
  ChevronDown,
  Cpu,
  Eye,
  Globe,
  ImagePlus,
  Loader2,
  PanelRight,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  X,
} from "lucide-react";
import { coreApi, listenChatEvents, pickImageFiles, startChatStream } from "../api";
import type {
  ChatMessage,
  ModelProfileItem,
  ProfilesResponse,
  RuntimeStatus,
} from "../types";

interface Props {
  runtime: RuntimeStatus | null;
  onRefreshRuntime: () => Promise<void>;
  compact?: boolean;
}

export function ChatView({ runtime, onRefreshRuntime, compact = false }: Props) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [memoriesSavedTotal, setMemoriesSavedTotal] = useState(0);
  const [sessionNotice, setSessionNotice] = useState<string | null>(null);
  const [resettingSession, setResettingSession] = useState(false);

  const [input, setInput] = useState("");
  const [attachedImages, setAttachedImages] = useState<string[]>([]);
  const [returnAfterVision, setReturnAfterVision] = useState(false);

  const [streaming, setStreaming] = useState(false);
  const [streamText, setStreamText] = useState("");
  const [liveStatus, setLiveStatus] = useState<string | null>(null);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);

  const [profilesData, setProfilesData] = useState<ProfilesResponse | null>(null);
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [eventsLog, setEventsLog] = useState<Array<{ ts_utc: string; type: string; detail: string }>>([]);

  const bottomRef = useRef<HTMLDivElement>(null);

  const loadSession = async () => {
    try {
      const sess = await coreApi.getCurrentSession();
      setMessages(sess.messages);
      setMemoriesSavedTotal(sess.memories_saved_count);
    } catch {
      /* core still connecting */
    }
  };

  const loadProfiles = async () => {
    try {
      const p = await coreApi.runtimeProfiles();
      setProfilesData(p);
    } catch {
      /* ignore */
    }
  };

  // Load current single companion session whenever mounted OR once startup finishes
  useEffect(() => {
    loadSession();
    loadProfiles();
  }, [runtime?.startup.status]);

  useEffect(() => {
    if (inspectorOpen) {
      coreApi.runtimeEvents().then((r) => setEventsLog(r.events.slice(-15).reverse())).catch(() => {});
    }
  }, [inspectorOpen, messages.length]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamText, liveStatus]);

  useEffect(() => {
    let unlisten: (() => void) | null = null;
    listenChatEvents((ev) => {
      if (ev.event === "status") {
        setLiveStatus(String(ev.data.message ?? ""));
      } else if (ev.event === "token") {
        setStreamText((prev) => prev + String(ev.data.delta ?? ""));
      } else if (ev.event === "done") {
        const msg = ev.data.message as ChatMessage | undefined;
        if (msg) {
          setMessages((prev) => [...prev, msg]);
        }
        if (typeof ev.data.memories_saved_total === "number") {
          setMemoriesSavedTotal(ev.data.memories_saved_total);
        }
        setStreamText("");
        setLiveStatus(null);
        setStreaming(false);
        onRefreshRuntime();
      } else if (ev.event === "error") {
        setErrorBanner(String(ev.data.message ?? "Kesalahan inferensi."));
        setStreamText("");
        setLiveStatus(null);
        setStreaming(false);
      }
    }).then((fn) => {
      unlisten = fn;
    });
    return () => {
      if (unlisten) unlisten();
    };
  }, [onRefreshRuntime]);

  const handleResetSession = async () => {
    if (streaming || resettingSession) return;
    setResettingSession(true);
    setErrorBanner(null);
    try {
      const res = await coreApi.resetSession();
      setMessages(res.session.messages);
      setMemoriesSavedTotal(res.session.memories_saved_count);
      if (res.previous_consolidation?.consolidated && (res.previous_consolidation.turn_count ?? 0) > 0) {
        setSessionNotice(
          `Ringkasan sesi sebelumnya disimpan ke memori (${res.previous_consolidation.turn_count} pesan). Sesi baru dimulai!`,
        );
        window.setTimeout(() => setSessionNotice(null), 5000);
      }
    } catch (err) {
      setErrorBanner(String(err));
    } finally {
      setResettingSession(false);
    }
  };

  const handleAttachImages = async () => {
    const picked = await pickImageFiles();
    if (picked.length > 0) {
      setAttachedImages((prev) => Array.from(new Set([...prev, ...picked])));
    }
  };

  const handleSend = async () => {
    const trimmed = input.trim();
    if ((!trimmed && attachedImages.length === 0) || streaming) return;
    setErrorBanner(null);
    setSessionNotice(null);

    const optimisticUser: ChatMessage = {
      message_id: `tmp-${Date.now()}`,
      role: "user",
      content: trimmed || "[Lampiran Gambar]",
      image_paths: [...attachedImages],
      meta: {},
      created_at: new Date().toISOString(),
    };
    const imgsToSend = [...attachedImages];

    setMessages((prev) => [...prev, optimisticUser]);
    setInput("");
    setAttachedImages([]);
    setStreaming(true);
    setStreamText("");
    setLiveStatus("Menyiapkan konteks memori...");

    try {
      await startChatStream({
        message: trimmed,
        image_paths: imgsToSend,
        auto_vision_switch: true,
        return_to_primary_after_vision: returnAfterVision,
      });
    } catch (err) {
      setErrorBanner(String(err));
      setStreaming(false);
      setLiveStatus(null);
    }
  };

  const handleSwitchProfile = async (profile: ModelProfileItem) => {
    setSwitcherOpen(false);
    if (profile.is_active || switchingModel) return;
    setSwitchingModel(true);
    setErrorBanner(null);
    try {
      const res = await coreApi.switchModel(profile.model_id);
      if (!res.success) {
        setErrorBanner(res.error || res.message);
      }
      await onRefreshRuntime();
      await loadProfiles();
    } catch (err) {
      setErrorBanner(String(err));
    } finally {
      setSwitchingModel(false);
    }
  };

  const handleReturnPrimary = async () => {
    setSwitchingModel(true);
    setErrorBanner(null);
    try {
      const res = await coreApi.exitVision();
      if (!res.success) setErrorBanner(res.error || res.message);
      await onRefreshRuntime();
      await loadProfiles();
    } catch (err) {
      setErrorBanner(String(err));
    } finally {
      setSwitchingModel(false);
    }
  };

  const lastAssistant = [...messages].reverse().find((m) => m.role === "assistant" && !m.meta?.is_greeting);
  const residencyLabel =
    runtime?.residency_mode === "full_vram"
      ? "Full-VRAM"
      : runtime?.residency_mode === "hybrid"
        ? "Hybrid"
        : "Unloaded";

  return (
    <div className="flex h-full min-h-0 overflow-hidden">
      {/* Single Personal Companion Chat Pane (No multi-thread sidebar) */}
      <div className="flex-1 flex flex-col min-w-0 min-h-0">
        {/* Top runtime & session bar */}
        <header
          className={`${compact ? "h-11 px-3" : "h-13 px-5 py-2"} shrink-0 border-b border-slate-200 dark:border-slate-800/80 flex items-center justify-between gap-2 bg-white/80 dark:bg-slate-950/70 backdrop-blur`}
        >
          <div className="relative flex items-center gap-1.5 min-w-0">
            <button
              onClick={() => {
                loadProfiles();
                setSwitcherOpen((v) => !v);
              }}
              disabled={switchingModel || streaming}
              className="flex items-center gap-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-100/80 dark:bg-slate-900 px-2.5 py-1 text-xs font-medium text-slate-800 dark:text-slate-100 hover:border-brand-500/60 transition min-w-0"
            >
              {switchingModel ? (
                <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-brand-500" />
              ) : (
                <Cpu className="h-3.5 w-3.5 shrink-0 text-brand-500" />
              )}
              <span className={`truncate ${compact ? "max-w-[155px]" : "max-w-[240px]"}`}>
                {runtime?.display_name ?? "Memuat model..."}
              </span>
              {!compact && (
                <span
                  className={`rounded-md px-1.5 py-0.5 text-[10px] font-semibold uppercase tracking-wider ${
                    runtime?.residency_mode === "full_vram"
                      ? "bg-emerald-500/15 text-emerald-600 dark:text-emerald-400"
                      : runtime?.residency_mode === "hybrid"
                        ? "bg-amber-500/15 text-amber-600 dark:text-amber-400"
                        : "bg-slate-500/15 text-slate-500"
                  }`}
                >
                  {residencyLabel}
                </span>
              )}
              <ChevronDown className="h-3.5 w-3.5 shrink-0 text-slate-400" />
            </button>

            {switcherOpen && profilesData && (
              <div
                className={`absolute left-0 top-9 z-40 ${compact ? "w-[355px]" : "w-[390px]"} rounded-xl border border-slate-200 dark:border-slate-700 bg-white dark:bg-slate-900 p-2 shadow-2xl`}
              >
                <div className="px-2 py-1 text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                  Pilih Profil Runtime Lokal
                </div>
                <div className="mt-1 space-y-1">
                  {profilesData.profiles.map((p) => (
                    <button
                      key={p.model_id}
                      onClick={() => handleSwitchProfile(p)}
                      className={`w-full text-left rounded-lg p-2.5 text-xs transition ${
                        p.is_active
                          ? "bg-brand-500/15 border border-brand-500/40"
                          : "hover:bg-slate-100 dark:hover:bg-slate-800 border border-transparent"
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-semibold text-slate-800 dark:text-slate-100">{p.display_name}</span>
                        <span
                          className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                            p.is_full_vram
                              ? "bg-emerald-500/15 text-emerald-500"
                              : p.supports_vision
                                ? "bg-violet-500/15 text-violet-400"
                                : "bg-sky-500/15 text-sky-400"
                          }`}
                        >
                          {p.tier.toUpperCase()}
                        </span>
                      </div>
                      <div className="mt-1 flex items-center justify-between text-[11px] text-slate-500 dark:text-slate-400">
                        <span>
                          ctx {p.context_length} · {p.supports_vision ? "Vision" : "Text"}
                        </span>
                        <span className={p.preflight.ok ? "text-emerald-500" : "text-amber-500"}>
                          {p.preflight.ok ? "Siap dimuat" : "RAM/VRAM terbatas"}
                        </span>
                      </div>
                    </button>
                  ))}
                </div>
              </div>
            )}

            {runtime?.vision_enabled && (
              <button
                onClick={handleReturnPrimary}
                disabled={switchingModel || streaming}
                title="Kembali ke Gemma 4 E4B Full-VRAM Text"
                className="inline-flex items-center gap-1 rounded-lg bg-violet-500/15 px-2 py-1 text-[10px] font-medium text-violet-600 dark:text-violet-300 hover:bg-violet-500/25 transition shrink-0"
              >
                <RotateCcw className="h-3 w-3" />
                {compact ? "Full-VRAM" : "Kembali ke Full-VRAM Text"}
              </button>
            )}
          </div>

          <div className="flex items-center gap-2 text-[11px] text-slate-500 dark:text-slate-400">
            {memoriesSavedTotal > 0 && (
              <span
                title="Jumlah fakta/info penting yang otomatis tersimpan ke memori pada sesi ini"
                className="inline-flex items-center gap-1 rounded-lg bg-emerald-500/15 px-2 py-1 text-[10px] font-medium text-emerald-600 dark:text-emerald-400 shrink-0"
              >
                <Brain className="h-3 w-3" />
                {memoriesSavedTotal} tersimpan
              </span>
            )}

            {runtime?.memory && !compact && (
              <div className="hidden lg:flex items-center gap-2 font-mono bg-slate-100 dark:bg-slate-900 px-2.5 py-1 rounded-lg border border-slate-200 dark:border-slate-800">
                <span>
                  VRAM:{" "}
                  <strong className="text-slate-700 dark:text-slate-200">
                    {runtime.memory.vram_used_mb != null ? `${Math.round(runtime.memory.vram_used_mb)} MiB` : "—"}
                  </strong>
                </span>
                <span className="text-slate-400">|</span>
                <span>
                  RAM Bebas:{" "}
                  <strong className="text-slate-700 dark:text-slate-200">
                    {Math.round(runtime.memory.ram_available_mb)} MiB
                  </strong>
                </span>
              </div>
            )}

            <button
              onClick={handleResetSession}
              disabled={streaming || resettingSession}
              title="Simpan ringkasan & fakta sesi ini ke memori, lalu mulai sesi baru"
              className="inline-flex items-center gap-1 rounded-lg border border-slate-200 dark:border-slate-800 px-2 py-1 text-[11px] text-slate-500 hover:border-brand-500/50 hover:text-brand-500 disabled:opacity-40 transition shrink-0"
            >
              <RefreshCw className={`h-3 w-3 ${resettingSession ? "animate-spin" : ""}`} />
              {!compact && <span>Sesi Baru</span>}
            </button>

            {!compact && (
              <button
                onClick={() => setInspectorOpen((v) => !v)}
                className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-xs transition ${
                  inspectorOpen
                    ? "border-brand-500 bg-brand-500/10 text-brand-500"
                    : "border-slate-200 dark:border-slate-800 text-slate-500 hover:text-slate-800 dark:hover:text-slate-200"
                }`}
                title="Buka Inspector Konteks & Sumber"
              >
                <PanelRight className="h-3.5 w-3.5" />
                Inspector
              </button>
            )}
          </div>
        </header>

        {/* Notices */}
        {runtime?.startup.fallback_notice && (
          <div className="mx-3 mt-2.5 flex items-center gap-2 rounded-xl border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-700 dark:text-amber-300">
            <AlertCircle className="h-4 w-4 shrink-0" />
            <span>{runtime.startup.fallback_notice}</span>
          </div>
        )}
        {sessionNotice && (
          <div className="mx-3 mt-2.5 flex items-center gap-2 rounded-xl border border-emerald-500/35 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-700 dark:text-emerald-300">
            <Brain className="h-4 w-4 shrink-0" />
            <span>{sessionNotice}</span>
          </div>
        )}
        {errorBanner && (
          <div className="mx-3 mt-2.5 flex items-center justify-between gap-2 rounded-xl border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-xs text-rose-700 dark:text-rose-300">
            <span className="flex items-center gap-2">
              <AlertCircle className="h-4 w-4 shrink-0" />
              {errorBanner}
            </span>
            <button onClick={() => setErrorBanner(null)}>
              <X className="h-3.5 w-3.5" />
            </button>
          </div>
        )}

        {/* Single companion conversation stream */}
        <div className="flex-1 overflow-y-auto px-4 py-4">
          <div className={`${compact ? "space-y-3.5" : "mx-auto max-w-3xl space-y-4"}`}>
            {messages.map((m) => {
              const isGreeting = Boolean(m.meta?.is_greeting);
              const savedCount = m.meta?.memory_saved_count ?? 0;
              const savedCats = m.meta?.memory_saved_categories ?? [];
              return (
                <div key={m.message_id} className={`flex ${m.role === "user" ? "justify-end" : "justify-start"}`}>
                  <div
                    className={`${compact ? "max-w-[88%]" : "max-w-[78%]"} rounded-2xl px-3.5 py-2.5 text-sm leading-relaxed shadow-sm ${
                      m.role === "user"
                        ? "bg-brand-600 text-white"
                        : isGreeting
                          ? "border border-brand-500/30 bg-gradient-to-br from-brand-500/10 via-white to-sky-50/70 dark:from-brand-950/50 dark:via-slate-900 dark:to-slate-900 text-slate-800 dark:text-slate-100"
                          : "border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-900/90 text-slate-800 dark:text-slate-100"
                    }`}
                  >
                    {isGreeting && (
                      <div className="mb-1.5 flex items-center gap-1.5 text-[10px] font-semibold uppercase tracking-wider text-brand-600 dark:text-brand-400">
                        <Sparkles className="h-3 w-3" />
                        CASSANDRA · Sesi Baru
                      </div>
                    )}

                    {m.image_paths.length > 0 && (
                      <div className="mb-2 flex flex-wrap gap-1.5">
                        {m.image_paths.map((p) => (
                          <span
                            key={p}
                            className="inline-flex items-center gap-1 rounded-md bg-black/20 px-2 py-0.5 text-[11px]"
                          >
                            <Eye className="h-3 w-3" />
                            {p.split(/[\\/]/).pop()}
                          </span>
                        ))}
                      </div>
                    )}

                    <div className="whitespace-pre-wrap break-words">{m.content}</div>

                    {m.role === "assistant" && !isGreeting && m.meta && (
                      <div className="mt-2 flex flex-wrap items-center gap-1.5 pt-1.5 border-t border-slate-100 dark:border-slate-800/80 text-[10px] text-slate-500 dark:text-slate-400">
                        {m.meta.tokens_per_second ? (
                          <span className="font-mono rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5">
                            {m.meta.tokens_per_second} tok/s · {Math.round(m.meta.latency_ms ?? 0)} ms
                          </span>
                        ) : null}
                        {savedCount > 0 && (
                          <span className="inline-flex items-center gap-1 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 px-1.5 py-0.5 font-medium">
                            <Brain className="h-2.5 w-2.5" />
                            Disimpan ke memori ({savedCount}{savedCats.length ? `: ${savedCats.join(", ")}` : ""})
                          </span>
                        )}
                        {m.meta.rag_used_local_knowledge && (
                          <span className="inline-flex items-center gap-1 rounded bg-teal-500/15 text-teal-600 dark:text-teal-400 px-1.5 py-0.5 font-medium">
                            <BookOpen className="h-2.5 w-2.5" />
                            Local RAG
                          </span>
                        )}
                        {m.meta.rag_used_external_web && (
                          <span className="inline-flex items-center gap-1 rounded bg-sky-500/15 text-sky-600 dark:text-sky-400 px-1.5 py-0.5 font-medium">
                            <Globe className="h-2.5 w-2.5" />
                            Exa Web
                          </span>
                        )}
                        {(m.meta.rag_citations?.length ?? 0) > 0 && (
                          <span className="rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5">
                            {m.meta.rag_citations?.length} sumber
                          </span>
                        )}
                      </div>
                    )}
                  </div>
                </div>
              );
            })}

            {streaming && (
              <div className="flex justify-start">
                <div
                  className={`${compact ? "max-w-[88%]" : "max-w-[78%]"} rounded-2xl border border-brand-500/30 bg-white dark:bg-slate-900 px-3.5 py-2.5 text-sm leading-relaxed text-slate-800 dark:text-slate-100 shadow-sm`}
                >
                  {liveStatus && (
                    <div className="mb-1.5 flex items-center gap-2 text-xs text-brand-500">
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      <span>{liveStatus}</span>
                    </div>
                  )}
                  {streamText ? (
                    <div className="whitespace-pre-wrap break-words">{streamText}</div>
                  ) : (
                    <div className="h-4 w-24 animate-pulse rounded bg-slate-200 dark:bg-slate-800" />
                  )}
                </div>
              </div>
            )}
            <div ref={bottomRef} />
          </div>
        </div>

        {/* Composer */}
        <div className="shrink-0 border-t border-slate-200 dark:border-slate-800/80 bg-white/90 dark:bg-slate-950/90 p-3">
          <div className={compact ? "" : "mx-auto max-w-3xl"}>
            {attachedImages.length > 0 && (
              <div className="mb-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-violet-500/30 bg-violet-500/10 px-3 py-1.5 text-xs">
                <div className="flex flex-wrap gap-1.5">
                  {attachedImages.map((img) => (
                    <span
                      key={img}
                      className="inline-flex items-center gap-1 rounded-lg bg-violet-500/20 px-2 py-0.5 text-violet-700 dark:text-violet-200"
                    >
                      <Eye className="h-3 w-3" />
                      {img.split(/[\\/]/).pop()}
                      <button onClick={() => setAttachedImages((prev) => prev.filter((x) => x !== img))}>
                        <X className="h-3 w-3" />
                      </button>
                    </span>
                  ))}
                </div>
                <label className="flex items-center gap-1.5 text-[11px] text-slate-600 dark:text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={returnAfterVision}
                    onChange={(e) => setReturnAfterVision(e.target.checked)}
                    className="rounded border-slate-400"
                  />
                  Kembali ke Full-VRAM
                </label>
              </div>
            )}

            <div className="flex items-end gap-2">
              <button
                onClick={handleAttachImages}
                disabled={streaming}
                title="Lampirkan gambar (otomatis beralih ke Vision)"
                className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:border-brand-500 hover:text-brand-500 disabled:opacity-50 transition"
              >
                <ImagePlus className="h-4 w-4" />
              </button>

              <textarea
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    handleSend();
                  }
                }}
                rows={1}
                placeholder="Cerita atau tanya sesuatu ke CASSANDRA..."
                disabled={streaming}
                className="flex-1 resize-none rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900 px-3.5 py-2.5 text-sm text-slate-800 dark:text-slate-100 placeholder:text-slate-400 focus:border-brand-500 focus:outline-none max-h-36"
              />

              <button
                onClick={handleSend}
                disabled={streaming || (!input.trim() && attachedImages.length === 0)}
                className="flex h-10 items-center gap-1.5 rounded-xl bg-brand-600 px-3.5 text-xs font-medium text-white shadow-sm hover:bg-brand-500 disabled:opacity-40 transition"
              >
                {streaming ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                {!compact && <span>Kirim</span>}
              </button>
            </div>
          </div>
        </div>
      </div>

      {/* Optional Context & Provenance Inspector Drawer (Workspace only) */}
      {!compact && inspectorOpen && (
        <aside className="w-72 shrink-0 border-l border-slate-200 dark:border-slate-800/80 bg-slate-50/80 dark:bg-slate-900/50 p-4 overflow-y-auto space-y-4 text-xs">
          <div>
            <h3 className="font-semibold text-slate-800 dark:text-slate-100">Residency & Buffer GPU</h3>
            <div className="mt-2 space-y-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950/60 p-3 font-mono text-[11px]">
              <div className="flex justify-between">
                <span className="text-slate-400">CUDA0 Buffer</span>
                <span>{runtime?.cuda_model_buffer_mb?.toFixed(1) ?? "0.0"} MiB</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">CPU_Mapped</span>
                <span>{runtime?.cpu_mapped_buffer_mb?.toFixed(1) ?? "0.0"} MiB</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">CUDA_Host</span>
                <span>{runtime?.cuda_host_model_buffer_mb?.toFixed(1) ?? "0.0"} MiB</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Graph Splits</span>
                <span>{runtime?.graph_splits ?? "—"}</span>
              </div>
              <div className="flex justify-between">
                <span className="text-slate-400">Rust Scoring</span>
                <span className="text-emerald-500">{runtime?.rust_memory_backend?.active_backend ?? "—"}</span>
              </div>
            </div>
          </div>

          <div>
            <h3 className="font-semibold text-slate-800 dark:text-slate-100">Sitasi Turn Terakhir</h3>
            {(lastAssistant?.meta?.rag_citations?.length ?? 0) === 0 ? (
              <p className="mt-1.5 text-slate-400">Belum ada sitasi dokumen/web pada turn terakhir.</p>
            ) : (
              <div className="mt-2 space-y-2">
                {lastAssistant?.meta?.rag_citations?.map((c, i) => (
                  <div
                    key={i}
                    className="rounded-lg border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950/60 p-2.5"
                  >
                    <div className="font-medium text-slate-800 dark:text-slate-200 line-clamp-2">
                      {c.title || c.source_path || "Sumber"}
                    </div>
                    <div className="mt-1 text-[10px] text-slate-400 break-all">{c.url || c.source_path}</div>
                  </div>
                ))}
              </div>
            )}
          </div>

          <div>
            <h3 className="font-semibold text-slate-800 dark:text-slate-100">Aktivitas Runtime Terbaru</h3>
            <div className="mt-2 space-y-1.5">
              {eventsLog.map((ev, i) => (
                <div key={i} className="rounded-lg bg-white dark:bg-slate-950/50 border border-slate-200 dark:border-slate-800 p-2">
                  <div className="text-[10px] font-semibold uppercase text-brand-500">{ev.type}</div>
                  <div className="text-[11px] text-slate-600 dark:text-slate-300 mt-0.5">{ev.detail}</div>
                </div>
              ))}
            </div>
          </div>
        </aside>
      )}
    </div>
  );
}
