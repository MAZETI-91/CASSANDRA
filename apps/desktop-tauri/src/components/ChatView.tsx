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
  Mic,
  PanelRight,
  RefreshCw,
  RotateCcw,
  Send,
  Sparkles,
  Square,
  X,
} from "lucide-react";
import { coreApi, listenChatEvents, pickImageFiles, startChatStream } from "../api";
import { SpeakerBadge } from "./SpeakerBadge";
import type {
  ChatMessage,
  MemoryPipelineTraceItem,
  ModelProfileItem,
  ProfilesResponse,
  RuntimeStatus,
  SpeakerView,
  VoiceInputStatus,
} from "../types";

interface Props {
  runtime: RuntimeStatus | null;
  speaker?: SpeakerView | null;
  onSpeakerChange?: (sp: SpeakerView) => void;
  onConfirmOwner?: () => void;
  confirmingOwner?: boolean;
  onRefreshRuntime: () => Promise<void>;
  onMemoryMutated?: () => void;
  compact?: boolean;
  wakeVoiceTriggerId?: number;
}

export function ChatView({
  runtime,
  speaker = null,
  onSpeakerChange,
  onConfirmOwner,
  confirmingOwner = false,
  onRefreshRuntime,
  onMemoryMutated,
  compact = false,
  wakeVoiceTriggerId = 0,
}: Props) {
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

  const [voiceStatus, setVoiceStatus] = useState<VoiceInputStatus | null>(runtime?.voice_input ?? null);
  const [autoSendVoice, setAutoSendVoice] = useState<boolean>(
    () => localStorage.getItem("cassandra_voice_auto_send") !== "false",
  );
  const [voiceAutoStop, setVoiceAutoStop] = useState<boolean>(
    () => localStorage.getItem("cassandra_voice_auto_stop") !== "false",
  );
  const handledVoiceJobId = useRef<string>(runtime?.voice_input?.last_result?.job_id ?? "");
  const handledWakeTriggerId = useRef<number>(wakeVoiceTriggerId);

  const [profilesData, setProfilesData] = useState<ProfilesResponse | null>(null);
  const [switcherOpen, setSwitcherOpen] = useState(false);
  const [switchingModel, setSwitchingModel] = useState(false);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [eventsLog, setEventsLog] = useState<Array<{ ts_utc: string; type: string; detail: string }>>([]);
  const [memoryTraces, setMemoryTraces] = useState<MemoryPipelineTraceItem[]>([]);

  const bottomRef = useRef<HTMLDivElement>(null);

  const loadSession = async () => {
    try {
      const sess = await coreApi.getCurrentSession();
      setMessages(sess.messages);
      setMemoriesSavedTotal(sess.memories_saved_count);
      if (sess.speaker && onSpeakerChange) {
        onSpeakerChange(sess.speaker);
      }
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
      if ((speaker ?? runtime?.speaker)?.can_administer) {
        coreApi
          .getMemoryTraces(8)
          .then((r) => setMemoryTraces((r.traces ?? []).slice().reverse()))
          .catch(() => setMemoryTraces([]));
      }
    }
  }, [inspectorOpen, messages.length, speaker?.can_administer, runtime?.speaker?.can_administer]);

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, streamText, liveStatus]);

  useEffect(() => {
    let unlisten: (() => void) | null = null;
    listenChatEvents((ev) => {
      if (ev.event === "status") {
        setLiveStatus(String(ev.data.message ?? ""));
      } else if (ev.event === "speaker") {
        const sp = ev.data as unknown as SpeakerView;
        if (sp && sp.name && onSpeakerChange) {
          onSpeakerChange(sp);
        }
      } else if (ev.event === "token") {
        setStreamText((prev) => prev + String(ev.data.delta ?? ""));
      } else if (ev.event === "memory_write") {
        const mwStatus = String(ev.data.status ?? "");
        const mwCount = Number(ev.data.saved_count ?? 0);
        if (typeof ev.data.memories_saved_total === "number") {
          setMemoriesSavedTotal(ev.data.memories_saved_total);
        }
        if ((mwStatus === "PERSISTED" || mwStatus === "UPDATED" || mwCount > 0) && onMemoryMutated) {
          onMemoryMutated();
        }
      } else if (ev.event === "done") {
        const msg = ev.data.message as ChatMessage | undefined;
        const followup = ev.data.followup_message as ChatMessage | undefined;
        const sp = ev.data.speaker as SpeakerView | undefined;
        const opStatus = String(ev.data.memory_operation_status ?? msg?.meta?.memory_operation_status ?? "");
        if (sp && sp.name && onSpeakerChange) {
          onSpeakerChange(sp);
        }
        if (msg || followup) {
          setMessages((prev) => [
            ...prev,
            ...(msg ? [msg] : []),
            ...(followup ? [followup] : []),
          ]);
        }
        if (typeof ev.data.memories_saved_total === "number") {
          setMemoriesSavedTotal(ev.data.memories_saved_total);
        }
        if (
          (opStatus === "PERSISTED" ||
            opStatus === "UPDATED" ||
            (msg?.meta?.memory_saved_count ?? 0) > 0) &&
          onMemoryMutated
        ) {
          onMemoryMutated();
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
  }, [onRefreshRuntime, onSpeakerChange, onMemoryMutated]);

  const handleResetSession = async () => {
    if (streaming || resettingSession) return;
    setResettingSession(true);
    setErrorBanner(null);
    try {
      const res = await coreApi.resetSession();
      setMessages(res.session.messages);
      setMemoriesSavedTotal(res.session.memories_saved_count);
      if (res.session.speaker && onSpeakerChange) {
        onSpeakerChange(res.session.speaker);
      }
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

  const sendUserMessage = async (rawText: string, images: string[] = []) => {
    const trimmed = rawText.trim();
    if ((!trimmed && images.length === 0) || streaming) return;
    setErrorBanner(null);
    setSessionNotice(null);

    const optimisticUser: ChatMessage = {
      message_id: `tmp-${Date.now()}`,
      role: "user",
      content: trimmed || "[Lampiran Gambar]",
      image_paths: [...images],
      meta: {},
      created_at: new Date().toISOString(),
    };
    const imgsToSend = [...images];

    setMessages((prev) => [...prev, optimisticUser]);
    setInput("");
    setAttachedImages([]);
    setStreaming(true);
    setStreamText("");
    setLiveStatus(null);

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

  const handleSend = async () => {
    await sendUserMessage(input, attachedImages);
  };

  const handleStartVoiceInput = async (modeOverride?: "auto_vad" | "manual") => {
    if (streaming || voiceStatus?.recording || voiceStatus?.transcribing) return;
    const chosenMode = modeOverride ?? (voiceAutoStop ? "auto_vad" : "manual");
    setErrorBanner(null);
    setSessionNotice(null);
    try {
      const res = await coreApi.voiceInputStart({
        mode: chosenMode,
        silence_timeout_s: 2.4,
        no_speech_timeout_s: 10.0,
        max_duration_s: 180.0,
        language_hint: "id",
      });
      setVoiceStatus(res.voice_input);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const handleStopVoiceInput = async () => {
    try {
      const res = await coreApi.voiceInputStop(false);
      setVoiceStatus(res.voice_input);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  const handleCancelVoiceInput = async () => {
    try {
      const res = await coreApi.voiceInputCancel();
      setVoiceStatus(res.voice_input);
    } catch (err) {
      setErrorBanner(err instanceof Error ? err.message : String(err));
    }
  };

  // Persist Auto-Send & Auto-Stop Voice preferences
  useEffect(() => {
    localStorage.setItem("cassandra_voice_auto_send", autoSendVoice ? "true" : "false");
  }, [autoSendVoice]);

  useEffect(() => {
    localStorage.setItem("cassandra_voice_auto_stop", voiceAutoStop ? "true" : "false");
  }, [voiceAutoStop]);

  // Hands-free trigger from Wake Word detection
  useEffect(() => {
    if (wakeVoiceTriggerId > handledWakeTriggerId.current) {
      handledWakeTriggerId.current = wakeVoiceTriggerId;
      handleStartVoiceInput("auto_vad");
    }
  }, [wakeVoiceTriggerId]);

  // Fast 250 ms polling while RECORDING or TRANSCRIBING so live audio level, VAD & transcript stay snappy
  useEffect(() => {
    if (!voiceStatus?.recording && !voiceStatus?.transcribing) return;
    let alive = true;
    const tick = async () => {
      try {
        const st = await coreApi.voiceInputStatus();
        if (!alive) return;
        setVoiceStatus(st);
        if (st.state === "ERROR" && st.last_error) {
          setErrorBanner(st.last_error);
        }
        const res = st.last_result;
        if (!st.recording && !st.transcribing && res && res.job_id && res.job_id !== handledVoiceJobId.current) {
          handledVoiceJobId.current = res.job_id;
          await onRefreshRuntime();
          if (res.error) {
            setErrorBanner(res.error);
          } else if (res.transcript.trim()) {
            const clean = res.transcript.trim();
            setSessionNotice(
              `Gemma Audio STT (${(res.transcribe_ms / 1000).toFixed(2)} dtk): "${clean.slice(0, 72)}${clean.length > 72 ? "…" : ""}"`,
            );
            if (autoSendVoice) {
              sendUserMessage(clean, attachedImages);
            } else {
              setInput((prev) => (prev.trim() ? `${prev.trim()} ${clean}` : clean));
            }
          } else if (res.stop_reason === "no_speech") {
            setSessionNotice("Tidak ada suara yang terdeteksi.");
          } else {
            setSessionNotice("Suara terlalu pelan atau tidak terdengar ucapan yang jelas.");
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
  }, [voiceStatus?.recording, voiceStatus?.transcribing, autoSendVoice, attachedImages, onRefreshRuntime]);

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

        {/* Active Speaker Identity & Verification Badge (P0) */}
        <SpeakerBadge
          speaker={speaker ?? runtime?.speaker}
          onConfirmOwner={onConfirmOwner}
          confirming={confirmingOwner}
          compact={compact}
        />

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

                    {m.role === "user" && m.meta?.is_visitor_message && m.meta?.speaker_name && (
                      <div className="mb-1 flex items-center gap-1.5 text-[10px] font-medium text-white/80">
                        <span>{m.meta.speaker_name}</span>
                        <span>·</span>
                        <span>klaim teks</span>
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
                        {m.meta.is_local_identity_reply && (
                          <span className="rounded bg-sky-500/15 text-sky-600 dark:text-sky-300 px-1.5 py-0.5 font-medium">
                            Identitas & Privasi Lokal
                          </span>
                        )}
                        {m.meta.deliberate_telemetry?.response_depth && (
                          <span
                            title={`Depth: ${m.meta.deliberate_telemetry.response_depth} · ${m.meta.deliberate_telemetry.detected_intent_count} intent · ${m.meta.deliberate_telemetry.validation_result}`}
                            className={`rounded px-1.5 py-0.5 font-mono font-semibold uppercase tracking-wide ${
                              m.meta.deliberate_telemetry.response_depth === "DEEP"
                                ? "bg-violet-500/15 text-violet-600 dark:text-violet-300"
                                : m.meta.deliberate_telemetry.response_depth === "DELIBERATE"
                                  ? "bg-amber-500/15 text-amber-600 dark:text-amber-300"
                                  : "bg-slate-100 dark:bg-slate-800 text-slate-500 dark:text-slate-400"
                            }`}
                          >
                            {m.meta.deliberate_telemetry.response_depth}
                          </span>
                        )}
                        {m.meta.tokens_per_second ? (
                          <span className="font-mono rounded bg-slate-100 dark:bg-slate-800 px-1.5 py-0.5">
                            {m.meta.tokens_per_second} tok/s · {Math.round(m.meta.latency_ms ?? 0)} ms
                          </span>
                        ) : null}
                        {(() => {
                          const wt = m.meta?.memory_write_trace;
                          const opStatus = m.meta?.memory_operation_status;
                          const factsCreated = wt?.facts_created ?? ((wt?.created_count ?? 0) + (wt?.people_saved ?? 0));
                          const factsUpdated = wt?.facts_updated ?? (wt?.updated_count ?? 0);
                          const episodesSaved = wt?.episodes_saved ?? 0;
                          const threadsUpdated = wt?.threads_updated ?? 0;
                          const sensitiveSaved = wt?.sensitive_saved ?? 0;
                          const verifiedFactCount = wt?.verified_fact_ids?.length ?? 0;
                          const hasStructuredBreakdown =
                            wt != null &&
                            (factsCreated > 0 ||
                              factsUpdated > 0 ||
                              episodesSaved > 0 ||
                              threadsUpdated > 0 ||
                              sensitiveSaved > 0);
                          const verifiedTitle = m.meta?.memory_verified_in_db
                            ? "Terverifikasi lewat read-back SQLite lokal"
                            : "Diproses oleh pipeline memori lokal";

                          return (
                            <>
                              {hasStructuredBreakdown ? (
                                <>
                                  {factsCreated > 0 && (
                                    <span
                                      title={verifiedTitle}
                                      className="inline-flex items-center gap-1 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 px-1.5 py-0.5 font-medium"
                                    >
                                      <Brain className="h-2.5 w-2.5" />
                                      {factsCreated} fakta tersimpan
                                    </span>
                                  )}
                                  {factsUpdated > 0 && (
                                    <span
                                      title={verifiedTitle}
                                      className="inline-flex items-center gap-1 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 px-1.5 py-0.5 font-medium"
                                    >
                                      <Brain className="h-2.5 w-2.5" />
                                      {factsUpdated} fakta diperbarui
                                    </span>
                                  )}
                                  {sensitiveSaved > 0 && (
                                    <span
                                      title={verifiedTitle}
                                      className="inline-flex items-center gap-1 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 px-1.5 py-0.5 font-medium"
                                    >
                                      <Brain className="h-2.5 w-2.5" />
                                      {sensitiveSaved} data sensitif tersimpan
                                    </span>
                                  )}
                                  {episodesSaved > 0 && (
                                    <span
                                      title="Disimpan sebagai cerita/episode (bukan fakta terstruktur)"
                                      className="inline-flex items-center gap-1 rounded bg-sky-500/15 text-sky-600 dark:text-sky-300 px-1.5 py-0.5 font-medium"
                                    >
                                      {episodesSaved} episode tersimpan
                                    </span>
                                  )}
                                  {threadsUpdated > 0 && (
                                    <span
                                      title="Topik percakapan diperbarui di SQLite lokal"
                                      className="inline-flex items-center gap-1 rounded bg-indigo-500/15 text-indigo-600 dark:text-indigo-300 px-1.5 py-0.5 font-medium"
                                    >
                                      Thread diperbarui
                                    </span>
                                  )}
                                </>
                              ) : savedCount > 0 ? (
                                <span
                                  title={verifiedTitle}
                                  className="inline-flex items-center gap-1 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 px-1.5 py-0.5 font-medium"
                                >
                                  <Brain className="h-2.5 w-2.5" />
                                  {opStatus === "UPDATED" ? "Memori diperbarui" : "Tersimpan ke DB"} ({savedCount}
                                  {savedCats.length ? `: ${savedCats.join(", ")}` : ""})
                                </span>
                              ) : null}

                              {!hasStructuredBreakdown &&
                                savedCount === 0 &&
                                opStatus === "DUPLICATE" &&
                                wt?.explicit_save_requested &&
                                verifiedFactCount > 0 && (
                                  <span
                                    title={verifiedTitle}
                                    className="inline-flex items-center gap-1 rounded bg-emerald-500/15 text-emerald-600 dark:text-emerald-400 px-1.5 py-0.5 font-medium"
                                  >
                                    <Brain className="h-2.5 w-2.5" />
                                    {verifiedFactCount} fakta terverifikasi di DB
                                  </span>
                                )}

                              {!hasStructuredBreakdown &&
                                savedCount === 0 &&
                                opStatus === "NO_CANDIDATE" &&
                                wt?.explicit_save_requested &&
                                !wt?.clarification_needed && (
                                  <span className="inline-flex items-center gap-1 rounded bg-slate-500/15 text-slate-600 dark:text-slate-300 px-1.5 py-0.5 font-medium">
                                    Tidak ada fakta baru
                                  </span>
                                )}

                              {savedCount === 0 && opStatus === "FAILED" && (
                                <span className="inline-flex items-center gap-1 rounded bg-rose-500/15 text-rose-600 dark:text-rose-400 px-1.5 py-0.5 font-medium">
                                  <AlertCircle className="h-2.5 w-2.5" />
                                  Gagal menyimpan
                                </span>
                              )}

                              {savedCount === 0 && opStatus === "REJECTED_BY_POLICY" && (
                                <span
                                  title="Kandidat fakta tidak disimpan karena kebijakan privasi atau mode tamu aktif"
                                  className="inline-flex items-center gap-1 rounded bg-amber-500/15 text-amber-600 dark:text-amber-300 px-1.5 py-0.5 font-medium"
                                >
                                  Ditolak kebijakan privasi
                                </span>
                              )}
                            </>
                          );
                        })()}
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

            {(voiceStatus?.recording || voiceStatus?.transcribing) && (
              <div
                className={`mb-2 flex flex-wrap items-center justify-between gap-2 rounded-xl border px-3 py-2 text-xs ${
                  voiceStatus.recording
                    ? "border-rose-500/40 bg-rose-500/10 text-rose-700 dark:text-rose-200"
                    : "border-brand-500/40 bg-brand-500/10 text-brand-700 dark:text-brand-200"
                }`}
              >
                <div className="flex items-center gap-2 min-w-0">
                  {voiceStatus.recording ? (
                    <span className="relative flex h-2.5 w-2.5 shrink-0">
                      <span className="animate-ping absolute inline-flex h-full w-full rounded-full bg-rose-500 opacity-75" />
                      <span className="relative inline-flex rounded-full h-2.5 w-2.5 bg-rose-500" />
                    </span>
                  ) : (
                    <Loader2 className="h-3.5 w-3.5 shrink-0 animate-spin text-brand-500" />
                  )}
                  <div className="min-w-0">
                    <div className="font-medium truncate">
                      {voiceStatus.recording
                        ? voiceStatus.speech_detected
                          ? `Merekam suara (${voiceStatus.elapsed_s.toFixed(1)}s) · Suara terdeteksi`
                          : `Mendengarkan (${voiceStatus.elapsed_s.toFixed(1)}s)... silakan bicara`
                        : voiceStatus.status_message || "Gemma 4 E4B sedang mentranskripsi suara..."}
                    </div>
                    {voiceStatus.recording && (
                      <div className="mt-1 h-1.5 w-36 overflow-hidden rounded-full bg-rose-500/20">
                        <div
                          className="h-full rounded-full bg-rose-500 transition-all duration-100"
                          style={{ width: `${Math.max(8, Math.round(voiceStatus.audio_level * 100))}%` }}
                        />
                      </div>
                    )}
                  </div>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <label
                    title="Jika OFF (Manual), rekaman tidak berhenti otomatis saat kamu jeda mikir (maks 3 menit)."
                    className="inline-flex items-center gap-1 text-[11px] cursor-pointer select-none opacity-90"
                  >
                    <input
                      type="checkbox"
                      checked={voiceAutoStop}
                      onChange={(e) => setVoiceAutoStop(e.target.checked)}
                      className="rounded border-slate-400"
                    />
                    Auto-stop VAD
                  </label>
                  <label className="inline-flex items-center gap-1 text-[11px] cursor-pointer select-none opacity-90">
                    <input
                      type="checkbox"
                      checked={autoSendVoice}
                      onChange={(e) => setAutoSendVoice(e.target.checked)}
                      className="rounded border-slate-400"
                    />
                    Auto-kirim
                  </label>
                  {voiceStatus.recording && (
                    <>
                      <button
                        type="button"
                        onClick={handleStopVoiceInput}
                        className="inline-flex items-center gap-1 rounded-lg bg-rose-600 px-2.5 py-1 text-[11px] font-semibold text-white hover:bg-rose-500 transition"
                      >
                        <Square className="h-2.5 w-2.5 fill-current" />
                        Selesai
                      </button>
                      <button
                        type="button"
                        onClick={handleCancelVoiceInput}
                        className="rounded-lg border border-rose-500/30 px-2 py-1 text-[11px] hover:bg-rose-500/15 transition"
                      >
                        Batal
                      </button>
                    </>
                  )}
                </div>
              </div>
            )}

            <div className="flex items-end gap-2">
              <button
                onClick={handleAttachImages}
                disabled={streaming || voiceStatus?.recording || voiceStatus?.transcribing}
                title="Lampirkan gambar (otomatis beralih ke Vision)"
                className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:border-brand-500 hover:text-brand-500 disabled:opacity-50 transition"
              >
                <ImagePlus className="h-4 w-4" />
              </button>

              <button
                type="button"
                onClick={() => (voiceStatus?.recording ? handleStopVoiceInput() : handleStartVoiceInput())}
                disabled={streaming || voiceStatus?.transcribing}
                title={
                  voiceStatus?.recording
                    ? "Klik untuk selesai merekam & transkripsi dengan Gemma 4 Audio"
                    : "Input suara lokal via Gemma 4 E4B Native Audio (hingga 3 menit, Ctrl+Shift+V untuk Hands-Free Bubble)"
                }
                className={`flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border transition disabled:opacity-50 ${
                  voiceStatus?.recording
                    ? "border-rose-500 bg-rose-500 text-white shadow-sm animate-pulse hover:bg-rose-600"
                    : voiceStatus?.transcribing
                      ? "border-brand-500/60 bg-brand-500/15 text-brand-500"
                      : "border-slate-200 dark:border-slate-800 bg-slate-50 dark:bg-slate-900 text-slate-600 dark:text-slate-300 hover:border-emerald-500 hover:text-emerald-500"
                }`}
              >
                {voiceStatus?.transcribing ? (
                  <Loader2 className="h-4 w-4 animate-spin" />
                ) : voiceStatus?.recording ? (
                  <Square className="h-3.5 w-3.5 fill-current" />
                ) : (
                  <Mic className="h-4 w-4" />
                )}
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
                placeholder={
                  voiceStatus?.recording
                    ? "Sedang mendengarkan suara..."
                    : "Cerita atau tanya sesuatu ke CASSANDRA..."
                }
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
          {(speaker ?? runtime?.speaker) && (
            <div>
              <h3 className="font-semibold text-slate-800 dark:text-slate-100">Konteks Pembicara</h3>
              <div className="mt-2 space-y-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950/60 p-3 text-[11px]">
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Pemilik Perangkat</span>
                  <span className="font-medium">{(speaker ?? runtime?.speaker)?.owner_name}</span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Pembicara Aktif</span>
                  <span className="font-medium">{(speaker ?? runtime?.speaker)?.name}</span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Status Identitas</span>
                  <span className="text-brand-500 font-medium">{(speaker ?? runtime?.speaker)?.status_label}</span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Bukti</span>
                  <span className="font-mono text-[10px]">{(speaker ?? runtime?.speaker)?.evidence}</span>
                </div>
              </div>
            </div>
          )}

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

          {lastAssistant?.meta?.deliberate_telemetry && (
            <div>
              <h3 className="font-semibold text-slate-800 dark:text-slate-100">Detail Deliberasi (Dev)</h3>
              <div className="mt-2 space-y-1.5 rounded-xl border border-slate-200 dark:border-slate-800 bg-white dark:bg-slate-950/60 p-3 font-mono text-[10px]">
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Response Depth</span>
                  <span className="font-semibold text-brand-500">
                    {lastAssistant.meta.deliberate_telemetry.response_depth}
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Intent Count</span>
                  <span>{lastAssistant.meta.deliberate_telemetry.detected_intent_count}</span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Validation</span>
                  <span
                    className={
                      lastAssistant.meta.deliberate_telemetry.validation_passed
                        ? "text-emerald-500 font-semibold"
                        : "text-amber-500 font-semibold"
                    }
                  >
                    {lastAssistant.meta.deliberate_telemetry.validation_result}
                    {lastAssistant.meta.deliberate_telemetry.revision_count > 0
                      ? ` (rev ${lastAssistant.meta.deliberate_telemetry.revision_count})`
                      : ""}
                  </span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Tool Rounds</span>
                  <span>{lastAssistant.meta.deliberate_telemetry.tool_rounds}</span>
                </div>
                <div className="flex justify-between gap-2">
                  <span className="text-slate-400">Prep Time</span>
                  <span>{Math.round(lastAssistant.meta.deliberate_telemetry.total_preparation_time_ms)} ms</span>
                </div>
                {lastAssistant.meta.deliberate_telemetry.required_answer_slots.length > 0 && (
                  <div className="pt-1 border-t border-slate-100 dark:border-slate-800/80">
                    <div className="text-slate-400 mb-0.5">Required Slots:</div>
                    <div className="text-slate-600 dark:text-slate-300 break-words">
                      {lastAssistant.meta.deliberate_telemetry.required_answer_slots.join(", ")}
                    </div>
                  </div>
                )}
                {lastAssistant.meta.deliberate_telemetry.retrieval_operations.length > 0 && (
                  <div className="pt-1 border-t border-slate-100 dark:border-slate-800/80">
                    <div className="text-slate-400 mb-0.5">Retrieval Ops:</div>
                    <div className="text-slate-600 dark:text-slate-300 break-words">
                      {lastAssistant.meta.deliberate_telemetry.retrieval_operations.join(", ")}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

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

          {(speaker ?? runtime?.speaker)?.can_administer && (
            <div>
              <h3 className="font-semibold text-slate-800 dark:text-slate-100">Trace Memori (Owner)</h3>
              {memoryTraces.length === 0 ? (
                <p className="mt-1.5 text-slate-400">Belum ada trace retrieval/write pada sesi ini.</p>
              ) : (
                <div className="mt-2 space-y-1.5">
                  {memoryTraces.slice(0, 5).map((tr, i) => (
                    <div
                      key={tr.request_id || i}
                      className="rounded-lg bg-white dark:bg-slate-950/60 border border-slate-200 dark:border-slate-800 p-2 font-mono text-[10px] space-y-0.5"
                    >
                      <div className="flex items-center justify-between gap-1">
                        <span className="font-semibold text-brand-500">{tr.write?.operation_status ?? "—"}</span>
                        <span className={tr.write?.verified_in_db ? "text-emerald-500" : "text-slate-400"}>
                          {tr.write?.verified_in_db ? "DB OK" : tr.retrieval?.retrieval_executed ? "READ" : "IDLE"}
                        </span>
                      </div>
                      {tr.retrieval?.source_classes?.length ? (
                        <div className="text-slate-500 dark:text-slate-400 truncate">
                          src: {tr.retrieval.source_classes.join(", ")}
                        </div>
                      ) : null}
                      {tr.retrieval?.selected_fact_keys?.length ? (
                        <div className="text-slate-600 dark:text-slate-300 truncate">
                          keys: {tr.retrieval.selected_fact_keys.join(", ")}
                        </div>
                      ) : null}
                      {tr.write?.persisted_keys?.length ? (
                        <div className="text-emerald-600 dark:text-emerald-400 truncate">
                          saved: {tr.write.persisted_keys.join(", ")}
                        </div>
                      ) : null}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}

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
