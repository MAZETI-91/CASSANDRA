import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { open } from "@tauri-apps/plugin-dialog";
import type {
  AppSettings,
  AudioInputDevice,
  CompanionSession,
  CoreBridgeStatus,
  EpisodeItem,
  InteractionRuleItem,
  KnowledgeDoc,
  KnowledgeHit,
  MemoryItem,
  MemoryPipelineTraceItem,
  PeopleListResponse,
  PersonItem,
  ProfilesResponse,
  ResearchStatus,
  RuntimeStatus,
  SpeakerView,
  VoiceInputStatus,
  WakeWordEvent,
  WakeWordStatus,
  WindowMode,
  WindowUiState,
} from "./types";

export const windowApi = {
  getState: () => invoke<WindowUiState>("get_window_ui_state"),
  setMode: (mode: WindowMode) => invoke<WindowUiState>("set_window_mode", { mode }),
  setPinned: (pinned: boolean) => invoke<WindowUiState>("set_always_on_top", { pinned }),
  startDrag: () => invoke<void>("start_window_drag"),
  minimize: () => invoke<void>("minimize_window"),
  close: () => invoke<void>("close_window"),
};

export async function getCoreStatus(): Promise<CoreBridgeStatus> {
  return invoke<CoreBridgeStatus>("get_core_status");
}

async function api<T>(method: "GET" | "POST" | "PATCH" | "DELETE", path: string, body?: unknown): Promise<T> {
  return invoke<T>("api_request", {
    method,
    path,
    body: body ?? null,
  });
}

export const coreApi = {
  runtimeStatus: () => api<RuntimeStatus>("GET", "/v1/runtime/status"),
  runtimeProfiles: () => api<ProfilesResponse>("GET", "/v1/runtime/profiles"),
  runtimeEvents: () =>
    api<{ events: Array<{ ts_utc: string; type: string; detail: string }>; session_metrics: Record<string, unknown> }>(
      "GET",
      "/v1/runtime/events",
    ),
  getMemoryTraces: (limit = 20) =>
    api<{ restricted?: boolean; reason?: string; traces: MemoryPipelineTraceItem[]; trace_log_path?: string }>(
      "GET",
      `/v1/diagnostics/memory_traces?limit=${encodeURIComponent(String(limit))}`,
    ),
  triggerStartup: () => api<unknown>("POST", "/v1/runtime/startup", {}),
  switchModel: (model_id: string, remember?: boolean) =>
    api<{ success: boolean; active_model_id: string; message: string; error?: string; fell_back?: boolean; runtime: RuntimeStatus }>(
      "POST",
      "/v1/runtime/switch",
      { model_id, remember },
    ),
  enterVision: () =>
    api<{ success: boolean; active_model_id: string; message: string; error?: string; runtime: RuntimeStatus }>(
      "POST",
      "/v1/runtime/vision/enter",
      {},
    ),
  exitVision: () =>
    api<{ success: boolean; active_model_id: string; message: string; error?: string; runtime: RuntimeStatus }>(
      "POST",
      "/v1/runtime/vision/exit",
      {},
    ),
  unloadModels: () => api<{ ok: boolean; runtime: RuntimeStatus }>("POST", "/v1/runtime/unload", {}),

  // Speaker identity (P0)
  getCurrentSpeaker: () => api<SpeakerView>("GET", "/v1/speaker/current"),
  confirmOwner: () => api<{ ok: boolean; speaker: SpeakerView }>("POST", "/v1/speaker/confirm_owner", {}),

  getCurrentSession: () => api<CompanionSession>("GET", "/v1/session/current"),
  resetSession: () =>
    api<{ previous_consolidation: { consolidated: boolean; turn_count?: number; memories_saved_count?: number }; session: CompanionSession }>(
      "POST",
      "/v1/session/reset",
      {},
    ),

  // Memory Management CRUD (P1)
  listMemories: (q?: string, category?: string) => {
    const params = new URLSearchParams();
    if (q?.trim()) params.set("q", q.trim());
    if (category && category !== "all") params.set("category", category);
    const qs = params.toString() ? `?${params.toString()}` : "";
    return api<{ restricted?: boolean; reason?: string; speaker?: SpeakerView; items: MemoryItem[] }>(
      "GET",
      `/v1/memory/items${qs}`,
    );
  },
  addMemory: (payload: {
    category: string;
    memory_key: string;
    memory_value: string;
    detail?: string;
    importance?: number;
  }) =>
    api<{ action: string; reason: string; memory_id?: string | null; item?: MemoryItem | null }>(
      "POST",
      "/v1/memory/items",
      payload,
    ),
  updateMemory: (
    id: string,
    payload: {
      category?: string;
      memory_value?: string;
      detail?: string;
      importance?: number;
      reason?: string;
    },
  ) => api<{ ok: boolean; item: MemoryItem }>("PATCH", `/v1/memory/items/${encodeURIComponent(id)}`, payload),
  deleteMemory: (id: string) =>
    api<{ deleted: boolean; memory_id?: string }>("DELETE", `/v1/memory/items/${encodeURIComponent(id)}`),

  listEpisodes: () =>
    api<{ restricted?: boolean; reason?: string; speaker?: SpeakerView; episodes: EpisodeItem[] }>(
      "GET",
      "/v1/memory/episodes",
    ),
  updateEpisode: (
    id: string,
    payload: { topic?: string; summary?: string; status?: string; unresolved_context?: string; importance?: string },
  ) => api<{ ok: boolean; episode: EpisodeItem }>("PATCH", `/v1/memory/episodes/${encodeURIComponent(id)}`, payload),
  deleteEpisode: (id: string) =>
    api<{ deleted: boolean; episode_id?: string }>("DELETE", `/v1/memory/episodes/${encodeURIComponent(id)}`),

  listRules: () =>
    api<{ restricted?: boolean; reason?: string; speaker?: SpeakerView; rules: InteractionRuleItem[] }>(
      "GET",
      "/v1/memory/rules",
    ),
  createRule: (trigger_text: string, response_text: string, enabled = true) =>
    api<{ ok: boolean; rule: InteractionRuleItem }>("POST", "/v1/memory/rules", {
      trigger_text,
      response_text,
      enabled,
    }),
  toggleRule: (id: string, enabled: boolean) =>
    api<{ ok: boolean }>("PATCH", `/v1/memory/rules/${encodeURIComponent(id)}`, { enabled }),
  deleteRule: (id: string) => api<{ deleted: boolean }>("DELETE", `/v1/memory/rules/${encodeURIComponent(id)}`),

  // People Management CRUD (P1)
  listPeople: () => api<PeopleListResponse>("GET", "/v1/people"),
  getPersonDetail: (id: string) => api<{ person: PersonItem }>("GET", `/v1/people/${encodeURIComponent(id)}`),
  createPerson: (payload: {
    canonical_name: string;
    preferred_reference?: string;
    aliases?: string[];
    relationship_to_user?: string;
    relationship_status?: string;
    disambiguator?: string;
    facts?: string[];
  }) => api<{ action: string; person: PersonItem }>("POST", "/v1/people", payload),
  updatePerson: (
    id: string,
    payload: {
      canonical_name?: string;
      preferred_reference?: string;
      clear_preferred_reference?: boolean;
      aliases?: string[];
      relationship_to_user?: string;
      relationship_status?: string;
      disambiguator?: string;
      facts?: string[];
      display_name?: string;
      memory_enabled?: boolean;
      allow_self_delete?: boolean;
      is_active?: boolean;
    },
  ) => api<{ ok: boolean; person: PersonItem }>("PATCH", `/v1/people/${encodeURIComponent(id)}`, payload),
  addPersonAlias: (id: string, alias: string, set_as_preferred = false) =>
    api<{ ok: boolean; person: PersonItem }>("POST", `/v1/people/${encodeURIComponent(id)}/aliases`, {
      alias,
      set_as_preferred,
    }),
  removePersonAlias: (id: string, alias: string) =>
    api<{ ok: boolean; person: PersonItem }>(
      "DELETE",
      `/v1/people/${encodeURIComponent(id)}/aliases?alias=${encodeURIComponent(alias)}`,
    ),
  confirmPerson: (
    id: string,
    payload: {
      action: "confirm" | "correct" | "separate";
      relationship_to_user?: string;
      denied?: string;
      ended?: boolean;
      statement?: string;
    },
  ) => api<{ ok: boolean; action: string; person: PersonItem }>("POST", `/v1/people/${encodeURIComponent(id)}/confirm`, payload),
  deletePerson: (id: string, mode: "delete" | "erase_data" = "delete") =>
    api<{ deleted: boolean; erased_data: boolean }>(
      "DELETE",
      `/v1/people/${encodeURIComponent(id)}?mode=${encodeURIComponent(mode)}`,
    ),

  listKnowledgeDocs: () => api<{ knowledge_dir: string; documents: KnowledgeDoc[] }>("GET", "/v1/knowledge/documents"),
  ingestKnowledgeFile: (file_path: string) =>
    api<{ ok: boolean; status: string; chunks: number; message: string }>("POST", "/v1/knowledge/ingest", { file_path }),
  deleteKnowledgeDoc: (doc_id: string) =>
    api<{ deleted: boolean }>("DELETE", `/v1/knowledge/documents/${encodeURIComponent(doc_id)}`),
  searchKnowledge: (query: string, top_k = 6) =>
    api<{ query: string; hits: KnowledgeHit[] }>("POST", "/v1/knowledge/search", { query, top_k }),

  researchStatus: () => api<ResearchStatus>("GET", "/v1/research/status"),
  updateResearchConfig: (payload: { enabled?: boolean; ask_every_time?: boolean; api_key?: string }) =>
    api<ResearchStatus & { ok: boolean }>("POST", "/v1/research/config", payload),
  testExa: () =>
    api<{ ok: boolean; status_code: string; status_label: string; message: string; latency_ms?: number; http_status?: number }>(
      "POST",
      "/v1/research/test",
      {},
    ),
  exaSearch: (query: string, num_results = 5, search_type = "auto") =>
    api<{ ok?: boolean; results?: Array<{ title: string; url: string; snippet?: string; highlights?: string[]; published_date?: string }>; error?: string }>(
      "POST",
      "/v1/research/search",
      { query, num_results, search_type },
    ),

  getSettings: () => api<AppSettings>("GET", "/v1/settings"),
  patchSettings: (payload: Partial<{ auto_memory_enabled: boolean; adaptive_greeting_enabled: boolean; remember_model_selection: boolean; model_id: string }>) =>
    api<{ ok: boolean }>("PATCH", "/v1/settings", payload),

  // Voice V0.1: Isolated Wake Word controls (engine-agnostic API)
  wakeWordStatus: () => api<WakeWordStatus>("GET", "/v1/voice/wake-word/status"),
  wakeWordDevices: () => api<{ devices: AudioInputDevice[] }>("GET", "/v1/voice/wake-word/devices"),
  wakeWordEvents: (limit = 20) =>
    api<{ events: WakeWordEvent[] }>("GET", `/v1/voice/wake-word/events?limit=${encodeURIComponent(String(limit))}`),
  wakeWordEnable: () => api<{ ok: boolean; wake_word: WakeWordStatus }>("POST", "/v1/voice/wake-word/enable", {}),
  wakeWordDisable: () => api<{ ok: boolean; wake_word: WakeWordStatus }>("POST", "/v1/voice/wake-word/disable", {}),
  wakeWordMute: (muted: boolean) =>
    api<{ ok: boolean; wake_word: WakeWordStatus }>("POST", "/v1/voice/wake-word/mute", { muted }),
  wakeWordUpdateConfig: (
    payload: Partial<{
      enabled: boolean;
      muted: boolean;
      threshold: number;
      vad_threshold: number;
      cooldown_seconds: number;
      device_index: number | null;
      device_name: string | null;
      use_default_device: boolean;
      patience_frames: number;
    }>,
  ) => api<{ ok: boolean; wake_word: WakeWordStatus }>("PATCH", "/v1/voice/wake-word/config", payload),

  // Voice Input: Local mic capture + Silero VAD endpointing + Gemma 4 native audio STT
  voiceInputStatus: () => api<VoiceInputStatus>("GET", "/v1/voice/input/status"),
  voiceInputStart: (
    payload: Partial<{
      mode: "auto_vad" | "manual";
      silence_timeout_s: number;
      no_speech_timeout_s: number;
      max_duration_s: number;
      language_hint: string;
    }> = {},
  ) => api<{ ok: boolean; voice_input: VoiceInputStatus }>("POST", "/v1/voice/input/start", payload),
  voiceInputStop: (wait = false) =>
    api<{ ok: boolean; voice_input: VoiceInputStatus }>("POST", "/v1/voice/input/stop", { wait }),
  voiceInputCancel: () => api<{ ok: boolean; voice_input: VoiceInputStatus }>("POST", "/v1/voice/input/cancel", {}),
};

export interface ChatStreamPayload {
  message: string;
  image_paths: string[];
  auto_vision_switch: boolean;
  return_to_primary_after_vision: boolean;
}

export interface ChatStreamEvent {
  event: "status" | "token" | "speaker" | "memory_write" | "done" | "error";
  data: Record<string, unknown>;
}

export async function listenChatEvents(cb: (ev: ChatStreamEvent) => void): Promise<UnlistenFn> {
  return listen<ChatStreamEvent>("cassandra://chat-event", (event) => cb(event.payload));
}

export async function listenHandsFreeShortcut(cb: () => void): Promise<UnlistenFn> {
  return listen("cassandra://handsfree-shortcut", () => cb());
}

export async function startChatStream(payload: ChatStreamPayload): Promise<void> {
  return invoke<void>("chat_stream", { payload });
}

export async function pickImageFiles(): Promise<string[]> {
  const selected = await open({
    multiple: true,
    title: "Pilih Gambar untuk Analisis Vision",
    filters: [{ name: "Gambar", extensions: ["png", "jpg", "jpeg", "webp", "bmp"] }],
  });
  if (!selected) return [];
  return Array.isArray(selected) ? selected : [selected];
}

export async function pickKnowledgeFile(): Promise<string | null> {
  const selected = await open({
    multiple: false,
    title: "Pilih Dokumen untuk Knowledge Base Lokal",
    filters: [
      {
        name: "Dokumen & Media",
        extensions: ["txt", "md", "pdf", "docx", "json", "csv", "png", "jpg", "jpeg", "webp"],
      },
    ],
  });
  if (!selected) return null;
  return Array.isArray(selected) ? selected[0] ?? null : selected;
}
