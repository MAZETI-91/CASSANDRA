export interface CoreBridgeStatus {
  connected: boolean;
  starting: boolean;
  port: number | null;
  core_pid: number | null;
  project_root: string | null;
  error: string | null;
}

export interface StartupState {
  status: "idle" | "loading" | "ready" | "error";
  stage_index: number;
  total_stages: number;
  message: string;
  fallback_notice: string | null;
  greeting: string | null;
  error: string | null;
}

export interface MemorySnapshot {
  ram_total_mb: number;
  ram_available_mb: number;
  ram_used_mb: number;
  vram_total_mb: number | null;
  vram_used_mb: number | null;
  vram_free_mb: number | null;
}

export interface RuntimeStatus {
  startup: StartupState;
  active_model_id: string;
  display_name: string;
  tier: string;
  modality: string;
  is_loaded: boolean;
  vision_enabled: boolean;
  audio_enabled: boolean;
  residency_mode: "full_vram" | "hybrid" | "unloaded";
  status_badge: string;
  runtime_backend: string;
  runtime_version: string | null;
  cuda_model_buffer_mb: number;
  cpu_mapped_buffer_mb: number;
  cuda_host_model_buffer_mb: number;
  graph_splits: number | null;
  offloaded_layers: number | null;
  total_layers: number | null;
  full_vram_resident: boolean;
  runtime_memory_warning: string | null;
  memory: MemorySnapshot;
  exa: {
    enabled: boolean;
    configured: boolean;
    has_api_key: boolean;
    ask_every_time: boolean;
    search_type: string;
  };
  rust_memory_backend: {
    active_backend: string;
    rust_available: boolean;
    self_check_passed: boolean;
  };
}

export interface ProfilePreflight {
  ok: boolean;
  blocking_reason: string | null;
  recovery_hint: string | null;
  required_ram_mb: number;
  required_vram_mb: number;
  warnings: string[];
}

export interface ModelProfileItem {
  model_id: string;
  display_name: string;
  short_label: string;
  tier: string;
  status: string;
  modality: string;
  is_full_vram: boolean;
  supports_vision: boolean;
  audio_enabled: boolean;
  context_length: number;
  batch_size: number;
  ubatch_size: number;
  lazy_mode: string | null;
  load_mode: string | null;
  override_tensor: string | null;
  artifacts_ok: boolean;
  artifacts_message: string;
  preflight: ProfilePreflight;
  warning: string | null;
  notes: string | null;
  is_active: boolean;
}

export interface ProfilesResponse {
  primary_model_id: string;
  fallback_model_id: string;
  active_model_id: string;
  remember_selection: boolean;
  remembered_model_id: string | null;
  profiles: ModelProfileItem[];
}

export interface CitationItem {
  index?: number;
  domain?: string;
  source_class?: string;
  title?: string;
  url?: string;
  source_path?: string;
  source_domain?: string;
  published_at?: string | null;
  channels?: string[];
}

export interface ChatMessageMeta {
  model_id?: string;
  latency_ms?: number;
  tokens_per_second?: number;
  prompt_tokens?: number;
  generated_tokens?: number;
  rag_route?: string;
  rag_used_local_knowledge?: boolean;
  rag_used_external_web?: boolean;
  rag_citations?: CitationItem[];
  retrieved_memory_ids?: string[];
  conversation_level?: string;
  switched_for_vision?: boolean;
  is_greeting?: boolean;
  greeting_mode?: string;
  memory_saved_count?: number;
  memory_saved_categories?: string[];
}

export interface CompanionSession {
  session_id: string;
  started_at_utc: string;
  messages: ChatMessage[];
  memories_saved_count: number;
  saved_topics: string[];
  consolidated: boolean;
}

export interface ChatMessage {
  message_id: string;
  role: "user" | "assistant";
  content: string;
  image_paths: string[];
  meta: ChatMessageMeta;
  created_at: string;
}

export interface ConversationSummary {
  conversation_id: string;
  title: string;
  created_at: string;
  updated_at: string;
  msg_count: number;
}

export interface ConversationDetail extends ConversationSummary {
  messages: ChatMessage[];
}

export interface MemoryItem {
  memory_id: string;
  category: string;
  memory_key: string;
  memory_value: string;
  detail: string | null;
  confidence: number;
  status: string;
  updated_at: string;
  extraction_method: string;
}

export interface EpisodeItem {
  episode_id: string;
  topic: string;
  summary: string;
  status: string;
  source: string;
  people_names: string[];
  key_facts: string[];
  latest_development: string | null;
  created_at: string;
  updated_at: string;
}

export interface InteractionRuleItem {
  rule_id: string;
  rule_type: string;
  trigger_text: string;
  response_text: string;
  enabled: boolean;
  trigger_count: number;
  last_triggered_at: string | null;
  created_at: string;
}

export interface PersonFactItem {
  fact_key: string | null;
  fact_value: string | null;
  text: string;
  topic: string;
  source: string;
  confidence: number;
  status: string;
  told_at: string;
}

export interface PersonItem {
  person_id: string;
  canonical_name: string;
  preferred_reference: string | null;
  aliases: string[];
  relationship_to_user: string | null;
  relationship_status: string;
  verification_status: string;
  confidence: number;
  facts: PersonFactItem[];
  updated_at: string;
}

export interface KnowledgeDoc {
  doc_id: string;
  title: string;
  source_path: string;
  modality: string;
  chunk_count: number;
  updated_at: string;
}

export interface KnowledgeHit {
  hit_id: string;
  doc_id: string;
  source_type: string;
  title: string;
  source_path: string;
  text: string;
  score: number;
  channels: string[];
  heading: string | null;
  page_number: number | null;
}

export interface ResearchStatus {
  enabled: boolean;
  configured: boolean;
  has_api_key: boolean;
  ask_every_time: boolean;
  search_type: string;
  max_results: number;
}

export interface AppSettings {
  auto_memory_enabled: boolean;
  adaptive_greeting_enabled: boolean;
  remember_model_selection: boolean;
  remembered_model_id: string | null;
  exa_enabled: boolean;
  exa_ask_every_time: boolean;
  owner_name: string;
  db_path: string;
  rag_db_path: string;
}

export type NavSection = "chat" | "memory" | "people" | "knowledge" | "research" | "settings";

export type WindowMode = "bubble" | "panel" | "workspace";

export interface WindowUiState {
  mode: WindowMode;
  pinned: boolean;
}
