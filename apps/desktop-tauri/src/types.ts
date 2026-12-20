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

export interface SpeakerView {
  owner_name: string;
  owner_profile_id: string;
  active_profile_id: string;
  name: string;
  raw_name: string | null;
  role: string;
  is_owner: boolean;
  is_unknown: boolean;
  has_record: boolean;
  is_remembered: boolean;
  identity_state: string;
  evidence: string;
  confidence: number;
  known_person_id: string | null;
  is_uncertain: boolean;
  status_label: string;
  note: string;
  relationship: string | null;
  relationship_status: string | null;
  can_open_memory: boolean;
  can_administer: boolean;
  confirm_owner_label: string;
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
  speaker?: SpeakerView;
  wake_word?: WakeWordStatus;
  voice_input?: VoiceInputStatus;
}

export type VoiceInputState = "IDLE" | "RECORDING" | "TRANSCRIBING" | "ERROR";

export interface VoiceInputResult {
  job_id: string;
  transcript: string;
  duration_s: number;
  transcribe_ms: number;
  prompt_ms: number;
  tokens_per_second: number | null;
  model_id: string;
  auto_switched_audio_profile: boolean;
  stop_reason: string;
  chunks_count?: number;
  completed_at_utc: string;
  error: string | null;
}

export interface VoiceInputStatus {
  state: VoiceInputState;
  recording: boolean;
  transcribing: boolean;
  job_id: string | null;
  mode: string;
  elapsed_s: number;
  remaining_standby_s?: number;
  audio_level: number;
  speech_detected: boolean;
  silence_ms: number;
  vad_active: boolean;
  device_name: string | null;
  status_message: string;
  last_error: string | null;
  gemma_audio_ready: boolean;
  last_result: VoiceInputResult | null;
}

export type WakeWordState =
  | "DISABLED"
  | "INITIALIZING"
  | "STANDBY"
  | "WAKE_DETECTED"
  | "COOLDOWN"
  | "ERROR";

export interface AudioInputDevice {
  index: number;
  name: string;
  hostapi: string;
  max_input_channels: number;
  default_samplerate: number;
  is_default: boolean;
}

export interface WakeWordEvent {
  event_id: string;
  event_type: string;
  timestamp_utc: string;
  state: WakeWordState;
  model_id: string;
  active_phrase: string;
  target_phrase: string;
  is_placeholder_model: boolean;
  score: number;
  threshold: number;
  vad_threshold: number;
  vad_enabled: boolean;
  detection_latency_ms: number;
  pre_roll_ms: number;
  handoff_status: string;
  grants_identity_or_auth: boolean;
  message: string;
}

export interface WakeWordMetrics {
  init_time_ms: number;
  avg_frame_infer_ms: number;
  avg_vad_infer_ms: number;
  avg_capture_latency_ms: number;
  last_detection_latency_ms: number;
  last_score: number;
  last_vad_score: number | null;
  frames_processed: number;
  dropped_frames: number;
  overflow_count: number;
  pre_roll_buffer_bytes: number;
  worker_rss_mb: number;
  onnx_delta_ram_mb: number;
  dedicated_vram_delta_mb: number;
  execution_provider: string;
  vad_enabled: boolean;
  vad_execution_provider: string | null;
}

export interface WakeWordStatus {
  state: WakeWordState;
  enabled: boolean;
  muted: boolean;
  microphone_active: boolean;
  device_index: number | null;
  device_name: string | null;
  native_samplerate: number | null;
  target_samplerate: number;
  frame_samples: number;
  threshold: number;
  vad_threshold: number;
  vad_enabled: boolean;
  vad_model_available: boolean;
  vad_role_note: string;
  cooldown_seconds: number;
  model_id: string;
  active_phrase: string;
  target_phrase: string;
  is_placeholder_model: boolean;
  custom_model_validated: boolean;
  model_license: string;
  last_error: string | null;
  wake_count: number;
  last_wake_event: WakeWordEvent | null;
  metrics: WakeWordMetrics;
  privacy_guarantees: {
    on_device_only: boolean;
    raw_audio_persisted_to_disk: boolean;
    audio_uploaded: boolean;
    grants_speaker_authentication: boolean;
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

export type MemoryOperationStatus =
  | "EXTRACTED"
  | "PERSISTED"
  | "UPDATED"
  | "DUPLICATE"
  | "REJECTED_BY_POLICY"
  | "NO_CANDIDATE"
  | "FAILED";

export interface MemoryRetrievalTrace {
  request_id?: string;
  active_profile_id?: string | null;
  authorized_scope?: string;
  retrieval_executed?: boolean;
  resolution_path?: string;
  detected_intent?: string | null;
  query_scope?: string | null;
  subject_scope?: string | null;
  candidate_count?: number;
  selected_fact_ids?: string[];
  selected_fact_keys?: string[];
  selected_subject_ids?: string[];
  source_classes?: string[];
  missing_requested_fact?: boolean;
  context_included?: boolean;
  prompt_included?: boolean;
  exclusion_reasons?: string[];
}

export interface MemoryWriteTrace {
  operation_status: MemoryOperationStatus;
  stages?: string[];
  candidates_found?: number;
  facts_created?: number;
  facts_updated?: number;
  created_count?: number;
  updated_count?: number;
  people_saved?: number;
  episodes_saved?: number;
  threads_updated?: number;
  sensitive_saved?: number;
  duplicate_count?: number;
  rejected_policy_count?: number;
  rejected_low_confidence_count?: number;
  failed_count?: number;
  persisted_categories?: string[];
  persisted_memory_ids?: string[];
  persisted_person_ids?: string[];
  persisted_keys?: string[];
  verified_fact_ids?: string[];
  verified_in_db?: boolean;
  explicit_save_requested?: boolean;
  explicit_consent_recorded?: boolean;
  clarification_needed?: boolean;
  policy_classification?: string;
  error_type?: string | null;
}

export interface MemoryPipelineTraceItem {
  timestamp_utc: string;
  request_id: string;
  session_id: string;
  active_profile_id: string;
  speaker_role: string;
  identity_state: string;
  retrieval: MemoryRetrievalTrace | null;
  write: MemoryWriteTrace;
}

export interface DeliberateTelemetry {
  response_depth: "QUICK" | "DELIBERATE" | "DEEP" | string;
  detected_intent_count: number;
  required_answer_slots: string[];
  retrieval_operations: string[];
  tool_rounds: number;
  validation_result: "passed" | "incomplete" | string;
  validation_passed: boolean;
  validation_missing_slots: string[];
  revision_count: number;
  total_preparation_time_ms: number;
  thinking_enabled_for_turn?: boolean;
  date_calculation_used?: boolean;
  phases_executed?: string[];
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
  response_depth?: string | null;
  deliberate_telemetry?: DeliberateTelemetry | null;
  switched_for_vision?: boolean;
  is_greeting?: boolean;
  greeting_mode?: string;
  memory_saved_count?: number;
  memory_saved_categories?: string[];
  memory_operation_status?: MemoryOperationStatus;
  memory_verified_in_db?: boolean;
  memory_retrieval_trace?: MemoryRetrievalTrace | null;
  memory_write_trace?: MemoryWriteTrace | null;
  speaker_profile_id?: string;
  speaker_name?: string;
  speaker_role?: string;
  identity_state?: string;
  evidence?: string;
  is_visitor_message?: boolean;
  is_local_identity_reply?: boolean;
  is_followup_prompt?: boolean;
  retracted_turn_request_id?: string | null;
}

export interface CompanionSession {
  session_id: string;
  started_at_utc: string;
  messages: ChatMessage[];
  memories_saved_count: number;
  saved_topics: string[];
  consolidated: boolean;
  speaker?: SpeakerView;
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

export interface StatementAttributionView {
  speaker: string | null;
  speaker_id: string;
  subjects: string[];
  stance: string;
  basis: string;
  heard_from: string | null;
  about_time: string | null;
  said_at: string;
  speaker_confidence: number;
  note: string;
}

export interface MemoryItem {
  memory_id: string;
  category: string;
  memory_key: string;
  memory_value: string;
  detail: string | null;
  confidence: number;
  importance: number;
  status: string;
  privacy_class: string;
  extraction_method: string;
  source_label: string;
  source_request_id: string | null;
  created_at: string;
  updated_at: string;
  last_accessed_at: string | null;
  expires_at: string | null;
  attribution: StatementAttributionView | null;
  associated_person: string | null;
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
  unresolved_context?: string | null;
  importance?: string;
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
  source_provenance?: string;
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

export interface RelationshipOption {
  value: string;
  label: string;
}

export interface RelationshipHistoryItem {
  record_id: string;
  relationship: string;
  relationship_label: string;
  status: string;
  status_label: string;
  source: string;
  source_name: string | null;
  statement: string | null;
  note: string | null;
  valid_from: string;
  valid_until: string | null;
  verified_at: string | null;
}

export interface VisitItem {
  session_id: string;
  started_at: string;
  ended_at: string | null;
  turn_count: number;
  topics: string[];
  highlights: Array<{ text: string; request_id?: string; at?: string }>;
}

export interface PersonItem {
  person_id: string;
  person_key: string;
  known_person_id: string | null;
  profile_id: string | null;
  kind: string;
  is_owner: boolean;
  canonical_name: string;
  display_name: string;
  preferred_reference: string | null;
  aliases: string[];
  owner_given_nickname: string | null;
  name_chosen_by_themself: string | null;
  relationship_to_user: string | null;
  relationship_label: string;
  relationship_status: string;
  verification_status: string;
  verification_label: string;
  identity_verification_status: string;
  identity_verification_label: string;
  relationship_source: string;
  claimed_relationship: string | null;
  claimed_relationship_label: string | null;
  claimed_relationship_statement: string | null;
  disambiguator: string | null;
  has_talked_directly: boolean;
  conversation_count: number;
  interaction_count: number;
  memory_count: number;
  episode_count: number;
  last_active_at: string | null;
  consent_state: string | null;
  memory_enabled: boolean | null;
  allow_self_delete: boolean | null;
  is_active: boolean;
  can_separate: boolean;
  confidence: number;
  facts: PersonFactItem[];
  updated_at: string;
  relationship_history?: RelationshipHistoryItem[];
  visits?: VisitItem[];
}

export interface PeopleListResponse {
  restricted: boolean;
  reason?: string;
  speaker: SpeakerView;
  people: PersonItem[];
  relationship_options: RelationshipOption[];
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

export type WindowMode = "bubble" | "bubble_chat" | "panel" | "workspace";

export interface WindowUiState {
  mode: WindowMode;
  pinned: boolean;
}
