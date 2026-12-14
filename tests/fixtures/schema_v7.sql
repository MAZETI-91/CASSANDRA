-- Schema of a CASSANDRA database at memory schema v7 (before M5.5). Structure only, no data.

CREATE TABLE schema_migrations (
                    version INTEGER PRIMARY KEY,
                    applied_at TEXT NOT NULL
                );

CREATE TABLE feedback_records (
                feedback_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                session_id TEXT NOT NULL,
                user_message TEXT NOT NULL,
                assistant_response TEXT NOT NULL,
                feedback_type TEXT NOT NULL
                    CHECK(feedback_type IN ('helpful', 'not_helpful', 'correction', 'learning_example')),
                preferred_response TEXT,
                rejected_response TEXT,
                preference_category TEXT NOT NULL DEFAULT 'general',
                explicit_training_consent INTEGER NOT NULL DEFAULT 0
                    CHECK(explicit_training_consent IN (0, 1)),
                training_approved INTEGER NOT NULL DEFAULT 0
                    CHECK(training_approved IN (0, 1)),
                exported_status TEXT NOT NULL DEFAULT 'not_exported'
                    CHECK(exported_status IN ('not_exported', 'exported', 'excluded')),
                interaction_hash TEXT NOT NULL,
                submission_hash TEXT NOT NULL UNIQUE
            , request_id TEXT, model_id TEXT);

CREATE TABLE user_preferences (
                preference_id TEXT PRIMARY KEY,
                preference_category TEXT NOT NULL UNIQUE,
                preference_value TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                active_status INTEGER NOT NULL DEFAULT 1
                    CHECK(active_status IN (0, 1))
            );

CREATE TABLE dataset_exports (
                export_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                record_count INTEGER NOT NULL CHECK(record_count >= 0),
                dataset_hash TEXT NOT NULL,
                output_path TEXT NOT NULL,
                approval_status TEXT NOT NULL
                    CHECK(approval_status IN ('approved', 'cancelled', 'failed'))
            );

CREATE TABLE monitoring_schema_migrations (
                version INTEGER PRIMARY KEY,
                applied_at TEXT NOT NULL
            );

CREATE TABLE model_registry (
                model_id TEXT PRIMARY KEY,
                display_name TEXT NOT NULL,
                base_model TEXT NOT NULL,
                base_model_revision TEXT,
                adapter_path TEXT,
                adapter_sha256 TEXT,
                training_stage TEXT NOT NULL DEFAULT 'base',
                parent_model_id TEXT,
                registration_timestamp TEXT NOT NULL,
                evaluation_report_path TEXT,
                active_status INTEGER NOT NULL DEFAULT 0
                    CHECK(active_status IN (0, 1)),
                notes TEXT NOT NULL DEFAULT ''
            , runtime_backend TEXT NOT NULL DEFAULT 'transformers', quantization TEXT, model_path TEXT, model_sha256 TEXT, context_length INTEGER, runtime_version TEXT, model_status TEXT NOT NULL DEFAULT 'stable');

CREATE TABLE inference_logs (
                request_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                model_id TEXT NOT NULL,
                adapter_sha256 TEXT,
                prompt_version TEXT NOT NULL,
                safety_policy_version TEXT NOT NULL,
                device TEXT NOT NULL,
                inference_status TEXT NOT NULL
                    CHECK(inference_status IN ('success', 'safety_intercepted', 'error', 'cancelled')),
                latency_ms REAL NOT NULL DEFAULT 0.0,
                input_tokens INTEGER NOT NULL DEFAULT 0,
                output_tokens INTEGER NOT NULL DEFAULT 0,
                tokens_per_second REAL,
                peak_vram_mb REAL,
                available_system_ram_mb REAL,
                error_type TEXT
            , runtime_backend TEXT NOT NULL DEFAULT 'transformers', runtime_version TEXT, model_sha256 TEXT);

CREATE TABLE model_switch_events (
                event_id TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                from_model_id TEXT,
                to_model_id TEXT NOT NULL,
                status TEXT NOT NULL
                    CHECK(status IN ('switched', 'fallback', 'failed')),
                reason TEXT NOT NULL DEFAULT ''
            );

CREATE TABLE memory_schema_migrations (
            version INTEGER PRIMARY KEY,
            applied_at TEXT NOT NULL
        );

CREATE TABLE memory_items (
                memory_id TEXT PRIMARY KEY,
                category TEXT NOT NULL
                    CHECK(category IN (
                        'profile', 'education', 'work', 'project',
                        'goal', 'preference', 'routine', 'temporary_context'
                    )),
                memory_key TEXT NOT NULL,
                memory_value TEXT NOT NULL,
                source_request_id TEXT,
                confidence REAL NOT NULL CHECK(confidence >= 0.0 AND confidence <= 1.0),
                importance REAL NOT NULL DEFAULT 0.5 CHECK(importance >= 0.0 AND importance <= 1.0),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_accessed_at TEXT,
                expires_at TEXT,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'archived', 'expired', 'deleted', 'superseded')),
                extraction_method TEXT NOT NULL DEFAULT 'rule_structured',
                privacy_class TEXT NOT NULL DEFAULT 'personal_local'
                    CHECK(privacy_class IN ('personal_local', 'ephemeral_local', 'user_edited_local')),
                content_hash TEXT NOT NULL
            );

CREATE TABLE memory_history (
                history_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                action TEXT NOT NULL,
                old_value TEXT,
                new_value TEXT,
                old_status TEXT,
                new_status TEXT,
                source_request_id TEXT,
                reason TEXT NOT NULL DEFAULT '',
                timestamp TEXT NOT NULL
            );

CREATE TABLE memory_extraction_events (
                event_id TEXT PRIMARY KEY,
                source_request_id TEXT,
                timestamp TEXT NOT NULL,
                extraction_method TEXT NOT NULL,
                status TEXT NOT NULL,
                candidates_found INTEGER NOT NULL DEFAULT 0,
                saved_count INTEGER NOT NULL DEFAULT 0,
                updated_count INTEGER NOT NULL DEFAULT 0,
                duplicate_count INTEGER NOT NULL DEFAULT 0,
                rejected_policy_count INTEGER NOT NULL DEFAULT 0,
                rejected_low_confidence_count INTEGER NOT NULL DEFAULT 0,
                latency_ms REAL NOT NULL DEFAULT 0.0,
                error_type TEXT
            );

CREATE TABLE conversation_summaries (
                summary_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                summary_text TEXT NOT NULL,
                topics_json TEXT NOT NULL DEFAULT '[]',
                turn_count INTEGER NOT NULL DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

CREATE TABLE memory_access_logs (
                access_id TEXT PRIMARY KEY,
                memory_id TEXT NOT NULL,
                request_id TEXT,
                access_type TEXT NOT NULL,
                relevance_score REAL,
                timestamp TEXT NOT NULL
            );

CREATE TABLE memory_settings (
                setting_key TEXT PRIMARY KEY,
                setting_value TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

CREATE VIRTUAL TABLE memory_items_fts
                    USING fts5(
                        memory_id UNINDEXED,
                        category,
                        memory_key,
                        memory_value,
                        tokenize='unicode61 remove_diacritics 2'
                    );

CREATE TABLE memory_people (
                person_id TEXT PRIMARY KEY,
                canonical_name TEXT NOT NULL,
                aliases_json TEXT NOT NULL DEFAULT '[]',
                relationship_to_user TEXT NOT NULL DEFAULT 'acquaintance',
                relationship_status TEXT NOT NULL DEFAULT 'active',
                relationship_history_json TEXT NOT NULL DEFAULT '[]',
                relevant_context_json TEXT NOT NULL DEFAULT '[]',
                disambiguator TEXT,
                first_mentioned_at TEXT NOT NULL,
                last_mentioned_at TEXT NOT NULL,
                confidence REAL NOT NULL DEFAULT 0.80 CHECK(confidence >= 0.0 AND confidence <= 1.0),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'archived', 'merged', 'deleted')),
                merged_into_person_id TEXT,
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            , preferred_reference TEXT, alias_provenance_json TEXT NOT NULL DEFAULT '{}', merge_snapshot_json TEXT);

CREATE TABLE memory_episodes (
                episode_id TEXT PRIMARY KEY,
                occurred_date TEXT NOT NULL,
                topic TEXT NOT NULL DEFAULT 'general',
                summary TEXT NOT NULL,
                user_stated_feelings TEXT,
                user_intent TEXT,
                unresolved_context TEXT,
                importance TEXT NOT NULL DEFAULT 'medium'
                    CHECK(importance IN ('low', 'medium', 'high')),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'resolved', 'archived', 'deleted')),
                source_request_id TEXT,
                confidence REAL NOT NULL DEFAULT 0.80 CHECK(confidence >= 0.0 AND confidence <= 1.0),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            , extraction_provenance TEXT NOT NULL DEFAULT 'automatic', requested_continuation TEXT, linked_thread_id TEXT, persistence_status TEXT NOT NULL DEFAULT 'committed', idempotency_key TEXT, resolution_state TEXT NOT NULL DEFAULT 'active', background_context TEXT, key_facts_json TEXT NOT NULL DEFAULT '[]', chronology_json TEXT NOT NULL DEFAULT '[]', user_perspective TEXT, user_concerns TEXT, already_discussed_json TEXT NOT NULL DEFAULT '[]', latest_development TEXT, uncertainty_notes TEXT);

CREATE TABLE memory_episode_people (
                episode_id TEXT NOT NULL,
                person_id TEXT NOT NULL,
                role_in_episode TEXT NOT NULL DEFAULT 'mentioned',
                PRIMARY KEY (episode_id, person_id),
                FOREIGN KEY (episode_id) REFERENCES memory_episodes(episode_id) ON DELETE CASCADE,
                FOREIGN KEY (person_id) REFERENCES memory_people(person_id) ON DELETE CASCADE
            );

CREATE TABLE memory_threads (
                thread_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL DEFAULT 'general',
                title TEXT NOT NULL,
                people_ids_json TEXT NOT NULL DEFAULT '[]',
                last_known_context TEXT NOT NULL,
                already_explained_json TEXT NOT NULL DEFAULT '[]',
                status TEXT NOT NULL DEFAULT 'ongoing'
                    CHECK(status IN ('ongoing', 'resolved', 'historical', 'archived', 'deleted')),
                user_preference_mode TEXT NOT NULL DEFAULT 'unspecified',
                sensitive_for_greeting INTEGER NOT NULL DEFAULT 0,
                first_discussed_at TEXT NOT NULL,
                last_discussed_at TEXT NOT NULL,
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

CREATE TABLE memory_sensitive_records (
                record_id TEXT PRIMARY KEY,
                record_type TEXT NOT NULL
                    CHECK(record_type IN ('home_address', 'precise_location', 'phone_number', 'personal_note')),
                label TEXT NOT NULL,
                encrypted_value TEXT NOT NULL,
                encryption_scheme TEXT NOT NULL DEFAULT 'windows_dpapi_v1',
                explicit_user_request INTEGER NOT NULL DEFAULT 1,
                source_request_id TEXT,
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'deleted')),
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

CREATE VIRTUAL TABLE memory_longitudinal_fts
                    USING fts5(
                        entity_id UNINDEXED,
                        entity_type UNINDEXED,
                        title,
                        body,
                        tokenize='unicode61 remove_diacritics 2'
                    );

CREATE TABLE memory_write_events (
                event_id TEXT PRIMARY KEY,
                source_request_id TEXT,
                intent_type TEXT NOT NULL DEFAULT 'automatic_extraction',
                target_type TEXT NOT NULL DEFAULT 'episode',
                target_id TEXT,
                topic TEXT,
                state TEXT NOT NULL
                    CHECK(state IN (
                        'received', 'extracting', 'policy_checked', 'saving',
                        'committed', 'extraction_failed', 'policy_rejected',
                        'persistence_failed', 'cancelled'
                    )),
                state_history_json TEXT NOT NULL DEFAULT '[]',
                reason_code TEXT,
                reason_detail TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            );

CREATE TABLE memory_episode_revisions (
                revision_id TEXT PRIMARY KEY,
                episode_id TEXT NOT NULL,
                version_number INTEGER NOT NULL DEFAULT 1,
                change_type TEXT NOT NULL DEFAULT 'updated',
                previous_summary TEXT,
                new_summary TEXT NOT NULL,
                previous_latest_development TEXT,
                new_latest_development TEXT,
                reason TEXT,
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                FOREIGN KEY (episode_id) REFERENCES memory_episodes(episode_id) ON DELETE CASCADE
            );

CREATE TABLE "interaction_rules" (
                rule_id TEXT PRIMARY KEY,
                user_scope TEXT NOT NULL DEFAULT 'default',
                rule_type TEXT NOT NULL DEFAULT 'phrase_response'
                    CHECK(rule_type IN ('phrase_response', 'fixed_response', 'address_preference', 'style_preference')),
                trigger_text TEXT NOT NULL,
                normalized_trigger TEXT NOT NULL,
                trigger_mode TEXT NOT NULL DEFAULT 'exact'
                    CHECK(trigger_mode IN ('exact', 'exact_normalized', 'exact_case_insensitive')),
                action_type TEXT NOT NULL DEFAULT 'fixed_response'
                    CHECK(action_type IN ('fixed_response', 'behavior_instruction')),
                response_text TEXT NOT NULL,
                match_mode TEXT NOT NULL DEFAULT 'exact_normalized'
                    CHECK(match_mode IN ('exact_normalized', 'exact_case_insensitive', 'exact')),
                normalize_punctuation INTEGER NOT NULL DEFAULT 1,
                enabled INTEGER NOT NULL DEFAULT 1,
                priority INTEGER NOT NULL DEFAULT 100,
                scope TEXT NOT NULL DEFAULT 'global',
                source_provenance TEXT NOT NULL DEFAULT 'explicit_user_instruction',
                source_request_id TEXT,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_triggered_at TEXT,
                trigger_count INTEGER NOT NULL DEFAULT 0
            );

CREATE INDEX idx_feedback_approval_export
            ON feedback_records (training_approved, explicit_training_consent, exported_status);

CREATE INDEX idx_feedback_interaction_hash
            ON feedback_records (interaction_hash);

CREATE INDEX idx_feedback_request_model
            ON feedback_records (model_id, request_id);

CREATE INDEX idx_inference_logs_timestamp
            ON inference_logs (timestamp);

CREATE INDEX idx_inference_logs_model_ts
            ON inference_logs (model_id, timestamp);

CREATE INDEX idx_memory_items_category ON memory_items (category);

CREATE INDEX idx_memory_items_status ON memory_items (status);

CREATE INDEX idx_memory_items_updated_at ON memory_items (updated_at);

CREATE INDEX idx_memory_items_expires_at ON memory_items (expires_at);

CREATE INDEX idx_memory_items_memory_key ON memory_items (memory_key);

CREATE INDEX idx_memory_items_cat_key_status
            ON memory_items (category, memory_key, status);

CREATE INDEX idx_memory_history_memory_id ON memory_history (memory_id);

CREATE INDEX idx_memory_history_timestamp ON memory_history (timestamp);

CREATE INDEX idx_memory_extraction_events_ts
            ON memory_extraction_events (timestamp);

CREATE INDEX idx_conversation_summaries_session
            ON conversation_summaries (session_id, updated_at);

CREATE INDEX idx_memory_access_logs_memory_ts
            ON memory_access_logs (memory_id, timestamp);

CREATE INDEX idx_memory_people_name ON memory_people (canonical_name);

CREATE INDEX idx_memory_people_rel_status ON memory_people (relationship_to_user, status);

CREATE INDEX idx_memory_episodes_date ON memory_episodes (occurred_date);

CREATE INDEX idx_memory_episodes_topic_status ON memory_episodes (topic, status);

CREATE INDEX idx_memory_ep_people_person ON memory_episode_people (person_id);

CREATE INDEX idx_memory_threads_status_last ON memory_threads (status, last_discussed_at);

CREATE INDEX idx_memory_sensitive_type_status ON memory_sensitive_records (record_type, status);

CREATE INDEX idx_memory_episodes_idem ON memory_episodes (idempotency_key);

CREATE INDEX idx_memory_episodes_thread ON memory_episodes (linked_thread_id);

CREATE INDEX idx_memory_write_events_updated ON memory_write_events (updated_at DESC);

CREATE INDEX idx_memory_write_events_state ON memory_write_events (state);

CREATE INDEX idx_memory_ep_revisions_ep ON memory_episode_revisions (episode_id, version_number DESC);

CREATE INDEX idx_interaction_rules_norm ON interaction_rules (normalized_trigger, enabled, priority DESC);
