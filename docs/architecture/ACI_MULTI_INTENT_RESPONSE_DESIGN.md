# CASSANDRA — ACI Multi-Intent & Deliberate Response Architecture Design

**Date:** 2026-12-18  
**Workstream:** RUNTIME / ACI — Deliberate Response & Reasoning Optimization  
**Primary Runtime:** Gemma 4 E4B Q4_K_M Full-VRAM D3 (`llama.cpp` CUDA)  
**Design Principle:** Extend CASSANDRA's existing Adaptive Conversation Intelligence (ACI), Personal Memory, and Tool Orchestration — never replace or duplicate them.

---

## 1. Priority Hierarchy

CASSANDRA optimizes turns strictly in this order:
1. **Answer correctness** (verified personal facts, deterministic calculations, grounded tool evidence).
2. **Answer completeness** (every requested slot answered in one coherent turn).
3. **Context & memory accuracy** (strict owner vs. third-party subject isolation, M-P0.2 consent preservation, zero read-as-write mutation).
4. **Tool-use correctness** (bounded deterministic-first tools under `ToolPolicy`).
5. **Natural conversational quality** (no overthinking on casual turns, minimal unnecessary follow-ups).
6. **Latency** (fast on `QUICK`; deliberate investment of compute on `DELIBERATE` / `DEEP`, with zero artificial fixed delays).

---

## 2. Three-Tier Response-Depth Policy (`core/deliberate_response.py`)

Layered non-destructively over `core/conversation_depth.py` (`ConversationLevel` + `ResponseScope`):

| Tier | Trigger Criteria | Deliberation & Thinking Behavior | Validation & Revision |
|---|---|---|---|
| **`QUICK`** | Greetings, thank-you/acks (`"Terima kasih, Cassandra."`), single direct factual lookups (`"Siapa nama lengkapku?"`), simple casual follow-ups. | `enable_thinking = False` always; fast `PersonalFactResolver` or compact LLM budget (`<= 96–144` tokens). | No completeness revision loop; zero overthinking. |
| **`DELIBERATE`** | Multi-part questions (`>= 2` typed `required_answer_slots`), multi-fact owner/person queries, deterministic date/age/next-birthday calculations, comparisons, coding tasks. | 1. Decompose typed `required_answer_slots`.<br>2. Enrich slots read-only from `MemoryManager` & `core/birth_dates.py`.<br>3. Inject grounded facts & slot checklist.<br>4. Generate with expanded token headroom (`480–1,024+` tok). | Runs `AnswerCompletenessValidator`; triggers **at most 1 controlled revision** (`MAX_COMPLETENESS_REVISIONS = 1`) on omission. |
| **`DEEP`** | Complex 4+ deliverable coding/debugging, multi-step planning, detailed technical analysis, hybrid Personal Memory + External Web (Exa) synthesis. | Bounded task plan (`MAX_PLANNING_ITERATIONS = 2`), personal + local RAG + sanitized Exa evidence under `ToolPolicy`, explicit source-class separation (`PERSONAL_MEMORY` vs `EXTERNAL_WEB`), generous token budget (`>= 1,152` tok). | Full `AnswerCompletenessValidator` checking every deliverable, synthesis, and zero thought leakage; max 1 bounded revision. |

---

## 3. End-to-End Orchestration Pipeline

```mermaid
flowchart TD
    U[User Message] --> P1["Phase 1: Memahami permintaan<br/>decompose_user_intent() -> depth + required_answer_slots"]
    P1 --> QCheck{"Single direct owner fact<br/>& NOT multi-intent?"}
    QCheck -- Yes (QUICK) --> PFR["PersonalFactResolver<br/>(exact SQLite + deterministic date)"]
    PFR --> Out["Phase 5: Menjawab (SSE stream)"]
    QCheck -- No --> P2["Phase 2: Mengumpulkan konteks<br/>Read-only multi-slot fact lookup +<br/>core/birth_dates.py + MemoryRetriever +<br/>AgenticRagOrchestrator (Local RAG / Exa)"]
    P2 --> P3["Phase 3: Menyusun jawaban<br/>Gemma 4 D3 (+ ToolOrchestrator under ToolPolicy)<br/>Safe thought-tag stripping"]
    P3 --> DCheck{"DELIBERATE or DEEP<br/>with required_answer_slots?"}
    DCheck -- No (QUICK) --> Out
    DCheck -- Yes --> P4["Phase 4: Memeriksa kelengkapan<br/>AnswerCompletenessValidator"]
    P4 --> Valid{"All slots covered &<br/>no question-deflection?"}
    Valid -- Yes --> Out
    Valid -- No (rev < 1) --> Rev["1x Controlled Revision<br/>(targeted missing-slot prompt, enable_thinking=False)"]
    Rev --> ReVal["Re-validate (+ deterministic slot safety net)"]
    ReVal --> Out
```

---

## 4. Key Module Responsibilities & Invariants

1. **Deterministic Date Engine (`core/birth_dates.py`):**
   - `get_local_current_date()`, `calculate_birth_date_schedule()`, and `extract_inline_birth_date_from_text()`.
   - Computes exact `age_years`, `birthday_has_passed_this_year`, `is_birthday_today`, `next_birthday_iso/display_id`, `age_at_next_birthday`, and `days_until_next_birthday`.
   - Handles leap-day (`Feb 29`) birthdays cleanly and reports `date_unavailable_reason` instead of fabricating a date if the system clock is unavailable.
   - **Never persists derived age** as a static fact (`profile.age` stays 0 rows).

2. **Multi-Intent Slot Decomposer & Read-Only Enricher (`core/deliberate_response.py`):**
   - Produces typed `AnswerSlot` entries across personal memory (`owner_full_name`, `owner_university`, `owner_major`, `owner_semester`, `owner_internship`, `owner_project`, `owner_work`, `owner_location`, `owner_hobbies`), date calculations (`birth_date`, `current_age`, `next_birthday`), coding/analysis deliverables (`bug_identification`, `root_cause`, `solution`, `fixed_code`, `implementation_example`, `test_example`), and hybrid synthesis (`personal_topic_context`, `external_research`, `synthesis_relationship`).
   - `PersonalFactResolver.detect_intent()` explicitly yields (`return None`) on multi-intent queries and inline DOB calculation prompts so single-slot short-circuits never truncate multi-part questions, while adding `NEXT_BIRTHDAY_LOOKUP` for single-slot next-birthday queries.
   - `enrich_slots_with_verified_grounding()` is strictly **read-only** and scoped to `profile_context` (respecting `has_memory_space` so guests/visitors never see owner facts).

3. **Bounded Completeness Validator (`validate_answer_completeness()`):**
   - Evaluates structured requirements (retrieved fact markers, computed date/age values, code blocks, test assertions, cause/solution explanations, hybrid synthesis, non-deflection check, zero thought-tag leakage) without penalizing concise complete answers.
   - Strictly bounded: `MAX_COMPLETENESS_REVISIONS = 1`, `MAX_PLANNING_ITERATIONS = 2`. No unbounded agent loops.

4. **Hidden Thought Non-Leakage (`core/backends/llama_cpp_backend.py` & `core/inference.py`):**
   - Streaming chunk-boundary filter holds back partial `<|channel>thought` / `<think>` markers and suppresses everything until `<channel|>` / `</think>`, guaranteeing hidden thoughts never reach SSE `token` events, chat history, or SQLite.
   - `DeliberateTurnTelemetry` exposes only safe developer metadata (`response_depth`, `detected_intent_count`, `required_answer_slots`, `retrieval_operations`, `tool_rounds`, `validation_result`, `revision_count`, `total_preparation_time_ms`) in the Tauri Inspector (`ChatView.tsx`).
