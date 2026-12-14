"""Local-first Automatic & Longitudinal Personal Memory subsystem for CASSANDRA (M4.2–M5.2)."""

from continual_learning.memory.longitudinal_memory import (
    EntityResolutionResult,
    EpisodeRecord,
    LongitudinalMemoryStore,
    PersonRecord,
    SensitiveRecordMeta,
    ThreadRecord,
    VALID_PRONOUN_STYLES,
    VALID_RELATIONSHIPS,
    VALID_SENSITIVE_RECORD_TYPES,
)
from continual_learning.memory.memory_extractor import (
    ExtractionBatchResult,
    MemoryExtractor,
)
from continual_learning.memory.memory_manager import (
    CURRENT_MEMORY_SCHEMA_VERSION,
    ConversationSummary,
    MemoryCandidate,
    MemoryHistoryEntry,
    MemoryItem,
    MemoryManager,
    MemoryPolicyRejectedError,
    MemorySaveOutcome,
    MemoryStoreError,
    apply_memory_migrations,
    create_verified_db_backup,
    verify_database_integrity,
)
from continual_learning.memory.memory_policy import (
    VALID_MEMORY_CATEGORIES,
    VALID_MEMORY_STATUSES,
    VALID_PRIVACY_CLASSES,
    MemoryCategory,
    MemoryPolicy,
    MemoryStatus,
    PolicyDecision,
    PrivacyClass,
)
from continual_learning.memory.memory_ranker import MemoryRanker, RankedMemory
from continual_learning.memory.memory_retriever import (
    MemoryRetrievalBackend,
    MemoryRetriever,
    RetrievalResult,
    SQLiteFTS5RetrievalBackend,
)
from continual_learning.memory.memory_summarizer import MemorySummarizer
from continual_learning.memory.personal_fact_resolver import (
    INTENT_TO_MEMORY_KEYS,
    PersonalFactIntent,
    PersonalFactResolution,
    PersonalFactResolver,
)
from continual_learning.memory.sensitive_crypto import (
    LocalSensitiveVault,
    SCHEME_WINDOWS_DPAPI_V1,
    SensitiveCryptoUnavailableError,
)

__all__ = [
    "CURRENT_MEMORY_SCHEMA_VERSION",
    "ConversationSummary",
    "EntityResolutionResult",
    "EpisodeRecord",
    "ExtractionBatchResult",
    "INTENT_TO_MEMORY_KEYS",
    "LocalSensitiveVault",
    "LongitudinalMemoryStore",
    "MemoryCandidate",
    "MemoryCategory",
    "MemoryExtractor",
    "MemoryHistoryEntry",
    "MemoryItem",
    "MemoryManager",
    "MemoryPolicy",
    "MemoryPolicyRejectedError",
    "MemoryRanker",
    "MemoryRetrievalBackend",
    "MemoryRetriever",
    "MemorySaveOutcome",
    "MemoryStatus",
    "MemoryStoreError",
    "MemorySummarizer",
    "PersonRecord",
    "PersonalFactIntent",
    "PersonalFactResolution",
    "PersonalFactResolver",
    "PolicyDecision",
    "PrivacyClass",
    "RankedMemory",
    "RetrievalResult",
    "SCHEME_WINDOWS_DPAPI_V1",
    "SQLiteFTS5RetrievalBackend",
    "SensitiveCryptoUnavailableError",
    "SensitiveRecordMeta",
    "ThreadRecord",
    "VALID_MEMORY_CATEGORIES",
    "VALID_MEMORY_STATUSES",
    "VALID_PRIVACY_CLASSES",
    "VALID_PRONOUN_STYLES",
    "VALID_RELATIONSHIPS",
    "VALID_SENSITIVE_RECORD_TYPES",
    "apply_memory_migrations",
    "create_verified_db_backup",
    "verify_database_integrity",
]
