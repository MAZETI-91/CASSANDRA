"""Explicit user feedback policy controller for CASSANDRA (Milestone 3).

Enforces the strict separation between:
1. Feedback signals (helpful / not helpful) — stored locally, NOT auto-approved.
2. Corrected responses — user-authored replacement targets.
3. Approved training examples — explicitly consented & reviewed targets.

Never captures ordinary chat messages automatically and never infers
psychological traits, clinical diagnoses, or mental-health states.
"""

from __future__ import annotations

import logging
import uuid
from typing import Optional

from continual_learning.experience_store import (
    DuplicateFeedbackError,
    ExperienceStore,
    ExportStatus,
    FeedbackRecord,
    FeedbackType,
    PreferenceCategory,
    UserPreferenceRecord,
    ValidationError,
    normalize_text,
)

logger = logging.getLogger(__name__)


class FeedbackCollector:
    """High-level coordinator enforcing CASSANDRA's explicit feedback policy."""

    def __init__(
        self,
        store: ExperienceStore,
        session_id: Optional[str] = None,
    ) -> None:
        self._store = store
        self._session_id = (session_id or "").strip() or str(uuid.uuid4())

    @property
    def store(self) -> ExperienceStore:
        """Return the underlying local ExperienceStore."""
        return self._store

    @property
    def session_id(self) -> str:
        """Return the active conversation session identifier."""
        return self._session_id

    def begin_session(self, session_id: str) -> None:
        """Attribute further feedback to a newly started conversation."""
        self._session_id = session_id

    def _upsert_interaction_feedback(
        self,
        *,
        user_message: str,
        assistant_response: str,
        feedback_type: FeedbackType,
        preferred_response: Optional[str],
        rejected_response: Optional[str],
        preference_category: PreferenceCategory | str,
        explicit_training_consent: bool,
        training_approved: bool,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """Insert new feedback or upgrade existing feedback on the same turn."""
        sid = (session_id or self._session_id).strip()
        existing = self._store.find_by_interaction(
            sid, user_message, assistant_response
        )
        if existing is not None:
            try:
                return self._store.update_feedback(
                    existing.feedback_id,
                    feedback_type=feedback_type,
                    preferred_response=preferred_response,
                    clear_preferred_response=preferred_response is None,
                    rejected_response=rejected_response,
                    preference_category=preference_category,
                    explicit_training_consent=explicit_training_consent,
                    training_approved=training_approved,
                    exported_status=ExportStatus.NOT_EXPORTED,
                    request_id=request_id,
                    model_id=model_id,
                )
            except DuplicateFeedbackError:
                return existing

        return self._store.insert_feedback(
            session_id=sid,
            user_message=user_message,
            assistant_response=assistant_response,
            feedback_type=feedback_type,
            preferred_response=preferred_response,
            rejected_response=rejected_response,
            preference_category=preference_category,
            explicit_training_consent=explicit_training_consent,
            training_approved=training_approved,
            request_id=request_id,
            model_id=model_id,
        )

    def record_helpful(
        self,
        user_message: str,
        assistant_response: str,
        *,
        preference_category: PreferenceCategory | str = PreferenceCategory.GENERAL,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """Record explicit positive feedback (signal only; not auto-approved for training)."""
        return self._upsert_interaction_feedback(
            user_message=user_message,
            assistant_response=assistant_response,
            feedback_type=FeedbackType.HELPFUL,
            preferred_response=assistant_response.strip(),
            rejected_response=None,
            preference_category=preference_category,
            explicit_training_consent=False,
            training_approved=False,
            session_id=session_id,
            request_id=request_id,
            model_id=model_id,
        )

    def record_not_helpful(
        self,
        user_message: str,
        assistant_response: str,
        *,
        preference_category: PreferenceCategory | str = PreferenceCategory.GENERAL,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """Record negative feedback; NEVER automatically eligible as an SFT target."""
        return self._upsert_interaction_feedback(
            user_message=user_message,
            assistant_response=assistant_response,
            feedback_type=FeedbackType.NOT_HELPFUL,
            preferred_response=None,
            rejected_response=assistant_response.strip(),
            preference_category=preference_category,
            explicit_training_consent=False,
            training_approved=False,
            session_id=session_id,
            request_id=request_id,
            model_id=model_id,
        )

    def record_correction(
        self,
        user_message: str,
        assistant_response: str,
        preferred_response: str,
        *,
        preference_category: PreferenceCategory | str = PreferenceCategory.GENERAL,
        explicit_training_consent: bool = False,
        approve_for_training: bool = False,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """Store a user-authored replacement answer (optional explicit training approval)."""
        clean_pref = (preferred_response or "").strip()
        if not clean_pref:
            raise ValidationError("Jawaban koreksi tidak boleh kosong.")
        if approve_for_training and not explicit_training_consent:
            raise ValidationError(
                "Persetujuan contoh pelatihan memerlukan izin eksplisit pengguna."
            )
        return self._upsert_interaction_feedback(
            user_message=user_message,
            assistant_response=assistant_response,
            feedback_type=FeedbackType.CORRECTION,
            preferred_response=clean_pref,
            rejected_response=assistant_response.strip(),
            preference_category=preference_category,
            explicit_training_consent=bool(explicit_training_consent),
            training_approved=bool(approve_for_training and explicit_training_consent),
            session_id=session_id,
            request_id=request_id,
            model_id=model_id,
        )

    def save_learning_example(
        self,
        user_message: str,
        assistant_response: str,
        *,
        preferred_response: Optional[str] = None,
        preference_category: PreferenceCategory | str = PreferenceCategory.GENERAL,
        explicit_training_consent: bool = False,
        approve_for_training: bool = False,
        session_id: Optional[str] = None,
        request_id: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> FeedbackRecord:
        """Explicitly save an interaction as a candidate or approved learning example."""
        target = (
            preferred_response.strip()
            if preferred_response is not None and preferred_response.strip()
            else assistant_response.strip()
        )
        if not target:
            raise ValidationError("Target jawaban untuk contoh belajar tidak boleh kosong.")
        if approve_for_training and not explicit_training_consent:
            raise ValidationError(
                "Izin eksplisit pengguna wajib diberikan sebelum menyetujui contoh pelatihan."
            )
        rejected = (
            assistant_response.strip()
            if normalize_text(target) != normalize_text(assistant_response)
            else None
        )
        return self._upsert_interaction_feedback(
            user_message=user_message,
            assistant_response=assistant_response,
            feedback_type=FeedbackType.LEARNING_EXAMPLE,
            preferred_response=target,
            rejected_response=rejected,
            preference_category=preference_category,
            explicit_training_consent=bool(explicit_training_consent),
            training_approved=bool(approve_for_training and explicit_training_consent),
            session_id=session_id,
            request_id=request_id,
            model_id=model_id,
        )

    # ------------------------------------------------------------------
    # Review, editing, approval, rejection, deletion, and preferences
    # ------------------------------------------------------------------

    def list_all_feedback(self) -> list[FeedbackRecord]:
        return self._store.list_feedback()

    def list_approved_examples(self) -> list[FeedbackRecord]:
        return self._store.list_feedback(approved_only=True)

    def edit_preferred_response(
        self,
        feedback_id: str,
        preferred_response: str,
        *,
        preference_category: Optional[PreferenceCategory | str] = None,
        explicit_training_consent: Optional[bool] = None,
        training_approved: Optional[bool] = None,
    ) -> FeedbackRecord:
        """Edit the preferred target answer for a stored feedback record."""
        clean_pref = (preferred_response or "").strip()
        if not clean_pref:
            raise ValidationError("Jawaban yang diharapkan tidak boleh kosong.")

        existing = self._store.get_feedback(feedback_id)
        if existing is None:
            raise ValidationError(f"Feedback tidak ditemukan: {feedback_id}")

        # Upgrade negative-only feedback to correction when user provides a replacement
        new_type: Optional[FeedbackType] = None
        if existing.feedback_type == FeedbackType.NOT_HELPFUL.value:
            new_type = FeedbackType.CORRECTION

        return self._store.update_feedback(
            feedback_id,
            feedback_type=new_type,
            preferred_response=clean_pref,
            preference_category=preference_category,
            explicit_training_consent=explicit_training_consent,
            training_approved=training_approved,
            exported_status=ExportStatus.NOT_EXPORTED,
        )

    def approve_example(
        self,
        feedback_id: str,
        *,
        explicit_training_consent: bool = True,
    ) -> FeedbackRecord:
        """Explicitly approve an eligible stored record for dataset export."""
        return self._store.update_feedback(
            feedback_id,
            explicit_training_consent=bool(explicit_training_consent),
            training_approved=True,
            exported_status=ExportStatus.NOT_EXPORTED,
        )

    def reject_example(self, feedback_id: str) -> FeedbackRecord:
        """Reject/exclude a stored record from training exports."""
        return self._store.update_feedback(
            feedback_id,
            training_approved=False,
            exported_status=ExportStatus.EXCLUDED,
        )

    def delete_example(self, feedback_id: str) -> bool:
        """Permanently delete one stored feedback record."""
        return self._store.delete_feedback(feedback_id)

    def delete_all_feedback(self) -> int:
        """Permanently delete all stored personal feedback records."""
        return self._store.delete_all_feedback()

    def set_user_preference(
        self,
        category: PreferenceCategory | str,
        value: str,
        *,
        active_status: bool = True,
    ) -> UserPreferenceRecord:
        """Persist an explicit user-confirmed preference setting."""
        return self._store.upsert_preference(
            preference_category=category,
            preference_value=value,
            active_status=active_status,
        )

    def list_user_preferences(
        self, *, active_only: bool = False
    ) -> list[UserPreferenceRecord]:
        return self._store.list_preferences(active_only=active_only)

    def delete_user_preference(self, preference_id: str) -> bool:
        return self._store.delete_preference(preference_id)
