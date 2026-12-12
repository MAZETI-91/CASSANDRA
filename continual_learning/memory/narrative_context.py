"""Structured narrative summarization and grounded context builder for CASSANDRA (M5.3.4).

Prioritizes semantic fidelity over aggressive compression:
- Extracts explicit user-stated facts, perspective, and concerns without inventing
  timelines, motives, or psychological diagnoses.
- Builds a compact, explicitly segmented prompt context block separating:
  CONFIRMED_USER_FACTS, USER_STATED_PERSPECTIVE, PREVIOUS_DISCUSSION,
  LATEST_DEVELOPMENT, UNRESOLVED_CONTEXT, and UNKNOWN_INFORMATION.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from core.attribution import asks_for_a_fact, note_for

_WS_RE = re.compile(r"\s+")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")

_PERSPECTIVE_CUE_RE = re.compile(
    r"\b(?:menurutku|menurut\s+saya|bagiku|buatku|rasanya|aku\s+merasa|saya\s+merasa|"
    r"pengguna\s+merasa|sebenarnya|jujur|pandanganku|pandangannya|melihatnya\s+sebagai)\b",
    re.IGNORECASE,
)

_CONCERN_CUE_RE = re.compile(
    r"(?:\?|\b(?:khawatir|takut|bingung|ragu|dilema|kepikiran|belum\s+tahu|tidak\s+yakin|"
    r"gimana\s+harus|apa\s+yang\s+harus)\b)",
    re.IGNORECASE,
)

_PRONOUN_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bdiriku\b", re.IGNORECASE), "dirinya"),
    (re.compile(r"\bkemampuanku\b", re.IGNORECASE), "kemampuannya"),
    (re.compile(r"\bperasaanku\b", re.IGNORECASE), "perasaannya"),
    (re.compile(r"\bpikiranku\b", re.IGNORECASE), "pikirannya"),
    (re.compile(r"\bkeraguanku\b", re.IGNORECASE), "keraguannya"),
    (re.compile(r"\bceritaku\b", re.IGNORECASE), "ceritanya"),
    (re.compile(r"\bmasalahku\b", re.IGNORECASE), "masalahnya"),
    (re.compile(r"\bhidupku\b", re.IGNORECASE), "hidupnya"),
    (re.compile(r"\bpandanganku\b", re.IGNORECASE), "pandangannya"),
    (re.compile(r"\bkeputusanku\b", re.IGNORECASE), "keputusannya"),
    (re.compile(r"\btemanku\b", re.IGNORECASE), "temannya"),
    (re.compile(r"\bpacarku\b", re.IGNORECASE), "pacarnya"),
    (re.compile(r"\bmantanku\b", re.IGNORECASE), "mantannya"),
    (re.compile(r"\bkeluargaku\b", re.IGNORECASE), "keluarganya"),
    (re.compile(r"\bkarierku\b", re.IGNORECASE), "kariernya"),
    (re.compile(r"\bproyekku\b", re.IGNORECASE), "proyeknya"),
    (re.compile(r"\bskripsiku\b", re.IGNORECASE), "skripsinya"),
    (re.compile(r"\bpresentasiku\b", re.IGNORECASE), "presentasinya"),
    (re.compile(r"\b(?:aku|saya|gue|gw)\b", re.IGNORECASE), "pengguna"),
)


def _clean_segment(text: str, max_len: int = 360) -> str:
    cleaned = _WS_RE.sub(" ", (text or "").strip()).strip("() ")
    if len(cleaned) > max_len:
        # Cut cleanly on word boundary without leaving dangling '('
        cut = cleaned[: max_len - 1].rsplit(" ", 1)[0].rstrip(" ,;:-(")
        cleaned = (cut or cleaned[: max_len - 1].rstrip()) + "…"
    return cleaned


def normalize_user_perspective_text(text: str, *, max_len: int = 420) -> str:
    """Normalize first-person user phrasing to clear, objective user-attributed framing."""
    out = _clean_segment(text, max_len=max_len)
    if not out:
        return out
    for pat, repl in _PRONOUN_SUBS:
        out = pat.sub(repl, out)
    if out.startswith("pengguna "):
        out = "Pengguna " + out[len("pengguna "):]
    return _clean_segment(out, max_len=max_len)


@dataclass(frozen=True)
class NarrativeExtractionPayload:
    """Structured narrative components extracted strictly from user-stated text."""

    summary: str
    background_context: Optional[str]
    key_facts: tuple[str, ...]
    user_perspective: Optional[str]
    user_concerns: Optional[str]
    already_discussed: tuple[str, ...]


def extract_narrative_structure(
    story_text: str,
    *,
    people_names: Sequence[str] = (),
    explicit_feelings: Optional[str] = None,
) -> NarrativeExtractionPayload:
    """Extract high-fidelity structured narrative fields strictly from user text.

    Unknown fields remain ``None`` or empty; never invents timelines, motives, or diagnoses.
    """
    normalized_full = normalize_user_perspective_text(story_text, max_len=460)
    raw_sentences = [
        _clean_segment(s, max_len=220)
        for s in _SENTENCE_SPLIT_RE.split((story_text or "").strip())
        if len(s.strip()) >= 8
    ]
    norm_sentences = [normalize_user_perspective_text(s, max_len=200) for s in raw_sentences]

    # Key facts: preserve distinct factual/event clauses explicitly stated by the user
    key_facts: list[str] = []
    seen: set[str] = set()
    for ns in norm_sentences[:6]:
        nk = ns.lower()
        if nk not in seen and not asks_for_a_fact(ns):
            seen.add(nk)
            key_facts.append(ns)
    if not key_facts and normalized_full:
        key_facts.append(_clean_segment(normalized_full, max_len=200))

    if people_names:
        who_fact = f"Orang yang disebut pengguna: {', '.join(people_names[:4])}"
        if who_fact.lower() not in seen:
            key_facts.append(who_fact)

    # Background context: first substantive sentence (or full normalized summary if single-sentence)
    background_context = norm_sentences[0] if norm_sentences else (normalized_full or None)

    # User-stated perspective (ONLY if explicit perspective cue exists)
    user_perspective: Optional[str] = None
    for raw_s, norm_s in zip(raw_sentences, norm_sentences):
        if _PERSPECTIVE_CUE_RE.search(raw_s):
            user_perspective = norm_s
            break

    # User-stated concerns / questions (ONLY if explicit concern/question cue exists)
    user_concerns: Optional[str] = None
    for raw_s, norm_s in zip(raw_sentences, norm_sentences):
        if _CONCERN_CUE_RE.search(raw_s):
            user_concerns = norm_s
            break
    if user_concerns is None and explicit_feelings:
        user_concerns = f"Perasaan yang disebut pengguna: {explicit_feelings}"

    already_discussed = tuple(key_facts[:3])

    return NarrativeExtractionPayload(
        summary=normalized_full,
        background_context=background_context,
        key_facts=tuple(key_facts[:8]),
        user_perspective=user_perspective,
        user_concerns=user_concerns,
        already_discussed=already_discussed,
    )


def build_structured_narrative_context(
    *,
    episodes: Sequence[Any],
    threads: Sequence[Any],
    people: Sequence[Any] = (),
) -> list[str]:
    """Build compact, explicitly segmented narrative grounding lines for Qwen3.5.

    Explicitly separates:
    - CONFIRMED_USER_FACTS
    - USER_STATED_PERSPECTIVE
    - PREVIOUS_DISCUSSION
    - LATEST_DEVELOPMENT
    - UNRESOLVED_CONTEXT
    - UNKNOWN_INFORMATION
    """
    if not episodes and not threads:
        return []

    lines: list[str] = []

    # 1. CONFIRMED_USER_FACTS
    facts: list[str] = []
    seen_facts: set[str] = set()
    for p in people[:3]:
        rel = getattr(p, "relationship_to_user", "")
        name = getattr(p, "canonical_name", "")
        pref = getattr(p, "effective_reference", None) or name
        aliases = tuple(getattr(p, "aliases", ()) or ())
        if name:
            alias_note = (
                f", alias/panggilan: {', '.join(aliases)}, satu orang yang sama"
                if aliases
                else ""
            )
            f_line = f"{pref} (nama: {name}{alias_note}, hubungan: {rel})" if rel else f"{pref} ({name}{alias_note})"
            if f_line.lower() not in seen_facts:
                seen_facts.add(f_line.lower())
                facts.append(f_line)

    for ep in episodes[:2]:
        ep_facts = getattr(ep, "key_facts", ()) or ()
        if ep_facts:
            for f in ep_facts[:3]:
                if f.lower() not in seen_facts:
                    seen_facts.add(f.lower())
                    facts.append(f)
        else:
            s = str(getattr(ep, "summary", "") or "").strip()
            if s and s.lower() not in seen_facts:
                seen_facts.add(s.lower())
                facts.append(s)

    if facts:
        lines.append(f"- CONFIRMED_USER_FACTS: {' ; '.join(facts[:4])}")

    # 2. USER_STATED_PERSPECTIVE
    perspectives: list[str] = []
    for ep in episodes[:2]:
        persp = getattr(ep, "user_perspective", None)
        feel = getattr(ep, "user_stated_feelings", None)
        if persp:
            perspectives.append(persp)
        if feel:
            perspectives.append(f"perasaan disebut pengguna: {feel}")
    if perspectives:
        lines.append(f"- USER_STATED_PERSPECTIVE: {' | '.join(dict.fromkeys(perspectives))}")

    # 3. PREVIOUS_DISCUSSION
    prev_items: list[str] = []
    explained_notes: list[str] = []
    for ep in episodes[:2]:
        occ = getattr(ep, "occurred_date", "")
        bg = getattr(ep, "background_context", None) or getattr(ep, "summary", "")
        if bg:
            note = note_for(getattr(ep, "attribution", None))
            prev_items.append(
                (f"[{occ}] " if occ else "") + str(bg) + (f" [{note}]" if note else "")
            )
    for th in threads[:2]:
        for ex in (getattr(th, "already_explained", ()) or ())[-2:]:
            if ex:
                explained_notes.append(str(ex))
    if prev_items or explained_notes:
        explained_part = (
            f" | Sudah dijelaskan pengguna (jangan tanyakan ulang): {'; '.join(dict.fromkeys(explained_notes[:2]))}"
            if explained_notes
            else ""
        )
        lines.append(f"- PREVIOUS_DISCUSSION: {' ; '.join(prev_items[:2])}{explained_part}")

    # 4. LATEST_DEVELOPMENT
    latest_devs: list[str] = []
    for ep in episodes[:2]:
        ld = getattr(ep, "latest_development", None)
        if ld:
            latest_devs.append(str(ld))
        else:
            chrono = getattr(ep, "chronology", ()) or ()
            if len(chrono) >= 2:
                last_ev = chrono[-1]
                latest_devs.append(f"[{last_ev.get('date', '')}] {last_ev.get('event', '')}".strip())
    if latest_devs:
        lines.append(f"- LATEST_DEVELOPMENT: {' ; '.join(dict.fromkeys(latest_devs))}")

    # 5. UNRESOLVED_CONTEXT
    unresolved: list[str] = []
    for ep in episodes[:2]:
        st = getattr(ep, "status", "active")
        res_st = getattr(ep, "resolution_state", st)
        if st == "resolved":
            unresolved.append("Status: pengguna sudah menyatakan masalah ini selesai.")
        else:
            uc = getattr(ep, "unresolved_context", None) or getattr(ep, "user_concerns", None)
            if uc:
                unresolved.append(f"[{res_st}] {uc}")
            req_c = getattr(ep, "requested_continuation", None)
            if req_c:
                unresolved.append(req_c)
    for th in threads[:1]:
        if getattr(th, "user_preference_mode", "") == "listening_only":
            unresolved.append("Preferensi pengguna: ingin didengarkan dulu sebelum diberi saran.")
    if unresolved:
        lines.append(f"- UNRESOLVED_CONTEXT: {' | '.join(dict.fromkeys(unresolved[:3]))}")

    # 6. UNKNOWN_INFORMATION (explicit anti-fabrication boundary!)
    unknowns: list[str] = [
        "durasi/sejak kapan masalah bermula (jika tidak tertulis di atas)",
        "motif atau tindakan pihak lain yang tidak disebut pengguna",
    ]
    if not latest_devs:
        unknowns.append("perkembangan terbaru setelah sesi sebelumnya")
    if all(getattr(ep, "status", "active") != "resolved" for ep in episodes[:2]):
        unknowns.append("apakah masalah sudah membaik/selesai (JANGAN berasumsi sudah membaik)")
    lines.append(f"- UNKNOWN_INFORMATION (JANGAN dikarang): {'; '.join(unknowns)}")

    return lines
