"""Strict Indonesian & English Birth-Date Parsing, ISO Normalization & Dynamic Age Calculation.

Design invariants (M-P0.2):
- Exact dates of birth (day + month + year) normalize to canonical ISO ``YYYY-MM-DD``.
- Birthdays without a year normalize to RFC-style month-day ``--MM-DD`` and NEVER guess a year.
- Invalid calendar dates (e.g. 31 Februari 2005, 30 Februari, month 13) and future dates are rejected.
- Age is ALWAYS computed dynamically from ``YYYY-MM-DD`` and the active runtime date — never cached
  as a permanent static memory value.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Optional

_MONTH_NAME_TO_NUM: dict[str, int] = {
    "januari": 1, "january": 1, "jan": 1,
    "februari": 2, "february": 2, "pebruari": 2, "feb": 2,
    "maret": 3, "march": 3, "mar": 3,
    "april": 4, "apr": 4,
    "mei": 5, "may": 5,
    "juni": 6, "june": 6, "jun": 6,
    "juli": 7, "july": 7, "jul": 7,
    "agustus": 8, "august": 8, "agu": 8, "ags": 8, "aug": 8,
    "september": 9, "sept": 9, "sep": 9,
    "oktober": 10, "october": 10, "okt": 10, "oct": 10,
    "november": 11, "nopember": 11, "nov": 11,
    "desember": 12, "december": 12, "des": 12, "dec": 12,
}

_MONTH_NUM_TO_ID: dict[int, str] = {
    1: "Januari",
    2: "Februari",
    3: "Maret",
    4: "April",
    5: "Mei",
    6: "Juni",
    7: "Juli",
    8: "Agustus",
    9: "September",
    10: "Oktober",
    11: "November",
    12: "Desember",
}

MONTH_TOKEN_PATTERN = (
    r"(?:januari|january|jan|februari|february|pebruari|feb|maret|march|mar|"
    r"april|apr|mei|may|juni|june|jun|juli|july|jul|agustus|august|agu|ags|aug|"
    r"september|sept|sep|oktober|october|okt|oct|november|nopember|nov|desember|december|des|dec)"
)

_ISO_FULL_RE = re.compile(r"^\s*(\d{4})-(\d{1,2})-(\d{1,2})\s*$")
_ISO_MD_RE = re.compile(r"^\s*--(\d{1,2})-(\d{1,2})\s*$")
_DMY_MONTH_NAME_RE = re.compile(
    rf"\b(?P<day>\d{{1,2}})\s*(?:[-/.\s]+)\s*(?P<month>{MONTH_TOKEN_PATTERN})\.?"
    r"(?:\s*(?:[-/,.\s]+)\s*(?P<year>\d{4}))?\b",
    re.IGNORECASE,
)
_MDY_MONTH_NAME_RE = re.compile(
    rf"\b(?P<month>{MONTH_TOKEN_PATTERN})\.?\s+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?"
    r"(?:\s*,\s*|\s+)?(?P<year>\d{4})?\b",
    re.IGNORECASE,
)
_DMY_NUMERIC_RE = re.compile(
    r"\b(?P<day>\d{1,2})\s*([/\-.])\s*(?P<month>\d{1,2})(?:\s*\2\s*(?P<year>\d{4}))?\b"
)
_YMD_NUMERIC_RE = re.compile(r"\b(?P<year>\d{4})\s*([/\-])\s*(?P<month>\d{1,2})\s*\2\s*(?P<day>\d{1,2})\b")

_MIN_BIRTH_YEAR = 1900


@dataclass(frozen=True)
class ParsedBirthDate:
    """Validated canonical birth date or yearless birthday."""

    iso_value: str  # "YYYY-MM-DD" when has_year else "--MM-DD"
    has_year: bool
    year: Optional[int]
    month: int
    day: int
    display_id: str  # "1 September 2005" or "1 September"

    @property
    def memory_key(self) -> str:
        return "profile.birth_date" if self.has_year else "profile.birthday"


def _build_validated(
    *,
    day: int,
    month: int,
    year: Optional[int],
    reference_date: Optional[date] = None,
) -> Optional[ParsedBirthDate]:
    if not (1 <= month <= 12):
        return None
    if not (1 <= day <= 31):
        return None
    ref = reference_date or date.today()
    if year is not None:
        if year < _MIN_BIRTH_YEAR or year > ref.year:
            return None
        try:
            dt = date(year, month, day)
        except ValueError:
            return None
        if dt > ref:
            return None
        return ParsedBirthDate(
            iso_value=f"{year:04d}-{month:02d}-{day:02d}",
            has_year=True,
            year=year,
            month=month,
            day=day,
            display_id=f"{day} {_MONTH_NUM_TO_ID[month]} {year}",
        )
    # Yearless birthday: validate calendar day using leap year 2000 so Feb 29 is valid, Feb 30/31 rejected
    try:
        date(2000, month, day)
    except ValueError:
        return None
    return ParsedBirthDate(
        iso_value=f"--{month:02d}-{day:02d}",
        has_year=False,
        year=None,
        month=month,
        day=day,
        display_id=f"{day} {_MONTH_NUM_TO_ID[month]}",
    )


def parse_birth_date(
    raw: str,
    *,
    reference_date: Optional[date] = None,
    allow_without_year: bool = True,
) -> Optional[ParsedBirthDate]:
    """Parse an Indonesian/English/ISO date expression into a validated ``ParsedBirthDate``.

    Returns ``None`` on invalid calendar dates, out-of-range/future years, or ambiguous text.
    Never invents a missing year.
    """
    cleaned = re.sub(r"\s+", " ", (raw or "").strip()).strip(" .!?,;:\"'()")
    if not cleaned:
        return None

    # 1. Canonical ISO YYYY-MM-DD
    m = _ISO_FULL_RE.match(cleaned)
    if m:
        return _build_validated(
            year=int(m.group(1)),
            month=int(m.group(2)),
            day=int(m.group(3)),
            reference_date=reference_date,
        )

    # 2. Canonical yearless --MM-DD
    m = _ISO_MD_RE.match(cleaned)
    if m and allow_without_year:
        return _build_validated(
            year=None,
            month=int(m.group(1)),
            day=int(m.group(2)),
            reference_date=reference_date,
        )

    # 3. YYYY-MM-DD / YYYY/MM/DD embedded
    m = _YMD_NUMERIC_RE.search(cleaned)
    if m:
        return _build_validated(
            year=int(m.group("year")),
            month=int(m.group("month")),
            day=int(m.group("day")),
            reference_date=reference_date,
        )

    # 4. DD <MonthName> [YYYY] (most common Indonesian format: "1 September 2005", "14 Februari")
    m = _DMY_MONTH_NAME_RE.search(cleaned)
    if m:
        month_num = _MONTH_NAME_TO_NUM.get(m.group("month").lower())
        if month_num is None:
            return None
        year_raw = m.group("year")
        if year_raw is None and not allow_without_year:
            return None
        return _build_validated(
            year=int(year_raw) if year_raw else None,
            month=month_num,
            day=int(m.group("day")),
            reference_date=reference_date,
        )

    # 5. <MonthName> DD[, YYYY] (English format: "September 1, 2005")
    m = _MDY_MONTH_NAME_RE.search(cleaned)
    if m:
        month_num = _MONTH_NAME_TO_NUM.get(m.group("month").lower())
        if month_num is None:
            return None
        year_raw = m.group("year")
        if year_raw is None and not allow_without_year:
            return None
        return _build_validated(
            year=int(year_raw) if year_raw else None,
            month=month_num,
            day=int(m.group("day")),
            reference_date=reference_date,
        )

    # 6. DD/MM/YYYY or DD-MM-YYYY (Indonesian day-first convention; reject ambiguous numeric without year unless <= 12)
    m = _DMY_NUMERIC_RE.search(cleaned)
    if m:
        year_raw = m.group("year")
        if year_raw is None and not allow_without_year:
            return None
        day_num = int(m.group("day"))
        month_num = int(m.group("month"))
        if year_raw is None and not (1 <= month_num <= 12 and 1 <= day_num <= 31):
            return None
        return _build_validated(
            year=int(year_raw) if year_raw else None,
            month=month_num,
            day=day_num,
            reference_date=reference_date,
        )

    return None


def format_birth_date_id(value: str) -> str:
    """Format canonical ``YYYY-MM-DD`` or ``--MM-DD`` into natural Indonesian display text."""
    parsed = parse_birth_date(value, allow_without_year=True)
    if parsed is not None:
        return parsed.display_id
    return (value or "").strip()


def format_date_id(dt: date) -> str:
    """Format a Python ``date`` as ``'15 Desember 2026'``."""
    return f"{dt.day} {_MONTH_NUM_TO_ID[dt.month]} {dt.year}"


def get_local_current_date() -> Optional[date]:
    """Return the actual local system calendar date safely (never invented)."""
    try:
        today = date.today()
        if today.year < 2000 or today.year > 2100:
            return None
        return today
    except Exception:
        return None


def _safe_birthday_in_year(year: int, month: int, day: int) -> date:
    """Resolve (month, day) in ``year`` safely, mapping Feb 29 -> Feb 28 in non-leap years."""
    try:
        return date(year, month, day)
    except ValueError:
        if month == 2 and day == 29:
            return date(year, 2, 28)
        raise


@dataclass(frozen=True)
class BirthDateSchedule:
    """Deterministic birth-date, dynamic age, and next-birthday calculation bundle."""

    birth_date_iso: str
    has_birth_year: bool
    birth_date_display_id: str
    current_date_iso: Optional[str]
    current_date_display_id: Optional[str]
    age_years: Optional[int]
    is_birthday_today: Optional[bool]
    birthday_has_passed_this_year: Optional[bool]
    next_birthday_iso: Optional[str]
    next_birthday_display_id: Optional[str]
    age_at_next_birthday: Optional[int]
    days_until_next_birthday: Optional[int]
    date_unavailable_reason: Optional[str] = None


def calculate_age_years(iso_birth_date: str, *, on_date: Optional[date] = None) -> Optional[int]:
    """Dynamically compute exact whole-year age from canonical ``YYYY-MM-DD`` and ``on_date``."""
    ref = on_date or get_local_current_date()
    if ref is None:
        return None
    parsed = parse_birth_date(iso_birth_date, reference_date=ref, allow_without_year=False)
    if parsed is None or not parsed.has_year or parsed.year is None:
        return None
    age = ref.year - parsed.year - ((ref.month, ref.day) < (parsed.month, parsed.day))
    return age if age >= 0 else None


def calculate_birth_date_schedule(
    raw_or_iso_birth_date: str,
    *,
    on_date: Optional[date] = None,
    allow_system_clock: bool = True,
) -> Optional[BirthDateSchedule]:
    """Compute exact age, next birthday, age at next birthday, and countdown deterministically.

    Never stores or caches derived age. If no valid current date is available, sets
    ``date_unavailable_reason`` so callers communicate uncertainty instead of inventing a date.
    """
    ref: Optional[date] = on_date if on_date is not None else (get_local_current_date() if allow_system_clock else None)
    parsed = parse_birth_date(
        raw_or_iso_birth_date,
        reference_date=ref,
        allow_without_year=True,
    )
    if parsed is None:
        return None

    if ref is None:
        return BirthDateSchedule(
            birth_date_iso=parsed.iso_value,
            has_birth_year=parsed.has_year,
            birth_date_display_id=parsed.display_id,
            current_date_iso=None,
            current_date_display_id=None,
            age_years=None,
            is_birthday_today=None,
            birthday_has_passed_this_year=None,
            next_birthday_iso=None,
            next_birthday_display_id=None,
            age_at_next_birthday=None,
            days_until_next_birthday=None,
            date_unavailable_reason="Tanggal lokal sistem tidak tersedia saat ini sehingga umur dan ulang tahun berikutnya belum dapat dihitung pasti.",
        )

    this_year_bday = _safe_birthday_in_year(ref.year, parsed.month, parsed.day)
    is_today = (ref == this_year_bday)
    has_passed = (ref > this_year_bday)

    if has_passed:
        next_bday = _safe_birthday_in_year(ref.year + 1, parsed.month, parsed.day)
    elif is_today:
        # On the birthday itself, the upcoming next birthday is next year; current age already incremented.
        next_bday = _safe_birthday_in_year(ref.year + 1, parsed.month, parsed.day)
    else:
        next_bday = this_year_bday

    days_until = (next_bday - ref).days

    age_now: Optional[int] = None
    age_next: Optional[int] = None
    if parsed.has_year and parsed.year is not None:
        age_now = ref.year - parsed.year - ((ref.month, ref.day) < (parsed.month, parsed.day))
        if age_now < 0:
            return None
        age_next = next_bday.year - parsed.year

    return BirthDateSchedule(
        birth_date_iso=parsed.iso_value,
        has_birth_year=parsed.has_year,
        birth_date_display_id=parsed.display_id,
        current_date_iso=ref.isoformat(),
        current_date_display_id=format_date_id(ref),
        age_years=age_now,
        is_birthday_today=is_today,
        birthday_has_passed_this_year=has_passed,
        next_birthday_iso=next_bday.isoformat(),
        next_birthday_display_id=format_date_id(next_bday),
        age_at_next_birthday=age_next,
        days_until_next_birthday=days_until,
        date_unavailable_reason=None,
    )


_INLINE_DOB_CUE_RE = re.compile(
    r"\b(?:(?:aku|saya|gue|gw)\s+lahir(?:\s+(?:di|pada))?(?:\s+(?:tanggal|tgl\.?))?"
    r"|(?:tanggal|tgl\.?)\s+lahir(?:ku|\s+(?:saya|aku))?(?:\s+(?:adalah|itu|:))?"
    r"|(?:ulang\s*tahun|ultah)(?:ku|\s+(?:saya|aku))?(?:\s+(?:adalah|di|pada|tanggal|tgl\.?|:))*"
    r"|i\s+was\s+born(?:\s+on)?|my\s+(?:date\s+of\s+birth|birth\s*date|birthday)\s+is)\s+"
    r"([0-9]{1,4}[^.!?\n,;]{3,36}|[A-Za-z]{3,12}\s+[0-9]{1,2}[^.!?\n;]{0,14})",
    re.IGNORECASE,
)


def extract_inline_birth_date_from_text(
    text: str,
    *,
    reference_date: Optional[date] = None,
) -> Optional[ParsedBirthDate]:
    """Extract a validated DOB/birthday mentioned inline inside a user message (read-only helper)."""
    cleaned = (text or "").strip()
    if not cleaned:
        return None
    for m in _INLINE_DOB_CUE_RE.finditer(cleaned):
        candidate_span = (m.group(1) or "").strip()
        parsed = parse_birth_date(
            candidate_span,
            reference_date=reference_date,
            allow_without_year=True,
        )
        if parsed is not None:
            return parsed
    return None
