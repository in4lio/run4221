"""Recognize a normalized race date in a verbatim organizer quote."""

from __future__ import annotations

import re
from datetime import date

# Month names used by the tracked races' English, German, Spanish, Dutch,
# Portuguese, Danish, French and Italian pages. Match whole names or abbreviations.
_MONTHS = (
    "january jan januar enero ene januari janeiro janvier janv gennaio gen",
    "february feb februar febrero februari fevereiro fev février févr febbraio",
    "march mar märz mär maerz marzo maart mrt março mars",
    "april apr abril abr avril avr aprile",
    "may mai mayo mei maio maggio mag",
    "june jun juni junio junho juin giugno giu",
    "july jul juli julio julho juillet juil luglio lug",
    "august aug agosto ago augustus août",
    "september sep sept septiembre setiembre setembro septembre settembre set",
    "october oct oktober okt octubre outubro out octobre ottobre ott",
    "november nov noviembre novembre novembro",
    "december dec dezember dez diciembre dic dezembro décembre déc dicembre",
)

_EDITION = (
    r"(?:edition|edición|edição|édition|edizione|editie|ausgabe|"
    r"marathon|maratón|maratona|race|lauf)"
)
_YEAR = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")
_ENTRY = re.compile(
    r"\b(?:lotter\w*|ballot|registr\w*|entries|entry|signup|anmeld\w*|meldeschluss|"
    r"verlos\w*|sorteo|inscrip\w*|inscriç\w*|inschri\w*|iscriz\w*|tilmelding)\b"
    r"|抽選|エントリー",
    re.IGNORECASE,
)
_SENTENCE_END = re.compile(r"[!?;\n]|\.(?:\s+(?=[A-ZÀ-Þ])|$)")


def _page_identifies_year(title: str, primary: str, year: int) -> bool:
    expected = str(year)
    if set(_YEAR.findall(f"{title} {primary}")) != {expected}:
        return False
    if expected in _YEAR.findall(title) and re.search(_EDITION, title, re.IGNORECASE):
        return True
    return bool(re.search(
        rf"\b(?:{year}\s+{_EDITION}|{_EDITION}\s+(?:of\s+|de\s+)?{year})\b",
        primary, re.IGNORECASE,
    ))


def supports_event_date(value: str, quote: str, primary: str, title: str) -> bool:
    try:
        race_date = date.fromisoformat(value)
    except ValueError:
        return False
    day, month, year = race_date.day, race_date.month, race_date.year
    month_name = "(?:" + "|".join(_MONTHS[month - 1].split()) + ")"
    numbered_day = rf"0?{day}(?:st|nd|rd|th|º|°)?"
    day_first = rf"{numbered_day}\.?\s+(?:(?:of|de|den)\s+)?{month_name}"
    month_first = rf"{month_name}\.?\s+{numbered_day}"
    named = rf"(?:{day_first}|{month_first})"
    formats = [
        value, rf"0?{day}\.0?{month}\.{year}", rf"{year}年\s*0?{month}月\s*0?{day}日",
        rf"{named}\.?,?\s+(?:de\s+)?{year}",
    ]
    if day > 12 or day == month:
        formats.extend([rf"0?{day}/0?{month}/{year}", rf"0?{month}/0?{day}/{year}"])
    if _page_identifies_year(title, primary, year):
        formats.append(rf"{named}(?![,\s]+(?:de\s+)?\d)")
    # Check boundaries in the original text so a quote truncated by the model
    # cannot turn a different day (or year) into the proposed date.
    pattern = r"(?<!\w)(?:" + "|".join(formats) + r")(?!\w)"
    spans = [m.span() for m in re.finditer(re.escape(quote), primary)]
    for match in re.finditer(pattern, primary, re.IGNORECASE):
        if not any(start <= match.start() and match.end() <= end for start, end in spans):
            continue
        # A registration deadline is not a race date, even if the quote contains
        # only the date. Inspect the surrounding organizer statement.
        before = _SENTENCE_END.split(primary[:match.start()])[-1]
        after = _SENTENCE_END.split(primary[match.end():], maxsplit=1)[0]
        if not _ENTRY.search(before + match.group() + after):
            return True
    return False
