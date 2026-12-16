"""Recognize a normalized race date in a verbatim organizer quote."""

from __future__ import annotations

import re
from collections.abc import Iterator
from datetime import date, datetime

# Month names used by the tracked races' English, German, Spanish, Dutch,
# Portuguese, Danish, French and Italian pages. Match whole names or abbreviations.
_MONTHS = (
    "january jan januar enero ene januari janeiro janvier janv gennaio gen",
    "february feb februar febrero februari fevereiro fev février févr febbraio",
    "march mar märz mär maerz marzo maart mrt março mars marts",
    "april apr abril abr avril avr aprile",
    "may mai mayo mei maio maggio mag maj",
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
    r"\b(?:lotter\w*|ballot|cut[ -]?offs?|clos(?:es|ing)|registr\w*|entries|entry|"
    r"sign[\s‐‑-]?up|deadlines?|applications?|apply|anmeld\w*|meldeschluss|bewerb\w*|verlos\w*|sorteo|"
    r"inscrip\w*|inscriç\w*|inschri\w*|iscriz\w*|tilmelding)\b"
    r"|抽選|エントリー|受付|申込|締切",
    re.IGNORECASE,
)
_ENTRY_ACTION = re.compile(
    r"\b(?:deadlines?|clos(?:e|es|ed|ing)|(?:open|end|start)(?:s|ed|ing)?|apply|by|until)\b",
    re.IGNORECASE,
)
_RACE_SCHEDULE = re.compile(
    r"\b(?:[^\W\d_]*(?:marathon|lauf)|race|event|maratón|maratona|carrera|course|wedstrijd|løbet)\s+"
    r"(?P<predicate>(?:is |was |has been )?(?:postponed|rescheduled|moved|scheduled)|"
    r"takes place|starts|is)?\s*(?:on|to|for|am|el|le|op|den)\s*$",
    re.IGNORECASE,
)
_STATEMENT_END = re.compile(r"[!?;。！？]|\b(?P<word>\w+)\.(?=\s+[A-ZÀ-Þ]|$)")
_ABBREVIATIONS = {"bzw", "ca", "einschl", "inkl", "lt", "sept", "vgl", "zzgl"}
_CONJUNCTION = re.compile(r"\s+(?:and|but|und|aber|y|et|og|maar)\s+", re.IGNORECASE)
_MONTH_WORD = "(?:" + "|".join(word for names in _MONTHS for word in names.split()) + ")"
_DAY = r"(?:0?[1-9]|[12]\d|3[01])(?:st|nd|rd|th|er)?"
_NAMED_DAY = rf"(?:{_DAY}\.?\s+(?:(?:of|de|den)\s+)?{_MONTH_WORD}|{_MONTH_WORD}\.?\s+{_DAY})"
_DATE = (
    rf"(?:{_NAMED_DAY}(?:\.?,?\s+(?:de\s+)?\d{{4}})?|\d{{4}}-\d{{2}}-\d{{2}}|"
    rf"{_DAY}[./]{_DAY}[./]\d{{4}}|(?:\d{{4}}年)?\d{{1,2}}月\d{{1,2}}日)"
)
_RANGE = r"(?:[-–—〜～]|\b(?:to|through|until|and|bis(?:\s+zum)?|tot|til|au|al|a)\b)"
_RANGE_BEFORE = re.compile(rf"(?<![\dA-Za-z])(?:{_DATE}|{_DAY})\.?\s*{_RANGE}\s*$", re.IGNORECASE)
_RANGE_AFTER = re.compile(
    rf"^\s*{_RANGE}\s*(?:{_DATE}(?!\d)|{_DAY}(?=\s*[.!?;)]?\s*$))", re.IGNORECASE
)


def statement_spans(primary: str) -> Iterator[tuple[int, int]]:
    start = 0
    for boundary in _STATEMENT_END.finditer(primary):
        word = boundary["word"]
        if word and (
            (word.isdigit() and len(word) <= 2)
            or (len(word) == 1 or word.casefold() in _ABBREVIATIONS)
        ):
            continue  # Ordinal days and abbreviations can precede capitalized month names.
        yield start, boundary.end()
        start = boundary.end()
    yield start, len(primary)


def _date_governs_race(before: str, after: str) -> bool:
    if _RANGE_BEFORE.search(before) or _RANGE_AFTER.search(after):
        return False
    if not _ENTRY.search(before) and not _ENTRY.search(after):
        return True
    # In a mixed statement, bind the date to an explicit race phrase. A conjunction
    # alone can share the previous subject ("Registration opens ... and closes ...").
    left = _CONJUNCTION.split(before)[-1]
    race = _RACE_SCHEDULE.search(left)
    if not race:
        return False
    subject = left[: race.start()]
    if _ENTRY_ACTION.search(subject) or (race["predicate"] and _ENTRY.search(subject)):
        return False  # "The lottery for the marathon is on [date]" schedules the lottery.
    # "The marathon is postponed to [date] and all entries remain valid" dates the race.
    return not _ENTRY.search(_CONJUNCTION.split(after, maxsplit=1)[0])


def _page_identifies_year(title: str, primary: str, year: int) -> bool:
    expected = str(year)
    if set(_YEAR.findall(f"{title} {primary}")) != {expected}:
        return False
    if expected in _YEAR.findall(title) and re.search(_EDITION, title, re.IGNORECASE):
        return True
    return bool(
        re.search(
            rf"\b(?:{year}\s+{_EDITION}|{_EDITION}\s+(?:of\s+|de\s+)?{year})\b",
            primary,
            re.IGNORECASE,
        )
    )


def has_entry_window(primary: str, quote: str, opening: str, deadline: str) -> bool:
    """Keep both dates in one printed range, even if a quote clips a digit."""
    if not opening or not deadline:
        return False
    bounds = re.compile(
        rf"(?<!\w){re.escape(opening)}\s*{_RANGE}\s*{re.escape(deadline)}(?!\w)",
        re.IGNORECASE,
    )
    return any(
        match.start() <= span.start() and span.end() <= match.end()
        for span in bounds.finditer(primary)
        for match in re.finditer(re.escape(quote), primary)
    )


def has_closing_bound(quote: str, deadline: str) -> bool:
    if not deadline:
        return False
    # A dash denotes a range only when it follows the opening day.
    bound = r"(?:\b(?:to|until|through|by|clos(?:e[sd]?) on|end(?:s|ed)? on)\s+|"
    bound += rf"(?<!\w)(?:{_DATE}|{_DAY})\s*[-–—]\s*)"
    return bool(re.search(bound + re.escape(deadline) + r"(?!\w)", quote, re.IGNORECASE))


def deadline_editions(quote: str, deadline: str, race_name: str) -> set[str]:
    """Edition labels in the quoted statement containing the closing date."""
    label = f"(?:{re.escape(race_name)}|{_EDITION})" if race_name else _EDITION
    pattern = rf"\b(?:(\d{{4}})\s+{label}|{label}\s+(?:of\s+|de\s+)?(\d{{4}}))\b"
    years = set()
    for start, end in statement_spans(quote):
        statement = quote[start:end]
        if deadline in statement:
            label_text = statement.replace(deadline, " ")
            years.update(a or b for a, b in re.findall(pattern, label_text, re.IGNORECASE))
    return years


def supports_event_date(value: str, quote: str, primary: str, title: str) -> bool:
    try:
        race_date = date.fromisoformat(value)
    except ValueError:
        return False
    day, month, year = race_date.day, race_date.month, race_date.year
    month_name = "(?:" + "|".join(_MONTHS[month - 1].split()) + ")"
    suffix = "st|nd|rd|th|º|°|er" if day == 1 else "st|nd|rd|th|º|°"
    numbered_day = rf"0?{day}(?:{suffix})?"
    day_first = rf"{numbered_day}\.?\s+(?:(?:of|de|den)\s+)?{month_name}"
    month_first = rf"{month_name}\.?\s+{numbered_day}"
    named = rf"(?:{day_first}|{month_first})"
    formats = [
        rf"0?{day}\.0?{month}\.{year}",
        rf"{named}\.?,?\s+(?:de\s+)?{year}",
    ]
    if day > 12 or day == month:
        formats.extend([rf"0?{day}/0?{month}/{year}", rf"0?{month}/0?{day}/{year}"])
    if _page_identifies_year(title, primary, year):
        formats.append(rf"{named}(?![,\s]+(?:de\s+)?\d)")
    # Check boundaries in the original text so a quote truncated by the model
    # cannot turn a different day (or year) into the proposed date.
    # Timestamps have a word character after the date. Match and validate the time
    # even when the quote contains only the ISO calendar date.
    iso_time = r"(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?"
    formats.append(rf"(?P<iso>{value}{iso_time})(?![:\d])")
    western = r"(?<!\w)(?:" + "|".join(formats) + r")(?!\w)"
    japanese = rf"(?<![0-9A-Za-z_]){year}年\s*0?{month}月\s*0?{day}日(?![0-9A-Za-z_])"
    pattern = re.compile(rf"{western}|{japanese}", re.IGNORECASE)
    spans = [m.span() for m in re.finditer(re.escape(quote), primary)]
    for start, end in statement_spans(primary):
        for match in pattern.finditer(primary, start, end):
            date_end = match.end()
            if timestamp := match["iso"]:
                try:
                    datetime.fromisoformat(timestamp)
                except ValueError:
                    continue
                date_end = match.start() + len(value)
            if not any(a <= match.start() and date_end <= b for a, b in spans):
                continue
            if _date_governs_race(primary[start : match.start()], primary[match.end() : end]):
                return True
    return False
