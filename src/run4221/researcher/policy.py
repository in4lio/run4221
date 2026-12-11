from __future__ import annotations

import re
from datetime import date, datetime
from urllib.parse import urlsplit
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from run4221.researcher.schemas import validate_http_url


def source_domain(url: str) -> str:
    validate_http_url(url)
    hostname = urlsplit(url).hostname
    assert hostname is not None
    return hostname.rstrip(".").casefold()


def tracked_race_day(stored: str | None, correction: str | None) -> str | None:
    """Keep refresh on the tracked edition. A move across years needs a moderator."""
    if correction and (not stored or correction[:4] == stored[:4]):
        return correction
    return stored


def registration_window_is_invalid(value: str, race_day: str | None, timezone: str) -> bool:
    # fromisoformat also accepts compact dates, week dates and arbitrary time separators.
    if not re.fullmatch(r"\d{4}-\d{2}(?:-\d{2}(?:[T ]\d{2}:\d{2}.*)?)?", value):
        return True
    try:
        # Even the earliest possible day of a month-only value must be after the race.
        when = datetime.fromisoformat(value + "-01" if len(value) == 7 else value)
        if race_day and when.tzinfo is not None:
            when = when.astimezone(ZoneInfo(timezone))
        return bool(race_day and when.date() > date.fromisoformat(race_day))
    except (ValueError, OverflowError, ZoneInfoNotFoundError):
        return True
