"""Plan from approved registration windows and atomically admit one paid check."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from sqlalchemy import select
from sqlalchemy.orm import Session

from run4221.db import models
from run4221.db.bootstrap import ensure_database_schema
from run4221.db.repository import (
    base_event_query,
    current_domain_registration_window,
    event_to_domain,
)
from run4221.db.research import ResearchSourceRecord
from run4221.db.session import run_serialized_transaction

DAY = timedelta(days=1)


@dataclass(frozen=True)
class ScheduledCheck:
    source: ResearchSourceRecord
    reason: str
    due_at: datetime | None


def _utc(value: datetime) -> datetime:
    # SQLite returns stored UTC timestamps without tzinfo.
    return value.replace(tzinfo=UTC) if value.tzinfo is None else value.astimezone(UTC)


def _check_time(raw: str | None, timezone: str, *, hour: int) -> datetime | None:
    if not raw:
        return None
    try:
        if len(raw) == 10:
            local = datetime.combine(date.fromisoformat(raw), time(hour), ZoneInfo(timezone))
            return local.astimezone(UTC)
        stamp = datetime.fromisoformat(raw)
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=ZoneInfo(timezone))
        return stamp.astimezone(UTC)
    except (ValueError, ZoneInfoNotFoundError, OverflowError):
        return None


def registration_checks(event: models.Event) -> dict[datetime, str]:
    """Recompute on each poll so edits and cancellations take effect immediately."""
    window = current_domain_registration_window(event)
    if (
        window is None
        or window.approved_at is None
        or window.event_edition_id not in (None, event.current_edition_id)
        or event.registration_status in {"closed", "sold_out"}
    ):
        return {}

    checks = {}
    if event.registration_status in {
        "announced",
        "unknown",
    } and window.registration_open_precision not in {"month_only", "estimated"}:
        opening = _check_time(window.registration_open_at, event.timezone, hour=9)
        if opening is not None:
            checks[opening] = "opening"
    closing = _check_time(window.registration_close_at, event.timezone, hour=20)
    if closing is not None:
        checks[closing] = "closing"
    return checks


def _next_check(
    session: Session,
    *,
    now: datetime,
    daily_limit: int,
    include_regular: bool,
    event_public_id: str | None,
) -> ScheduledCheck | None:
    midnight = now.replace(hour=0, minute=0, second=0, microsecond=0)
    cutoff = now - DAY
    latest = {}
    remaining = daily_limit
    for attempt in session.scalars(
        select(models.ScheduledResearchAttempt)
        .where(models.ScheduledResearchAttempt.started_at >= cutoff)
        .order_by(models.ScheduledResearchAttempt.started_at)
    ):
        started = _utc(attempt.started_at)
        latest[attempt.event_id] = started
        if midnight <= started < midnight + DAY:
            remaining -= 1
    if remaining <= 0:
        return None

    # A scheduled post can win the race with this worker. Keep the approved
    # boundary eligible for a real source check, without charging it twice.
    published = {
        (message.event_id, message.registration_window_id, message.message_type)
        for message in session.scalars(
            select(models.ChannelMessage)
            .join(
                models.PublishedRegistration,
                models.PublishedRegistration.message_id == models.ChannelMessage.id,
            )
            .where(
                models.ChannelMessage.status == "published",
                models.ChannelMessage.message_type.in_(("opens_today", "registration_closed")),
                models.ChannelMessage.scheduled_for >= cutoff,
                models.ChannelMessage.scheduled_for <= now,
            )
        )
    }
    query = base_event_query().where(models.Event.status == "monitoring")
    if event_public_id is not None:
        query = query.where(models.Event.public_id == event_public_id)

    reserved = 0
    due = []
    regular = []
    for event in session.scalars(query):
        source = min(
            (item for item in event.sources if item.active),
            key=lambda item: (item.source_type != "registration_page", item.priority, item.id),
            default=None,
        )
        if source is None:
            continue
        last = max(
            (_utc(s.last_checked_at) for s in event.sources if s.last_checked_at is not None),
            default=datetime.min.replace(tzinfo=UTC),
        )
        last = max(last, latest.get(event.id, last))
        checks = registration_checks(event)
        window = current_domain_registration_window(event)
        if window:
            for kind, status, value, hour, reason in (
                ("opens_today", "open", window.registration_open_at, 9, "opening"),
                ("registration_closed", "closed", window.registration_close_at, 20, "closing"),
            ):
                if event.registration_status == status and (event.id, window.id, kind) in published:
                    boundary = _check_time(value, event.timezone, hour=hour)
                    if boundary is not None and boundary <= now:
                        checks[boundary] = reason
        upcoming = [stamp for stamp in checks if now < stamp < midnight + DAY]
        reserved += len(upcoming)
        # One fetch after both boundaries covers the most recent transition.
        when = max((t for t in checks if cutoff < t <= now and t > last), default=None)
        if when is not None:
            due.append((when, source, checks[when]))
        elif include_regular and last <= cutoff and not upcoming:
            regular.append((last, source, "regular"))

    if not due and (not regular or remaining <= reserved):
        return None
    stamp, source, reason = min(
        due or regular, key=lambda row: (row[0], row[1].priority, row[1].id)
    )
    return ScheduledCheck(
        ResearchSourceRecord(source.id, event_to_domain(source.event), source.url),
        reason,
        stamp if due else None,
    )


def claim_scheduled_check(
    *,
    now: datetime,
    daily_limit: int,
    include_regular: bool,
    event_public_id: str | None = None,
    database_url: str | None = None,
) -> ScheduledCheck | None:
    """Commit before network access. A failure or restart still consumes the slot."""
    ensure_database_schema(database_url)
    now = _utc(now)

    def claim(session: Session) -> ScheduledCheck | None:
        check = _next_check(
            session,
            now=now,
            daily_limit=daily_limit,
            include_regular=include_regular,
            event_public_id=event_public_id,
        )
        if check is None:
            return None
        source = session.get(models.EventSource, check.source.source_id)
        assert source is not None
        source.last_checked_at = now
        session.add(
            models.ScheduledResearchAttempt(
                event_id=check.source.event.id,
                started_at=now,
                reason=check.reason,
                due_at=check.due_at,
            )
        )
        return check

    return run_serialized_transaction(claim, database_url=database_url)
