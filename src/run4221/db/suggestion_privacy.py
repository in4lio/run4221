"""Limit Telegram suggestions without retaining sender profiles."""

from __future__ import annotations

import hmac
import re
from typing import Literal

from sqlalchemy import or_, select, update
from sqlalchemy.orm import Session

from run4221.db.models import EventSuggestion
from run4221.db.session import run_serialized_transaction

# Keep the existing nullable VARCHAR(40) compatible with older worker images.
# NULL is reserved for system-authored suggestions. A generic Telegram marker
# keeps a subscriber's text distinct from trusted researcher evidence.
TELEGRAM = "telegram"
SEED = "seed:launch"
_TAG = re.compile(r"tg1:[0-9a-f]{32}")
SuggestionSource = Literal["telegram", "seed", "system"]


def quota_tag(user_id: int, secret: str) -> str:
    if user_id <= 0 or not secret:
        raise ValueError("Missing suggestion quota credentials.")
    payload = f"run4221:suggest:v1:{user_id}".encode()
    return "tg1:" + hmac.digest(secret.encode(), payload, "sha256")[:16].hex()


def is_quota_tag(value: str | None) -> bool:
    return bool(value and _TAG.fullmatch(value))


def suggestion_source(row: EventSuggestion) -> SuggestionSource:
    if row.submitter_user_id == SEED:
        return "seed"
    if any(
        value is not None
        for value in (row.submitter_user_id, row.submitter_username, row.submitter_display_name)
    ):
        return "telegram"
    return "system"


def clear_sender(row: EventSuggestion) -> None:
    if suggestion_source(row) == "telegram":
        row.submitter_user_id = TELEGRAM
        row.submitter_username = None
        row.submitter_display_name = None


def minimize_legacy_senders(
    *, database_url: str, secret: str, moderator_ids: tuple[int, ...]
) -> int:
    """Replace legacy profiles before polling, preserving pending quota counts."""

    def minimize(session: Session) -> int:
        rows = session.execute(
            select(
                EventSuggestion.id,
                EventSuggestion.status,
                EventSuggestion.submitter_user_id,
                EventSuggestion.submitter_username.is_not(None),
                EventSuggestion.submitter_display_name.is_not(None),
            ).where(
                EventSuggestion.submitter_user_id.is_distinct_from(SEED),
                or_(
                    EventSuggestion.submitter_user_id != TELEGRAM,
                    EventSuggestion.submitter_username.is_not(None),
                    EventSuggestion.submitter_display_name.is_not(None),
                ),
            )
        ).all()
        changed = 0
        for row_id, status, old, has_username, has_name in rows:
            tag = TELEGRAM
            if status == "pending" and old:
                if is_quota_tag(old):
                    tag = old
                elif old.isdecimal() and int(old) > 0 and int(old) not in moderator_ids:
                    tag = quota_tag(int(old), secret)
            if old != tag or has_username or has_name:
                session.execute(
                    update(EventSuggestion)
                    .where(EventSuggestion.id == row_id)
                    .values(
                        submitter_user_id=tag,
                        submitter_username=None,
                        submitter_display_name=None,
                        updated_at=EventSuggestion.updated_at,
                    )
                )
                changed += 1
        return changed

    return run_serialized_transaction(minimize, database_url=database_url)
