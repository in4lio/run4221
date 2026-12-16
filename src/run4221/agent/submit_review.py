"""Execute a single verified agent verdict with a local, revision-bound permit.

The trusted operator supplies the database and one allowed revision. The cloud
agent supplies a verdict, never an event edit, a channel name or post text.
"""

import argparse
import hashlib
import json
import math
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import select
from sqlalchemy.orm import Session

from run4221.agent.review_queue import current_review
from run4221.db import models
from run4221.db.repository import (
    approve_proposed_event_update_in_session,
    reject_proposed_event_update_in_session,
)
from run4221.db.session import require_initialized_database, run_serialized_transaction
from run4221.events import TrackedEvent
from run4221.posting.ledger import current_registration_window_id_in_session, target_channel_id
from run4221.posting.templates import render_channel_message

MIN_CONFIDENCE = 0.90
CHANNEL = "@run4221"
NEWS = {
    "open": "registration_open",
    "closed": "registration_closed",
    "sold_out": "sold_out",
    "waitlist": "waitlist",
}


class Assessment(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    decision: Literal["approve", "reject", "human"]
    confidence: float = Field(ge=0, le=1)
    official_urls: list[str] = Field(max_length=5)
    unambiguous: bool
    reason: str = Field(min_length=1, max_length=600)


class Verdict(Assessment):
    review_id: str = Field(pattern=r"^update:[1-9][0-9]{0,17}$")
    revision: str = Field(pattern=r"^[a-f0-9]{64}$")
    checked_at: AwareDatetime
    run_id: str = Field(pattern=r"^[a-zA-Z0-9_-]{1,100}$")


def approval_preview(item: dict) -> str | None:
    """Render only the status proposal in the exact snapshot read by the moderator."""
    proposed = item.get("proposed", {})
    if set(proposed) != {"registration_status"} or proposed["registration_status"] not in NEWS:
        return None
    race = item["race"]
    approved = item["approved"]
    event = TrackedEvent(
        id=item["event_id"],
        public_id=item["event_id"],
        legacy_ids=(),
        search_keywords=(),
        regions=(),
        collections=(),
        name=race["name"],
        city=race["city"],
        country=race["country"],
        timezone=race["timezone"],
        distances=tuple(race["distances"]),
        event_date=approved["event_date"],
        registration_status=proposed["registration_status"],
        official_url=race["official_url"],
        registration_url=approved["registration_url"],
        registration_close_at=approved["registration_close_at"],
    )
    return render_channel_message(NEWS[event.registration_status], event)


class ManualReview(Exception):
    """Abort the entire transaction, including any generated draft."""


def _host(url: str) -> str | None:
    if (
        not url
        or len(url) > 2048
        or any(not c.isprintable() or c.isspace() or c in "\\@" for c in url)
    ):
        return None
    try:
        parts = urlsplit(url)
        if parts.scheme == "https" and parts.hostname and parts.port in (None, 443):
            return parts.hostname.removeprefix("www.")
    except ValueError:
        pass
    return None


def _official_source(url: str, host: str, registration_url: str | None) -> bool:
    source_host = _host(url)
    if not source_host:
        return False
    if source_host == host:
        return True
    # A shared entry provider may serve unrelated races on the same host.
    # Trust only the approved page, including its query and any hash route.
    if not registration_url or not _host(registration_url):
        return False
    source, approved = urlsplit(url), urlsplit(registration_url)
    return source._replace(path=source.path or "/") == approved._replace(path=approved.path or "/")


def _check(session: Session, verdict: Verdict) -> models.ProposedEventUpdate:
    item = current_review(session, verdict.review_id, verdict.revision)
    if "error" in item:
        raise ManualReview(item["error"])
    update = session.get(models.ProposedEventUpdate, int(verdict.review_id.split(":")[1]))
    if not update or update.status != "pending":
        raise ManualReview("missing_or_changed")
    if verdict.decision == "human" or not verdict.unambiguous or not verdict.reason.strip():
        raise ManualReview("unresolved")
    score = update.confidence
    if (
        score is None
        or not math.isfinite(score)
        or not MIN_CONFIDENCE <= score <= 1
        or verdict.confidence < MIN_CONFIDENCE
    ):
        raise ManualReview("low_confidence")
    if not timedelta(0) <= datetime.now(UTC) - verdict.checked_at <= timedelta(hours=1):
        raise ManualReview("expired_review")
    if (
        set(update.proposed_fields) != {"registration_status"}
        or update.proposed_fields["registration_status"] not in NEWS
        or update.proposed_fields["registration_status"] == item["approved"]["registration_status"]
        or not item["race"]["edition"]
        or not item["race"]["distances"]
        or not item["approved"]["event_date"]
    ):
        raise ManualReview("unsupported_change")
    evidence = item["evidence"]
    host = _host(item["race"]["official_url"] or "")
    if (
        evidence["conflicts"]
        or evidence["truncated"]
        or not evidence["sources"]
        or not host
        or not verdict.official_urls
        or not all(
            _official_source(url, host, item["approved"]["registration_url"])
            for url in verdict.official_urls
        )
    ):
        raise ManualReview("insufficient_evidence")
    return update


def _review(session: Session, verdict: Verdict, *, actor: str) -> dict:
    update = _check(session, verdict)
    result = {
        "review_id": verdict.review_id,
        "revision": verdict.revision,
        "decision": verdict.decision,
        "researcher": update.confidence,
        "reviewer": verdict.confidence,
    }
    if verdict.decision == "reject":
        if not reject_proposed_event_update_in_session(session, update.id, reviewer_user_id=actor):
            raise ManualReview("lost_claim")
    else:
        message = models.ChannelMessage
        news_type = NEWS[update.proposed_fields["registration_status"]]
        window = current_registration_window_id_in_session(session, update.event_id)
        if not window or target_channel_id() != CHANNEL:
            raise ManualReview("unknown_target")
        # Never reuse, replace or retry a queued, failed or uncertain send.
        conflict = session.scalar(
            select(message.id)
            .where(
                message.event_id == update.event_id,
                message.target_chat_id == CHANNEL,
                message.status.in_(
                    (
                        "pending_review",
                        "pending",
                        "publishing",
                        "ambiguous",
                        "failed",
                        "reconciled_absent",
                    )
                ),
            )
            .limit(1)
        )
        if conflict is not None:
            raise ManualReview("existing_delivery")
        last = session.scalar(
            select(models.PublishedRegistration.status)
            .join(message, message.id == models.PublishedRegistration.message_id)
            .where(
                message.event_id == update.event_id,
                message.target_chat_id == CHANNEL,
                message.status == "published",
                message.registration_window_id == window,
            )
            .order_by(message.published_at.desc(), message.id.desc())
            .limit(1)
        )
        if last != update.current_fields["registration_status"]:
            raise ManualReview("unconfirmed_baseline")
        applied = approve_proposed_event_update_in_session(
            session, update.id, reviewer_user_id=actor
        )
        if not applied or not applied.channel_message:
            raise ManualReview("missing_draft")
        draft = session.get(message, applied.channel_message.id)
        if (
            not draft
            or draft.status != "pending_review"
            or draft.attempt_count
            or draft.target_chat_id != CHANNEL
            or draft.message_type != news_type
            or draft.registration_window_id != window
            or draft.event_id != update.event_id
            or draft.approved_by_user_id
            or draft.scheduled_for
            or draft.next_attempt_at
            or draft.telegram_message_id is not None
            or draft.published_at
            or draft.failure_reason
            or draft.text != render_channel_message(news_type, applied.event)
        ):
            raise ManualReview("unsafe_draft")
        draft.status = "pending"
        draft.approved_by_user_id = actor
        result.update(draft=draft.text, channel=CHANNEL)
    # Bind the execution receipt to the reviewed inputs and exact public copy.
    receipt = {**verdict.model_dump(mode="json"), **result, "actor": actor}
    fingerprint = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    receipt.pop("draft", None)
    receipt["fingerprint"] = fingerprint
    if verdict.decision == "approve":
        receipt["message_id"] = result["message_id"] = draft.id
    update.evidence = [*update.evidence, "agent-review:v1 " + json.dumps(receipt, sort_keys=True)]
    session.flush()
    return {**result, "fingerprint": fingerprint}


def submit_review(database: Path, verdict: Verdict, *, permit: str | None = None) -> dict:
    """Preview rolls back. Commit only the exact fingerprint from the trusted relay."""
    url = f"sqlite:///{database.resolve(strict=True)}"
    require_initialized_database(url)

    def operation(session: Session):
        transaction = session.begin_nested()
        result = _review(session, verdict, actor="agent:astra")
        if permit is None:
            transaction.rollback()
            return {**result, "status": "preview"}
        elif permit != result["fingerprint"]:
            raise ManualReview("preview_changed")
        transaction.commit()
        return {**result, "status": "queued" if verdict.decision == "approve" else "rejected"}

    try:
        return run_serialized_transaction(operation, database_url=url)
    except ManualReview as exc:
        return {"status": "human", "reason": str(exc)}


def submit_moderated_review(database: Path, verdict: Verdict, *, approved_preview: str) -> dict:
    """Only for the authenticated moderator, after the server has matched the preview."""
    url = f"sqlite:///{database.resolve(strict=True)}"
    require_initialized_database(url)

    def operation(session: Session):
        try:
            with session.begin_nested():
                result = _review(session, verdict, actor="agent:chatgpt")
                if not approved_preview or (
                    verdict.decision == "approve" and result["draft"] != approved_preview
                ):
                    raise ManualReview("preview_changed")
        except ManualReview as exc:
            reason = str(exc)
            # Only uncertainty about this exact pending item reserves it for
            # the owner. Never lock a different revision or a delivery retry.
            if reason in {"unresolved", "low_confidence", "insufficient_evidence"}:
                update = session.get(
                    models.ProposedEventUpdate, int(verdict.review_id.split(":")[1])
                )
                marker = {
                    "reason": reason,
                    "reviewer": verdict.confidence,
                    "revision": verdict.revision,
                    "run_id": verdict.run_id,
                }
                update.evidence = [*update.evidence, "agent-review-human:v1 " + json.dumps(marker)]
            return {"status": "human", "reason": reason}
        if verdict.decision == "reject":
            return {"status": "rejected"}
        return {"status": "queued", "message_id": result["message_id"]}

    return run_serialized_transaction(operation, database_url=url)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--permit", help="Commit only a previously checked preview fingerprint.")
    args = parser.parse_args()
    try:
        raw = sys.stdin.buffer.read(16385)
        if len(raw) > 16384:
            parser.error("Review too large. No action taken.")
        verdict = Verdict.model_validate_json(raw)
    except ValidationError:
        parser.error("Invalid review. No action taken.")
    print(json.dumps(submit_review(args.database, verdict, permit=args.permit), ensure_ascii=False))


if __name__ == "__main__":
    main()
