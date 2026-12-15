import asyncio
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime

import pytest
from web.publish import publish, snapshot

from run4221.db.bootstrap import initialize_database
from run4221.db.repository import (
    ProposedEventUpdateCreate,
    add_event,
    approve_proposed_event_update,
    archive_event,
    create_proposed_event_update,
)
from run4221.posting.ledger import (
    approve_channel_message,
    list_channel_messages,
    reconcile_ambiguous_channel_message,
)
from run4221.posting.publisher import publish_channel_message
from tests.test_channel_posting import FakeBot, event_payload


@pytest.fixture
def catalog(tmp_path):
    db = tmp_path / "source.sqlite3"
    url = f"sqlite:///{db}"
    initialize_database(url, seed_initial_events=False)
    event = add_event(
        event_payload(name="A & B <Race>", registration_status="open"), database_url=url
    )
    draft = next(
        m for m in list_channel_messages(database_url=url) if m.message_type == "event_announced"
    )
    return db, url, event, draft


def test_public_feed_changes_only_on_confirmed_publication(catalog, tmp_path):
    db, url, event, draft = catalog
    site = tmp_path / "site"
    feed = site / "races.json"
    publish(db, site, {})
    assert json.loads(feed.read_bytes()) == []
    approve_channel_message(draft.id, reviewer_user_id="private-reviewer", database_url=url)
    assert snapshot(db, {}, []) == []
    asyncio.run(publish_channel_message(FakeBot(), draft.id, database_url=url))
    publish(db, site, {})
    first = feed.read_bytes()
    [race] = json.loads(first)
    assert race["name"] == event.name
    assert race["status"] == "open"
    assert race["closeAt"] == event.registration_close_at
    assert race["msg"] == 123
    assert b"private-reviewer" not in first

    proposal = create_proposed_event_update(
        ProposedEventUpdateCreate(
            event_id=event.id,
            update_type="registration_window",
            current_fields={"registration_status": "open"},
            proposed_fields={"registration_status": "sold_out"},
            evidence=("Internal note",),
            confidence=0.99,
        ),
        database_url=url,
    )
    approved = approve_proposed_event_update(proposal.id, reviewer_user_id="42", database_url=url)
    notice = approved.channel_message
    assert notice.message_type == "sold_out"
    modified = feed.stat().st_mtime_ns
    publish(db, site, {})
    assert feed.read_bytes() == first and feed.stat().st_mtime_ns == modified

    approve_channel_message(notice.id, reviewer_user_id="42", database_url=url)
    asyncio.run(publish_channel_message(FakeBot(error=TimeoutError()), notice.id, database_url=url))
    publish(db, site, {})
    assert feed.read_bytes() == first
    reconcile_ambiguous_channel_message(
        notice.id, reviewer_user_id="42", decision="published", database_url=url
    )
    publish(db, site, {})
    [latest] = json.loads(feed.read_bytes())
    assert latest["status"] == "sold_out" and latest["msg"] is None
    assert latest["closeAt"] is None and b"Internal note" not in feed.read_bytes()
    archive_event(event.id, database_url=url)
    publish(db, site, {})
    assert json.loads(feed.read_bytes()) == []


def test_reminders_keep_public_date_range_and_reject_unsafe_links(catalog):
    db, url, event, draft = catalog
    with closing(sqlite3.connect(db)) as conn:
        text = draft.text.replace(
            "Event date: 2099-09-27", "Event dates: 2099-09-26 and 2099-09-27"
        )
        text = text.replace(event.registration_url, "javascript:alert(1)")
        conn.execute(
            """UPDATE channel_messages SET status='published', message_type='opens_today',
               published_at=?, text=?, target_chat_id='@other' WHERE id=?""",
            (datetime.now(UTC).replace(tzinfo=None).isoformat(" "), text, draft.id),
        )
        conn.execute(
            "INSERT INTO published_registrations (message_id, status) VALUES (?, 'open')",
            (draft.id,),
        )
        conn.commit()
        assert not snapshot(db, {}, [])
        conn.execute(
            "UPDATE channel_messages SET target_chat_id='@run4221' WHERE id=?", (draft.id,)
        )
        conn.commit()
    [row] = snapshot(db, {}, [])
    assert row["dates"] == ["2099-09-26", "2099-09-27"]
    assert row["registration"] is None and row["official"] == event.official_url
    assert row["status"] == "open"


def test_read_failure_preserves_working_site(tmp_path):
    missing = tmp_path / "missing.sqlite3"
    feed = tmp_path / "races.json"
    feed.write_text("[]")
    with pytest.raises(sqlite3.OperationalError):
        publish(missing, tmp_path, {})
    assert feed.read_text() == "[]"
    assert not missing.exists()


def _approved_calendar(tmp_path):
    db = tmp_path / "calendar.sqlite3"
    url = f"sqlite:///{db}"
    initialize_database(url, seed_initial_events=False)
    event = add_event(event_payload(), database_url=url)
    ids = {m.message_type: m.id for m in list_channel_messages(database_url=url)}
    announcement = ids["event_announced"]
    approve_channel_message(announcement, reviewer_user_id="42", database_url=url)
    asyncio.run(publish_channel_message(FakeBot(), announcement, database_url=url))
    return db, url, event, ids


def _check_registration(db, expected):
    with closing(sqlite3.connect(db)) as conn:
        assert conn.execute(
            "select e.registration_status,w.status from events e "
            "join registration_windows w on w.event_id=e.id"
        ).fetchone() == (expected, expected)
    [race] = snapshot(db, {}, [])
    assert race["status"] == expected
    return race


def test_confirmed_schedule_changes_db_and_public_snapshot_together(tmp_path):
    db, url, event, ids = _approved_calendar(tmp_path)
    for kind, hour, day, expected in (
        ("opens_tomorrow", 8, 9, "announced"),
        ("opens_today", 8, 10, "open"),
        ("closes_tomorrow", 16, 19, "open"),
        ("registration_closed", 16, 20, "closed"),
    ):
        now = datetime(2099, 9, day, hour, tzinfo=UTC)
        result = asyncio.run(
            publish_channel_message(FakeBot(), ids[kind], database_url=url, now=now)
        )
        assert result.status == "published"
        race = _check_registration(db, expected)
        if expected == "open":
            assert race["closeAt"] == event.registration_close_at


def test_calendar_timeout_waits_for_confirmation_and_does_not_infer_status(tmp_path, monkeypatch):
    from run4221.posting import ledger

    db, url, _, ids = _approved_calendar(tmp_path)
    opening = ids["opens_today"]
    now = datetime(2099, 9, 10, 8, tzinfo=UTC)
    result = asyncio.run(
        publish_channel_message(FakeBot(error=TimeoutError()), opening, database_url=url, now=now)
    )
    assert result.status == "ambiguous"
    _check_registration(db, "announced")

    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            return now

    monkeypatch.setattr(ledger, "datetime", Clock)
    reconcile_ambiguous_channel_message(
        opening, reviewer_user_id="42", decision="published", database_url=url
    )
    _check_registration(db, "open")


def test_scheduled_messages_cannot_announce_unreviewed_race_or_send_stale_open(tmp_path):
    db = tmp_path / "unpublished.sqlite3"
    url = f"sqlite:///{db}"
    initialize_database(url, seed_initial_events=False)
    add_event(event_payload(), database_url=url)
    ids = {m.message_type: m.id for m in list_channel_messages(database_url=url)}
    bot = FakeBot()
    asyncio.run(
        publish_channel_message(
            bot, ids["opens_tomorrow"], database_url=url, now=datetime(2099, 9, 9, 8, tzinfo=UTC)
        )
    )
    assert not bot.sent and not snapshot(db, {}, [])
    approve_channel_message(ids["event_announced"], reviewer_user_id="42", database_url=url)
    asyncio.run(publish_channel_message(FakeBot(), ids["event_announced"], database_url=url))
    asyncio.run(
        publish_channel_message(
            bot, ids["opens_today"], database_url=url, now=datetime(2099, 9, 20, 17, tzinfo=UTC)
        )
    )
    assert not bot.sent
    _check_registration(db, "announced")


def test_backfill_latest_calendar_post_once_without_republishing(tmp_path):
    from run4221.posting.ledger import backfill_public_registrations

    db, url, _, ids = _approved_calendar(tmp_path)
    with closing(sqlite3.connect(db)) as c:
        c.execute("delete from published_registrations")
        c.execute(
            "update channel_messages set status='published', published_at=scheduled_for,"
            "telegram_message_id=456 where id=?",
            (ids["opens_today"],),
        )
        c.commit()
    assert backfill_public_registrations(database_url=url) == 1
    assert backfill_public_registrations(database_url=url) == 0
    assert _check_registration(db, "open")["msg"] == 456


def test_calendar_publish_keeps_real_check_due_even_after_status_change(tmp_path):
    from run4221.db.research_schedule import claim_scheduled_check

    db, url, _, ids = _approved_calendar(tmp_path)
    for kind, hour, day, reason in (
        ("opens_today", 8, 10, "opening"),
        ("registration_closed", 16, 20, "closing"),
    ):
        now = datetime(2099, 9, day, hour, tzinfo=UTC)
        asyncio.run(publish_channel_message(FakeBot(), ids[kind], database_url=url, now=now))
        options = dict(database_url=url, daily_limit=1, now=now, include_regular=False)
        assert claim_scheduled_check(**options).reason == reason
        assert claim_scheduled_check(**options) is None


def test_published_snapshot_survives_rebuild_with_unpublished_edit(catalog):
    db, url, event, draft = catalog
    approve_channel_message(draft.id, reviewer_user_id="42", database_url=url)
    asyncio.run(publish_channel_message(FakeBot(), draft.id, database_url=url))
    [original] = snapshot(db, {}, [])
    proposal = create_proposed_event_update(
        ProposedEventUpdateCreate(
            event_id=event.id,
            update_type="registration_window",
            current_fields={"registration_status": "open"},
            proposed_fields={"registration_status": "sold_out"},
            evidence=("Confirmed by organizer.",),
            confidence=0.98,
        ),
        database_url=url,
    )
    approve_proposed_event_update(proposal.id, reviewer_user_id="42", database_url=url)
    assert snapshot(db, {}, []) == [original]
