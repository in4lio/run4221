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
