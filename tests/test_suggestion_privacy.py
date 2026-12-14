from dataclasses import replace

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from run4221.agent.moderator_tools import serialize_suggestion
from run4221.bot.moderator import format_suggestion_detail
from run4221.config import Settings
from run4221.db.bootstrap import initialize_database
from run4221.db.models import EventSuggestion
from run4221.db.repository import (
    EventWriteError,
    add_event,
    add_event_from_suggestion,
    add_event_suggestion,
    get_event_suggestion,
    update_event_suggestion_status,
)
from run4221.db.research import find_research_queue_reference
from run4221.db.session import session_scope
from run4221.db.suggestion_privacy import SEED, TELEGRAM, minimize_legacy_senders, quota_tag
from tests.test_database import suggestion_payload
from tests.test_research_repository import event_payload


@pytest.fixture
def db(tmp_path):
    url = f"sqlite:///{tmp_path / 'suggestions.sqlite3'}"
    initialize_database(url, seed_initial_events=False)
    return url


def test_quota_tag_uses_an_independent_key_when_configured():
    def settings(key):
        return Settings(
            _env_file=None, telegram_bot_token="token", telegram_suggestion_quota_key=key
        )

    assert settings(None).suggestion_quota_secret.get_secret_value() == "token"
    key = "a" * 32
    assert settings(key).suggestion_quota_secret.get_secret_value() == key
    assert key not in repr(settings(key))
    assert quota_tag(42, key) != quota_tag(42, "b" * 32)
    assert quota_tag(42, key) != quota_tag(43, key)
    with pytest.raises(ValidationError):
        settings("too short")


def test_raw_sender_cannot_be_written_through_the_repository(db):
    with pytest.raises(EventWriteError, match="quota tag"):
        add_event_suggestion(replace(suggestion_payload(), submitter_key="123456789"), db)
    with session_scope(db) as session:
        assert session.scalar(select(EventSuggestion)) is None


@pytest.mark.parametrize("outcome", ["converted", "removed"])
def test_quota_is_private_and_cleared_on_resolution(db, outcome):
    payload = suggestion_payload(submitter_user_id=123456789)
    record = add_event_suggestion(payload, db)
    with session_scope(db) as session:
        row = session.get(EventSuggestion, record.id)
        assert row.submitter_user_id == quota_tag(123456789, "test-secret")
        assert row.submitter_username is row.submitter_display_name is None
    assert payload.submitter_key not in repr(payload)
    assert serialize_suggestion(record)["source"] == "telegram"
    for view in (
        repr(record),
        repr(serialize_suggestion(record)),
        format_suggestion_detail(record),
    ):
        assert "123456789" not in view and "tg1:" not in view and "submitter" not in view
    if outcome == "converted":
        add_event_from_suggestion(event_payload(), record.id, db)
    else:
        update_event_suggestion_status(record.id, outcome, db)
    with session_scope(db) as session:
        row = session.get(EventSuggestion, record.id)
        assert row.status == outcome
        assert row.submitter_user_id == TELEGRAM
        assert row.submitter_username is row.submitter_display_name is None


def test_failed_conversion_keeps_pending_quota(db):
    add_event(event_payload(), db)
    record = add_event_suggestion(suggestion_payload(), db)
    with pytest.raises(EventWriteError, match="Event ID already exists"):
        add_event_from_suggestion(event_payload(), record.id, db)
    with session_scope(db) as session:
        row = session.get(EventSuggestion, record.id)
        assert row.status == "pending"
        assert row.submitter_user_id == quota_tag(42, "test-secret")


def test_legacy_cleanup_preserves_quota_history_and_research_provenance(db):
    marker = "research-decision:fixture"
    with session_scope(db) as session:
        for index, (sender, status) in enumerate(
            [("42", "pending")] * 3
            + [
                ("77", "pending"),
                ("42", "converted"),
                ("42", "removed"),
                (None, "pending"),
                (SEED, "converted"),
            ],
            start=1,
        ):
            session.add(
                EventSuggestion(
                    id=index,
                    event_name=f"Race {index}",
                    status=status,
                    submitter_user_id=sender,
                    submitter_username="legacy_handle" if sender else None,
                    submitter_display_name="Legacy Name" if sender else None,
                    note=marker,
                )
            )
    with session_scope(db) as session:
        timestamps = session.execute(select(EventSuggestion.id, EventSuggestion.updated_at)).all()
    legacy = get_event_suggestion(1, database_url=db)
    assert "Telegram user" in format_suggestion_detail(legacy)
    assert "legacy_handle" not in str(serialize_suggestion(legacy))
    assert "Legacy Name" not in format_suggestion_detail(legacy)
    args = dict(database_url=db, secret="test-secret", moderator_ids=(77,))
    assert minimize_legacy_senders(**args) == 6
    assert minimize_legacy_senders(**args) == 0
    with session_scope(db) as session:
        rows = session.scalars(select(EventSuggestion).order_by(EventSuggestion.id)).all()
        assert {r.id: r.updated_at for r in rows} == dict(timestamps)
        tag = quota_tag(42, "test-secret")
        assert [r.submitter_user_id for r in rows] == [tag] * 3 + [TELEGRAM] * 3 + [None, SEED]
        assert all(r.submitter_username is r.submitter_display_name is None for r in rows[:6])
        assert all(r.event_name == f"Race {r.id}" and r.note == marker for r in rows)
        assert rows[-1].submitter_display_name == "Legacy Name"
    assert (
        find_research_queue_reference("suggest_event", decision_marker=marker, database_url=db)
        == "event_suggestion:7"
    )
    with pytest.raises(EventWriteError, match="3 pending"):
        add_event_suggestion(suggestion_payload(9), db)
    add_event_suggestion(suggestion_payload(10, submitter_user_id=43), db)
    update_event_suggestion_status(1, "removed", db)
    add_event_suggestion(suggestion_payload(9), db)
