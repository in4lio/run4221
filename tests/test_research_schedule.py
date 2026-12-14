from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta

import pytest
from sqlalchemy import select

from run4221.db import models
from run4221.db.bootstrap import initialize_database
from run4221.db.repository import (
    EventCreate,
    ProposedEventUpdateCreate,
    add_event,
    approve_proposed_event_update,
    archive_event,
    create_proposed_event_update,
    find_event,
)
from run4221.db.research_schedule import claim_scheduled_check
from run4221.db.session import session_scope

OPEN = datetime(2026, 12, 15, 10, tzinfo=UTC)
MINUTE = timedelta(minutes=1)
DAY = timedelta(days=1)


@pytest.fixture
def db(tmp_path):
    url = f"sqlite:///{tmp_path / 'schedule.db'}"
    initialize_database(url, seed_initial_events=False)
    return url


def add(db, name="race", **changes):
    return add_event(
        EventCreate(
            public_id=f"{name}.42",
            name=f"{name} Marathon",
            city="Test City",
            country="Spain",
            distances=("marathon",),
            regions=("global",),
            official_url=f"https://example.org/{name}",
            timezone=changes.pop("timezone", "Europe/Madrid"),
            event_date="2027-10-10",
            **changes,
        ),
        database_url=db,
    )


def take(db, now=OPEN, *, regular=False, limit=10, scope=None):
    return claim_scheduled_check(
        now=now,
        daily_limit=limit,
        include_regular=regular,
        event_public_id=scope,
        database_url=db,
    )


def test_reserve_both_boundaries_and_prefer_registration_over_older_races(db):
    oldest = add(db, "oldest")
    add(db, "older")
    race = add(
        db,
        registration_status="announced",
        registration_open_precision="datetime",
        registration_open_at="2026-12-15T11:00:00+01:00",
        registration_close_at="2026-12-15T17:00:00",
        registration_url="https://entry.example.org/race",
    )
    before = OPEN - MINUTE
    assert take(db, before, regular=True, limit=3).source.event.id == oldest.id
    assert take(db, before, regular=True, limit=3) is None
    opened = take(db, OPEN, regular=True, limit=3)
    assert (opened.source.url, opened.due_at, opened.reason) == (
        race.registration_url,
        OPEN,
        "opening",
    )
    assert take(db, OPEN + MINUTE, regular=True, limit=3) is None
    close = OPEN + timedelta(hours=6)
    closed = take(db, close, regular=True, limit=3)
    assert (closed.source.event.id, closed.due_at, closed.reason) == (race.id, close, "closing")
    assert take(db, close + MINUTE, regular=True, limit=3) is None
    assert find_event(race.id, database_url=db).registration_status == "announced"


def test_approval_moves_a_check_and_bypasses_the_normal_cooldown(db):
    race = add(db, registration_status="announced", registration_open_at=OPEN.isoformat())
    assert take(db, OPEN - timedelta(hours=11), regular=True).reason == "regular"
    moved = OPEN + MINUTE
    proposal = create_proposed_event_update(
        ProposedEventUpdateCreate(
            event_id=race.id,
            update_type="registration_window",
            current_fields={"registration_open_at": OPEN.isoformat()},
            proposed_fields={"registration_open_at": moved.isoformat()},
            evidence=("Organizer moved registration.",),
            confidence=0.98,
            change_summary="New opening time.",
        ),
        database_url=db,
    )
    assert take(db, OPEN - MINUTE) is None
    approve_proposed_event_update(proposal.id, reviewer_user_id="42", database_url=db)
    assert take(db, OPEN) is None
    assert take(db, moved).due_at == moved
    assert take(db, moved + MINUTE, regular=True) is None


def test_after_restart_only_latest_unchecked_transition_is_due(db):
    event = add(
        db,
        registration_open_at=(OPEN - MINUTE).isoformat(),
        registration_close_at=OPEN.isoformat(),
    )
    assert take(db, OPEN + MINUTE).reason == "closing"
    with session_scope(db) as session:
        # A profile edit may recreate the source and lose its timestamp.
        for source in session.get(models.Event, event.id).sources:
            source.last_checked_at = None
    assert take(db, OPEN + MINUTE, regular=True) is None


def test_date_only_uses_local_day_and_daylight_saving_time(db):
    add(
        db,
        timezone="America/New_York",
        registration_open_at="2027-03-14",
        registration_open_precision="date_only",
        registration_close_at="2027-11-07",
    )
    local_nine = datetime(2027, 3, 14, 13, tzinfo=UTC)
    local_twenty = datetime(2027, 11, 8, 1, tzinfo=UTC)
    for when in (local_nine, local_twenty):
        assert take(db, when - MINUTE) is None
        assert take(db, when).due_at == when


@pytest.mark.parametrize(
    "changes",
    [
        {"registration_status": "open"},
        {"registration_status": "closed", "registration_close_at": OPEN.isoformat()},
        {"registration_status": "sold_out", "registration_close_at": OPEN.isoformat()},
        {"registration_open_precision": "month_only"},
        {"registration_open_precision": "estimated"},
        {"registration_open_at": "bad date"},
        {"registration_open_at": (OPEN - DAY).isoformat()},
        {"registration_open_at": "2026-12-15", "timezone": "missing/timezone"},
    ],
)
def test_no_calendar_call_for_resolved_imprecise_or_stale_dates(db, changes):
    add(db, **{"registration_open_at": OPEN.isoformat(), **changes})
    assert take(db) is None


def test_archived_inactive_and_unapproved_sources_are_ignored_and_scope_is_respected(db):
    archived, inactive, pending, valid = [
        add(db, name, registration_open_at=OPEN.isoformat())
        for name in ("archived", "inactive", "pending", "valid")
    ]
    archive_event(archived.id, database_url=db)
    with session_scope(db) as session:
        session.get(models.Event, inactive.id).sources[0].active = False
        session.get(models.Event, pending.id).registration_windows[0].approved_at = None
    assert take(db, scope=archived.public_id) is None
    assert take(db).source.event.id == valid.id
    assert take(db) is None


def test_ten_attempts_are_shared_across_scopes_concurrent_claims_and_day_boundary(db):
    for index in range(11):
        add(db, f"city{index}", registration_open_at=OPEN.isoformat())
    assert take(db, scope="city9.42").source.event.id == "city9.42"
    with ThreadPoolExecutor(max_workers=3) as pool:
        checks = list(pool.map(lambda _: take(db, regular=True), range(12)))
    assert len({c.source.event.id for c in checks if c}) == 9
    with session_scope(db) as session:
        assert len(session.scalars(select(models.ScheduledResearchAttempt)).all()) == 10
    assert take(db, OPEN + timedelta(hours=13, minutes=59)) is None
    assert take(db, OPEN + timedelta(hours=14)).reason == "opening"
