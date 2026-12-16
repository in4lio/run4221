import asyncio
import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from run4221.agent.review_queue import list_reviews
from run4221.agent.submit_review import Verdict, submit_review
from run4221.db.bootstrap import initialize_database
from run4221.db.repository import (
    ProposedEventUpdateCreate,
    add_event,
    create_proposed_event_update,
    get_proposed_event_update,
    reject_proposed_event_update,
)
from run4221.posting.ledger import (
    approve_channel_message,
    claim_channel_message,
    list_channel_messages,
    mark_channel_message_published,
)
from run4221.posting.publisher import publish_ready_channel_messages
from tests.test_channel_posting import FakeBot, event_payload


@pytest.fixture
def ready(tmp_path):
    path = tmp_path / "agent.sqlite3"
    url = f"sqlite:///{path}"
    initialize_database(url, seed_initial_events=False)
    event = add_event(event_payload(registration_status="waitlist"), database_url=url)
    news = next(
        m
        for m in list_channel_messages(event_id=event.id, database_url=url)
        if m.message_type == "event_announced"
    )
    approve_channel_message(news.id, reviewer_user_id="owner", database_url=url)
    claim_channel_message(news.id, database_url=url)
    mark_channel_message_published(news.id, telegram_message_id=41, database_url=url)
    update = create_proposed_event_update(
        ProposedEventUpdateCreate(
            event_id=event.id,
            update_type="registration_window",
            current_fields={"registration_status": "waitlist"},
            proposed_fields={"registration_status": "sold_out"},
            confidence=0.90,
            evidence=(
                "researcher-evidence:v1 run=test source=https://example.com/entry "
                "captured_at=2026-01-01",
            ),
            change_summary="Changed",
        ),
        database_url=url,
    )
    [item] = list_reviews(path)["reviews"]
    assert item["review_id"] == f"update:{update.id}"
    verdict = Verdict(
        review_id=item["review_id"],
        revision=item["revision"],
        decision="approve",
        confidence=0.9,
        checked_at=datetime.now(UTC),
        run_id="run_1",
        official_urls=["https://www.example.com/entries"],
        unambiguous=True,
        reason="Organizer confirms no general places remain.",
    )
    return path, url, verdict


def snapshot(path):
    with closing(sqlite3.connect(path)) as db:
        return [
            db.execute("select registration_status from events").fetchone()[0],
            db.execute("select status from proposed_event_updates").fetchone()[0],
            db.execute(
                "select status from published_registrations order by message_id desc"
            ).fetchone()[0],
        ]


def test_preview_is_rolled_back_and_approved_news_is_sent_once(ready):
    path, url, v = ready
    preview = submit_review(path, v)
    assert preview["status"] == "preview" and "Sold out" in preview["draft"]
    assert snapshot(path) == ["waitlist", "pending", "waitlist"]
    result = submit_review(path, v, permit=preview["fingerprint"])
    assert result["status"] == "queued"
    assert snapshot(path) == ["sold_out", "applied", "waitlist"]
    assert submit_review(path, v, permit=preview["fingerprint"])["status"] == "human"
    record = get_proposed_event_update(1, database_url=url)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("select reviewed_by_user_id from proposed_event_updates").fetchone() == (
            "agent:astra",
        )
    receipt = json.loads(record.evidence[-1].removeprefix("agent-review:v1 "))
    assert receipt["revision"] == v.revision and receipt["official_urls"] == v.official_urls
    assert receipt["researcher"] == receipt["reviewer"] == 0.9
    bot = FakeBot()
    asyncio.run(publish_ready_channel_messages(bot, database_url=url))
    asyncio.run(publish_ready_channel_messages(bot, database_url=url))
    assert len(bot.sent) == 1 and bot.sent[0]["text"] == preview["draft"]
    assert snapshot(path) == ["sold_out", "applied", "sold_out"]


def test_rejection_does_not_change_race_or_prepare_news(ready):
    path, url, v = ready
    v = v.model_copy(update={"decision": "reject"})
    before = list_channel_messages(database_url=url)
    preview = submit_review(path, v)
    assert "draft" not in preview
    assert submit_review(path, v, permit=preview["fingerprint"])["status"] == "rejected"
    assert before == list_channel_messages(database_url=url)
    assert snapshot(path) == ["waitlist", "rejected", "waitlist"]


@pytest.mark.parametrize("decision", ["approve", "reject"])
def test_approved_registration_page_is_independent_of_organizer_host(ready, decision):
    path, _, v = ready
    with closing(sqlite3.connect(path)) as db:
        db.execute("update events set registration_url='https://entries.example/'")
        db.commit()
    [item] = list_reviews(path)["reviews"]
    v = v.model_copy(update={
        "revision": item["revision"], "decision": decision,
        "official_urls": ["https://entries.example", "https://example.com/news"],
    })
    preview = submit_review(path, v)
    assert preview["status"] == "preview"
    with closing(sqlite3.connect(path)) as db:
        db.execute("update events set registration_url='https://entries.example/other'")
        db.commit()
    assert submit_review(path, v, permit=preview["fingerprint"])["status"] == "human"
    assert snapshot(path) == ["waitlist", "pending", "waitlist"]


@pytest.mark.parametrize("other", [
    "https://entries.example/other?race=1", "https://entries.example/run?race=2",
    "https://entries.example/run?race=1#/other", "http://entries.example/run?race=1",
    "https://entries.example:8443/run?race=1",
])
def test_shared_platform_does_not_authorize_another_race(ready, other):
    path, _, v = ready
    approved = "https://entries.example/run?race=1"
    with closing(sqlite3.connect(path)) as db:
        db.execute("update events set registration_url=?", (approved,))
        db.commit()
    [item] = list_reviews(path)["reviews"]
    v = v.model_copy(update={"revision": item["revision"], "official_urls": [approved]})
    assert submit_review(path, v)["status"] == "preview"
    mixed = v.model_copy(update={"official_urls": [approved, other]})
    assert submit_review(path, mixed)["reason"] == "insufficient_evidence"
    assert snapshot(path) == ["waitlist", "pending", "waitlist"]


@pytest.mark.parametrize(
    "changes",
    [
        {"decision": "human"},
        {"confidence": 0.89},
        {"unambiguous": False},
        {"official_urls": []},
        {"official_urls": ["http://example.com/news"]},
        {"official_urls": ["https://example.com@other.invalid/"]},
        {"official_urls": ["https://example.com/\x00"]},
        {"official_urls": ["https://example.com.other.invalid/news"]},
        {"revision": "0" * 64},
        {"checked_at": datetime.now(UTC) - timedelta(hours=2)},
    ],
)
def test_uncertain_or_incorrect_inputs_do_not_mutate(ready, changes):
    path, _, v = ready
    assert submit_review(path, v.model_copy(update=changes), permit="bad")["status"] == "human"
    assert snapshot(path) == ["waitlist", "pending", "waitlist"]


@pytest.mark.parametrize(
    "sql",
    [
        "update proposed_event_updates set confidence=0.89",
        "update registration_windows set status='closed'",
        "update events set next_event_date='2100-01-01'",
        "update channel_messages set status='ambiguous' where message_type='event_announced'",
        "update proposed_event_updates set proposed_fields='{}'",
        "update published_registrations set status='closed'",
        "update events set canonical_name='Other'",
    ],
)
def test_changes_between_preview_and_commit_fail_closed(ready, sql):
    path, _, v = ready
    preview = submit_review(path, v)
    with closing(sqlite3.connect(path)) as db:
        db.execute(sql)
        db.commit()
    before = snapshot(path)
    assert submit_review(path, v, permit=preview["fingerprint"])["status"] == "human"
    assert snapshot(path) == before


def test_permit_cannot_be_reused_after_operator_decision_or_edit(ready):
    path, url, v = ready
    permit = submit_review(path, v)["fingerprint"]
    assert (
        submit_review(path, v.model_copy(update={"decision": "reject"}), permit=permit)["status"]
        == "human"
    )
    assert submit_review(path, v, permit="wrong")["reason"] == "preview_changed"
    assert snapshot(path) == ["waitlist", "pending", "waitlist"]
    reject_proposed_event_update(1, database_url=url)
    assert submit_review(path, v, permit=permit)["status"] == "human"
    assert snapshot(path) == ["waitlist", "rejected", "waitlist"]


@pytest.mark.parametrize("decision", ["approve", "reject"])
@pytest.mark.parametrize(
    "sql,reason",
    [
        ("update proposed_event_updates set confidence=0.89", "low_confidence"),
        ("update proposed_event_updates set evidence='[]'", "insufficient_evidence"),
        (
            """update proposed_event_updates
               set evidence=json_insert(evidence,'$[#]',
                   'Researcher field support: registration_status <- page | ' ||
                   printf('%0501d', 1))""",
            "insufficient_evidence",
        ),
        (
            """update proposed_event_updates
               set evidence=json_insert(evidence,'$[#]',
                   'Researcher conflict: registration_status')""",
            "insufficient_evidence",
        ),
    ],
)
def test_review_does_not_override_researcher_limits(ready, decision, sql, reason):
    path, _, v = ready
    with closing(sqlite3.connect(path)) as db:
        db.execute(sql)
        db.commit()
    [item] = list_reviews(path)["reviews"]
    v = v.model_copy(update={"decision": decision, "revision": item["revision"]})
    assert submit_review(path, v) == {"status": "human", "reason": reason}
    assert snapshot(path) == ["waitlist", "pending", "waitlist"]


def test_cannot_release_an_unreviewed_template_or_channel(ready, monkeypatch):
    path, url, v = ready
    preview = submit_review(path, v)
    before = list_channel_messages(database_url=url)
    with monkeypatch.context() as m:
        m.setattr("run4221.agent.submit_review.target_channel_id", lambda: "@other")
        assert submit_review(path, v, permit=preview["fingerprint"])["reason"] == "unknown_target"
    monkeypatch.setattr("run4221.agent.submit_review.render_channel_message", lambda *_: "new")
    assert submit_review(path, v, permit=preview["fingerprint"])["reason"] == "unsafe_draft"
    assert snapshot(path) == ["waitlist", "pending", "waitlist"]
    assert before == list_channel_messages(database_url=url)


def test_concurrent_delivery_claims_only_once(ready):
    path, url, v = ready
    permit = submit_review(path, v)["fingerprint"]
    with ThreadPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(lambda _: submit_review(path, v, permit=permit), range(2)))
    assert sorted(row["status"] for row in rows) == ["human", "queued"]
    assert len([m for m in list_channel_messages(database_url=url) if m.status == "pending"]) == 1


def test_verdict_cannot_supply_replacement_fields_or_text(ready):
    _, _, v = ready
    for bad in (
        {"text": "new post"},
        {"replacement": {}},
        {"confidence": float("nan")},
        {"review_id": "announcement:1"},
        {"target_chat_id": "@other"},
    ):
        with pytest.raises(ValidationError):
            Verdict.model_validate(v.model_dump() | bad)
