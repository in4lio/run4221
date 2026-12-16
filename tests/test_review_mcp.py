import asyncio
import json
import sqlite3
import sys
from contextlib import closing
from dataclasses import replace

import pytest
import uvicorn
from mcp import Client, StdioServerParameters, types
from starlette.testclient import TestClient

from run4221.agent.review_mcp import create_server, main
from run4221.agent.review_queue import get_review, list_events, list_reviews
from run4221.db.bootstrap import initialize_database
from run4221.db.repository import (
    add_event,
    add_event_from_suggestion,
    add_event_suggestion,
    archive_event,
    create_proposed_event_update,
    reject_proposed_event_update,
)
from run4221.posting.ledger import approve_channel_message, list_channel_messages
from tests.test_channel_posting import event_payload
from tests.test_database import suggestion_payload
from tests.test_research_repository import proposed_update_payload


@pytest.fixture
def db(tmp_path):
    path = tmp_path / "reviews.sqlite3"
    url = f"sqlite:///{path}"
    initialize_database(url, seed_initial_events=False)
    return path, url


def proposal(url):
    event = add_event(event_payload(registration_status="unknown"), url)
    payload = replace(
        proposed_update_payload(event.id),
        confidence=0.97861,
        change_summary="Internal opinion",
        evidence=(
            "Researcher worker: Internal opinion",
            "researcher-decision:v1 run=internal",
            "researcher-evidence:v1 run=internal artifact=test sha256=abcd "
            "source=https://example.com/entry captured_at=2026-12-15T10:00:00Z",
            "Researcher field support: registration_status <- test#abcd | Entry is open.",
            "private note",
        ),
    )
    return create_proposed_event_update(payload, database_url=url)


def fetch(path, item):
    return get_review(path, item["review_id"], item["revision"])


def test_tunnel_transport_discovers_and_reads_review_without_public_listener(db, monkeypatch):
    path, url = db
    proposal(url)
    configs = []

    async def capture(server):
        configs.append(server.config)

    monkeypatch.setattr(uvicorn.Server, "serve", capture)
    monkeypatch.setattr(
        sys, "argv", ["review", "--database", str(path), "--loopback-http", "--synthetic"]
    )
    main()
    [config] = configs
    assert (config.host, config.port) == ("127.0.0.1", 8082)
    version = "2026-07-28"

    def request(method, name=None, **args):
        params = {
            "_meta": {
                types.PROTOCOL_VERSION_META_KEY: version,
                types.CLIENT_INFO_META_KEY: {"name": "review-test", "version": "1"},
                types.CLIENT_CAPABILITIES_META_KEY: {},
            }
        }
        headers = {
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": version,
            "Mcp-Method": method,
        }
        if name:
            params.update(name=name, arguments=args)
            headers["Mcp-Name"] = name
        response = client.post(
            "/mcp",
            headers=headers,
            json={"jsonrpc": "2.0", "id": 1, "method": method, "params": params},
        )
        assert response.status_code == 200
        result = response.json()["result"]
        return json.loads(result["content"][0]["text"]) if name else result

    with TestClient(config.app, base_url="http://127.0.0.1:8082") as client:
        assert version in request("server/discover")["supportedVersions"]
        tools = request("tools/list")["tools"]
        assert {tool["name"] for tool in tools} == {"list_events", "list_reviews", "get_review"}
        assert request("tools/call", "list_events", query="berlin") == list_events(path)
        [item] = request("tools/call", "list_reviews")["reviews"]
        review = request(
            "tools/call", "get_review", review_id=item["review_id"], revision=item["revision"]
        )
        assert review == fetch(path, item)
        assert review["proposed"] == {"registration_status": "open"}


def test_stdio_roundtrip_has_only_read_tools_and_no_private_data(db):
    path, url = db
    proposal(url)
    add_event_suggestion(suggestion_payload(submitter_user_id=777777), url)
    path.chmod(0o444)
    before = path.read_bytes()

    async def scenario():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "run4221.agent.review_mcp", "--database", str(path)],
        )
        async with Client(params, read_timeout_seconds=10) as client:
            tools = (await client.list_tools()).tools
            assert {tool.name for tool in tools} == {"list_events", "list_reviews", "get_review"}
            assert all(tool.annotations.read_only_hint for tool in tools)
            catalogue = await client.call_tool("list_events", {})
            [race] = json.loads(catalogue.content[0].text)["events"]
            assert race["event_id"] == "berlin.42"
            assert race["registration_status"] == "unknown"
            assert set(race) == {
                "event_id", "name", "city", "country", "distances", "edition", "event_date",
                "registration_status", "official_url", "registration_url", "series",
            }
            for args in ({"distance": "5k"}, {"query": "x" * 161}, {"offset": -1}):
                assert (await client.call_tool("list_events", args)).is_error
            result = await client.call_tool("list_reviews", {})
            [item] = json.loads(result.content[0].text)["reviews"]
            assert set(item) == {"review_id", "kind", "event_id", "revision"}
            assert item["event_id"] == "berlin.42"
            args = {k: item[k] for k in ("review_id", "revision")}
            result = await client.call_tool("get_review", args)
            text = result.content[0].text
            review = json.loads(text)
            assert review["approved"]["registration_status"] == "unknown"
            assert review["proposed"] == {"registration_status": "open"}
            assert review["race"]["distances"] == ["marathon"]
            assert review["evidence"]["support"][0]["excerpt"] == "Entry is open."
            assert review["evidence"]["sources"][0]["url"] == "https://example.com/entry"
            for secret in (
                "confidence",
                "0.97861",
                "Internal opinion",
                "run=internal",
                "private note",
                "777777",
                "tg1:",
                "Baden Marathon",
                "submitter",
                "reviewed_by",
                str(path),
            ):
                assert secret not in text
            forged = await client.call_tool("get_review", {**args, "review_id": "suggestion:1"})
            assert forged.is_error

    asyncio.run(scenario())
    assert before == path.read_bytes()


def test_catalogue_search_does_not_depend_on_the_queue(db):
    path, url = db
    event = add_event(event_payload(), url)
    add_event(event_payload(
        public_id="berlin.21", distances=("half_marathon",), name="Frühjahr Half",
        event_date="2099-04-04",
    ), url)
    assert not list_reviews(path)["reviews"]
    half, full = list_events(path, query=" BERLIN ")["events"]
    assert half["distances"] == ["half_marathon"]
    assert full["event_id"] == "berlin.42"
    assert list_events(path, query="FRÜHJAHR")["events"] == [half]
    assert list_events(path, distance="marathon")["events"] == [full]
    assert not list_events(path, query="%_")["events"]
    assert not list_events(path, query="' OR 1=1 --")["events"]
    archive_event(event.id, database_url=url)
    assert list_events(path, query="germany")["events"] == [half]


def test_catalogue_pages_do_not_drop_events_with_the_same_date(db):
    path, url = db
    for i in range(26):
        add_event(event_payload(public_id=f"city{i}.42"), url)
    first = list_events(path)
    assert len(first["events"]) == first["next_offset"] == 25
    second = list_events(path, offset=first["next_offset"])
    assert second["next_offset"] is None
    assert len({r["event_id"] for r in first["events"] + second["events"]}) == 26


@pytest.mark.parametrize("change", ["proposal", "edition", "window", "resolved", "archived"])
def test_stale_reference_cannot_fetch_changed_or_resolved_work(db, change):
    path, url = db
    update = proposal(url)
    [original] = list_reviews(path)["reviews"]
    if change == "resolved":
        reject_proposed_event_update(update.id, database_url=url)
    elif change == "archived":
        archive_event(update.event_id, database_url=url)
    else:
        with closing(sqlite3.connect(path)) as conn:
            conn.execute(
                {
                    "proposal": """UPDATE proposed_event_updates SET evidence='["changed"]'""",
                    "edition": "UPDATE events SET next_event_date='2100-09-10'",
                    "window": "UPDATE registration_windows SET registration_close_at=NULL",
                }[change]
            )
            conn.commit()
    assert fetch(path, original) == {"error": "missing_or_changed"}


def test_stale_baseline_and_unknown_fields_are_never_recommended(db):
    path, url = db
    proposal(url)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute("UPDATE events SET registration_status='closed'")
        conn.commit()
        assert fetch(path, list_reviews(path)["reviews"][0]) == {"error": "inconsistent_window"}
        conn.execute("UPDATE registration_windows SET status='closed'")
        conn.commit()
        assert fetch(path, list_reviews(path)["reviews"][0]) == {"error": "stale_proposal"}
        conn.execute("""UPDATE proposed_event_updates SET proposed_fields='{"note":"private"}'""")
        conn.commit()
        assert fetch(path, list_reviews(path)["reviews"][0]) == {"error": "unsupported_fields"}


@pytest.mark.parametrize("owner_confirmed", [True, False])
def test_first_announcement_requires_owner_confirmation_and_fresh_draft(db, owner_confirmed):
    path, url = db
    suggestion = add_event_suggestion(suggestion_payload(), url)
    add_event_from_suggestion(
        event_payload(), suggestion.id, database_url=url, owner_confirmed=owner_confirmed
    )
    reviews = list_reviews(path)["reviews"]
    if not owner_confirmed:
        assert reviews == []
        return
    [item] = reviews
    draft = next(
        m for m in list_channel_messages(database_url=url) if m.message_type == "event_announced"
    )
    assert item["kind"] == "announcement"
    assert fetch(path, item)["draft"] == draft.text
    approve_channel_message(draft.id, reviewer_user_id="private", database_url=url)
    assert list_reviews(path)["reviews"] == []
    assert fetch(path, item) == {"error": "missing_or_changed"}


@pytest.mark.parametrize(
    "assignment",
    [
        "status='ambiguous'",
        "attempt_count=1",
        "target_chat_id='@other'",
        "message_type='correction'",
        "registration_window_id=NULL",
    ],
)
def test_manual_only_drafts_are_invisible(db, assignment):
    path, url = db
    add_event(event_payload(), url, owner_confirmed=True)
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            f"UPDATE channel_messages SET {assignment} WHERE message_type='event_announced'"
        )
        conn.commit()
    assert list_reviews(path)["reviews"] == []


def test_pagination_and_missing_database(db, tmp_path):
    path, url = db
    for i in range(11):
        add_event(event_payload(public_id=f"city{i}.42"), url, owner_confirmed=True)
    first = list_reviews(path)
    assert len(first["reviews"]) == 10
    second = list_reviews(path, offset=first["next_offset"])
    assert second["next_offset"] is None
    assert len({r["review_id"] for r in first["reviews"] + second["reviews"]}) == 11
    missing = tmp_path / "missing.sqlite3"

    async def scenario():
        async with Client(create_server(missing)) as client:
            result = await client.call_tool("list_reviews", {})
            assert json.loads(result.content[0].text) == {"error": "queue_unavailable"}
            result = await client.call_tool("list_events", {})
            assert json.loads(result.content[0].text) == {"error": "catalogue_unavailable"}

    asyncio.run(scenario())
    assert not missing.exists()
