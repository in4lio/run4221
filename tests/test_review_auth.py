import asyncio
import base64
import hashlib
import re
import sys
import time
from types import SimpleNamespace
from unittest.mock import AsyncMock
from urllib.parse import parse_qs, urlsplit

import pytest
from aiogram.filters import CommandObject
from mcp import types
from starlette.testclient import TestClient

from run4221.agent import review_access as grants
from run4221.agent.review_mcp import create_server, main
from run4221.agent.review_oauth import (
    CLIENT,
    ISSUER,
    REDIRECT,
    RESOURCE,
    SCOPE,
    chatgpt_client,
    create_auth_app,
)
from run4221.bot import moderator
from tests.test_review_mcp import db, proposal  # noqa: F401

VERIFIER = "X" * 50
CHALLENGE = base64.urlsafe_b64encode(hashlib.sha256(VERIFIER.encode()).digest()).decode()[:-1]
QUERY = {
    "client_id": CLIENT,
    "redirect_uri": REDIRECT,
    "response_type": "code",
    "scope": SCOPE,
    "state": "opaque+value",
    "code_challenge": CHALLENGE,
    "code_challenge_method": "S256",
    "resource": RESOURCE,
}


def test_callback_is_pinned_to_a_single_chatgpt_client():
    assert chatgpt_client(None) == (
        "https://chatgpt.com/oauth/client.json",
        "https://chatgpt.com/connector_platform_oauth_redirect",
    )
    assert chatgpt_client("project_test-1") == (
        "https://chatgpt.com/oauth/project_test-1/client.json",
        "https://chatgpt.com/connector/oauth/project_test-1",
    )
    for bad in ("", "evil.invalid/a", "../client", "?query", "https://other.invalid"):
        with pytest.raises(ValueError):
            chatgpt_client(bad)


@pytest.fixture
def auth(tmp_path):
    path = tmp_path / "auth.sqlite3"
    with TestClient(create_auth_app(path), base_url=ISSUER, follow_redirects=False) as client:
        yield path, client


def bot_command(
    monkeypatch, path, command="review_login", ids=(7,), chat=7, kind="private", forwarded=False
):
    settings = SimpleNamespace(moderator_ids=ids, review_auth_db=path)
    monkeypatch.setattr(moderator, "get_settings", lambda: settings)
    message = SimpleNamespace(
        chat=SimpleNamespace(type=kind, id=chat),
        from_user=SimpleNamespace(id=7, is_bot=False),
        forward_origin=True if forwarded else None,
        answer=AsyncMock(),
    )
    asyncio.run(moderator.handle_review_access(message, CommandObject(command=command)))
    return message.answer


def login_form(client):
    page = client.get("/authorize", params=QUERY)
    assert page.status_code == 200 and page.headers["cache-control"] == "no-store"
    assert page.headers["referrer-policy"] == "strict-origin"
    assert "HttpOnly" in page.headers["set-cookie"]
    return re.search('name="nonce" value="([^"]+)"', page.text)[1]


def consent(client, login, nonce, query=QUERY, origin=ISSUER):
    return client.post(
        "/authorize",
        params=query,
        headers={"Origin": origin},
        data={"login": login, "nonce": nonce},
    )


def grant_request(path, client, login=None):
    login = login or grants.issue_login(path)
    response = consent(client, login, login_form(client))
    assert response.status_code == 303
    callback = urlsplit(response.headers["location"])
    assert callback._replace(query="").geturl() == REDIRECT
    params = parse_qs(callback.query)
    assert params["iss"] == [ISSUER] and params["state"] == [QUERY["state"]]
    return {
        "grant_type": "authorization_code",
        "redirect_uri": REDIRECT,
        "code": params["code"][0],
        "client_id": CLIENT,
        "code_verifier": VERIFIER,
        "resource": RESOURCE,
    }


def refresh_request(pair):
    return {
        "grant_type": "refresh_token",
        "client_id": CLIENT,
        "resource": RESOURCE,
        "refresh_token": pair["refresh_token"],
    }


def mcp_read(client, token):
    version = "2026-07-28"
    return client.post(
        "/mcp",
        headers={
            "Accept": "application/json, text/event-stream",
            "MCP-Protocol-Version": version,
            "Mcp-Method": "tools/call",
            "Mcp-Name": "list_reviews",
            "Authorization": f"Bearer {token}",
        },
        json={
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {
                "name": "list_reviews",
                "arguments": {},
                "_meta": {
                    types.PROTOCOL_VERSION_META_KEY: version,
                    types.CLIENT_INFO_META_KEY: {"name": "review-test", "version": "1"},
                    types.CLIENT_CAPABILITIES_META_KEY: {},
                },
            },
        },
    )


def test_owner_login_end_to_end_and_revocation(auth, db, monkeypatch):  # noqa: F811
    path, client = auth
    events, url = db
    proposal(url)
    snapshot = events.read_bytes()
    assert client.post("/mcp").status_code == 404
    assert client.post("/register").status_code == 404
    info = client.get("/.well-known/oauth-authorization-server").json()
    assert info["issuer"] == ISSUER and info["scopes_supported"] == [SCOPE]
    assert info["code_challenge_methods_supported"] == ["S256"]
    reply = bot_command(monkeypatch, path)
    assert reply.await_args.kwargs["protect_content"]
    login = re.search("<code>([^<]+)</code>", reply.await_args.args[0])[1]
    assert reply.await_args.kwargs["reply_markup"].inline_keyboard[0][0].copy_text.text == login
    data = grant_request(path, client, login)
    assert consent(client, login, login_form(client)).status_code == 403
    response = client.post("/token", data=data)
    assert response.status_code == 200 and response.headers["cache-control"] == "no-store"
    pair = response.json()
    assert pair["scope"] == SCOPE
    assert client.post("/token", data=data).status_code == 400
    for secret in (login, data["code"], pair["access_token"], pair["refresh_token"]):
        assert secret.encode() not in path.read_bytes()
    app = create_server(events, auth_state=path).streamable_http_app(
        stateless_http=True, json_response=True
    )
    with TestClient(app, base_url="http://127.0.0.1:8082") as mcp:
        denied = mcp.post("/mcp")
        assert denied.status_code == 401
        route = "/.well-known/oauth-protected-resource/mcp"
        assert ISSUER + route in denied.headers["www-authenticate"]
        assert mcp.get(route).json()["resource"] == RESOURCE
        for secret in (login, data["code"], pair["refresh_token"], "unknown"):
            assert mcp_read(mcp, secret).status_code == 401
        assert "update:1" in mcp_read(mcp, pair["access_token"]).text
        renewed = client.post("/token", data=refresh_request(pair)).json()
        assert mcp_read(mcp, pair["access_token"]).status_code == 401
        assert "update:1" in mcp_read(mcp, renewed["access_token"]).text
        bot_command(monkeypatch, path, "review_revoke").assert_awaited_once()
        assert mcp_read(mcp, renewed["access_token"]).status_code == 401
        assert client.post("/token", data=refresh_request(renewed)).status_code == 400
    assert snapshot == events.read_bytes()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"ids": (9,)},
        {"ids": ()},
        {"ids": (7, 9)},
        {"chat": 8},
        {"kind": "group"},
        {"forwarded": True},
    ],
)
def test_no_code_or_revocation_outside_owner_chat(auth, monkeypatch, kwargs):
    path, _ = auth
    login = grants.issue_login(path)
    for command in ("review_login", "review_revoke"):
        bot_command(monkeypatch, path, command, **kwargs).assert_not_awaited()
    assert grants.lookup(path, "login", login)


@pytest.mark.parametrize(
    "bad",
    [
        {"resource": "https://other.invalid"},
        {"client_id": "unregistered"},
        {"redirect_uri": REDIRECT + "/other"},
        {"scope": "reviews:write"},
        {"code_challenge_method": "plain"},
        {"code_challenge": ""},
        {"state": ""},
    ],
)
def test_invalid_consent_request_is_not_redirected(auth, bad):
    _, client = auth
    assert client.get("/authorize", params=QUERY | bad).status_code == 400


def test_stale_browser_page_explains_reconnection_without_consuming_code(auth):
    path, client = auth
    old_page = login_form(client)
    login = grants.issue_login(path)
    client.cookies.clear()
    denied = consent(client, login, old_page)
    assert denied.status_code == 403
    assert "expires after 10 minutes" in denied.text and "Connect" in denied.text
    assert login not in denied.text and old_page not in denied.text
    assert grants.lookup(path, "login", login)
    assert consent(client, login, login_form(client)).status_code == 303


def test_consent_binding_and_expiry(auth, monkeypatch):
    path, client = auth
    old = grants.issue_login(path)
    login = grants.issue_login(path)
    nonce = login_form(client)
    assert consent(client, old, nonce).status_code == 403
    assert consent(client, login, nonce, origin="https://other.invalid").status_code == 403
    assert consent(client, login, nonce, origin="null").status_code == 403
    assert consent(client, login, nonce, QUERY | {"state": "changed"}).status_code == 403
    assert consent(client, login, "guess").status_code == 403
    assert grants.lookup(path, "login", login)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + grants.LOGIN_SECONDS + 1)
    assert consent(client, login, nonce).status_code == 403
    assert not grants.lookup(path, "login", login)


@pytest.mark.parametrize(
    "bad",
    [
        {"client_id": "unregistered"},
        {"resource": ""},
        {"resource": "https://other.invalid"},
        {"code_verifier": "Y" * 50},
        {"redirect_uri": REDIRECT + "?bad"},
        {"scope": "reviews:write"},
    ],
)
def test_token_request_cannot_change_grant(auth, bad):
    path, client = auth
    data = grant_request(path, client)
    assert client.post("/token", data=data | bad).status_code == 400


def test_expired_code_and_absolute_session_expiry(auth, monkeypatch):
    path, client = auth
    data = grant_request(path, client)
    now = time.time()
    monkeypatch.setattr(time, "time", lambda: now + 61)
    assert client.post("/token", data=data).status_code == 400
    pair = client.post("/token", data=grant_request(path, client)).json()
    monkeypatch.setattr(time, "time", lambda: now + 62 + grants.ACCESS_SECONDS)
    assert not grants.lookup(path, "access", pair["access_token"])
    new = client.post("/token", data=refresh_request(pair)).json()
    monkeypatch.setattr(time, "time", lambda: now + 62 + grants.SESSION_SECONDS)
    assert client.post("/token", data=refresh_request(new)).status_code == 400


def test_refresh_replay_revokes_current_family(auth):
    path, client = auth
    pair = client.post("/token", data=grant_request(path, client)).json()
    refresh = refresh_request(pair)
    assert client.post("/token", data=refresh | {"scope": "reviews:write"}).status_code == 400
    new = client.post("/token", data=refresh).json()
    assert client.post("/token", data=refresh).status_code == 400
    assert not grants.lookup(path, "access", new["access_token"])
    assert client.post("/token", data=refresh_request(new)).status_code == 400


def test_disconnect_and_login_replacement(auth):
    path, client = auth
    one = client.post("/token", data=grant_request(path, client)).json()
    two = client.post("/token", data=grant_request(path, client)).json()
    assert not grants.lookup(path, "access", one["access_token"])
    assert client.post(
        "/revoke", data={"client_id": CLIENT, "token": two["refresh_token"]}
    ).is_success
    assert not grants.lookup(path, "access", two["access_token"])


def test_http_requires_explicit_mode_and_separate_state(auth, monkeypatch):
    path, _ = auth
    for args in ([], ["--auth-state", str(path)], ["--auth-state", str(path), "--synthetic"]):
        monkeypatch.setattr(
            sys, "argv", ["review", "--database", str(path), "--loopback-http", *args]
        )
        with pytest.raises(SystemExit):
            main()
