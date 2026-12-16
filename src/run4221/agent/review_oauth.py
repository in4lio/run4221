"""Single-client OAuth with separate grants for review reads and decisions."""

import argparse
import hashlib
import os
import re
import secrets
from pathlib import Path
from urllib.parse import urlencode

import uvicorn
from mcp.server.auth.handlers.token import TokenHandler
from mcp.server.auth.middleware.client_auth import ClientAuthenticator
from mcp.server.auth.provider import AccessToken, AuthorizationCode, RefreshToken, TokenError
from mcp.server.auth.routes import create_protected_resource_routes
from mcp.server.auth.settings import AuthSettings
from mcp.server.transport_security import RequestBodyLimitMiddleware
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from starlette.routing import Route

from run4221.agent import review_access as grants

ISSUER = "https://run4221.com"
RESOURCE = ISSUER + "/mcp"
SCOPE = "reviews:read"
MODERATE = "reviews:moderate"


def review_auth() -> AuthSettings:
    return AuthSettings(
        issuer_url=ISSUER,
        resource_server_url=RESOURCE,
        required_scopes=[SCOPE],
    )


def chatgpt_client(callback_id: str | None) -> tuple[str, str]:
    """Pin one published client/redirect pair. Never derive it from an incoming request."""
    if callback_id is None:
        return (
            "https://chatgpt.com/oauth/client.json",
            "https://chatgpt.com/connector_platform_oauth_redirect",
        )
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", callback_id):
        raise ValueError("Invalid ChatGPT callback ID")
    return (
        f"https://chatgpt.com/oauth/{callback_id}/client.json",
        f"https://chatgpt.com/connector/oauth/{callback_id}",
    )


CLIENT, REDIRECT = chatgpt_client(os.getenv("REVIEW_CHATGPT_CALLBACK_ID"))
COOKIE = "__Host-review"
FORM_MINUTES = 10
HEADERS = {
    "Cache-Control": "no-store",
    # A browser can send Origin: null on form POSTs with "no-referrer".
    # Send the origin only, keeping the OAuth query out of referrers.
    "Referrer-Policy": "strict-origin",
    "Content-Security-Policy": (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
        "form-action 'self' https://chatgpt.com"
    ),
}


class ReviewVerifier:
    def __init__(self, path: Path, *, moderate: bool = False):
        self.path = path
        self.moderate = moderate

    async def verify_token(self, token: str) -> AccessToken | None:
        row = grants.lookup(self.path, "access", token)
        scopes = [SCOPE]
        if not row and self.moderate:
            row = grants.lookup(self.path, "access", token, moderate=True)
            scopes.append(MODERATE)
        if row:
            return AccessToken(
                token=token,
                client_id=CLIENT,
                subject="owner",
                resource=RESOURCE,
                scopes=scopes,
                expires_at=row[0],
                claims={"iss": ISSUER},
            )
        return None


class _Provider:
    """The MCP SDK validates the grant, client, redirect URI and S256 verifier."""

    def __init__(self, path: Path, moderate: bool):
        self.path = path
        self.moderate = moderate
        self.scopes = [SCOPE, MODERATE] if moderate else [SCOPE]
        self.scope = " ".join(self.scopes)

    async def get_client(self, client_id):
        if client_id == CLIENT:
            return OAuthClientInformationFull(
                client_id=CLIENT,
                redirect_uris=[REDIRECT],
                scope=self.scope,
                token_endpoint_auth_method="none",
            )

    async def load_authorization_code(self, client, authorization_code):
        if row := grants.lookup(self.path, "code", authorization_code, moderate=self.moderate):
            return AuthorizationCode(
                code=authorization_code,
                client_id=CLIENT,
                subject="owner",
                resource=RESOURCE,
                expires_at=row[0],
                scopes=self.scopes,
                code_challenge=row[1],
                redirect_uri=REDIRECT,
                redirect_uri_provided_explicitly=True,
            )

    async def load_refresh_token(self, client, refresh_token):
        if row := grants.lookup(self.path, "refresh", refresh_token, moderate=self.moderate):
            return RefreshToken(
                token=refresh_token,
                client_id=CLIENT,
                subject="owner",
                expires_at=row[0],
                scopes=self.scopes,
            )
        if grants.lookup(self.path, "spent", refresh_token, moderate=self.moderate):
            grants.revoke(self.path, refresh_token)

    def _exchange(self, kind, secret):
        result = grants.exchange(self.path, kind, secret, moderate=self.moderate)
        if not result:
            raise TokenError("invalid_grant")
        access, refresh, ttl = result
        return OAuthToken(
            access_token=access, refresh_token=refresh, expires_in=ttl, scope=self.scope
        )

    async def exchange_authorization_code(self, client, authorization_code):
        return self._exchange("code", authorization_code.code)

    async def exchange_refresh_token(self, client, refresh_token, scopes):
        return self._exchange("refresh", refresh_token.token)


async def metadata(request: Request):
    return JSONResponse(
        {
            "issuer": ISSUER,
            "authorization_endpoint": ISSUER + "/authorize",
            "token_endpoint": ISSUER + "/token",
            "revocation_endpoint": ISSUER + "/revoke",
            "scopes_supported": request.app.state.scopes,
            "response_types_supported": ["code"],
            "grant_types_supported": ["authorization_code", "refresh_token"],
            "code_challenge_methods_supported": ["S256"],
            "token_endpoint_auth_methods_supported": ["none"],
            "revocation_endpoint_auth_methods_supported": ["none"],
            "authorization_response_iss_parameter_supported": True,
            "client_id_metadata_document_supported": True,
        }
    )


def _form(request: Request) -> bool:
    return request.headers.get("content-type", "").split(";")[0] == (
        "application/x-www-form-urlencoded"
    )


async def authorize(request: Request):
    q = request.query_params
    requested = q.get("scope", SCOPE).split()
    moderate = MODERATE in requested
    expected = {
        "client_id": CLIENT,
        "redirect_uri": REDIRECT,
        "response_type": "code",
        "resource": RESOURCE,
        "code_challenge_method": "S256",
    }
    if (
        len(q.multi_items()) != len(q)
        or any(q.get(k) != v for k, v in expected.items())
        or not requested
        or len(set(requested)) != len(requested)
        or not set(requested).issubset(request.app.state.scopes)
        or not re.fullmatch(r"[a-zA-Z0-9_-]{43}", q.get("code_challenge", ""))
        or not 1 <= len(q.get("state", "")) <= 2048
    ):
        return JSONResponse({"error": "invalid_request"}, status_code=400, headers=HEADERS)

    # Bind this browser to this exact request without storing anonymous sessions.
    def binding(nonce: str) -> str:
        return hashlib.sha256(nonce.encode() + b":" + request.scope["query_string"]).hexdigest()

    if request.method == "GET":
        nonce = secrets.token_urlsafe(24)
        if moderate:
            title = "Allow ChatGPT to moderate registration changes?"
            detail = (
                "For up to 30 days, ChatGPT can read tracked events and pending reviews, "
                "and approve or reject "
                "registration status changes. Approval queues a standard public post to "
                "@run4221 and updates run4221.com after publication. Both scores must be "
                "at least 0.90. ChatGPT cannot add events, change dates or write custom posts."
            )
            command, button = "/review_moderate", "Allow status decisions and public posts"
        else:
            title = "Allow ChatGPT to read pending reviews?"
            detail = (
                "ChatGPT can read tracked events, proposed changes and eligible announcement "
                "drafts for up to 30 days. It cannot edit events, make decisions or publish posts."
            )
            command, button = "/review_login", "Allow read access"
        page = HTMLResponse(
            f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Run4221 review access</title><h1>{title}</h1>
<p>{detail}</p>
<p>Complete this step within {FORM_MINUTES} minutes of opening the page.
If you come back later, start a new connection from ChatGPT.</p>
<p>Continue only if you started this connection in ChatGPT. Send <code>{command}</code>
to <a href="https://t.me/run4221bot" target="_blank" rel="noopener">@run4221bot</a>
in a private chat. Paste the code here within five minutes.</p>
<form method="post"><input type="hidden" name="nonce" value="{nonce}">
<label>One-time code <input name="login" required type="password"
autocomplete="one-time-code" maxlength="32"></label>
<button>{button}</button></form>
<p>Close this tab to cancel. Send <code>/review_revoke</code> to the bot to disconnect.</p>
</html>""",
            headers=HEADERS,
        )
        page.set_cookie(
            COOKIE,
            binding(nonce),
            max_age=FORM_MINUTES * 60,
            secure=True,
            httponly=True,
            samesite="strict",
        )
        return page
    if request.headers.get("origin") != ISSUER or not _form(request):
        return Response(
            "Run4221 could not verify the request origin. Open Run4221 Review in ChatGPT "
            "and select Connect in a regular browser window.",
            status_code=403,
            media_type="text/plain",
            headers=HEADERS,
        )
    form = await request.form()
    if not secrets.compare_digest(
        request.cookies.get(COOKIE, "").encode(), binding(str(form.get("nonce", ""))).encode()
    ):
        return HTMLResponse(
            f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Restart Run4221 sign-in</title><h1>This sign-in page is no longer valid</h1>
<p>The page expires after {FORM_MINUTES} minutes. Opening another sign-in page or blocking
cookies can also invalidate it. This request did not use your Telegram code.</p>
<p>Open <a href="https://chatgpt.com/plugins" rel="noreferrer">ChatGPT Plugins</a>,
choose <strong>Run4221 Review</strong> and select <strong>Connect</strong>.
Request a new code from @run4221bot if your code is more than five minutes old.</p>
</html>""",
            status_code=403,
            headers=HEADERS,
        )
    code = grants.consent(
        request.app.state.path,
        str(form.get("login", "")).strip(),
        q["code_challenge"],
        moderate=moderate,
    )
    if not code:
        return Response(
            "Code invalid or expired. Go back and request a new code from @run4221bot.",
            status_code=403,
            media_type="text/plain",
            headers=HEADERS,
        )
    query = urlencode({"code": code, "state": q["state"], "iss": ISSUER})
    result = RedirectResponse(REDIRECT + "?" + query, status_code=303, headers=HEADERS)
    result.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict")
    return result


async def token(request: Request):
    if not _form(request):
        return Response(status_code=415)
    data = await request.form()
    if len(data.multi_items()) != len(data) or data.get("client_id") != CLIENT:
        return JSONResponse({"error": "invalid_request"}, status_code=400, headers=HEADERS)
    if request.url.path == "/revoke":
        grants.revoke(request.app.state.path, str(data.get("token", "")))
        return Response(headers=HEADERS)
    if data.get("resource") != RESOURCE:
        return JSONResponse({"error": "invalid_target"}, status_code=400, headers=HEADERS)
    if data.get("grant_type") == "authorization_code" and not re.fullmatch(
        r"[a-zA-Z0-9._~-]{43,128}", str(data.get("code_verifier", ""))
    ):
        return JSONResponse({"error": "invalid_grant"}, status_code=400, headers=HEADERS)
    # Select the handler from the original grant, never from requested scope.
    refresh = data.get("grant_type") == "refresh_token"
    secret = str(data.get("refresh_token" if refresh else "code", ""))
    kinds = ("refresh", "spent") if refresh else ("code",)
    moderate = MODERATE in request.app.state.scopes and any(
        grants.lookup(request.app.state.path, kind, secret, moderate=True) for kind in kinds
    )
    if "scope" in data:
        requested = set(str(data["scope"]).split())
        expected = {SCOPE, MODERATE} if moderate else {SCOPE}
        if requested != expected and not (moderate and requested == {MODERATE}):
            return JSONResponse({"error": "invalid_scope"}, status_code=400, headers=HEADERS)
    return await request.app.state.handlers[moderate].handle(request)


def create_auth_app(path: Path, *, moderate: bool = False):
    grants.initialize(path)
    auth = review_auth()
    scopes = [SCOPE, MODERATE] if moderate else [SCOPE]
    app = Starlette(
        routes=[
            *create_protected_resource_routes(
                resource_url=auth.resource_server_url,
                authorization_servers=[auth.issuer_url],
                scopes_supported=scopes,
            ),
            Route("/.well-known/oauth-authorization-server", metadata),
            Route("/authorize", authorize, methods=["GET", "POST"]),
            Route("/token", token, methods=["POST"]),
            Route("/revoke", token, methods=["POST"]),
        ]
    )
    app.state.path = path
    app.state.scopes = scopes
    app.state.handlers = {}
    for mode in [False, True] if moderate else [False]:
        provider = _Provider(path, mode)
        app.state.handlers[mode] = TokenHandler(provider, ClientAuthenticator(provider))
    return RequestBodyLimitMiddleware(app, 8192)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state", required=True, type=Path)
    parser.add_argument("--moderate", action="store_true", help="Require a new moderator grant.")
    parser.add_argument(
        "--container-http",
        action="store_true",
        help="Listen in an isolated container. Publish only to the host loopback interface.",
    )
    args = parser.parse_args()
    uvicorn.run(
        create_auth_app(args.state, moderate=args.moderate),
        host="0.0.0.0" if args.container_http else "127.0.0.1",
        port=8083,
        access_log=False,
        proxy_headers=False,
    )


if __name__ == "__main__":
    main()
