"""One owner, one ChatGPT connection. Store only digests in a dedicated database."""

import hashlib
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from pathlib import Path

LOGIN_SECONDS = 300
CODE_SECONDS = 60
ACCESS_SECONDS = 3600
SESSION_SECONDS = 30 * 86400


def _digest(value: str) -> bytes:
    return hashlib.sha256(value.encode()).digest()


def initialize(path: Path) -> None:
    with closing(sqlite3.connect(path)) as db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS review_grants (
                kind TEXT NOT NULL, digest BLOB PRIMARY KEY, expires INTEGER NOT NULL,
                challenge TEXT
            )"""
        )


@contextmanager
def _write(path: Path):
    with closing(sqlite3.connect(path.resolve(strict=True).as_uri() + "?mode=rw", uri=True)) as db:
        with db:
            db.execute("BEGIN IMMEDIATE")
            yield db


def _issue(db, kind, expiry, *, challenge=None):
    secret = secrets.token_urlsafe(24)
    db.execute(
        "INSERT INTO review_grants VALUES(?,?,?,?)", (kind, _digest(secret), expiry, challenge)
    )
    return secret


def _lookup(db, kind, secret):
    return db.execute(
        "SELECT expires, challenge FROM review_grants WHERE kind=? AND digest=? AND expires>?",
        (kind, _digest(secret), int(time.time())),
    ).fetchone()


def _kind(kind: str, moderate: bool) -> str:
    # Keep both profiles disjoint, including logins and outstanding refresh
    # tokens. Switching the server mode cannot upgrade an earlier consent.
    return f"moderate:{kind}" if moderate else kind


def issue_login(path: Path, *, moderate: bool = False) -> str:
    with _write(path) as db:
        db.execute("DELETE FROM review_grants WHERE kind IN ('login','moderate:login')")
        return _issue(db, _kind("login", moderate), int(time.time()) + LOGIN_SECONDS)


def consent(path: Path, login: str, challenge: str, *, moderate: bool = False) -> str | None:
    with _write(path) as db:
        if not _lookup(db, _kind("login", moderate), login):
            return None
        # A fresh approval supersedes all previous sessions and pending codes.
        db.execute("DELETE FROM review_grants")
        return _issue(
            db, _kind("code", moderate), int(time.time()) + CODE_SECONDS, challenge=challenge
        )


def lookup(
    path: Path, kind: str, secret: str, *, moderate: bool = False
) -> tuple[int, str | None] | None:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return _lookup(db, _kind(kind, moderate), secret)


def _revoke_family(db):
    db.execute(
        "DELETE FROM review_grants "
        "WHERE kind NOT IN ('login','moderate:login','code','moderate:code')"
    )


def exchange(
    path: Path, kind: str, secret: str, *, moderate: bool = False
) -> tuple[str, str, int] | None:
    if kind not in ("code", "refresh"):
        raise ValueError("Invalid grant type")
    with _write(path) as db:
        grant = _lookup(db, _kind(kind, moderate), secret)
        if not grant:
            if kind == "refresh" and _lookup(db, _kind("spent", moderate), secret):
                _revoke_family(db)
            return None
        now = int(time.time())
        end = now + SESSION_SECONDS if kind == "code" else grant[0]
        ttl = min(end - now, ACCESS_SECONDS)
        if ttl <= 0:
            return None
        db.execute(
            "DELETE FROM review_grants WHERE kind IN (?,?)",
            (_kind("code", moderate), _kind("access", moderate)),
        )
        db.execute(
            "UPDATE review_grants SET kind=? WHERE kind=?",
            (_kind("spent", moderate), _kind("refresh", moderate)),
        )
        return (
            _issue(db, _kind("access", moderate), now + ttl),
            _issue(db, _kind("refresh", moderate), end),
            ttl,
        )


def revoke(path: Path, token: str | None = None) -> None:
    with _write(path) as db:
        if token is None:
            db.execute("DELETE FROM review_grants")
        elif any(
            _lookup(db, _kind(kind, mode), token)
            for mode in (False, True)
            for kind in ("access", "refresh", "spent")
        ):
            _revoke_family(db)
