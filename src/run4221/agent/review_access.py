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


def issue_login(path: Path) -> str:
    with _write(path) as db:
        db.execute("DELETE FROM review_grants WHERE kind='login'")
        return _issue(db, "login", int(time.time()) + LOGIN_SECONDS)


def consent(path: Path, login: str, challenge: str) -> str | None:
    with _write(path) as db:
        if not _lookup(db, "login", login):
            return None
        # A fresh approval supersedes all previous sessions and pending codes.
        db.execute("DELETE FROM review_grants")
        return _issue(db, "code", int(time.time()) + CODE_SECONDS, challenge=challenge)


def lookup(path: Path, kind: str, secret: str) -> tuple[int, str | None] | None:
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        return _lookup(db, kind, secret)


def exchange(path: Path, kind: str, secret: str) -> tuple[str, str, int] | None:
    if kind not in ("code", "refresh"):
        raise ValueError("Invalid grant type")
    with _write(path) as db:
        grant = _lookup(db, kind, secret)
        if not grant:
            if kind == "refresh" and _lookup(db, "spent", secret):
                db.execute("DELETE FROM review_grants WHERE kind IN ('access','refresh','spent')")
            return None
        now = int(time.time())
        end = now + SESSION_SECONDS if kind == "code" else grant[0]
        ttl = min(end - now, ACCESS_SECONDS)
        if ttl <= 0:
            return None
        db.execute("DELETE FROM review_grants WHERE kind IN ('code','access')")
        db.execute("UPDATE review_grants SET kind='spent' WHERE kind='refresh'")
        return _issue(db, "access", now + ttl), _issue(db, "refresh", end), ttl


def revoke(path: Path, token: str | None = None) -> None:
    with _write(path) as db:
        if token is None:
            db.execute("DELETE FROM review_grants")
        elif any(_lookup(db, kind, token) for kind in ("access", "refresh", "spent")):
            db.execute("DELETE FROM review_grants WHERE kind IN ('access','refresh','spent')")
