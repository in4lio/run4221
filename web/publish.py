"""Publish a read-only projection of the Telegram ledger as a static race list."""

import argparse
import json
import logging
import re
import sqlite3
import tempfile
import time
from contextlib import closing
from datetime import date, datetime
from html import unescape
from pathlib import Path
from urllib.parse import urlsplit

# Only the public post carries the name, location, dates and links as published.
# In particular, do not read editable event details or moderation queue payloads.
POSTS = """
WITH public AS (
    SELECT m.event_id, m.message_type, m.text, m.registration_window_id,
           m.telegram_message_id, m.published_at, e.public_id,
           row_number() OVER (
               PARTITION BY e.id ORDER BY m.published_at DESC, m.id DESC
           ) AS position
    FROM channel_messages m JOIN events e ON e.id = m.event_id
    WHERE m.status = 'published' AND m.target_chat_id = '@run4221'
      AND m.published_at IS NOT NULL AND e.removed_at IS NULL
      AND m.created_at >= e.created_at
)
SELECT p.*, w.status AS window_status, w.registration_open_at, w.registration_close_at,
       (SELECT c.name FROM event_collection_members AS cm
        JOIN event_collections AS c ON c.slug = cm.collection_slug
        WHERE cm.event_id = p.event_id AND c.active
        ORDER BY cm.sort_order, c.slug LIMIT 1) AS series
FROM public p
LEFT JOIN registration_windows w
       ON w.id = p.registration_window_id AND w.event_id = p.event_id
      AND w.approved_at <= p.published_at
WHERE p.position = 1
ORDER BY p.published_at DESC, p.telegram_message_id DESC, p.public_id
"""

STATUS = {
    "registration_open": "open",
    "opens_today": "open",
    "opens_tomorrow": "announced",
    "registration_date_discovered": "announced",
    "registration_closed": "closed",
    "sold_out": "sold_out",
    "waitlist": "waitlist",
}
DISTANCE = {"Marathon": 42.2, "Half marathon": 21.1}


def public_url(value: str) -> str | None:
    value = unescape(value).strip()
    try:
        parts = urlsplit(value)
        if parts.scheme in ("https", "http") and parts.hostname and not parts.username:
            return value
    except ValueError:
        pass
    return None


def iso_time(value: str | None) -> str | None:
    if not value:
        return None
    try:
        if len(value) == 10:
            return date.fromisoformat(value).isoformat()
        return datetime.fromisoformat(value.replace(" +", "+").replace(" -", "-")).isoformat()
    except ValueError:
        return None


def public_race(post: sqlite3.Row, subseries: dict, previous: dict | None) -> dict:
    """Read the fixed public template, including older two-day announcements."""
    message = post["text"]
    header, _, update = message.partition("\n\n")
    name, distance, *details = header.splitlines()
    if not name.startswith("<b>") or not name.endswith("</b>") or not details:
        raise ValueError("Unrecognized public event header")
    place = unescape(details[-1])
    dates = [
        date.fromisoformat(d).isoformat()
        for d in re.findall(r"\d{4}-\d{2}-\d{2}", " ".join(details[:-1]))
    ]
    links = {
        label: public_url(url)
        for url, label in re.findall(
            r'<a href="([^"]+)">(Official event|Registration) page</a>', message
        )
    }
    series = post["series"]
    if series == "SuperHalfs":
        series = subseries.get(post["public_id"], series)

    kind = post["message_type"]
    status = STATUS.get(kind, post["window_status"] or "unknown")
    opened = iso_time(post["registration_open_at"])
    closed = iso_time(post["registration_close_at"])
    # A window can be replaced while its successor is still awaiting publication.
    if previous and previous["dates"] == dates and not post["window_status"]:
        if kind in {"correction", "registration_updated", "closes_tomorrow"}:
            status = previous["status"]
            opened, closed = previous["openAt"], previous["closeAt"]
    lines = update.split("\n\n", 1)[0].splitlines()[1:]
    for line in lines:
        if line.startswith("Registration opens: "):
            opened = iso_time(line.removeprefix("Registration opens: "))
        elif line.startswith("Registration closes: "):
            closed = iso_time(line.removeprefix("Registration closes: "))
        elif kind in {"registration_date_discovered", "opens_tomorrow", "opens_today"}:
            opened = iso_time(line) or opened
        elif kind in {"registration_closed", "closes_tomorrow"}:
            closed = iso_time(line) or closed
    if kind == "closes_tomorrow" and status in {"announced", "unknown"}:
        status = "open"

    return {
        "id": post["public_id"],
        "msg": post["telegram_message_id"],
        "stamp": post["published_at"],
        "name": unescape(name[3:-4]),
        "km": DISTANCE.get(distance),
        "dates": dates,
        "place": place,
        "country": place.rsplit(", ", 1)[-1],
        "series": series,
        "status": status,
        "openAt": opened if status == "announced" else None,
        "closeAt": closed if status in {"open", "closed", "waitlist"} else None,
        "official": links.get("Official event"),
        "registration": links.get("Registration"),
    }


def snapshot(database: Path, subseries: dict, previous: list[dict]) -> list[dict]:
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        posts = db.execute(POSTS).fetchall()
    known = {race["id"]: race for race in previous}
    races = []
    for post in posts:
        old = known.get(post["public_id"])
        if old and (old["msg"], old["stamp"]) == (
            post["telegram_message_id"],
            post["published_at"],
        ):
            races.append(old)
            continue
        try:
            races.append(public_race(post, subseries, old))
        except ValueError:
            logging.warning("Invalid public template for message %s", post["telegram_message_id"])
            if old:
                races.append(old)
    if posts and not races:
        raise ValueError("No readable public messages")
    return races


def replace_if_changed(path: Path, content: bytes) -> bool:
    if path.is_file() and path.read_bytes() == content:
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as output:
        temporary = Path(output.name)
        try:
            output.write(content)
            output.flush()
            temporary.chmod(0o644)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
    return True


def publish(database: Path, destination: Path, subseries: dict) -> None:
    feed = destination / "races.json"
    previous = json.loads(feed.read_bytes()) if feed.exists() else []
    races = snapshot(database, subseries, previous)
    data = json.dumps(races, ensure_ascii=False, separators=(",", ":")).encode()
    if replace_if_changed(feed, data):
        logging.info("Updated public list (%d races)", len(races))


def install_assets(destination: Path) -> None:
    public = Path(__file__).parent / "public"
    # Publish dependencies before switching the entry point.
    for source in sorted(public.rglob("*"), key=lambda p: p.name == "index.html"):
        if source.is_file() and not source.is_symlink() and not source.name.startswith("."):
            replace_if_changed(destination / source.relative_to(public), source.read_bytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO)
    config = Path(__file__).with_name("subseries.json")
    subseries = json.loads(config.read_bytes()) if config.exists() else {}
    publish(args.database, args.destination, subseries)
    install_assets(args.destination)
    while args.loop:
        time.sleep(30)
        try:
            publish(args.database, args.destination, subseries)
        except (sqlite3.Error, OSError, ValueError):
            logging.exception("Could not update public list, keeping the previous version")


if __name__ == "__main__":
    main()
