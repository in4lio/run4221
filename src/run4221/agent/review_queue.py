"""Read-only, revision-bound views of work for independent review."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from urllib.parse import urlsplit

# Read the item, edition and window in one SQLite snapshot. Do not initialize the
# app or run migrations on this connection. The owner continues to see all work
# in Telegram, including corrections and delivery failures.
_PENDING = """
WITH items AS (
    SELECT 'update:' || id AS review_id, 'registration' AS kind, event_id,
           created_at, current_fields, proposed_fields, evidence,
           NULL AS draft, NULL AS draft_window
    FROM proposed_event_updates
    WHERE status='pending' AND update_type='registration_window'
      AND NOT EXISTS (
          SELECT 1 FROM json_each(CASE WHEN json_valid(evidence) THEN evidence ELSE '[]' END)
          WHERE value GLOB 'agent-review-human:v1 *'
      )
    UNION ALL
    SELECT 'announcement:' || id, 'announcement', event_id, created_at,
           NULL, NULL, NULL, text, registration_window_id
    FROM channel_messages
    WHERE status='pending_review' AND message_type='event_announced'
      AND target_chat_id='@run4221' AND scheduled_for IS NULL
      AND attempt_count=0 AND telegram_message_id IS NULL AND published_at IS NULL
)
SELECT i.*, e.public_id, e.canonical_name, e.city, e.country, e.distances, e.timezone,
       e.official_url, e.registration_url, e.registration_status, e.next_event_date,
       e.current_edition_id, ed.edition_label, w.id AS window_id, w.registration_open_at,
       w.registration_open_precision, w.registration_close_at, w.status AS window_status
FROM items i JOIN events e ON i.event_id=e.id
LEFT JOIN event_editions ed ON ed.event_id=e.id AND ed.id=e.current_edition_id
LEFT JOIN registration_windows w ON w.id=(
    SELECT max(id) FROM registration_windows
    WHERE event_id=e.id AND event_edition_id IS e.current_edition_id
)
WHERE e.status='monitoring' AND e.removed_at IS NULL
  AND (:review_id IS NULL OR i.review_id=:review_id)
  AND (i.kind='registration' OR (
      e.creation_source='telegram_owner' AND i.draft_window IS w.id
      AND e.updated_at <= i.created_at
      AND NOT EXISTS (
          SELECT 1 FROM channel_messages m WHERE m.event_id=e.id
          AND m.target_chat_id='@run4221' AND m.status IN ('published','ambiguous','publishing')
      )
  ))
ORDER BY i.created_at, i.review_id LIMIT :count OFFSET :start
"""


def _query(db: Path, sql: str, params: dict) -> list[sqlite3.Row]:
    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        conn.create_function("casefold", 1, str.casefold)
        return conn.execute(sql, params).fetchall()


def _read(db: Path, *, review_id: str | None, start: int, count: int) -> list[sqlite3.Row]:
    return _query(db, _PENDING, {"review_id": review_id, "start": start, "count": count})


def list_events(
    db: Path, *, query: str = "", distance: str | None = None, offset: int = 0
) -> dict:
    """Return approved catalogue data independently of the moderation queue."""
    if offset < 0:
        raise ValueError("Invalid offset")
    rows = _query(
        db,
        """
        SELECT e.public_id AS event_id, e.canonical_name AS name, e.city, e.country,
               e.distances, ed.edition_label AS edition, e.next_event_date AS event_date,
               e.registration_status, e.official_url, e.registration_url,
               (SELECT json_group_array(name) FROM (
                    SELECT c.name FROM event_collection_members cm
                    JOIN event_collections c ON c.slug=cm.collection_slug
                    WHERE cm.event_id=e.id AND c.active ORDER BY cm.sort_order, c.slug
               )) AS series
        FROM events e
        LEFT JOIN event_editions ed ON ed.event_id=e.id AND ed.id=e.current_edition_id
        WHERE e.removed_at IS NULL AND e.status='monitoring'
          AND (:q='' OR instr(casefold(e.public_id), :q) OR instr(casefold(e.canonical_name), :q)
               OR instr(casefold(e.city), :q) OR instr(casefold(e.country), :q)
               OR EXISTS (SELECT 1 FROM event_search_keywords k
                          WHERE k.event_id=e.id AND instr(casefold(k.keyword), :q)))
          AND (:distance IS NULL OR EXISTS (
              SELECT 1 FROM json_each(e.distances) WHERE value=:distance))
        ORDER BY e.next_event_date IS NULL, e.next_event_date, e.public_id
        LIMIT 26 OFFSET :offset
        """,
        {"q": query.strip().casefold(), "distance": distance, "offset": offset},
    )
    events = [
        {**row, "distances": json.loads(row["distances"]), "series": json.loads(row["series"])}
        for row in rows[:25]
    ]
    return {"events": events, "next_offset": offset + 25 if len(rows) > 25 else None}


def _summary(row: sqlite3.Row) -> dict:
    # Hash only the selected business values, never submitter or reviewer details.
    payload = json.dumps(dict(row), sort_keys=True, separators=(",", ":"))
    return {
        "review_id": row["review_id"],
        "kind": row["kind"],
        "event_id": row["public_id"],
        "revision": hashlib.sha256(payload.encode()).hexdigest(),
    }


def list_reviews(db: Path, *, offset: int = 0) -> dict:
    if offset < 0:
        raise ValueError("Invalid offset")
    rows = _read(db, review_id=None, start=offset, count=11)
    return {
        "reviews": [_summary(row) for row in rows[:10]],
        "next_offset": offset + 10 if len(rows) > 10 else None,
    }


def _evidence(lines: list[str]) -> dict:
    # Skip worker opinions, internal decision markers, file names and freeform notes.
    if not isinstance(lines, list) or not all(isinstance(line, str) for line in lines):
        raise ValueError("Invalid evidence")
    sources, support, conflicts = [], [], []
    truncated = False
    for line in lines:
        if line.startswith("researcher-evidence:v1 "):
            _, _, capture = line.partition(" source=")
            url, _, timestamp = capture.partition(" captured_at=")
            parsed = urlsplit(url)
            if (
                parsed.scheme == "https"
                and parsed.hostname
                and parsed.username is None
                and len(url) <= 2048
            ):
                sources.append({"url": url, "captured_at": timestamp[:40]})
            else:
                truncated = True
        elif line.startswith(("Researcher field support: ", "Researcher conflict: ")):
            field = line.split(": ", 1)[1].partition(" <- ")[0][:40]
            excerpt = line.partition(" | ")[2]
            truncated |= len(excerpt) > 500
            if line.startswith("Researcher conflict: "):
                conflicts.append({"field": field, "excerpt": excerpt[:500]})
            elif excerpt:
                support.append({"field": field, "excerpt": excerpt[:500]})
    return {
        "sources": sources[:6],
        "support": support[:12],
        "conflicts": conflicts[:6],
        "truncated": truncated or len(sources) > 6 or len(support) > 12 or len(conflicts) > 6,
    }


def get_review(db: Path, review_id: str, revision: str) -> dict:
    rows = _read(db, review_id=review_id, start=0, count=1)
    return _detail(rows[0] if rows else None, revision)


def current_review(session, review_id: str, revision: str) -> dict:
    """Recheck the identical projection under the executor's SQLite write lock."""
    row = session.connection().exec_driver_sql(
        _PENDING, {"review_id": review_id, "start": 0, "count": 1}
    ).mappings().one_or_none()
    return _detail(row, revision)


def _detail(row, revision: str) -> dict:
    if row is None or _summary(row)["revision"] != revision:
        return {"error": "missing_or_changed"}
    if row["window_id"] is not None and row["window_status"] != row["registration_status"]:
        return {"error": "inconsistent_window"}
    approved = {
        "event_date": row["next_event_date"],
        "registration_status": row["registration_status"],
        "registration_open_at": row["registration_open_at"],
        "registration_open_precision": row["registration_open_precision"] or "unknown",
        "registration_close_at": row["registration_close_at"],
        "registration_url": row["registration_url"],
    }
    review = {
        **_summary(row),
        "race": {
            "name": row["canonical_name"],
            "city": row["city"],
            "country": row["country"],
            "distances": json.loads(row["distances"]),
            "timezone": row["timezone"],
            "edition": row["edition_label"],
            "official_url": row["official_url"],
        },
        "approved": approved,
    }
    if row["kind"] == "announcement":
        return {**review, "draft": row["draft"]}

    before = json.loads(row["current_fields"])
    proposed = json.loads(row["proposed_fields"])
    if (
        not isinstance(proposed, dict)
        or not isinstance(before, dict)
        or not proposed
        or not proposed.keys() <= before.keys() <= approved.keys()
        or any(v is not None and not isinstance(v, str) for v in proposed.values())
    ):
        return {"error": "unsupported_fields"}
    if any(approved[key] != value for key, value in before.items()):
        return {"error": "stale_proposal"}
    return {
        **review,
        "proposed": proposed,
        "evidence": _evidence(json.loads(row["evidence"])),
    }
