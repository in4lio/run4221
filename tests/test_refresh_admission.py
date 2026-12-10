"""Refresh reports, captured HTML, and the resulting moderation queue."""

import asyncio
import json
from dataclasses import replace
from html import escape

import pytest
from pydantic import ValidationError

from run4221.db.repository import find_event, list_proposed_event_updates
from run4221.researcher.agent import ResearchAgentJob
from run4221.researcher.artifacts import ResearchArtifactStore
from run4221.researcher.schemas import ArtifactReference, RefreshAssessment, ResearchBudget
from run4221.researcher.service import ResearcherService
from tests.test_researcher_agent import FakeRunner, empty_report, fake_result, update_applicability
from tests.test_researcher_evidence_loop import FixtureFetcher
from tests.test_researcher_service import database_url, event_payload, tracked_source

DATE = "event_date"
STATUS = "registration_status"
OPENING = "registration_open_at"
PRECISION = "registration_open_precision"
RACE = "The race takes place on 19 September 2027."
OPEN = "Standard marathon registration is open."
SOLD = "Standard marathon entries – sold out."
LOTTERY = "The lottery opens on 1 October 2027."
DETAIL_URL = "https://baden.example/registration/details"


def report(observed, quotes, *, key="E1"):
    return {
        **empty_report(),
        "observed_fields": observed,
        "applicability": [update_applicability(key, applicable_fields=list(observed))],
        "field_support": [
            {"field": field, "quote": quote, "evidence_keys": [key]}
            for field, quote in quotes.items()
        ],
    }


def refresh(tmp_path, text, assessment, *, followup=None, event=None, candidate_date=None):
    """The provider outputs are scripted. Capture, resolution and queue admission are real."""
    url = database_url(tmp_path)
    source = tracked_source(url, event)
    pages = {source.url: f"<main><p>{escape(text)}</p></main>"}
    outputs = [fake_result(assessment)]
    if followup is not None:
        next_text, next_assessment = followup
        pages[DETAIL_URL] = f"<main><h1>Baden Marathon</h1><p>{escape(next_text)}</p></main>"
        candidate = {
            "source_url": DETAIL_URL,
            "title": "Baden Marathon",
            "snippet": "Entry details",
            "event_date": candidate_date,
        }
        outputs.extend(
            [
                fake_result({"candidates": [candidate]}, web_search_calls=1),
                fake_result(next_assessment),
            ]
        )
    outputs.append(fake_result({"candidates": []}, web_search_calls=1))
    runner = FakeRunner(*outputs)
    fetch = FixtureFetcher(pages)
    budget = ResearchBudget(max_wall_time_seconds_per_job=10)
    worker = ResearcherService(
        database_url=url,
        artifacts=ResearchArtifactStore(tmp_path / "runs"),
        budget=budget,
        agent=ResearchAgentJob(
            instructions="Assess the pages.", prompt_reference="test", budget=budget, runner=runner
        ),
        fetch_snapshot=fetch,
    )
    result = asyncio.run(worker.refresh(source))
    queries = [
        json.loads(call["input"].split("\n", 1)[1])["query"]
        for call in runner.calls
        if call["input"].startswith("SCOUT REQUEST")
    ]
    assert [page_url for page_url, _ in fetch.calls] == list(pages)
    assert find_event(source.event.id, url) == source.event
    assert len(runner.calls) - len(queries) == len(pages)
    assert result.status.status in {"skipped", "succeeded"}
    updates = list_proposed_event_updates(event_id=source.event.id, database_url=url)
    return result.status.outcome, [update.proposed_fields for update in updates], queries


@pytest.mark.parametrize(("observed_date", "expected"), [
    ("2027-09-21", [{"event_date": "2027-09-21"}]),
    ("2027-09-20", []),
])
def test_scout_day_discrepancy_requires_the_captured_race_date(tmp_path, observed_date, expected):
    first = {**empty_report(), "gap": {"purpose": "event_date", "description": "Find race day."}}
    text = "The Baden Marathon takes place on 21 September 2027."
    outcome, updates, _ = refresh(
        tmp_path, "Baden Marathon 2027", first,
        followup=(text, report({DATE: observed_date}, {DATE: text}, key="E2")),
        candidate_date="2027-09-20",
    )
    assert updates == expected
    assert outcome == ("proposal_created" if expected else "inconclusive")


def unscoped_conflict():
    return {
        **empty_report(),
        "observed_fields": dict.fromkeys(
            [DATE, STATUS, OPENING, PRECISION, "registration_url", "registration_close_at"]
        ),
        "applicability": [update_applicability()],
        "conflicts": [
            {
                "field": None,
                "summary": "The published instructions disagree.",
                "quotes": ["Entry is open.", "Entry is closed."],
                "evidence_keys": ["E1"],
            }
        ],
        "gap": {"purpose": "conflict_resolution", "description": "Reconcile the entry rules."},
    }


def test_unscoped_conflict_requires_an_empty_set_of_observations():
    assessment = unscoped_conflict()
    parsed = RefreshAssessment.model_validate(assessment)
    assert not parsed.observed_fields.changed_fields
    assert parsed.gap.purpose == "conflict_resolution"

    assessment["observed_fields"][STATUS] = "open"
    with pytest.raises(ValidationError, match="conflicting evidence"):
        RefreshAssessment.model_validate(assessment)


def test_all_null_observations_can_search_to_resolve_a_conflict(tmp_path):
    outcome, updates, queries = refresh(
        tmp_path,
        "Entry is open. Entry is closed.",
        unscoped_conflict(),
        followup=(OPEN, report({STATUS: "open"}, {STATUS: OPEN}, key="E2")),
    )
    assert len(queries) == 1 and "conflict_resolution" in queries[0]
    assert outcome == "proposal_created" and updates == [{STATUS: "open"}]


@pytest.mark.parametrize(
    ("text", "reported_date", "cite_date"),
    [
        ("La carrera se celebró el 6 de diciembre de 2026.", "2026-12-06", True),
        ("The next race takes place on Sunday, 17 September, 2028.", "2028-09-17", True),
        ("The next race takes place on 17 September 2028.", "2028-09-17", False),
        ("The 2027 Baden Marathon has been postponed to 16 January 2028.", "2028-01-16", True),
    ],
)
def test_wrong_edition_cannot_contribute_a_status(tmp_path, text, reported_date, cite_date):
    quotes = {STATUS: OPEN}
    if cite_date:
        quotes[DATE] = text
    assessment = report({DATE: reported_date, STATUS: "open"}, quotes)
    outcome, updates, queries = refresh(tmp_path, f"{text} {OPEN}", assessment)
    assert outcome == "inconclusive" and updates == []
    assert len(queries) == 1 and "event_edition" in queries[0]
    (artifact,) = (tmp_path / "runs").glob("*/assessment-*.json")
    audit = json.loads(artifact.read_text())["content"]
    assert audit["withheld_fields"] == [DATE, STATUS]
    assert audit["withheld_values"] == {DATE: reported_date, STATUS: "open"}
    (suspect,) = audit["suspect_sources"]
    store = ResearchArtifactStore(tmp_path / "runs")
    captured = store.read_artifact(ArtifactReference.model_validate(suspect))
    assert text in captured["content"]["primary_text"]


@pytest.mark.parametrize("with_followup", [False, True])
def test_unverified_change_is_not_confirmed_as_no_change(tmp_path, with_followup):
    assessment = report(
        {DATE: "2027-09-19", STATUS: "sold_out"},
        {DATE: RACE, STATUS: SOLD.replace("–", "-")},
    )
    followup = None
    if with_followup:
        assessment["gap"] = {"purpose": "registration_status", "description": "Verify entries."}
        followup = RACE, report({DATE: "2027-09-19"}, {DATE: RACE}, key="E2")
    outcome, updates, _ = refresh(
        tmp_path,
        f"{RACE} {SOLD}",
        assessment,
        followup=followup,
        event=replace(event_payload(), registration_status="open"),
    )
    assert outcome == "inconclusive" and updates == []


@pytest.mark.parametrize(
    ("followup_status", "quote", "key", "expected"),
    [
        ("open", OPEN, "E2", "inconclusive"),
        ("closed", "Standard entry is closed.", "E2", "inconclusive"),
        ("sold_out", SOLD, "E2", "proposal_created"),
        ("sold_out", SOLD, "E1", "proposal_created"),
    ],
)
def test_followup_must_confirm_the_previously_withheld_value(
    tmp_path, followup_status, quote, key, expected,
):
    first = report(
        {DATE: "2027-09-19", STATUS: "sold_out"}, {DATE: RACE, STATUS: SOLD.replace("–", "-")}
    )
    first["gap"] = {"purpose": "registration_status", "description": "Verify entries."}
    outcome, updates, _ = refresh(
        tmp_path,
        f"{RACE} {SOLD}",
        first,
        followup=(quote, report({STATUS: followup_status}, {STATUS: quote}, key=key)),
        event=replace(event_payload(), registration_status="open"),
    )
    assert outcome == expected
    assert updates == ([{STATUS: "sold_out"}] if expected == "proposal_created" else [])


def test_conflicting_followup_still_allows_a_separately_verified_change(tmp_path):
    first = report(
        {DATE: "2027-09-19", STATUS: "sold_out"}, {DATE: RACE, STATUS: SOLD.replace("–", "-")}
    )
    first["gap"] = {"purpose": "registration_status", "description": "Verify entries."}
    closing = "Registration closes on 10 September 2027."
    next_report = report(
        {STATUS: "closed", "registration_close_at": "2027-09-10"},
        {STATUS: "Standard entry is closed.", "registration_close_at": closing}, key="E2",
    )
    outcome, updates, _ = refresh(
        tmp_path, f"{RACE} {SOLD}", first,
        followup=(f"Standard entry is closed. {closing}", next_report),
        event=replace(event_payload(), registration_status="open"),
    )
    assert outcome == "proposal_created" and updates == [{"registration_close_at": "2027-09-10"}]


@pytest.mark.parametrize(
    ("verify_status", "expected"), [(True, "no_change"), (False, "inconclusive")]
)
def test_withheld_echo_of_stored_date_requires_other_verified_evidence(
    tmp_path, verify_status, expected,
):
    quotes = {DATE: "The race is on September 19."}
    fields = {DATE: "2027-09-19"}
    if verify_status:
        quotes[STATUS] = OPEN
        fields[STATUS] = "open"
    outcome, updates, _ = refresh(
        tmp_path, f"{RACE} {OPEN}", report(fields, quotes),
        event=replace(event_payload(), registration_status="open"),
    )
    assert outcome == expected and updates == []


def test_race_date_and_open_registration_in_one_sentence_confirm_no_change(tmp_path):
    quote = "Registration for the Baden Marathon on 19 September 2027 is open."
    outcome, updates, _ = refresh(
        tmp_path, quote, report({DATE: "2027-09-19", STATUS: "open"}, {DATE: quote, STATUS: quote}),
        event=replace(event_payload(), registration_status="open"),
    )
    assert outcome == "no_change" and updates == []


def test_postponement_and_unchanged_entries_can_share_a_sentence(tmp_path):
    quote = "The marathon is postponed to 26 September 2027 and all entries remain valid."
    outcome, updates, _ = refresh(tmp_path, quote, report({DATE: "2027-09-26"}, {DATE: quote}))
    assert outcome == "proposal_created" and updates == [{DATE: "2027-09-26"}]


@pytest.mark.parametrize(("quote", "race_day"), [
    ("Die Verlosung läuft vom 1. Oktober bis zum 15. November 2027.", "2027-11-15"),
    ("Deadline: 12 November 2027.", "2027-11-12"),
    ("Sign-up closes on 12 November 2027.", "2027-11-12"),
])
def test_registration_deadline_cannot_schedule_the_race(tmp_path, quote, race_day):
    outcome, updates, queries = refresh(tmp_path, quote, report({DATE: race_day}, {DATE: quote}))
    assert outcome == "inconclusive" and updates == []
    assert len(queries) == 1 and "event_edition" in queries[0]


def test_a_fully_verified_unchanged_report_remains_no_change(tmp_path):
    outcome, updates, _ = refresh(
        tmp_path,
        f"{RACE} {OPEN}",
        report({DATE: "2027-09-19", STATUS: "open"}, {DATE: RACE, STATUS: OPEN}),
        event=replace(event_payload(), registration_status="open"),
    )
    assert outcome == "no_change" and updates == []


def test_withheld_field_does_not_discard_an_independently_verified_change(tmp_path):
    closing = "Registration closes on 10 September 2027."
    assessment = report(
        {"registration_close_at": "2027-09-10", STATUS: "sold_out"},
        {"registration_close_at": closing, STATUS: SOLD.replace("–", "-")},
    )
    outcome, updates, _ = refresh(tmp_path, f"{closing} {SOLD}", assessment)
    assert outcome == "proposal_created" and updates == [{"registration_close_at": "2027-09-10"}]


@pytest.mark.parametrize("both_applicable", [True, False])
def test_wrongly_attributed_window_cannot_leave_lottery_page_free_to_supply_status(
    tmp_path, both_applicable
):
    first = {
        **empty_report(),
        "gap": {"purpose": "registration_status", "description": "Check the registration details."},
    }
    second = report({STATUS: "open", OPENING: "2027-10-01"}, {STATUS: OPEN})
    if not both_applicable:
        second["applicability"] = [update_applicability("E1", applicable_fields=[STATUS])]
    second["applicability"].append(update_applicability("E2", applicable_fields=[OPENING]))
    second["field_support"].append(
        {"field": OPENING, "evidence_keys": ["E2"], "quote": "The lottery opens on October first."}
    )
    outcome, updates, _ = refresh(
        tmp_path,
        f"{LOTTERY} {OPEN}",
        first,
        followup=(LOTTERY, second),
    )
    assert outcome == "inconclusive" and updates == []


@pytest.mark.parametrize("cited_page", ["E1", "E2"])
def test_followup_may_use_a_clean_page_but_cannot_reuse_the_lottery_page(tmp_path, cited_page):
    first = report({OPENING: "2027-10-01"}, {})
    first["gap"] = {"purpose": "event_edition", "description": "Find the tracked 2027 edition."}
    second = report({STATUS: "open"}, {STATUS: OPEN}, key=cited_page)
    outcome, updates, queries = refresh(
        tmp_path,
        f"{LOTTERY} {OPEN}",
        first,
        followup=(f"{RACE} {OPEN}", second),
    )
    assert queries and "event_edition" in queries[0]
    if cited_page == "E2":
        assert outcome == "proposal_created" and updates == [{STATUS: "open"}]
    else:
        assert outcome == "inconclusive" and updates == []


@pytest.mark.parametrize("verbatim", [True, False])
def test_opening_precision_requires_its_opening_observation(tmp_path, verbatim):
    opening = "Registration opens on 1 May 2027 at 12:00."
    quote = opening if verbatim else "Registration opens at noon on 1 May 2027."
    fields = {OPENING: "2027-05-01T12:00", PRECISION: "datetime"}
    outcome, updates, _ = refresh(
        tmp_path, opening, report(fields, {OPENING: quote, PRECISION: opening})
    )
    if verbatim:
        assert outcome == "proposal_created" and updates == [fields]
    else:
        assert outcome == "inconclusive" and updates == []


@pytest.mark.parametrize("quote", [None, "Lottery opens on 1 October 2027."])
def test_unverified_post_race_window_triggers_an_edition_search(tmp_path, quote):
    assessment = report({OPENING: "2027-10-01"}, {OPENING: quote} if quote else {})
    outcome, updates, queries = refresh(tmp_path, LOTTERY, assessment)
    assert outcome == "inconclusive" and updates == []
    assert len(queries) == 1 and "event_edition" in queries[0] and "2027" in queries[0]


def test_unverified_invalid_window_without_race_day_searches_for_registration_timing(tmp_path):
    outcome, updates, queries = refresh(
        tmp_path,
        LOTTERY,
        report({OPENING: "sometime in autumn"}, {}),
        event=replace(event_payload(), event_date=None),
    )
    assert outcome == "inconclusive" and updates == []
    assert len(queries) == 1 and "registration_timing" in queries[0]


def test_lottery_sentence_cannot_move_the_race_date_to_admit_its_window(tmp_path):
    quote = "The lottery closes on 12 November 2027."
    fields = {DATE: "2027-11-12", "registration_close_at": "2027-11-12"}
    assessment = report(fields, dict.fromkeys(fields, quote))
    outcome, updates, _ = refresh(tmp_path, quote, assessment)
    assert outcome == "inconclusive" and updates == []
