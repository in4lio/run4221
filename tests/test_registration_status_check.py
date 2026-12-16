import asyncio
import json
from datetime import UTC, datetime

import pytest
from pydantic import ValidationError

from run4221.researcher.agent import FrozenContextField, ResearchAgentJob
from run4221.researcher.registration_status import (
    RegistrationStatusCheck,
    StatusEvidenceError,
    StatusFact,
    resolve_registration_status,
    status_fragments,
)
from run4221.researcher.schemas import ResearchBudget
from tests.test_researcher_agent import FakeRunner, assessment_request, fake_result

DEADLINE = "2027 edition applications: October 1, 2026 to November 12, 2026."


def status_fact(**changes):
    return {
        "scope": "overall", "opening_text": None,
        "finding": "entry_deadline", "evidence_key": "E1",
        "fragment_ids": [1],
        "deadline_text": "November 12, 2026", "same_event": True, "same_edition": True,
        "same_distance": True, "standard_public_route": True, **changes,
    }


@pytest.mark.parametrize(("facts", "conflict", "as_of", "status", "failure"), [
    ([status_fact()], False, "2026-11-13", "closed", None),
    ([status_fact()], False, "2026-11-12", None, None),
    ([status_fact(deadline_text="October 1, 2026")], False, "2026-11-13",
     None, "unverified_status_deadline"),
    ([status_fact(fragment_ids=[3])], False, "2026-11-13", None, "unknown_status_fragment"),
    ([status_fact(evidence_key="E2")], False, "2026-11-13", None, "unknown_evidence_key"),
    ([status_fact(standard_public_route=False)], False, "2026-11-13", None, None),
    ([status_fact(same_edition=False)], False, "2026-11-13", None, None),
    ([status_fact()], True, "2026-11-13", None, None),
    ([status_fact(), status_fact(finding="open", deadline_text=None, fragment_ids=[2])],
     False, "2026-11-13", None, None),
    ([status_fact(finding="open", deadline_text=None, fragment_ids=[2])],
     False, "2026-11-13", "open", None),
])
def test_focused_status_uses_local_capture_day_and_scoped_evidence(
    facts, conflict, as_of, status, failure,
):
    runner = FakeRunner(fake_result({"facts": facts, "conflicting_status": conflict,
                                     "confidence": 0.9}))
    job = ResearchAgentJob(instructions="Assess the captures.", prompt_reference="test",
                           budget=ResearchBudget(), separate_status_check=True, runner=runner)
    request = assessment_request()
    page = request.evidence[0].model_copy(update={
        "fetched_at": datetime.fromisoformat(as_of).replace(tzinfo=UTC),
        "primary_text": DEADLINE + "  Entries reopened.",
        "chrome_text": "Menu with unrelated fees",
    })
    request = request.model_copy(update={
        "focus": "registration_status", "evidence": (page,),
        "context": (FrozenContextField(name="timezone", value="Europe/Berlin"),
                    FrozenContextField(name="event_date", value="2027-09-26")),
    })
    result = asyncio.run(job.assess(request))
    agent = runner.calls[0]["starting_agent"]
    payload = json.loads(runner.calls[0]["input"].split("\n", 1)[1])
    [source] = payload["evidence"]
    assert source["fragments"] == {"1": DEADLINE, "2": "  Entries reopened."}
    assert source.keys() == {"evidence_key", "fragments", "final_url", "title", "fetched_at"}
    assert agent.output_type is RegistrationStatusCheck and agent.tools == []
    assert agent.model == result.metadata.model == "gpt-6.1-terra"
    assert result.metadata.failure_reason == failure
    if failure:
        assert result.decision is None
    elif status:
        assert result.decision.proposed_fields.registration_status == status
        assert result.decision.field_support[0].evidence == (page.reference,)
        expected_quote = DEADLINE if status == "closed" else "Entries reopened."
        assert result.decision.field_support[0].quote == expected_quote
    else:
        assert result.decision.action == "inconclusive"


def status_request(*texts):
    request = assessment_request()
    template = request.evidence[0]
    pages = tuple(
        template.model_copy(update={
            "primary_text": text,
            "reference": template.reference.model_copy(update={"artifact_name": f"page-{n}.json"}),
        })
        for n, text in enumerate(texts)
    )
    return request.model_copy(update={"evidence": pages})


def select_passage(page, ids):
    fact = status_fact(finding="open", deadline_text=None, evidence_key=page, fragment_ids=ids)
    return RegistrationStatusCheck.model_validate({
        "facts": [fact], "conflicting_status": False, "confidence": 0.9,
    })


@pytest.mark.parametrize("changes", [
    {"fragment_ids": []}, {"fragment_ids": [False]}, {"fragment_ids": ["1"]},
    {"fragment_ids": [0]}, {"fragment_ids": [-1]}, {"quote": "Invented status."},
])
def test_model_can_only_select_positive_integer_identifiers(changes):
    with pytest.raises(ValidationError):
        StatusFact.model_validate(status_fact(**changes))


@pytest.mark.parametrize(("key", "ids", "error"), [
    ("E1", [4], "unknown_status_fragment"),
    ("E2", [3, 4], "unknown_status_fragment"),
    ("E1", [1, 3], "noncontiguous_status_fragments"),
    ("E1", [2, 1], "noncontiguous_status_fragments"),
    ("E1", [2, 2], "noncontiguous_status_fragments"),
])
def test_selection_cannot_skip_a_qualifier_or_mix_sources(key, ids, error):
    request = status_request("Entries open. Only for teams. Join now!", "Public entry open.")
    with pytest.raises(StatusEvidenceError, match=error):
        resolve_registration_status(select_passage(key, ids), request)


def test_selection_restores_original_whitespace_and_reference_across_a_split():
    passage = "Registration details " * 11 + "  01.12.2026 – 28.02.2027  €70."
    request = status_request("Another race.", passage)
    first, second = status_fragments(request)
    assert list(first) == [1] and list(second) == [2, 3]
    assert "".join(second.values()) == passage
    result = resolve_registration_status(select_passage("E2", [2, 3]), request)
    [support] = result.field_support
    assert support.evidence == (request.evidence[1].reference,)
    assert support.quote == passage


def test_empty_page_and_overlong_quote_are_not_citable():
    request = status_request("", "text " * 220)
    first, second = status_fragments(request)
    assert first == {}
    with pytest.raises(StatusEvidenceError, match="unknown_status_fragment"):
        resolve_registration_status(select_passage("E1", [1]), request)
    with pytest.raises(StatusEvidenceError, match="unverified_status_quote"):
        resolve_registration_status(select_passage("E2", list(second)), request)


@pytest.mark.parametrize(("window", "day", "approved", "expected"), [
    ("Applications closed on November 12, 2025.", "November 12, 2025", None, None),
    ("River Marathon 2026 entries ended on November 12, 2026.", "November 12, 2026",
     "2026-11-12", None),
    ("River Marathon 2027 entries: October 1 – November 12, 2025.", "November 12, 2025",
     None, "closed"),
    ("Applications closed on November 12, 2026.", "November 12, 2026",
     "2026-11-12", None),
    ("Applications closed on November 12, 2026.", "November 12, 2026",
     "2026-11-12T23:30:00Z", None),
])
def test_deadline_requires_evidence_linking_it_to_the_tracked_edition(window, day, approved,
                                                                     expected):
    decision = resolve_facts([status_fact(quote=window, deadline_text=day)], approved=approved)
    if expected:
        assert decision.proposed_fields.registration_status == expected
    else:
        assert decision.action == "inconclusive"


@pytest.mark.parametrize("reverse", [True, False])
def test_explicit_open_survives_future_deadline(reverse):
    facts = [
        status_fact(quote="Entries are open.", finding="open", deadline_text=None),
        status_fact(quote="Entries close on January 15, 2027.", deadline_text="January 15, 2027"),
    ]
    decision = resolve_facts(facts[::-1] if reverse else facts)
    assert decision.proposed_fields.registration_status == "open"
    assert decision.field_support[0].quote == "Entries are open."


def test_open_and_unscoped_past_deadline_need_more_evidence():
    decision = resolve_facts([
        status_fact(quote="Entries are open.", finding="open", deadline_text=None),
        status_fact(quote="Entries closed on November 12, 2026.",
                    deadline_text="November 12, 2026"),
    ])
    assert decision.action == "inconclusive"


@pytest.mark.parametrize("scope", ["phase_only", "uncertain", "public_window"])
@pytest.mark.parametrize("finding", ["closed", "sold_out", "entry_deadline"])
def test_partial_closure_cannot_end_public_entry(scope, finding):
    partial = status_fact(scope=scope, finding=finding)
    assert resolve_facts([partial]).action == "inconclusive"
    active = status_fact(
        scope="public_window", finding="open", opening_text="01.12.2026",
        deadline_text="28.02.2027", quote="Standard entry 01.12.2026 – 28.02.2027",
    )
    decision = resolve_facts([partial, active])
    assert decision.proposed_fields.registration_status == "open"
    assert decision.field_support[0].quote == active["quote"]


@pytest.mark.parametrize("start,end,quote", [
    ("2026-10-01", "2026-12-10", "Entries 2026-10-01 to 2026-12-10"),
    ("2026-12-12", "2027-01-30", "Entries 2026-12-12 to 2027-01-30"),
    ("2026-12-01", "2027-01-30", "Entries 2026-12-12 to 2027-01-30"),
    ("2026-12-01", "2027-01-30", "Entries 2026-12-01 to 2026-12-10"),
    ("2026-12-01", "2028-01-30", "Entries 2026-12-01 to 2028-01-30"),
    ("2026-12-01", "2027-01-30", "2026-12-01 to 2026-12-02 and 2027-01-01 to 2027-01-30"),
    ("1.12.2026", "30.01.2027", "Entries 21.12.2026 – 30.01.2027"),
])
def test_public_phase_needs_literal_current_dates(start, end, quote):
    fact = status_fact(scope="public_window", finding="open", opening_text=start,
                       deadline_text=end, quote=quote)
    assert resolve_facts([fact]).action == "inconclusive"


def test_final_closure_still_counts():
    fact = status_fact(finding="closed", deadline_text=None,
                       quote="All standard entries are closed.")
    assert resolve_facts([fact]).proposed_fields.registration_status == "closed"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("finding", ["sold_out", "closed"])
def test_active_reserve_after_general_entry_ends_cites_intake(finding, reverse):
    facts = [
        status_fact(quote="General entry has ended.", finding=finding, deadline_text=None),
        status_fact(quote="Join the reserve list now.", finding="waitlist", deadline_text=None),
    ]
    decision = resolve_facts(facts[::-1] if reverse else facts)
    assert decision.proposed_fields.registration_status == "waitlist"
    assert decision.field_support[0].quote == facts[1]["quote"]


@pytest.mark.parametrize("finding", ["sold_out", "closed", "entry_deadline"])
@pytest.mark.parametrize("exclusion", [
    None, {"same_distance": False}, {"same_edition": False}, {"standard_public_route": False},
    {"scope": "uncertain"}, {"scope": "phase_only"},
])
def test_general_closure_cannot_end_a_known_waitlist(finding, exclusion):
    fact = status_fact(finding=finding, deadline_text=None, quote="Direct entry has ended.")
    if finding == "entry_deadline":
        fact = status_fact()
    facts = [fact]
    if exclusion is not None:
        facts.append(status_fact(
            finding="waitlist_unavailable", deadline_text=None,
            quote="No new waiting list applications.", **exclusion,
        ))
    assert resolve_facts(facts, current="waitlist").action == "inconclusive"


def test_waitlist_closure_requires_both_facts_and_cites_the_change():
    request = status_request("All bibs sold.", "The waiting list is full.")
    request = request.model_copy(update={"context": (
        FrozenContextField(name="registration_status", value="waitlist"),
    )})
    sale = status_fact(finding="sold_out", deadline_text=None)
    ended = status_fact(
        finding="waitlist_unavailable", deadline_text=None, evidence_key="E2", fragment_ids=[2],
    )
    check = RegistrationStatusCheck(facts=[sale, ended], conflicting_status=False, confidence=0.98)
    result = resolve_registration_status(check, request)
    assert result.proposed_fields.registration_status == "sold_out"
    assert result.evidence == [page.reference for page in request.evidence]
    assert result.field_support[0].quote == "The waiting list is full."
    assert result.field_support[0].evidence == (request.evidence[1].reference,)
    only_list = check.model_copy(update={"facts": check.facts[1:]})
    assert resolve_registration_status(only_list, request).action == "inconclusive"


def test_conflicting_waitlist_intake_abstains_even_if_model_misses_conflict():
    active = status_fact(quote="Join now.", finding="waitlist", deadline_text=None)
    ended = status_fact(quote="List full.", finding="waitlist_unavailable", deadline_text=None)
    assert resolve_facts([active, ended]).action == "inconclusive"


def resolve_facts(facts, approved=None, current="unknown"):
    request = assessment_request()
    page = request.evidence[0].model_copy(update={
        "fetched_at": datetime(2026, 12, 11, tzinfo=UTC),
        "primary_text": " ".join(fact.get("quote", DEADLINE) for fact in facts),
    })
    context = {"event_date": "2027-09-26", "timezone": "Europe/Berlin", "name": "River Marathon"}
    context["registration_status"] = current
    if approved:
        context["registration_close_at"] = approved
    request = request.model_copy(update={
        "evidence": (page,),
        "context": tuple(FrozenContextField(name=k, value=v) for k, v in context.items()),
    })
    selections = []
    for number, fact in enumerate(facts, 1):
        selection = {**fact, "fragment_ids": [number]}
        selection.pop("quote", None)
        selections.append(selection)
    check = RegistrationStatusCheck.model_validate({
        "facts": selections, "conflicting_status": False, "confidence": 0.9,
    })
    return resolve_registration_status(check, request)
