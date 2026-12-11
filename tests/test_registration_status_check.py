import asyncio
from datetime import UTC, datetime

import pytest

from run4221.researcher.agent import FrozenContextField, ResearchAgentJob
from run4221.researcher.registration_status import (
    RegistrationStatusCheck,
    resolve_registration_status,
)
from run4221.researcher.schemas import ResearchBudget
from tests.test_researcher_agent import FakeRunner, assessment_request, fake_result


def status_fact(**changes):
    return {
        "finding": "entry_deadline", "evidence_key": "E1",
        "quote": "2027 edition applications: October 1, 2026 to November 12, 2026",
        "deadline_text": "November 12, 2026", "same_event": True, "same_edition": True,
        "same_distance": True, "standard_public_route": True, **changes,
    }


@pytest.mark.parametrize(("facts", "conflict", "as_of", "status", "failure"), [
    ([status_fact()], False, "2026-11-13", "closed", None),
    ([status_fact()], False, "2026-11-12", None, None),
    ([status_fact(deadline_text="October 1, 2026")], False, "2026-11-13",
     None, "unverified_status_deadline"),
    ([status_fact(quote="Different page")], False, "2026-11-13", None, "unverified_status_quote"),
    ([status_fact(evidence_key="E2")], False, "2026-11-13", None, "unknown_evidence_key"),
    ([status_fact(standard_public_route=False)], False, "2026-11-13", None, None),
    ([status_fact(same_edition=False)], False, "2026-11-13", None, None),
    ([status_fact()], True, "2026-11-13", None, None),
    ([status_fact(), status_fact(finding="open", deadline_text=None, quote="Entries reopened.")],
     False, "2026-11-13", None, None),
    ([status_fact(finding="open", deadline_text=None, quote="Entries reopened.")],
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
        "primary_text": status_fact()["quote"] + ". Entries reopened.",
    })
    request = request.model_copy(update={
        "focus": "registration_status", "evidence": (page,),
        "context": (FrozenContextField(name="timezone", value="Europe/Berlin"),
                    FrozenContextField(name="event_date", value="2027-09-26")),
    })
    result = asyncio.run(job.assess(request))
    agent = runner.calls[0]["starting_agent"]
    assert agent.output_type is RegistrationStatusCheck and agent.tools == []
    assert agent.model == result.metadata.model == "gpt-6.1-terra"
    assert result.metadata.failure_reason == failure
    if failure:
        assert result.decision is None
    elif status:
        assert result.decision.proposed_fields.registration_status == status
        assert result.decision.field_support[0].evidence == (page.reference,)
    else:
        assert result.decision.action == "inconclusive"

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


def resolve_facts(facts, approved=None):
    request = assessment_request()
    page = request.evidence[0].model_copy(update={
        "fetched_at": datetime(2026, 12, 11, tzinfo=UTC),
        "primary_text": " ".join(fact["quote"] for fact in facts),
    })
    context = {"event_date": "2027-09-26", "timezone": "Europe/Berlin", "name": "River Marathon"}
    if approved:
        context["registration_close_at"] = approved
    request = request.model_copy(update={
        "evidence": (page,),
        "context": tuple(FrozenContextField(name=k, value=v) for k, v in context.items()),
    })
    check = RegistrationStatusCheck.model_validate({
        "facts": facts, "conflicting_status": False, "confidence": 0.9,
    })
    return resolve_registration_status(check, request)
