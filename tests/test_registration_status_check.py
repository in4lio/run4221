import asyncio
from datetime import UTC, datetime

import pytest

from run4221.researcher.agent import FrozenContextField, ResearchAgentJob
from run4221.researcher.registration_status import RegistrationStatusCheck
from run4221.researcher.schemas import ResearchBudget
from tests.test_researcher_agent import FakeRunner, assessment_request, fake_result


def status_fact(**changes):
    return {
        "finding": "entry_deadline", "evidence_key": "E1",
        "quote": "Applications: October 1, 2026 to November 12, 2026",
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
                           budget=ResearchBudget(), separate_status_check=True, runner=runner,
                           status_model="gpt-6.1-terra")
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
