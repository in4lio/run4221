import asyncio
from unittest.mock import AsyncMock

import httpx
import pytest
from agents import Runner
from openai import InternalServerError, LengthFinishReasonError, RateLimitError
from openai.types.chat import ChatCompletion

from run4221.researcher.agent import AgentRunState, ResearchAgentJob, ScoutRequest
from run4221.researcher.schemas import ResearchBudget
from tests.test_researcher_agent import assessment_request, empty_report, fake_result


def job() -> ResearchAgentJob:
    return ResearchAgentJob(
        instructions="Read the captured pages.",
        prompt_reference="test",
        budget=ResearchBudget(max_retries_per_job=1, max_output_tokens_per_job=512),
    )


def http_error(status: int, code: str):
    response = httpx.Response(status, request=httpx.Request("POST", "https://example.com"))
    error_type = RateLimitError if status == 429 else InternalServerError
    return error_type("private error details", response=response, body={"code": code})


def test_initial_rate_limit_can_retry_and_complete(monkeypatch):
    run = AsyncMock(
        side_effect=[http_error(429, "rate_limit_exceeded"), fake_result(empty_report())]
    )
    sleep = AsyncMock()
    monkeypatch.setattr(Runner, "run", run)
    monkeypatch.setattr(asyncio, "sleep", sleep)

    result = asyncio.run(job().assess(assessment_request()))

    assert result.state is AgentRunState.SUCCEEDED
    assert run.await_count == 2
    sleep.assert_awaited_once()


@pytest.mark.parametrize(
    ("provider_code", "record_response", "expected_attempts", "error_code"),
    [
        ("rate_limit_exceeded", True, 1, "rate_limit"),
        ("insufficient_quota", False, 1, "quota"),
        ("rate_limit_exceeded", False, 2, "rate_limit"),
    ],
    ids=["already-spent-tokens", "quota", "retries-spent"],
)
def test_retry_stops_at_the_first_ineligible_attempt(
    monkeypatch, provider_code, record_response, expected_attempts, error_code
):
    async def reject(agent, input, *, hooks, **kwargs):
        if record_response:
            await hooks.on_llm_end(None, agent, fake_result(None).raw_responses[0])
        raise http_error(429, provider_code)

    run = AsyncMock(side_effect=reject)
    sleep = AsyncMock()
    monkeypatch.setattr(Runner, "run", run)
    monkeypatch.setattr(asyncio, "sleep", sleep)

    result = asyncio.run(job().assess(assessment_request()))

    assert run.await_count == expected_attempts
    assert sleep.await_count == expected_attempts - 1
    assert result.state is AgentRunState.FAILED
    assert result.error_code == error_code
    assert result.metadata.failure_reason == "provider_error"
    if record_response:
        assert result.metadata.model_responses == 1
        assert result.metadata.output_tokens == 24


@pytest.mark.parametrize(
    ("error", "state", "code", "reason", "stop_reason"),
    [
        (
            http_error(500, "server_error"),
            AgentRunState.FAILED, "provider_error", "provider_error", None,
        ),
        (
            LengthFinishReasonError(completion=ChatCompletion(
                id="test", choices=[], created=0, model="test", object="chat.completion",
            )),
            AgentRunState.INCONCLUSIVE, "malformed_output", "provider_output_truncated", "length",
        ),
    ],
)
def test_assessor_classifies_sdk_exceptions(monkeypatch, error, state, code, reason, stop_reason):
    run = AsyncMock(side_effect=error)
    monkeypatch.setattr(Runner, "run", run)

    result = asyncio.run(job().assess(assessment_request()))

    run.assert_awaited_once()
    assert result.state is state
    assert result.decision is None
    assert result.error_code == code
    assert result.metadata.failure_reason == reason
    assert result.metadata.stop_reason == stop_reason
    assert "private error details" not in repr(result)


@pytest.mark.parametrize("role", ["scout", "assessor"])
def test_token_exhaustion_inside_an_sdk_run_reports_the_local_cap(monkeypatch, role):
    async def spend_allowance(agent, input, *, hooks, run_config, **kwargs):
        response = fake_result(None, output_tokens=run_config.model_settings.max_tokens)
        response.raw_responses[0].stop_reason = "max_output_tokens"
        await hooks.on_llm_end(None, agent, response.raw_responses[0])
        await hooks.on_llm_start(None, agent, "", [])
        pytest.fail("The SDK started another model call after spending its allowance")

    monkeypatch.setattr(Runner, "run", spend_allowance)
    agent_job = job()
    if role == "scout":
        result = asyncio.run(agent_job.scout(ScoutRequest(mode="profile", query="Race date")))
    else:
        result = asyncio.run(agent_job.assess(assessment_request()))
        assert result.metadata.failure_reason == "job_budget_exhausted"

    assert result.state is AgentRunState.CAPPED
    assert result.error_code == "output_token_budget"
    assert result.metadata.model_responses == 1
    assert result.detail is None
