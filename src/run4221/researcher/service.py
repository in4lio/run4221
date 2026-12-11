from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from dataclasses import asdict, dataclass
from datetime import date
from typing import Protocol
from urllib.parse import urlparse

from pydantic import ValidationError

from run4221.db.models import RESEARCH_DECISION_MARKER_PREFIX
from run4221.db.research import (
    ProposedEventUpdateCreate,
    ResearchSourceRecord,
    admit_proposed_update,
    normalize_url,
)
from run4221.events import DISTANCE_LABELS, TrackedEvent
from run4221.ingestion.event_identity import (
    conflicts_with_event_identity,
    event_identity_tokens,
    matches_distance_url,
)
from run4221.ingestion.page_snapshot import (
    PageFetchError,
    PageSnapshot,
    blocked_page_reason,
    fetch_enriched_page_snapshot,
    fetch_page_snapshot,
)
from run4221.researcher.agent import (
    AgentRunState,
    AssessmentRequest,
    AssessmentRunResult,
    CapturedSnapshotEvidence,
    FrozenContextField,
    ScoutHandoff,
    ScoutRequest,
    ScoutRunResult,
    ScoutVerifiedFact,
)
from run4221.researcher.artifacts import ResearchArtifactStore
from run4221.researcher.policy import (
    registration_window_is_invalid,
    source_domain,
    tracked_race_day,
)
from run4221.researcher.schemas import (
    ArtifactReference,
    AssessmentVerdict,
    DecisionAction,
    EventProfileDraft,
    EventUpdateField,
    EvidenceGap,
    EvidenceRequestPurpose,
    ProposedEventChanges,
    ResearchBudget,
    ResearchCandidate,
    ResearchDecision,
    ResearchRunStatus,
    ResolvedFieldEvidenceSupport,
    RunOutcome,
    RunState,
)

AUDIT_SOURCE_URL = "https://run4221.invalid/researcher"
MAX_REFRESH_CONTINUATIONS = 2
MAX_REFRESH_CAPTURES = 4
MAX_REFRESH_WEB_SEARCHES = 2

_ALTERNATIVE_ENTRY_LINK_TERMS = frozenset(
    {
        "10k",
        "5k",
        "charity",
        "children",
        "extras",
        "handbike",
        "handbiker",
        "inline",
        "inlineskating",
        "jubilee",
        "junior",
        "kid",
        "kids",
        "mini",
        "relay",
        "school",
        "skating",
        "tour",
        "wheelchair",
        "youth",
    }
)

_REFRESH_LINK_TERM_WEIGHTS = {
    EvidenceRequestPurpose.REGISTRATION_STATUS: {
        "registration": 100,
        "register": 90,
        "status": 60,
        "information": 50,
        "info": 50,
        "results": 40,
        "lottery": 40,
        "entry": 35,
        "waitlist": 35,
        "sold": 35,
    },
    EvidenceRequestPurpose.REGISTRATION_TIMING: {
        "registration": 100,
        "register": 90,
        "deadline": 70,
        "dates": 60,
        "date": 60,
        "information": 50,
        "info": 50,
        "lottery": 40,
        "entry": 35,
    },
    EvidenceRequestPurpose.REGISTRATION_URL: {
        "registration": 100,
        "register": 90,
        "signup": 70,
        "application": 60,
        "entry": 50,
        "information": 40,
        "info": 40,
        "lottery": 25,
    },
    EvidenceRequestPurpose.EVENT_DATE: {
        "date": 100,
        "dates": 100,
        "calendar": 90,
        "schedule": 90,
        "information": 50,
        "info": 50,
        "event": 30,
        "race": 30,
    },
    EvidenceRequestPurpose.EVENT_IDENTITY: {
        "information": 70,
        "info": 70,
        "about": 60,
        "event": 50,
        "race": 40,
        "marathon": 30,
    },
    EvidenceRequestPurpose.EVENT_EDITION: {
        "edition": 100,
        "information": 60,
        "info": 60,
        "event": 50,
        "race": 40,
        "marathon": 30,
    },
    EvidenceRequestPurpose.DISTANCE_CATEGORY: {
        "distance": 100,
        "course": 80,
        "marathon": 60,
        "race": 40,
        "information": 30,
        "info": 30,
    },
    EvidenceRequestPurpose.CONFLICT_RESOLUTION: {
        "information": 70,
        "info": 70,
        "results": 60,
        "status": 60,
        "event": 40,
        "race": 40,
        "marathon": 30,
    },
}


class SnapshotFetcher(Protocol):
    def __call__(
        self,
        url: str,
        *,
        allowed_origin: str | None = None,
    ) -> Awaitable[PageSnapshot]: ...


class EnrichedSnapshotFetcher(Protocol):
    def __call__(
        self,
        url: str,
        *,
        max_linked_pages: int,
    ) -> Awaitable[PageSnapshot]: ...


class ResearchAgent(Protocol):
    async def scout(self, request: ScoutRequest) -> ScoutRunResult: ...

    async def assess(self, request: AssessmentRequest) -> AssessmentRunResult: ...


@dataclass(frozen=True)
class ResearchJobResult:
    run_id: str
    status: ResearchRunStatus
    terminal_reference: ArtifactReference
    queue_reference: str | None = None
    conflicting_update_id: int | None = None


@dataclass(frozen=True)
class ProfileJobResult:
    """One profile run's terminal truth: a cited draft or a typed failure."""

    run_id: str
    status: ResearchRunStatus
    terminal_reference: ArtifactReference
    draft: EventProfileDraft | None = None
    # True when the draft came from a page located via web search rather than
    # from the moderator-supplied URL; callers must surface that provenance.
    located: bool = False


class _RefreshLookupStopped(Exception):
    def __init__(self, state: RunState, detail: str) -> None:
        super().__init__(detail)
        self.state = state


class ResearcherService:
    """Deterministic bridge from captured evidence to proposal-only queues."""

    def __init__(
        self,
        *,
        database_url: str,
        artifacts: ResearchArtifactStore,
        agent: ResearchAgent,
        budget: ResearchBudget,
        fetch_snapshot: SnapshotFetcher = fetch_page_snapshot,
        fetch_enriched_snapshot: EnrichedSnapshotFetcher = fetch_enriched_page_snapshot,
        status_only: bool = False,
        persist_queue: bool = True,
        on_run_started: Callable[[str], None] | None = None,
    ) -> None:
        self.database_url = database_url
        self.artifacts = artifacts
        self.agent = agent
        self.budget = budget
        self.fetch_snapshot = fetch_snapshot
        self.fetch_enriched_snapshot = fetch_enriched_snapshot
        self.status_only = status_only
        self.persist_queue = persist_queue
        self.on_run_started = on_run_started

    async def refresh(self, source: ResearchSourceRecord) -> ResearchJobResult:
        """Assess one frozen approved source and, at most, enqueue one proposal."""

        frozen_event = source.event
        frozen_fields = _current_fields(frozen_event)
        run_id = await asyncio.to_thread(
            self.artifacts.create_run,
            job_type="refresh",
            metadata={
                "event_id": frozen_event.id,
                "source_id": source.source_id,
                "source_url": source.url,
                "frozen_fields": frozen_fields,
            },
        )
        self._announce_run(run_id)
        try:
            deadline = asyncio.get_running_loop().time() + self.budget.max_wall_time_seconds_per_job
            async with asyncio.timeout_at(deadline):
                return await self._refresh_started(
                    run_id,
                    source,
                    frozen_event,
                    frozen_fields,
                    deadline,
                )
        except TimeoutError:
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.CAPPED,
                RunOutcome.INCONCLUSIVE,
                "Refresh wall-time budget was exhausted.",
            )
        except ValidationError:
            # Request construction failed (e.g. an oversized context value):
            # fail closed with a terminal artifact instead of leaking the
            # error and leaving the run directory without terminal.json.
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.FAILED,
                RunOutcome.INCONCLUSIVE,
                "Refresh request construction failed schema validation.",
            )

    async def _refresh_started(
        self,
        run_id: str,
        source: ResearchSourceRecord,
        frozen_event: TrackedEvent,
        frozen_fields: dict[str, object],
        deadline: float,
    ) -> ResearchJobResult:
        try:
            captured = await self._capture(run_id, source.url)
        except PageFetchError as error:
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.FAILED,
                RunOutcome.INCONCLUSIVE,
                f"Approved source capture failed ({type(error).__name__}).",
            )
        if reason := blocked_page_reason(captured.snapshot):
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                f"Approved source was unusable: {reason}.",
            )
        if not _same_source_domain(captured.snapshot.final_url, source.url):
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Approved source redirected outside its stored domain.",
            )

        captures = [captured]
        context = _event_context(frozen_event, source.url)
        captured_final_urls = {normalize_url(captured.snapshot.final_url)}
        completed_purposes: set[EvidenceRequestPurpose] = set()
        seen_gaps: set[str] = set()
        successful_captures = 1
        completed_web_searches = 0
        suspect_sources: set[ArtifactReference] = set()
        # An empty set requires clean evidence after a wrong-edition claim. None means
        # a legacy assessment omitted the value, so a later report cannot confirm it.
        pending_changes: dict[EventUpdateField, set[str | None] | None] = {}

        async def extend_evidence(
            evidence_gap: EvidenceGap, *, needs_targeted_search: bool,
            handoff: ScoutHandoff | None = None,
        ) -> None:
            nonlocal successful_captures, completed_web_searches
            normalized_gap = " ".join(evidence_gap.description.casefold().split())
            purpose = evidence_gap.purpose
            if len(completed_purposes) >= MAX_REFRESH_CONTINUATIONS:
                raise _RefreshLookupStopped(
                    RunState.CAPPED,
                    "Refresh continuation budget was exhausted.",
                )
            if normalized_gap in seen_gaps or purpose in completed_purposes:
                raise _RefreshLookupStopped(
                    RunState.SKIPPED,
                    "Assessment repeated a previous evidence gap or purpose.",
                )
            capture_limit = min(
                MAX_REFRESH_CAPTURES,
                self.budget.max_static_pages_per_job,
            )
            if successful_captures >= capture_limit:
                raise _RefreshLookupStopped(
                    RunState.CAPPED,
                    "Refresh page-capture budget was exhausted.",
                )

            seen_gaps.add(normalized_gap)
            linked_candidate_urls = _refresh_link_candidate_urls(
                tuple(captures),
                request=evidence_gap,
                event=frozen_event,
                approved_source_url=source.url,
                captured_final_urls=frozenset(captured_final_urls),
            )
            candidate_urls = linked_candidate_urls
            search_limit = min(MAX_REFRESH_WEB_SEARCHES, self.budget.max_web_searches_per_job)
            if not candidate_urls or (
                needs_targeted_search and completed_web_searches < search_limit
            ):
                if completed_web_searches >= search_limit:
                    raise _RefreshLookupStopped(
                        RunState.CAPPED,
                        "Refresh web-search budget was exhausted.",
                    )
                scout = await self.agent.scout(
                    ScoutRequest(
                        mode="refresh",
                        query=_targeted_refresh_query(
                            frozen_event,
                            source.url,
                            evidence_gap,
                        ),
                        approved_source_url=source.url,
                        context=context,
                        handoff=handoff,
                    )
                )
                await asyncio.to_thread(self._record_scout, run_id, source.url, scout, handoff)
                if scout.state is not AgentRunState.SUCCEEDED:
                    raise _RefreshLookupStopped(
                        _AGENT_TERMINAL_STATES[scout.state],
                        scout.detail or scout.error_code or "Agent returned no usable decision.",
                    )
                if scout.metadata.web_search_calls > 1:
                    raise _RefreshLookupStopped(
                        RunState.CAPPED,
                        "Refresh scout exceeded its one-search provider cap.",
                    )
                completed_web_searches += scout.metadata.web_search_calls
                candidate_urls = _refresh_candidate_urls(
                    scout.candidates,
                    event=frozen_event,
                    approved_source_url=source.url,
                )
                if handoff:
                    reviewed = {normalize_url(url) for url in handoff.reviewed_urls}
                    candidate_urls = tuple(
                        url for url in candidate_urls if normalize_url(url) not in reviewed
                    )
                candidate_urls = candidate_urls or linked_candidate_urls
            if not candidate_urls:
                raise _RefreshLookupStopped(
                    RunState.SKIPPED,
                    "No same-domain qualified search or captured-link candidate URL was found.",
                )

            qualified: CapturedPage | None = None
            rejected_candidates: list[str] = []
            for candidate_url in candidate_urls:
                if successful_captures >= capture_limit:
                    raise _RefreshLookupStopped(
                        RunState.CAPPED,
                        "Refresh page-capture budget was exhausted.",
                    )
                try:
                    followup = await self._capture(
                        run_id,
                        candidate_url,
                        allowed_origin=source.url,
                    )
                except PageFetchError as error:
                    rejected_candidates.append(
                        f"capture failed ({type(error).__name__})"
                    )
                    continue
                successful_captures += 1
                if reason := blocked_page_reason(followup.snapshot):
                    rejected_candidates.append(f"page unusable ({reason})")
                    continue
                if not _same_source_domain(followup.snapshot.final_url, source.url):
                    rejected_candidates.append("cross-domain redirect")
                    continue
                normalized_final_url = normalize_url(followup.snapshot.final_url)
                if normalized_final_url in captured_final_urls:
                    rejected_candidates.append("duplicate final URL")
                    continue
                if _conflicts_with_tracked_event(followup.snapshot, frozen_event):
                    rejected_candidates.append("wrong event or distance/category")
                    continue
                if not _matches_tracked_event_identity(followup.snapshot, frozen_event):
                    rejected_candidates.append("wrong event identity or edition")
                    continue
                qualified = followup
                break
            if qualified is None:
                raise _RefreshLookupStopped(
                    RunState.SKIPPED,
                    (
                        "Targeted search produced no new qualified captured evidence: "
                        + "; ".join(rejected_candidates)[:700]
                    ),
                )

            captures.append(qualified)
            captured_final_urls.add(normalize_url(qualified.snapshot.final_url))
            completed_purposes.add(purpose)

        if self.status_only:
            # First read the organizer page for context. The status assessor owns the final
            # status decision, including when a search yields no additional usable page.
            intake = await self.agent.assess(AssessmentRequest(
                mode="refresh", context=context, evidence=(captured.as_agent_evidence(),),
                reserve_continuation=True,
            ))
            await asyncio.to_thread(self._record_assessment, run_id, source.url, intake)
            gap = EvidenceGap(
                purpose=EvidenceRequestPurpose.REGISTRATION_STATUS,
                description="Is standard public entry available for this edition and distance?",
            )
            handoff_suspects = set(intake.suspect_sources)
            if intake.decision:
                invalid, _ = _edition_limits(intake.decision, frozen_event)
                handoff_suspects.update(invalid)
                rejected = [
                    item for item in intake.decision.applicability
                    if AssessmentVerdict.REJECTED in (
                        item.event_identity, item.event_edition, item.distance_category,
                    )
                ]
                handoff_suspects.update(item.evidence for item in rejected)
                # Identity and distance describe the whole page. A different edition's
                # registration window can coexist with a current entry notice.
                suspect_sources.update(
                    item.evidence for item in rejected
                    if AssessmentVerdict.REJECTED in (item.event_identity, item.distance_category)
                    or EventUpdateField.REGISTRATION_STATUS in item.applicable_fields
                    or EventUpdateField.EVENT_DATE in item.applicable_fields
                )
                observed = intake.decision.proposed_fields
                race_date = (observed.event_date if observed else None) or (
                    intake.withheld_values.get(EventUpdateField.EVENT_DATE)
                )
                if (race_date and frozen_event.event_date
                        and race_date[:4] != frozen_event.event_date[:4]):
                    suspect_sources.update(handoff_suspects)
            else:
                suspect_sources.update(handoff_suspects)
            handoff = self._status_handoff(
                gap, intake, captured, frozen_event, source.url, handoff_suspects,
            )
            try:
                await extend_evidence(gap, needs_targeted_search=True, handoff=handoff)
            except _RefreshLookupStopped as stop:
                await asyncio.to_thread(
                    self.artifacts.write_artifact, run_id, artifact_type="lookup_stop",
                    source_url=source.url, content={"state": stop.state.value, "detail": str(stop)},
                )

        while True:
            assessment = await self.agent.assess(
                AssessmentRequest(
                    mode="refresh",
                    focus="registration_status" if self.status_only else None,
                    reserve_continuation=(
                        not self.status_only and len(captures) == 1
                        and self.budget.max_static_pages_per_job > 1
                    ),
                    context=context,
                    evidence=tuple(item.as_agent_evidence() for item in captures),
                )
            )
            await asyncio.to_thread(self._record_assessment, run_id, source.url, assessment)
            evidence_gap = assessment.gap
            needs_targeted_search = False
            if assessment.state is not AgentRunState.SUCCEEDED:
                # A clipped initial report supplies no facts. Use its reserved search
                # and require a new, qualified capture before the final assessment.
                limit = assessment.metadata.output_token_limit
                if not (
                    not self.status_only and len(captures) == 1
                    and assessment.state in {AgentRunState.INCONCLUSIVE, AgentRunState.CAPPED}
                    and assessment.metadata.failure_reason in {
                        "provider_output_truncated", "call_output_budget_exhausted"
                    }
                    and limit is not None and limit < self.budget.max_output_tokens_per_job
                ):
                    return await self._finish_agent_outcome(run_id, source.url, assessment)
                evidence_gap = EvidenceGap(
                    purpose=EvidenceRequestPurpose.EVENT_EDITION,
                    description="Find the official race edition and its standard entry conditions.",
                )
                needs_targeted_search = True
            elif assessment.decision is not None:
                try:
                    decision = ResearchDecision.model_validate(
                        assessment.decision.model_dump(mode="python")
                    )
                except Exception:
                    return await self._finish_without_queue(
                        run_id,
                        source.url,
                        RunState.SKIPPED,
                        RunOutcome.INCONCLUSIVE,
                        "Terminal decision failed host schema validation.",
                    )
                if (self.status_only and decision.proposed_fields
                        and decision.proposed_fields.changed_fields != {
                            EventUpdateField.REGISTRATION_STATUS,
                        }):
                    return await self._finish_without_queue(
                        run_id, source.url, RunState.SKIPPED, RunOutcome.INCONCLUSIVE,
                        "Status assessment returned a field outside the requested scope.",
                    )
                claimed_sources = {
                    ref for item in decision.field_support for ref in item.evidence
                }
                if decision.action is DecisionAction.NO_CHANGE:
                    claimed_sources.update(decision.evidence)
                invalid_sources, date_only = _edition_limits(decision, frozen_event)
                invalid_sources.update(assessment.suspect_sources)
                if frozen_event.event_date:
                    invalid_sources.update(
                        item.evidence for item in decision.applicability
                        if item.event_edition is AssessmentVerdict.REJECTED
                    )
                suspect_sources.update(invalid_sources)
                needs_edition_evidence = bool(invalid_sources or suspect_sources & claimed_sources)
                reported = {
                    item.field: getattr(decision.proposed_fields, item.field.value)
                    for item in decision.field_support
                }
                qualified = _qualified_capture_references(
                    tuple(captures), frozen_event, anchor_url=source.url
                )
                decision = _retain_refresh_support(
                    decision, suspect_sources, pending_changes, qualified, date_only=date_only
                )
                retained = {item.field for item in decision.field_support}
                for field in retained:
                    pending_changes.pop(field, None)
                for field in assessment.withheld_fields | (reported.keys() - retained):
                    if field in assessment.withheld_values:
                        value = assessment.withheld_values[field]
                        if value == frozen_fields[field]:
                            continue
                    elif field in reported:
                        value = reported[field]
                        if value == frozen_fields[field] and field not in pending_changes:
                            continue
                    else:
                        pending_changes[field] = None
                        continue
                    cited = {
                        item.evidence for item in decision.applicability
                        if field in item.applicable_fields
                    } or {capture.reference for capture in captures}
                    values = pending_changes.setdefault(field, set())
                    # A different edition cannot supply a competing value for this race.
                    # Still require fresh, qualified support before confirming this field.
                    if values is not None and (cited - suspect_sources) & qualified:
                        values.add(value)
                independent_changes = _changed_supported_fields(decision, frozen_fields)
                needs_targeted_search = needs_edition_evidence and not (
                    independent_changes or (retained and not pending_changes)
                )
                if needs_targeted_search:
                    if frozen_event.event_date:
                        evidence_gap = EvidenceGap(
                            purpose=EvidenceRequestPurpose.EVENT_EDITION,
                            description=f"Find the {frozen_event.event_date[:4]} race edition.",
                        )
                    else:
                        evidence_gap = EvidenceGap(
                            purpose=EvidenceRequestPurpose.REGISTRATION_TIMING,
                            description="Find a dated registration window for the tracked race.",
                        )
                elif evidence_gap:
                    if needs_edition_evidence and evidence_gap.purpose in {
                        EvidenceRequestPurpose.EVENT_EDITION,
                        EvidenceRequestPurpose.REGISTRATION_TIMING,
                    }:
                        evidence_gap = None
                    elif not _needs_followup(evidence_gap, decision, frozen_fields):
                        evidence_gap = None
                observed = decision.proposed_fields
                if (
                    evidence_gap is None
                    and len(captures) == 1
                    and observed is not None
                    and observed.changed_fields == {EventUpdateField.EVENT_DATE}
                    and observed.event_date == frozen_event.event_date
                    and observed.event_date is not None
                ):
                    registration = EvidenceGap(
                        purpose=EvidenceRequestPurpose.REGISTRATION_STATUS,
                        description="The overview confirms the date. Check the registration page.",
                    )
                    if _refresh_link_candidate_urls(
                        tuple(captures),
                        request=registration,
                        event=frozen_event,
                        approved_source_url=source.url,
                        captured_final_urls=frozenset(captured_final_urls),
                    ):
                        evidence_gap = registration
                if evidence_gap is None:
                    break
            if not isinstance(evidence_gap, EvidenceGap):
                return await self._finish_without_queue(
                    run_id,
                    source.url,
                    RunState.SKIPPED,
                    RunOutcome.INCONCLUSIVE,
                    "Assessment returned neither verified facts nor a specific evidence gap.",
                )
            try:
                await extend_evidence(evidence_gap, needs_targeted_search=needs_targeted_search)
            except _RefreshLookupStopped as stop:
                return await self._finish_without_queue(
                    run_id, source.url, stop.state, RunOutcome.INCONCLUSIVE, str(stop),
                )

        # An independently verified window can still go to moderation if the optional
        # status lookup exhausts its budget. Reserve time for the single queue admission.
        observed = decision.proposed_fields
        if (
            frozen_event.registration_status == "unknown"
            and observed is not None
            and (observed.registration_open_at or observed.registration_close_at)
            and observed.registration_status in {None, "unknown"}
            and EvidenceRequestPurpose.REGISTRATION_STATUS not in completed_purposes
        ):
            status_gap = EvidenceGap(
                purpose=EvidenceRequestPurpose.REGISTRATION_STATUS,
                description="Find the current status of standard public entry for this edition.",
            )
            try:
                async with asyncio.timeout_at(deadline - 1):
                    await extend_evidence(status_gap, needs_targeted_search=True)
                    status_request = AssessmentRequest(
                        mode="refresh", context=context, focus="registration_status",
                        evidence=tuple(page.as_agent_evidence() for page in captures),
                    )
                    status_result = await self.agent.assess(status_request)
                    await asyncio.to_thread(
                        self._record_assessment, run_id, source.url, status_result,
                    )
                    fresh = status_result.decision
                    if (
                        status_result.state is AgentRunState.SUCCEEDED and fresh is not None
                        and self._valid_cited_references(fresh, captures=tuple(captures))
                    ):
                        decision = _merge_status_evidence(
                            decision, status_result, frozen_event, pending_changes, suspect_sources,
                            _qualified_capture_references(
                                tuple(captures), frozen_event, anchor_url=source.url,
                            ),
                        )
            except (_RefreshLookupStopped, TimeoutError):
                pass

        if decision.action in {DecisionAction.NO_CHANGE, DecisionAction.INCONCLUSIVE}:
            if decision.action is DecisionAction.NO_CHANGE and (
                pending_changes or not await asyncio.to_thread(
                    self._valid_refresh_no_change,
                    decision,
                    captures=tuple(captures),
                    event=frozen_event,
                    anchor_url=source.url,
                )
            ):
                return await self._finish_without_queue(
                    run_id,
                    source.url,
                    RunState.SKIPPED,
                    RunOutcome.INCONCLUSIVE,
                    "No-change decision lacked confirmed applicable current-field evidence.",
                )
            outcome = (
                RunOutcome.NO_CHANGE
                if decision.action is DecisionAction.NO_CHANGE
                else RunOutcome.INCONCLUSIVE
            )
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SUCCEEDED if outcome is RunOutcome.NO_CHANGE else RunState.SKIPPED,
                outcome,
                decision.summary,
            )
        if decision.action is not DecisionAction.PROPOSE_UPDATE:
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Refresh decisions cannot create new-event suggestions.",
            )
        if not await asyncio.to_thread(
            self._valid_cited_references, decision, captures=tuple(captures)
        ):
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Update decision referenced uncaptured or unverifiable evidence.",
            )

        changed_fields = _changed_supported_fields(decision, frozen_fields)
        withheld = None
        for item in decision.field_support:
            field = item.field.value
            if field not in changed_fields or changed_fields[field] is not None:
                continue
            reason = None
            if item.withdrawn_value is not None and item.withdrawn_value != frozen_fields[field]:
                reason = "withdrawn_value_mismatch"
            elif item.field is EventUpdateField.EVENT_DATE and not _supports_date_withdrawal(
                frozen_event, item, tuple(captures)
            ):
                reason = "unconfirmed_date_withdrawal"
            if reason:
                del changed_fields[field]
                withheld = reason
        if withheld:
            if not changed_fields:
                return await self._finish_without_queue(
                    run_id,
                    source.url,
                    RunState.SKIPPED,
                    RunOutcome.INCONCLUSIVE,
                    "The source did not confirm withdrawal of the stored value.",
                    validation_reason=withheld,
                )
            decision = decision.model_copy(
                update={
                    "summary": "The quoted source supports the listed changes. "
                    "A separate withdrawal could not be confirmed."
                }
            )
        if not changed_fields:
            observed = decision.proposed_fields
            confirmed = (
                not pending_changes
                and not decision.conflicts
                and observed is not None
                and any(
                    set(item.evidence).issubset(qualified)
                    and getattr(observed, item.field.value) not in {None, "", "unknown"}
                    and getattr(observed, item.field.value) == frozen_fields[item.field.value]
                    for item in decision.field_support
                )
            )
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SUCCEEDED if confirmed else RunState.SKIPPED,
                RunOutcome.NO_CHANGE if confirmed else RunOutcome.INCONCLUSIVE,
                "No supported tracked-event field changed.",
            )
        if _proposes_stale_event_date(changed_fields, frozen_event):
            # Stale-edition guard: a page proposing a date strictly before the
            # stored event date is evidence about an older edition, never a
            # forward correction.
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Proposed event date is older than the stored event date.",
            )
        prepared_decision, validation_reason = self._validated_refresh_update(
            decision,
            captures=tuple(captures),
            event=frozen_event,
            changed_fields=changed_fields,
            anchor_url=source.url,
        )
        if prepared_decision is None:
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Update decision failed captured support, applicability, or conflict validation.",
                validation_reason=validation_reason,
            )
        if not self.persist_queue:
            if self.status_only:
                await asyncio.to_thread(
                    self.artifacts.write_artifact, run_id, artifact_type="shadow_proposal",
                    source_url=source.url, content=prepared_decision.model_dump(mode="json"),
                )
            return await self._finish_without_queue(
                run_id,
                source.url,
                RunState.SUCCEEDED,
                RunOutcome.INCONCLUSIVE,
                "Shadow mode validated a supported update without writing the queue.",
            )
        committed_status = ResearchRunStatus(
            status=RunState.SUCCEEDED,
            outcome=RunOutcome.PROPOSAL_CREATED,
        )
        prepared = await asyncio.to_thread(
            self.artifacts.prepare_decision,
            run_id,
            source_url=source.url,
            decision=prepared_decision,
            committed_status=committed_status,
            producer_deadline_seconds=self.budget.max_wall_time_seconds_per_job,
        )
        cited_captures = _decision_captures(prepared_decision, tuple(captures))
        evidence_lines = _moderation_evidence(
            decision.summary,
            cited_captures,
            trust_reason=(
                "stored approved event source plus same-domain official captured evidence"
                if len(captures) > 1
                else "stored approved event source"
            ),
            prepared=prepared,
            decision=prepared_decision,
        )
        try:
            admission = await asyncio.to_thread(
                admit_proposed_update,
                ProposedEventUpdateCreate(
                    event_id=frozen_event.id,
                    update_type="registration_window",
                    current_fields={key: frozen_fields[key] for key in changed_fields},
                    proposed_fields=changed_fields,
                    evidence=evidence_lines,
                    confidence=decision.confidence,
                    change_summary=decision.summary,
                ),
                max_pending=self.budget.max_pending_updates,
                database_url=self.database_url,
            )
        except Exception:
            return await self._finish_rejected_admission(
                prepared,
                RunState.FAILED,
                "Proposal admission failed before commit.",
            )
        if admission.outcome != "admitted" or admission.update is None:
            detail = {
                "conflicting_pending": "A conflicting pending proposal already exists.",
                "queue_full": "The researcher proposal queue is full.",
            }[admission.outcome]
            return await self._finish_rejected_admission(
                prepared,
                RunState.CAPPED if admission.outcome == "queue_full" else RunState.SKIPPED,
                detail,
                conflicting_update_id=admission.conflicting_update_id,
            )

        queue_reference = f"proposed_event_update:{admission.update.id}"
        terminal = await asyncio.to_thread(
            self.artifacts.finalize_committed,
            prepared,
            queue_reference=queue_reference,
        )
        return ResearchJobResult(
            run_id,
            committed_status,
            terminal,
            queue_reference=queue_reference,
        )

    async def profile(self, url: str) -> ProfileJobResult:
        """Draft one cited event profile from one enriched capture; never touch queues."""

        run_id = await asyncio.to_thread(
            self.artifacts.create_run,
            job_type="profile",
            metadata={"source_url": url},
        )
        self._announce_run(run_id)
        try:
            async with asyncio.timeout(self.budget.max_wall_time_seconds_per_profile_job):
                return await self._profile_started(run_id, url)
        except TimeoutError:
            return await self._finish_profile(
                run_id,
                url,
                RunState.CAPPED,
                RunOutcome.INCONCLUSIVE,
                "Profile wall-time budget was exhausted.",
            )
        except ValidationError:
            # Request construction failed (e.g. a URL longer than the frozen
            # context allows): fail closed with a terminal artifact instead of
            # leaking the error and leaving the run directory unterminated.
            return await self._finish_profile(
                run_id,
                url,
                RunState.FAILED,
                RunOutcome.INCONCLUSIVE,
                "Profile request construction failed schema validation.",
            )

    async def _profile_started(self, run_id: str, url: str) -> ProfileJobResult:
        # The root fetch plus every enrichment sub-fetch of BOTH captures must
        # stay inside the static-page budget for the whole job.
        locate_reserve = int(self.budget.max_web_searches_per_job > 0)
        first_linked_pages = max(0, self.budget.max_static_pages_per_job - 1 - locate_reserve)
        try:
            captured = await self._capture_enriched(
                run_id,
                url,
                max_linked_pages=first_linked_pages,
            )
        except PageFetchError as error:
            return await self._finish_profile(
                run_id,
                url,
                RunState.FAILED,
                RunOutcome.INCONCLUSIVE,
                f"Profile page capture failed ({type(error).__name__}).",
            )
        if reason := blocked_page_reason(captured.snapshot):
            return await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                f"Profile page was unusable: {reason}.",
            )

        decision, failure = await self._profile_assessment(
            run_id,
            url,
            captured,
            context=(FrozenContextField(name="requested_url", value=url),),
            # The first assessment must leave room for a potential locate
            # scout plus a second assessment (mirrors the refresh reserve).
            reserve_continuation=True,
        )
        if failure is not None:
            return failure
        assert decision is not None
        if decision.page_is_event is not False:
            assert decision.draft is not None
            if not _draft_matches_capture(decision.draft, captured.snapshot):
                return await self._finish_profile(
                    run_id,
                    url,
                    RunState.SKIPPED,
                    RunOutcome.INCONCLUSIVE,
                    "Draft URLs did not match the captured evidence.",
                )
            return await self._finish_profile_draft(run_id, url, decision)

        # The captured page is not the event's own page: run exactly one
        # bounded locating search, capture the official page, assess once more.
        assert decision.draft is not None
        if self.budget.max_web_searches_per_job < 1:
            return await self._finish_profile(
                run_id,
                url,
                RunState.CAPPED,
                RunOutcome.INCONCLUSIVE,
                "Profile locate-search budget was exhausted.",
            )
        pages_left = self.budget.max_static_pages_per_job - captured.snapshot.pages_attempted
        if pages_left < 1:
            return await self._finish_profile(
                run_id,
                url,
                RunState.CAPPED,
                RunOutcome.INCONCLUSIVE,
                "Profile page budget was exhausted before locating the official page.",
            )
        context = _profile_locate_context(url, decision.draft)
        scout = await self.agent.scout(
            ScoutRequest(
                mode="profile",
                query=_locate_profile_query(decision.draft),
                context=context,
            )
        )
        await asyncio.to_thread(self._record_scout, run_id, url, scout)
        if scout.state is not AgentRunState.SUCCEEDED:
            return await self._finish_profile_agent_outcome(run_id, url, scout)
        if scout.metadata.web_search_calls > 1:
            return await self._finish_profile(
                run_id,
                url,
                RunState.CAPPED,
                RunOutcome.INCONCLUSIVE,
                "Profile scout exceeded its one-search provider cap.",
            )
        official_url = _locate_candidate_url(
            scout.candidates,
            captured_urls=frozenset(
                {normalize_url(url), normalize_url(captured.snapshot.final_url)}
            ),
        )
        if official_url is None:
            return await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Locating search produced no new official-page candidate.",
            )
        if not _locate_candidate_corroborated(
            official_url,
            snapshot=captured.snapshot,
            draft=decision.draft,
        ):
            # A located URL is only trusted when the captured evidence can
            # deterministically vouch for it: the first capture links to or
            # mentions its domain, or the domain carries a significant token
            # of the event name. Anything else is never fetched.
            return await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Located page could not be corroborated by the captured evidence.",
            )
        try:
            # The locate capture may only enrich with whatever linked-page
            # allowance the first enriched capture left unspent.
            official = await self._capture_enriched(
                run_id,
                official_url,
                max_linked_pages=pages_left - 1,
            )
        except PageFetchError as error:
            return await self._finish_profile(
                run_id,
                url,
                RunState.FAILED,
                RunOutcome.INCONCLUSIVE,
                f"Official page capture failed ({type(error).__name__}).",
            )
        if reason := blocked_page_reason(official.snapshot):
            return await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                f"Official page was unusable: {reason}.",
            )
        located_decision, failure = await self._profile_assessment(
            run_id,
            url,
            official,
            context=context,
        )
        if failure is not None:
            return failure
        assert located_decision is not None
        if located_decision.page_is_event is False:
            return await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "The located page still was not the event's own page.",
            )
        assert located_decision.draft is not None
        if not _draft_matches_capture(located_decision.draft, official.snapshot):
            return await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Draft URLs did not match the captured evidence.",
            )
        return await self._finish_profile_draft(run_id, url, located_decision, located=True)

    async def _profile_assessment(
        self,
        run_id: str,
        url: str,
        capture: CapturedPage,
        *,
        context: tuple[FrozenContextField, ...],
        reserve_continuation: bool = False,
    ) -> tuple[ResearchDecision | None, ProfileJobResult | None]:
        assessment = await self.agent.assess(
            AssessmentRequest(
                mode="profile",
                context=context,
                evidence=(capture.as_agent_evidence(),),
                reserve_continuation=reserve_continuation,
            )
        )
        await asyncio.to_thread(self._record_assessment, run_id, url, assessment)
        if assessment.state is not AgentRunState.SUCCEEDED or assessment.decision is None:
            return None, await self._finish_profile_agent_outcome(run_id, url, assessment)
        try:
            decision = ResearchDecision.model_validate(
                assessment.decision.model_dump(mode="python")
            )
        except Exception:
            return None, await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Terminal decision failed host schema validation.",
            )
        if decision.action is DecisionAction.INCONCLUSIVE:
            return None, await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                decision.summary,
            )
        if decision.action is not DecisionAction.PROFILE_EVENT or decision.draft is None:
            return None, await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Profile assessments can only profile the captured page.",
            )
        if not await asyncio.to_thread(
            self._valid_cited_references, decision, captures=(capture,)
        ):
            return None, await self._finish_profile(
                run_id,
                url,
                RunState.SKIPPED,
                RunOutcome.INCONCLUSIVE,
                "Profile decision cited uncaptured or unverifiable evidence.",
            )
        return decision, None

    async def _capture_enriched(
        self,
        run_id: str,
        url: str,
        *,
        max_linked_pages: int,
    ) -> CapturedPage:
        try:
            snapshot = await self.fetch_enriched_snapshot(
                url,
                max_linked_pages=max_linked_pages,
            )
        except PageFetchError:
            raise
        except Exception as error:
            raise PageFetchError("Page capture failed.") from error
        reference = await asyncio.to_thread(self.artifacts.write_page_snapshot, run_id, snapshot)
        return CapturedPage(snapshot=snapshot, reference=reference)

    async def _finish_profile(
        self,
        run_id: str,
        source_url: str,
        state: RunState,
        outcome: RunOutcome,
        detail: str,
    ) -> ProfileJobResult:
        status = ResearchRunStatus(status=state, outcome=outcome, detail=detail[:1_000])
        terminal = await asyncio.to_thread(
            self.artifacts.finalize_without_queue,
            run_id,
            source_url=source_url,
            status=status,
        )
        return ProfileJobResult(run_id, status, terminal)

    async def _finish_profile_draft(
        self,
        run_id: str,
        source_url: str,
        decision: ResearchDecision,
        *,
        located: bool = False,
    ) -> ProfileJobResult:
        status = ResearchRunStatus(
            status=RunState.SUCCEEDED,
            outcome=RunOutcome.PROFILE_COMPLETED,
            detail=decision.summary[:1_000],
        )
        terminal = await asyncio.to_thread(
            self.artifacts.finalize_without_queue,
            run_id,
            source_url=source_url,
            status=status,
        )
        return ProfileJobResult(
            run_id,
            status,
            terminal,
            draft=decision.draft,
            located=located,
        )

    async def _finish_profile_agent_outcome(
        self,
        run_id: str,
        source_url: str,
        result: ScoutRunResult | AssessmentRunResult,
    ) -> ProfileJobResult:
        return await self._finish_profile(
            run_id,
            source_url,
            _AGENT_TERMINAL_STATES[result.state],
            RunOutcome.INCONCLUSIVE,
            result.detail or result.error_code or "Agent returned no usable decision.",
        )

    async def _capture(
        self,
        run_id: str,
        url: str,
        *,
        allowed_origin: str | None = None,
    ) -> CapturedPage:
        try:
            snapshot = await self.fetch_snapshot(url, allowed_origin=allowed_origin)
        except PageFetchError:
            raise
        except Exception as error:
            raise PageFetchError("Page capture failed.") from error
        reference = await asyncio.to_thread(self.artifacts.write_page_snapshot, run_id, snapshot)
        return CapturedPage(snapshot=snapshot, reference=reference)

    def _status_handoff(
        self, gap: EvidenceGap, intake: AssessmentRunResult, page: CapturedPage,
        event: TrackedEvent, anchor_url: str, suspect_sources: set[ArtifactReference],
    ) -> ScoutHandoff:
        facts = []
        decision = intake.decision
        if (
            intake.state is AgentRunState.SUCCEEDED and decision and decision.proposed_fields
            and page.reference not in suspect_sources
            and self._valid_cited_references(decision, captures=(page,))
            and page.reference in _qualified_capture_references(
                (page,), event, anchor_url=anchor_url,
            )
        ):
            _, date_only = _edition_limits(decision, event)
            retained = _retain_refresh_support(
                decision, suspect_sources, {},
                frozenset({page.reference}), date_only=date_only,
            )
            for item in retained.field_support:
                value = getattr(retained.proposed_fields, item.field.value)
                if item.field == EventUpdateField.EVENT_DATE and event.event_date != value:
                    continue
                if (item.field != EventUpdateField.REGISTRATION_STATUS and value and item.quote
                        and item.quote in page.snapshot.primary_text):
                    facts.append(ScoutVerifiedFact(
                        field=item.field, value=value, source_url=page.snapshot.final_url,
                        quote=item.quote,
                    ))
        return ScoutHandoff(
            open_question=gap, verified_facts=tuple(facts),
            reviewed_urls=tuple(dict.fromkeys((page.snapshot.source_url, page.snapshot.final_url))),
        )

    def _record_scout(
        self,
        run_id: str,
        source_url: str,
        result: ScoutRunResult,
        handoff: ScoutHandoff | None = None,
    ) -> ArtifactReference:
        return self.artifacts.write_artifact(
            run_id,
            artifact_type="search_summary",
            source_url=source_url,
            content={
                "state": result.state.value,
                "metadata": asdict(result.metadata),
                **({"handoff": handoff.model_dump(mode="json")} if handoff else {}),
                "candidates": [
                    candidate.model_dump(mode="json") for candidate in result.candidates
                ],
                "error_code": result.error_code,
                "detail": result.detail,
            },
        )

    def _announce_run(self, run_id: str) -> None:
        if self.on_run_started is not None:
            self.on_run_started(run_id)

    def _record_assessment(
        self,
        run_id: str,
        source_url: str,
        result: AssessmentRunResult,
    ) -> ArtifactReference:
        return self.artifacts.write_artifact(
            run_id,
            artifact_type="assessment",
            source_url=source_url,
            content={
                "state": result.state.value,
                "metadata": asdict(result.metadata),
                "decision": (
                    result.decision.model_dump(mode="json") if result.decision is not None else None
                ),
                "gap": result.gap.model_dump(mode="json") if result.gap is not None else None,
                "withheld_fields": sorted(field.value for field in result.withheld_fields),
                "withheld_values": dict(sorted(result.withheld_values.items())),
                "suspect_sources": [
                    ref.model_dump(mode="json")
                    for ref in sorted(
                        result.suspect_sources,
                        key=lambda ref: (ref.run_id, ref.artifact_name, ref.content_hash),
                    )
                ],
                "error_code": result.error_code,
                "detail": result.detail,
            },
        )

    def _valid_refresh_no_change(
        self,
        decision: ResearchDecision,
        *,
        captures: tuple[CapturedPage, ...],
        event: TrackedEvent,
        anchor_url: str | None = None,
    ) -> bool:
        if decision.conflicts or not self._valid_cited_references(decision, captures=captures):
            return False
        cited = set(decision.evidence)
        qualified = _qualified_capture_references(captures, event, anchor_url=anchor_url)
        return any(
            item.evidence in cited
            and item.evidence in qualified
            and item.event_identity is AssessmentVerdict.CONFIRMED
            and item.event_edition is AssessmentVerdict.CONFIRMED
            and item.distance_category is AssessmentVerdict.CONFIRMED
            and bool(item.applicable_fields)
            for item in decision.applicability
        )

    def _validated_refresh_update(
        self,
        decision: ResearchDecision,
        *,
        captures: tuple[CapturedPage, ...],
        event: TrackedEvent,
        changed_fields: dict[str, object],
        anchor_url: str | None = None,
    ) -> tuple[ResearchDecision | None, str | None]:
        retained_support = tuple(
            item for item in decision.field_support if item.field.value in changed_fields
        )
        if set(item.field.value for item in retained_support) != set(changed_fields):
            return None, "missing_field_support"
        cited = set(decision.evidence)
        if not cited or any(
            not set(item.evidence).issubset(cited) for item in retained_support
        ):
            return None, "uncited_support"
        qualified = _qualified_capture_references(captures, event, anchor_url=anchor_url)
        if any(not set(item.evidence).issubset(qualified) for item in retained_support):
            return None, "unqualified_support_capture"
        try:
            return ResearchDecision.model_validate(
                {
                    **decision.model_dump(mode="python"),
                    "proposed_fields": _normalized_proposed_changes(changed_fields),
                    "field_support": retained_support,
                }
            ), None
        except Exception:
            return None, "normalized_decision_invalid"

    def _valid_cited_references(
        self,
        decision: ResearchDecision,
        *,
        captures: tuple[CapturedPage, ...],
    ) -> bool:
        captured_references = {item.reference for item in captures}
        referenced = set(decision.evidence)
        referenced.update(item.evidence for item in decision.applicability)
        for support in decision.field_support:
            referenced.update(support.evidence)
        for conflict in decision.conflicts:
            referenced.update(conflict.evidence)
        if not referenced or not referenced.issubset(captured_references):
            return False
        try:
            for reference in referenced:
                self.artifacts.verify_artifact(reference)
        except Exception:
            return False
        return True

    async def _finish_agent_outcome(
        self,
        run_id: str,
        source_url: str,
        result: ScoutRunResult | AssessmentRunResult,
    ) -> ResearchJobResult:
        return await self._finish_without_queue(
            run_id,
            source_url,
            _AGENT_TERMINAL_STATES[result.state],
            RunOutcome.INCONCLUSIVE,
            result.detail or result.error_code or "Agent returned no usable decision.",
        )

    async def _finish_without_queue(
        self,
        run_id: str,
        source_url: str,
        state: RunState,
        outcome: RunOutcome,
        detail: str,
        *,
        validation_reason: str | None = None,
    ) -> ResearchJobResult:
        status = ResearchRunStatus(
            status=state,
            outcome=outcome,
            detail=detail[:1_000],
            validation_reason=validation_reason,
        )
        terminal = await asyncio.to_thread(
            self.artifacts.finalize_without_queue,
            run_id,
            source_url=source_url,
            status=status,
        )
        return ResearchJobResult(run_id, status, terminal)

    async def _finish_rejected_admission(
        self,
        prepared: ArtifactReference,
        state: RunState,
        detail: str,
        *,
        outcome: RunOutcome = RunOutcome.INCONCLUSIVE,
        conflicting_update_id: int | None = None,
    ) -> ResearchJobResult:
        status = ResearchRunStatus(status=state, outcome=outcome, detail=detail)
        terminal = await asyncio.to_thread(
            self.artifacts.finalize_uncommitted, prepared, status=status
        )
        return ResearchJobResult(
            prepared.run_id,
            status,
            terminal,
            conflicting_update_id=conflicting_update_id,
        )


_AGENT_TERMINAL_STATES = {
    AgentRunState.SUCCEEDED: RunState.SKIPPED,
    AgentRunState.FAILED: RunState.FAILED,
    AgentRunState.CAPPED: RunState.CAPPED,
    AgentRunState.INCONCLUSIVE: RunState.SKIPPED,
}


def _locate_profile_query(draft: EventProfileDraft) -> str:
    year = draft.event_date[:4] if draft.event_date else ""
    parts = (f'"{draft.name}"', draft.city, draft.country, year, "official event website")
    return " ".join(part for part in parts if part)[:500]


def _profile_locate_context(
    url: str,
    draft: EventProfileDraft,
) -> tuple[FrozenContextField, ...]:
    values = {
        "requested_url": url,
        "name": draft.name,
        "city": draft.city,
        "country": draft.country,
        "event_date": draft.event_date or "",
        "distances": ", ".join(draft.distances),
    }
    return tuple(FrozenContextField(name=name, value=str(value)) for name, value in values.items())


def _draft_matches_capture(draft: EventProfileDraft, snapshot: PageSnapshot) -> bool:
    """A returned draft must describe the page this run actually captured.

    Mirrors the deleted ``_candidate_matches_capture``: the draft's source URL
    must be the captured page (requested or final URL), and an optional
    official URL must stay on the captured page's domain.
    """

    captured_urls = {
        normalize_url(snapshot.source_url),
        normalize_url(snapshot.final_url),
    }
    if normalize_url(draft.source_url) not in captured_urls:
        return False
    return draft.official_url is None or _same_source_domain(
        draft.official_url,
        snapshot.final_url,
    )


def _supports_date_withdrawal(
    event: TrackedEvent, support: ResolvedFieldEvidenceSupport, captures: tuple[CapturedPage, ...]
) -> bool:
    """Only admit an explicit retraction of this exact scheduled race date."""
    if not event.event_date:
        return False
    try:
        previous = date.fromisoformat(event.event_date)
    except ValueError:
        return False
    month = previous.strftime("%B")
    day, year = previous.day, previous.year
    named_date = rf"(?:{previous.isoformat()}|{day} {month} {year}|{month} {day},? {year})"
    # Conservative admission for destructive edits. Other wording needs manual review.
    race_date = r"(?:the |our )?(?:previously (?:confirmed |announced )?)?(?:race|event) date"
    retraction = re.compile(
        rf"(?:we (?:have )?|the organi[sz]er (?:has )?)"
        rf"(?:withdrawn|withdrew|retracted) {race_date} (?:of |on )?{named_date}"
        rf"|{race_date} (?:of |on )?{named_date} (?:has been|is) (?:withdrawn|retracted)",
        re.IGNORECASE,
    )
    # A retraction can also announce a new date. Require an undated current schedule.
    unscheduled = re.compile(
        r"no (?:new|replacement) (?:race |event )?date (?:is confirmed|has been (?:set|announced))"
        r"|(?:the |a )?(?:new|replacement) (?:race |event )?date (?:is|has) yet to be announced",
        re.IGNORECASE,
    )
    for capture in captures:
        if capture.reference not in support.evidence:
            continue
        primary = capture.snapshot.primary_text
        for heading in (capture.snapshot.title, f"{event.name} {year}", event.name):
            if heading and primary.startswith(heading + " "):
                primary = primary[len(heading) :].lstrip()
                break
        statements = [
            sentence.rstrip(".").strip() for sentence in re.split(r"(?<=[.!?])\s+", primary)
        ]
        if len(statements) < 2 or not unscheduled.fullmatch(statements[-1]):
            continue
        if support.quote and statements[-1] not in support.quote:
            continue
        # A redundant confirmation of the withdrawal can separate the two sentences.
        # Any other intervening or later statement could change the schedule.
        before_unscheduled = statements[:-1]
        if before_unscheduled[-1].casefold() == "that date is no longer valid":
            before_unscheduled.pop()
        if before_unscheduled and retraction.fullmatch(before_unscheduled[-1]) and (
            support.quote is None or before_unscheduled[-1] in support.quote
        ):
            return True
    return False


def _proposes_stale_event_date(
    changed_fields: dict[str, object],
    event: TrackedEvent,
) -> bool:
    proposed = changed_fields.get("event_date")
    return (
        isinstance(proposed, str)
        and event.event_date is not None
        and proposed < event.event_date
    )


def _locate_candidate_url(
    candidates: tuple[ResearchCandidate, ...],
    *,
    captured_urls: frozenset[str],
) -> str | None:
    for candidate in candidates:
        if normalize_url(candidate.source_url) in captured_urls:
            continue
        return candidate.source_url
    return None


def _locate_candidate_corroborated(
    candidate_url: str,
    *,
    snapshot: PageSnapshot,
    draft: EventProfileDraft | None,
) -> bool:
    """The captured evidence must vouch for a located candidate URL.

    Either the FIRST capture already points at the candidate's domain (via a
    link or a mention in its normalized text), or the domain shares at least
    one significant event-name token with the profile draft (generic terms
    like marathon/run/race never corroborate).
    """

    domain = _safe_source_domain(candidate_url)
    if domain is None:
        return False
    if any(_safe_source_domain(link.url) == domain for link in snapshot.links):
        return True
    if domain in snapshot.normalized_text.casefold():
        return True
    if draft is None:
        return False
    name_tokens = event_identity_tokens("", draft.name) - _GENERIC_EVENT_IDENTITY_TERMS
    domain_labels = frozenset(re.findall(r"[^\W_]+", domain))
    return bool(name_tokens & domain_labels)


def _safe_source_domain(url: str) -> str | None:
    try:
        return source_domain(url)
    except ValueError:
        return None


@dataclass(frozen=True)
class CapturedPage:
    snapshot: PageSnapshot
    reference: ArtifactReference

    def as_agent_evidence(self) -> CapturedSnapshotEvidence:
        return CapturedSnapshotEvidence(
            reference=self.reference,
            final_url=self.snapshot.final_url,
            title=self.snapshot.title,
            fetched_at=self.snapshot.fetched_at,
            normalized_text=self.snapshot.normalized_text,
            primary_text=self.snapshot.primary_text,
            chrome_text=self.snapshot.chrome_text,
            text_hash=self.snapshot.text_hash,
        )


def _current_fields(event: TrackedEvent) -> dict[str, object]:
    return {
        "registration_status": event.registration_status,
        "registration_open_at": event.registration_open_at,
        "registration_open_precision": event.registration_open_precision,
        "registration_close_at": event.registration_close_at,
        "registration_url": event.registration_url,
        "event_date": event.event_date,
    }


def _event_context(event: TrackedEvent, approved_source_url: str) -> tuple[FrozenContextField, ...]:
    values = {
        "event_id": event.id,
        "name": event.name,
        "city": event.city,
        "country": event.country,
        "timezone": event.timezone,
        "distances": ", ".join(event.distances),
        "event_date": event.event_date or "",
        "registration_status": event.registration_status,
        "registration_open_at": event.registration_open_at or "",
        "registration_open_precision": event.registration_open_precision,
        "registration_close_at": event.registration_close_at or "",
        "registration_url": event.registration_url or "",
        "official_url": event.official_url,
        "approved_source_url": approved_source_url,
    }
    return tuple(FrozenContextField(name=name, value=str(value)) for name, value in values.items())


def _edition_limits(
    decision: ResearchDecision, event: TrackedEvent
) -> tuple[set[ArtifactReference], bool]:
    """Find wrong-edition captures and windows that depend on an unapproved race date."""
    observed = decision.proposed_fields
    if observed is None:
        return set(), False
    race_day = tracked_race_day(event.event_date, observed.event_date)
    sources: set[ArtifactReference] = set()
    date_only = False
    for support in decision.field_support:
        if support.field is EventUpdateField.EVENT_DATE:
            if event.event_date and observed.event_date and (
                event.event_date[:4] != observed.event_date[:4]
            ):
                sources.update(support.evidence)
            continue
        if support.field not in {
            EventUpdateField.REGISTRATION_OPEN_AT, EventUpdateField.REGISTRATION_CLOSE_AT
        }:
            continue
        value = getattr(observed, support.field.value)
        if value and registration_window_is_invalid(value, race_day, event.timezone):
            sources.update(support.evidence)
        elif value and event.event_date and race_day != event.event_date:
            if registration_window_is_invalid(value, event.event_date, event.timezone):
                date_only = True
    return sources, date_only


def _retain_refresh_support(
    decision: ResearchDecision,
    suspect_sources: set[ArtifactReference],
    pending_changes: dict[EventUpdateField, set[str | None] | None],
    qualified: frozenset[ArtifactReference],
    *,
    date_only: bool,
) -> ResearchDecision:
    """Keep only independently supported fields and their actual citations."""
    observed = decision.proposed_fields
    if observed is None or not (suspect_sources or pending_changes or date_only):
        return decision
    support = []
    for item in decision.field_support:
        if date_only and item.field is not EventUpdateField.EVENT_DATE:
            continue
        refs = tuple(ref for ref in item.evidence if ref not in suspect_sources)
        if item.field in pending_changes:
            value = getattr(observed, item.field.value)
            previous = pending_changes[item.field]
            if previous is None or previous - {value}:
                continue
            refs = tuple(ref for ref in refs if ref in qualified)
        if refs:
            support.append(item.model_copy(update={"evidence": refs}))
    if tuple(support) == decision.field_support:
        return decision
    fields = {item.field: getattr(observed, item.field.value) for item in support}
    if EventUpdateField.REGISTRATION_OPEN_AT not in fields:
        fields.pop(EventUpdateField.REGISTRATION_OPEN_PRECISION, None)
        support = [item for item in support if item.field in fields]
    return decision.model_copy(update={
        "action": DecisionAction.PROPOSE_UPDATE if support else DecisionAction.INCONCLUSIVE,
        "summary": (
            "The cited evidence supports the listed changes."
            if support else "No reported change has independent supporting evidence."
        ),
        "proposed_fields": _normalized_proposed_changes(fields) if support else None,
        "field_support": tuple(support),
        "evidence": list(dict.fromkeys(ref for item in support for ref in item.evidence)),
    })


def _merge_status_evidence(
    window: ResearchDecision,
    assessment: AssessmentRunResult,
    event: TrackedEvent,
    pending: dict[EventUpdateField, set[str | None] | None],
    suspect_sources: set[ArtifactReference],
    qualified: frozenset[ArtifactReference],
) -> ResearchDecision:
    """Keep earlier facts and their citations unless reassessment disputes them."""
    latest = assessment.decision
    if latest is None:
        return window
    invalid, date_only = _edition_limits(latest, event)
    invalid.update(suspect_sources | assessment.suspect_sources)
    invalid.update(ref for ref in latest.evidence if ref not in qualified)
    invalid.update(
        item.evidence for item in latest.applicability
        if AssessmentVerdict.REJECTED in (
            item.event_identity, item.event_edition, item.distance_category,
        )
    )
    window = _retain_refresh_support(window, invalid, {}, qualified, date_only=False)
    latest = _retain_refresh_support(latest, invalid, pending, qualified, date_only=date_only)
    conflicts = tuple(
        conflict for conflict in (*window.conflicts, *latest.conflicts)
        if set(conflict.evidence).issubset(qualified - invalid)
    )
    disputed = {conflict.field for conflict in conflicts}
    fields = {}
    if window.proposed_fields:
        fields = window.proposed_fields.model_dump(include=window.proposed_fields.changed_fields)
    if latest.proposed_fields:
        for item in latest.field_support:
            if item.field in fields and fields[item.field] != getattr(
                latest.proposed_fields, item.field.value
            ):
                disputed.add(item.field)
    if EventUpdateField.REGISTRATION_OPEN_AT in disputed:
        disputed.add(EventUpdateField.REGISTRATION_OPEN_PRECISION)

    status = EventUpdateField.REGISTRATION_STATUS
    support = [item for item in window.field_support if item.field not in disputed | {status}]
    if (
        status not in disputed and latest.proposed_fields
        and latest.proposed_fields.registration_status not in {None, "unknown"}
    ):
        support.extend(item for item in latest.field_support if item.field == status)
        fields[status] = latest.proposed_fields.registration_status
    if not support or None in disputed:
        return ResearchDecision(
            action=DecisionAction.INCONCLUSIVE, summary="No verified registration change remains.",
        )
    if support == list(window.field_support) and not conflicts:
        return window

    # Field supports already passed the per-assessment applicability gate. Combine
    # their field lists when both rounds cite the same immutable page.
    applicable = {}
    for item in (*window.applicability, *latest.applicability):
        applicable.setdefault(item.evidence, item)
        cited = tuple(fact.field for fact in support if item.evidence in fact.evidence)
        if cited and all(verdict is AssessmentVerdict.CONFIRMED for verdict in (
            item.event_identity, item.event_edition, item.distance_category,
        )):
            applicable[item.evidence] = item.model_copy(update={"applicable_fields": cited})
    proposed = {item.field: fields[item.field] for item in support}
    return window.model_copy(update={
        "action": DecisionAction.PROPOSE_UPDATE,
        "proposed_fields": _normalized_proposed_changes(proposed),
        "field_support": tuple(support),
        "applicability": tuple(applicable.values()),
        "conflicts": conflicts,
        "evidence": list(dict.fromkeys(ref for item in support for ref in item.evidence)),
        "confidence": min(window.confidence, latest.confidence),
        "summary": "The captured sources support the listed registration changes.",
    })


def _needs_followup(
    gap: EvidenceGap, decision: ResearchDecision, current_fields: dict[str, object]
) -> bool:
    observed = decision.proposed_fields
    if observed is None or gap.purpose in {
        EvidenceRequestPurpose.EVENT_IDENTITY,
        EvidenceRequestPurpose.EVENT_EDITION,
        EvidenceRequestPurpose.DISTANCE_CATEGORY,
    }:
        return True

    changed = _changed_supported_fields(decision, current_fields)
    if gap.purpose is EvidenceRequestPurpose.CONFLICT_RESOLUTION:
        # A scoped conflict already passed the schema's disjoint-field check.
        return not changed or not decision.conflicts
    if (
        gap.purpose is EvidenceRequestPurpose.REGISTRATION_URL
        and observed.registration_status in {"closed", "sold_out"}
        and "registration_url" not in changed
    ):
        return False
    if gap.purpose is EvidenceRequestPurpose.REGISTRATION_TIMING:
        return not changed or bool(
            changed.keys()
            & {"registration_open_at", "registration_open_precision", "registration_close_at"}
        )
    return not changed or gap.purpose.value in changed


def _targeted_refresh_query(
    event: TrackedEvent,
    approved_source_url: str,
    request: EvidenceGap,
) -> str:
    year = event.event_date[:4] if event.event_date else "current"
    distances = " ".join(event.distances).replace("_", " ")
    gap = " ".join(request.description.split())[:300]
    query = (
        f'site:{source_domain(approved_source_url)} "{event.name}" {year} {distances} '
        f"{request.purpose.value} {gap}"
    )
    return query[:500]


def _refresh_candidate_urls(
    candidates: tuple[ResearchCandidate, ...],
    *,
    event: TrackedEvent,
    approved_source_url: str,
) -> tuple[str, ...]:
    approved = normalize_url(approved_source_url)
    selected: list[str] = []
    selected_normalized: set[str] = {approved}
    for candidate in candidates:
        if not _same_source_domain(candidate.source_url, approved_source_url):
            continue
        # A scout date selects an edition for capture. Only captured evidence can
        # establish or correct the day within that edition.
        if (
            event.event_date is not None
            and candidate.event_date is not None
            and candidate.event_date[:4] != event.event_date[:4]
        ):
            continue
        if conflicts_with_event_identity(
            candidate.source_url,
            "",
            event.distances,
        ):
            continue
        if event_identity_tokens(candidate.source_url, "") & _ALTERNATIVE_ENTRY_LINK_TERMS:
            continue
        normalized = normalize_url(candidate.source_url)
        if normalized in selected_normalized:
            continue
        selected.append(candidate.source_url)
        selected_normalized.add(normalized)
    return tuple(selected)


def _refresh_link_candidate_urls(
    captures: tuple[CapturedPage, ...],
    *,
    request: EvidenceGap,
    event: TrackedEvent,
    approved_source_url: str,
    captured_final_urls: frozenset[str],
) -> tuple[str, ...]:
    weights = _REFRESH_LINK_TERM_WEIGHTS[request.purpose]
    ranked: list[tuple[int, int, str]] = []
    seen = set(captured_final_urls)
    order = 0
    for capture in captures:
        for link in capture.snapshot.links:
            order += 1
            if not _same_source_domain(link.url, approved_source_url):
                continue
            normalized = normalize_url(link.url)
            if normalized in seen:
                continue
            tokens = event_identity_tokens(link.url, link.text)
            if tokens & _ALTERNATIVE_ENTRY_LINK_TERMS:
                continue
            if conflicts_with_event_identity(link.url, link.text, event.distances):
                continue
            if request.purpose is EvidenceRequestPurpose.EVENT_EDITION and event.event_date:
                # A generic link from the wrong edition cannot resolve a year mismatch.
                # With no link naming the requested year, use the targeted scout.
                if event.event_date[:4] not in tokens:
                    continue
                score = 100
            else:
                score = sum(weight for term, weight in weights.items() if term in tokens)
            if score <= 0:
                continue
            path = urlparse(link.url).path.casefold()
            if "/registration/" in path or "/register/" in path:
                score += 30
            ranked.append((-score, order, link.url))
            seen.add(normalized)
    ranked.sort()
    return tuple(url for _, _, url in ranked)


def _same_source_domain(candidate_url: str, approved_source_url: str) -> bool:
    return source_domain(candidate_url) == source_domain(approved_source_url)


_GENERIC_EVENT_IDENTITY_TERMS = frozenset(
    {
        "event",
        "events",
        "lauf",
        "marathon",
        "race",
        "registration",
        "run",
        "running",
    }
)


def _matches_tracked_event_identity(
    snapshot: PageSnapshot,
    event: TrackedEvent,
    *,
    trusted_identity: bool = False,
) -> bool:
    searchable = f"{snapshot.title or ''} {_snapshot_primary_text(snapshot)[:2_000]}"
    captured_tokens = event_identity_tokens(snapshot.final_url, searchable)
    expected_tokens = event_identity_tokens("", event.name) - _GENERIC_EVENT_IDENTITY_TERMS
    event_year = event.event_date[:4] if event.event_date else None
    explicit_identity_years = _explicit_identity_years(snapshot)
    if (
        event_year is not None
        and explicit_identity_years
        and event_year not in explicit_identity_years
        # A stale <title> year alone must not condemn a page whose body
        # already talks about the stored edition's year.
        and event_year not in re.findall(r"\b20\d{2}\b", snapshot.normalized_text)
    ):
        return False
    if trusted_identity:
        return True
    if expected_tokens:
        required_name_tokens = min(2, len(expected_tokens))
        return len(expected_tokens & captured_tokens) >= required_name_tokens

    captured_years = frozenset(re.findall(r"\b20\d{2}\b", searchable))
    return event_year is not None and event_year in captured_years


def _conflicts_with_tracked_event(snapshot: PageSnapshot, event: TrackedEvent) -> bool:
    # The assessor checks the meaning of the cited passage. Only page identity
    # labels can independently disqualify an entire captured page.
    url = snapshot.final_url
    labels = f"{snapshot.title or ''} {snapshot.heading or ''}"
    if event_identity_tokens(url, "") & _ALTERNATIVE_ENTRY_LINK_TERMS:
        return True
    if conflicts_with_event_identity(url, labels, event.distances):
        return True
    # A generic H1 gives no distance. A title can name the organizer, so
    # corroborate its distance independently with the URL.
    declared = {
        distance for distance in DISTANCE_LABELS
        if matches_distance_url("", snapshot.heading or "", (distance,))
    } or {
        distance for distance in DISTANCE_LABELS
        if matches_distance_url("", snapshot.title or "", (distance,))
        and matches_distance_url(url, "", (distance,))
    }
    return bool(event.distances and declared and declared.isdisjoint(event.distances))


def _snapshot_primary_text(snapshot: PageSnapshot) -> str:
    return snapshot.primary_text or snapshot.normalized_text


def _qualified_capture_references(
    captures: tuple[CapturedPage, ...],
    event: TrackedEvent,
    *,
    anchor_url: str | None = None,
) -> frozenset[ArtifactReference]:
    # The moderator vouched that the stored approved source belongs to this
    # event, so the anchor capture skips the name-token guess (a localized
    # page, e.g. "Genève" vs "Geneva", must not disqualify it). The edition
    # year and distance-conflict checks still apply to every capture.
    return frozenset(
        capture.reference
        for capture in captures
        if not _conflicts_with_tracked_event(capture.snapshot, event)
        and _matches_tracked_event_identity(
            capture.snapshot,
            event,
            trusted_identity=_is_anchor_capture(capture, anchor_url),
        )
    )


def _is_anchor_capture(capture: CapturedPage, anchor_url: str | None) -> bool:
    if not anchor_url:
        return False
    normalized = normalize_url(anchor_url)
    return normalized in {
        normalize_url(capture.snapshot.source_url),
        normalize_url(capture.snapshot.final_url),
    }


def _explicit_identity_years(snapshot: PageSnapshot) -> frozenset[str]:
    years = re.findall(r"\b20\d{2}\b", f"{snapshot.final_url} {snapshot.title or ''}")
    primary_text = _snapshot_primary_text(snapshot)[:2_000]
    for pattern in (
        r"\b(20\d{2})\s+(?:edition|event|race)\b",
        r"\b(?:edition|event|race)\s+(?:of\s+)?(20\d{2})\b",
    ):
        years.extend(re.findall(pattern, primary_text, flags=re.IGNORECASE))
    return frozenset(years)


def _changed_supported_fields(
    decision: ResearchDecision,
    current_fields: dict[str, object],
) -> dict[str, object]:
    if decision.proposed_fields is None:
        return {}
    proposed = decision.proposed_fields.model_dump(
        mode="json",
        exclude={"clear_fields"},
        exclude_none=True,
    )
    proposed.update({field: None for field in decision.proposed_fields.clear_fields})
    return {
        field.value: proposed[field.value]
        for field in EventUpdateField
        if field in decision.proposed_fields.changed_fields
        and (proposed[field.value] is None or proposed[field.value] not in {"", "unknown"})
        and proposed[field.value] != current_fields[field.value]
    }


def _normalized_proposed_changes(
    changed_fields: dict[str, object],
) -> ProposedEventChanges:
    return ProposedEventChanges.model_validate(
        {
            **{field: value for field, value in changed_fields.items() if value is not None},
            "clear_fields": tuple(
                field for field, value in changed_fields.items() if value is None
            ),
        }
    )


def _decision_captures(
    decision: ResearchDecision,
    captures: tuple[CapturedPage, ...],
) -> tuple[CapturedPage, ...]:
    referenced = set(decision.evidence)
    for support in decision.field_support:
        referenced.update(support.evidence)
    for conflict in decision.conflicts:
        referenced.update(conflict.evidence)
    return tuple(capture for capture in captures if capture.reference in referenced)


def _moderation_evidence(
    summary: str,
    captures: tuple[CapturedPage, ...],
    *,
    trust_reason: str,
    prepared: ArtifactReference,
    decision: ResearchDecision | None = None,
) -> tuple[str, ...]:
    lines = [
        f"Researcher worker: {_single_line(summary, 500)}",
        f"Source check: {_single_line(trust_reason, 120)}.",
        decision_queue_marker(prepared),
    ]
    lines.extend(
        "researcher-evidence:v1 "
        f"run={capture.reference.run_id} artifact={capture.reference.artifact_name} "
        f"sha256={capture.reference.content_hash[:12]} "
        f"source={capture.snapshot.final_url} "
        f"captured_at={capture.snapshot.fetched_at.isoformat()}"
        for capture in captures
    )
    if decision is not None:
        lines.extend(_field_support_evidence_lines(decision))
        lines.extend(_conflict_evidence_lines(decision))
    return tuple(lines)


def _field_support_evidence_lines(decision: ResearchDecision) -> tuple[str, ...]:
    return tuple(
        "Researcher field support: "
        f"{support.field.value} <- "
        + ", ".join(
            f"{reference.artifact_name}#{reference.content_hash[:12]}"
            for reference in support.evidence
        )
        + (f" | {_single_line(support.quote, 500)}" if support.quote else "")
        for support in decision.field_support
    )


def _conflict_evidence_lines(decision: ResearchDecision) -> tuple[str, ...]:
    return tuple(
        "Researcher conflict: "
        f"{conflict.field.value if conflict.field is not None else 'general'} <- "
        + ", ".join(
            f"{reference.artifact_name}#{reference.content_hash[:12]}"
            for reference in conflict.evidence
        )
        + f" | {_single_line(conflict.summary, 300)}"
        + "".join(f" | {_single_line(quote, 180)}" for quote in conflict.quotes or ())
        for conflict in decision.conflicts
    )


def _single_line(value: str, max_length: int) -> str:
    return " ".join(value.split())[:max_length]


def decision_queue_marker(prepared: ArtifactReference) -> str:
    return (
        RESEARCH_DECISION_MARKER_PREFIX
        + f"run={prepared.run_id} artifact={prepared.artifact_name} "
        f"sha256={prepared.content_hash}"
    )
