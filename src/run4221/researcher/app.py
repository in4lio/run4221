from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
from collections.abc import Awaitable, Callable
from contextlib import suppress
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Protocol

from run4221.db.prompts import PromptVersionRecord
from run4221.db.research import (
    ResearchSourceRecord,
    find_research_queue_reference,
    get_refresh_source,
)
from run4221.db.research_schedule import claim_scheduled_check
from run4221.db.session import require_initialized_database
from run4221.researcher.artifacts import (
    QueueResolution,
    ReconciliationResult,
    ResearchArtifactStore,
)
from run4221.researcher.config import ResearcherSettings, load_researcher_prompt
from run4221.researcher.engine import ResearchEngine, SourceNotFoundError, build_engine
from run4221.researcher.health import HealthStore, check_researcher_health
from run4221.researcher.lock import ProcessLock
from run4221.researcher.schemas import ResearchBudget, ResearchRunStatus, RunOutcome, RunState
from run4221.researcher.service import (
    ResearcherService,
    ResearchJobResult,
    decision_queue_marker,
)

LOGGER = logging.getLogger(__name__)
CALENDAR_POLL_SECONDS = 60


@dataclass(frozen=True)
class CheckedConfig:
    prompt: PromptVersionRecord
    model: str
    budget: ResearchBudget


@dataclass(frozen=True)
class JobExecution:
    result: ResearchJobResult
    failed: bool


@dataclass(frozen=True)
class CycleResult:
    attempted: int = 0
    failed: int = 0


class ServiceFactory(Protocol):
    def __call__(
        self,
        shadow: bool,
        on_run_started: Callable[[str], None],
    ) -> ResearcherService: ...


def check_config(settings: ResearcherSettings) -> CheckedConfig:
    """Validate startup dependencies without constructing an agent or calling OpenAI."""

    require_initialized_database(settings.database_url)
    prompt = load_researcher_prompt(settings)
    return CheckedConfig(
        prompt=prompt,
        model=settings.model,
        budget=settings.budget,
    )


class ResearcherWorker:
    def __init__(
        self,
        settings: ResearcherSettings,
        *,
        service_factory: ServiceFactory | None = None,
        health: HealthStore | None = None,
        now: Callable[[], datetime] | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self.settings = settings
        self.health = health or HealthStore(settings.health_path)
        self.now = now or (lambda: datetime.now(UTC))
        self.sleep = sleep
        self.service_factory = service_factory or self._default_service_factory
        self._engine: ResearchEngine | None = None
        self._store: ResearchArtifactStore | None = None

    def initialize_health(self) -> None:
        self.health.initialize(enabled=self.settings.schedule_enabled)

    def _artifact_store(self) -> ResearchArtifactStore:
        # One store per worker: its terminal-run cache is what lets later
        # reconcile cycles skip directories that already reached a terminal.
        if self._store is None:
            self._store = ResearchArtifactStore(self.settings.artifact_dir)
        return self._store

    def reconcile_prepared(self) -> tuple[ReconciliationResult, ...]:
        """Finish interrupted queue lifecycles before accepting new work."""

        store = self._artifact_store()

        def resolve(prepared):
            try:
                queue_reference = find_research_queue_reference(
                    prepared.decision.action.value,
                    decision_marker=decision_queue_marker(prepared.reference),
                    database_url=self.settings.database_url,
                )
            except Exception as error:
                return QueueResolution.inconclusive(
                    f"Queue lookup failed with {type(error).__name__}."
                )
            if queue_reference is None:
                return QueueResolution.absent()
            return QueueResolution.committed(queue_reference)

        return store.reconcile_prepared(resolve)

    async def run_event(self, event_id: str, *, shadow: bool = False) -> JobExecution:
        # One-shot runs resolve the source with the same preference the
        # engine applies: the registration page outranks the official site.
        source = await asyncio.to_thread(
            get_refresh_source,
            event_id,
            database_url=self.settings.database_url,
        )
        if source is None:
            raise SourceNotFoundError(f"No active research source for event: {event_id}")
        return await self._execute_refresh(source, shadow=shadow)

    async def run_cycle(self, *, shadow: bool = False) -> CycleResult:
        # Finish any interrupted queue lifecycle before starting new work, on
        # every cycle rather than once per process.
        await asyncio.to_thread(self.reconcile_prepared)
        await asyncio.to_thread(self.prune_expired_runs)
        self.health.set_idle(enabled=self.settings.schedule_enabled)
        if not self.settings.schedule_enabled:
            return CycleResult()

        return await self._run_scheduled(include_regular=True, shadow=shadow)

    async def _run_scheduled(self, *, include_regular: bool, shadow: bool) -> CycleResult:
        attempted = failed = 0
        for _ in range(self.settings.max_events_per_cycle):
            check = await asyncio.to_thread(
                claim_scheduled_check,
                now=self.now(),
                daily_limit=self.settings.max_checks_per_day,
                include_regular=include_regular,
                event_public_id=self.settings.schedule_event_id,
                database_url=self.settings.database_url,
            )
            if check is None:
                break
            LOGGER.info(
                "Scheduled check event=%s reason=%s due=%s",
                check.source.event.public_id, check.reason, check.due_at,
            )
            execution = await self._execute_refresh(check.source, shadow=shadow)
            attempted += 1
            failed += int(execution.failed)

        return CycleResult(attempted=attempted, failed=failed)

    def prune_expired_runs(self) -> int:
        """Delete terminal run directories older than the retention window."""

        retention_days = self.settings.run_retention_days
        if retention_days < 1:
            return 0
        pruned = self._artifact_store().prune_terminal_runs(
            older_than=self.now() - timedelta(days=retention_days)
        )
        if pruned:
            LOGGER.info("Pruned %d expired research run directories.", pruned)
        return pruned

    async def run_loop(self, *, shadow: bool = False, max_cycles: int | None = None) -> None:
        cycles = 0
        next_regular = self.now()
        while max_cycles is None or cycles < max_cycles:
            now = self.now()
            try:
                if now >= next_regular:
                    next_regular = now + timedelta(seconds=self.settings.interval_seconds)
                    await self.run_cycle(shadow=shadow)
                elif self.settings.schedule_enabled:
                    # Check for approved date changes without repeating artifact maintenance.
                    await self._run_scheduled(include_regular=False, shadow=shadow)
            except Exception:
                LOGGER.exception("Researcher cycle failed; continuing after the interval.")
            cycles += 1
            if max_cycles is not None and cycles >= max_cycles:
                return
            delay = max(0, (next_regular - self.now()).total_seconds())
            if self.settings.schedule_enabled:
                delay = min(delay, CALENDAR_POLL_SECONDS)
            await self.sleep(delay)

    async def _execute_refresh(
        self,
        source: ResearchSourceRecord,
        *,
        shadow: bool,
    ) -> JobExecution:
        return await self._execute_job(
            label=f"refresh:{source.event.id}",
            source_url=source.url,
            shadow=shadow,
            invoke=lambda service: service.refresh(source),
        )

    async def _execute_job(
        self,
        *,
        label: str,
        source_url: str,
        shadow: bool,
        invoke: Callable[[ResearcherService], Awaitable[ResearchJobResult]],
    ) -> JobExecution:
        self.health.start_job()
        announced_run_id: str | None = None

        def on_run_started(run_id: str) -> None:
            nonlocal announced_run_id
            announced_run_id = run_id
            self.health.progress(run_id)

        service = self.service_factory(shadow, on_run_started)
        pulse = asyncio.create_task(self._pulse_health())
        try:
            result = await invoke(service)
        except Exception as error:
            LOGGER.exception("Researcher job failed: %s", label)
            result = await asyncio.to_thread(
                self._audit_failure,
                service,
                announced_run_id=announced_run_id,
                source_url=source_url,
                error=error,
            )
        finally:
            pulse.cancel()
            with suppress(asyncio.CancelledError):
                await pulse

        failed = result.status.status is RunState.FAILED
        self.health.finish_job(
            f"{result.status.status.value}:{result.status.outcome.value}",
            failed=failed,
        )
        return JobExecution(result=result, failed=failed)

    async def _pulse_health(self) -> None:
        interval = max(10, self.settings.health_stale_after_seconds // 3)
        while True:
            await asyncio.sleep(interval)
            self.health.progress()

    def _audit_failure(
        self,
        service: ResearcherService,
        *,
        announced_run_id: str | None,
        source_url: str,
        error: Exception,
    ) -> ResearchJobResult:
        status = ResearchRunStatus(
            status=RunState.FAILED,
            outcome=RunOutcome.INCONCLUSIVE,
            detail=f"Worker job failed ({type(error).__name__}).",
        )
        if announced_run_id is not None:
            try:
                terminal = service.artifacts.finalize_without_queue(
                    announced_run_id,
                    source_url=source_url,
                    status=status,
                )
                return ResearchJobResult(announced_run_id, status, terminal)
            except Exception:
                pass
        run_id = service.artifacts.create_run(
            job_type="worker_failure",
            metadata={"error_type": type(error).__name__},
        )
        terminal = service.artifacts.finalize_without_queue(
            run_id,
            source_url=source_url,
            status=status,
        )
        return ResearchJobResult(run_id, status, terminal)

    def _default_service_factory(
        self,
        shadow: bool,
        on_run_started: Callable[[str], None],
    ) -> ResearcherService:
        # The facade is the single construction point for per-job services;
        # building it once keeps the provider-key injection one-time.
        if self._engine is None:
            self._engine = build_engine(self.settings)
        return self._engine.build_service(
            persist_queue=not shadow,
            on_run_started=on_run_started,
        )


async def run_with_lock(
    worker: ResearcherWorker,
    operation: Callable[[], Awaitable[object]],
) -> object | None:
    lock = ProcessLock(worker.settings.lock_path)
    if not lock.acquire():
        LOGGER.info("Researcher lock is already owned; skipping this invocation.")
        return None
    try:
        worker.initialize_health()
        worker.reconcile_prepared()
        return await operation()
    finally:
        lock.release()


def _argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="run4221-researcher")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-config", action="store_true")
    mode.add_argument("--once", action="store_true")
    mode.add_argument("--cycle", action="store_true")
    mode.add_argument("--loop", action="store_true")
    mode.add_argument("--health", action="store_true")
    parser.add_argument("--event-id")
    parser.add_argument("--shadow", action="store_true")
    return parser


async def async_main(argv: list[str] | None = None) -> int:
    parser = _argument_parser()
    args = parser.parse_args(argv)
    if args.health:
        path = os.getenv("RESEARCHER_HEALTH_PATH", "data/researcher_health.json")
        stale = int(os.getenv("RESEARCHER_HEALTH_STALE_AFTER_SECONDS", "180"))
        check_researcher_health(path, stale_after_seconds=stale)
        return 0
    if args.once != bool(args.event_id):
        parser.error("--once and --event-id must be used together")

    settings = ResearcherSettings()
    check_config(settings)
    if args.check_config:
        print("run4221 researcher configuration passed")
        return 0

    worker = ResearcherWorker(settings)
    if args.once:
        async def operation() -> object:
            return await worker.run_event(args.event_id, shadow=args.shadow)
    elif args.cycle:
        async def operation() -> object:
            return await worker.run_cycle(shadow=args.shadow)
    else:
        async def operation() -> object:
            return await worker.run_loop(shadow=args.shadow)
    try:
        await run_with_lock(worker, operation)
    except SourceNotFoundError as error:
        print(f"run4221-researcher: {error}", file=sys.stderr)
        return 2
    return 0


def run() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    raise SystemExit(asyncio.run(async_main()))
