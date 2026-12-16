from __future__ import annotations

import asyncio
import re
from collections.abc import Awaitable, Callable
from contextlib import suppress
from datetime import date, datetime
from html import escape
from typing import TYPE_CHECKING
from uuid import uuid4

from aiogram import F, Router
from aiogram.filters import Command, CommandObject
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import (
    CallbackQuery,
    CopyTextButton,
    InlineKeyboardButton,
    InlineKeyboardMarkup,
    Message,
)

from run4221.agent import review_access
from run4221.bot.auth import is_moderator_account, require_moderator
from run4221.bot.formatting import (
    ResearcherProvenance,
    bounded_html_escape,
    format_bounded_field_line,
    format_event_detail,
    format_field_line,
    format_major_title,
    format_researcher_source_check,
    parse_researcher_provenance,
    research_outcome_headline,
)
from run4221.bot.keyboards import (
    dialog_keyboard,
    distance_dialog_keyboard,
    is_cancel_text,
    remove_dialog_keyboard,
)
from run4221.bot.prompts import waiting_prompt
from run4221.config import get_settings
from run4221.db.repository import (
    EVENT_SUGGESTION_MAX_PENDING_TOTAL,
    REGISTRATION_OPEN_PRECISIONS,
    REGISTRATION_STATUSES,
    EventCreate,
    EventUpdate,
    EventWriteError,
    ProposedEventUpdateRecord,
    add_event,
    add_event_from_suggestion,
    approve_proposed_event_update,
    archive_event,
    count_event_suggestions,
    count_proposed_event_updates,
    delete_event,
    find_archived_event,
    get_event_suggestion,
    get_proposed_event_update,
    list_archived_events,
    list_event_suggestions,
    list_events_by_url,
    list_proposed_event_updates,
    partial_apply_proposed_event_update,
    reject_proposed_event_update,
    restore_event,
    update_event,
    update_event_suggestion_status,
)
from run4221.db.repository import find_event as find_database_event
from run4221.events import (
    DISTANCE_CODE_TO_KEY,
    DISTANCE_KEY_TO_CODE,
    DISTANCE_LABELS,
    REGION_LABELS,
    TrackedEvent,
    normalize_event_id,
)
from run4221.ingestion.event_identity import (
    conflicts_with_event_identity,
    is_likely_article_url,
    resolve_timezone,
    select_registration_url_for_distances,
)
from run4221.posting.ledger import (
    ChannelMessageRecord,
    approve_channel_message,
    cancel_channel_message,
    count_actionable_channel_messages,
    get_channel_message,
    list_actionable_channel_messages,
    list_channel_messages,
    prepare_event_correction,
    reconcile_ambiguous_channel_message,
    retry_channel_message,
)
from run4221.posting.publisher import publish_channel_message
from run4221.researcher.engine import SourceNotFoundError
from run4221.researcher.policy import source_domain
from run4221.researcher.schemas import EventProfileDraft

if TYPE_CHECKING:
    from run4221.researcher.engine import ResearchEngine
    from run4221.researcher.service import ProfileJobResult, ResearchJobResult

router = Router(name="moderator")

# One AI lever: the researcher engine is built lazily on first use so the bot
# boots and serves every non-AI command without researcher configuration.
_engine: ResearchEngine | None = None

# KTD8 parse lock: chats with an event-page parse in flight. The marker is held
# for the duration of the engine call, so /cancel cannot resurrect or restart
# the flow while a parse is still running.
_parsing_chats: set[int | None] = set()

# Per-event registration-check guard shared by /update_event and the
# post-create background scan.
_refreshing_events: set[str] = set()

# Strong references to post-create background scans so they are not GC'd.
_background_refresh_tasks: set[asyncio.Task] = set()

PARSE_IN_PROGRESS_MESSAGE = (
    "An event page is already being parsed in this chat. "
    "Wait for it to finish before starting a new flow."
)


def get_engine() -> ResearchEngine:
    """Return the cached researcher engine, building it on first use."""

    global _engine
    if _engine is None:
        from run4221.researcher.engine import build_engine

        _engine = build_engine()
    return _engine


async def acquire_engine(message: Message) -> ResearchEngine | None:
    """Fail closed: any engine construction error becomes a named message."""

    try:
        return get_engine()
    except Exception as error:
        await message.answer(
            f"Researcher engine is not configured: {escape(str(error))}"
        )
        return None


def message_chat_id(message: Message) -> int | None:
    chat = getattr(message, "chat", None)
    chat_id = getattr(chat, "id", None)
    return int(chat_id) if chat_id is not None else None

ARCHIVE_LIST_DEFAULT_LIMIT = 10
ARCHIVE_LIST_MAX_LIMIT = 30
UPDATE_LIST_DEFAULT_LIMIT = 10
UPDATE_LIST_MAX_LIMIT = 30
UPDATE_LIST_CALLBACK_PREFIX = "update:list:"
UPDATE_CARD_CALLBACK_PREFIX = "update:card:"
UPDATE_SHOW_CALLBACK_PREFIX = "update:show:"
UPDATE_APPLY_CALLBACK_PREFIX = "update:apply:"
UPDATE_REJECT_CALLBACK_PREFIX = "update:reject:"
UPDATE_PARTIAL_CALLBACK_PREFIX = "update:partial:"
UPDATE_PARTIAL_TOGGLE_CALLBACK_PREFIX = "update:partial_toggle:"
UPDATE_PARTIAL_CONFIRM_CALLBACK_PREFIX = "update:partial_confirm:"
UPDATE_PARTIAL_APPLY_CALLBACK_PREFIX = "update:partial_apply:"
UPDATE_APPLY_CONFIRM_CALLBACK_PREFIX = "update:confirm_apply:"
UPDATE_REJECT_CONFIRM_CALLBACK_PREFIX = "update:confirm_reject:"
UPDATE_REVIEW_CANCEL_CALLBACK = "update:review_cancel"
PROPOSED_VALUES_MATCH_STORED_NOTE = (
    "Proposed values match the stored event; applying will change nothing."
)
INPUT_RECEIVED_MESSAGE = "Got it."
PANEL_CANCEL_CALLBACK = "panel:cancel"
SUGGESTION_LIST_DEFAULT_LIMIT = 10
ARCHIVE_EVENT_CALLBACK_PREFIX = "event:archive:"
ARCHIVE_LIST_CALLBACK_PREFIX = "archive:list:"
ARCHIVE_SHOW_CALLBACK_PREFIX = "archive:show:"
RESTORE_EVENT_CALLBACK_PREFIX = "event:restore:"
RESTORE_CONFIRM_CALLBACK_PREFIX = "event:confirm_restore:"
DELETE_EVENT_PREVIEW_CALLBACK_PREFIX = "event:delete_preview:"
DELETE_EVENT_CALLBACK_PREFIX = "event:delete:"
DELETE_EVENT_CONFIRM_CALLBACK_PREFIX = "event:confirm_delete:"
SUGGESTION_ADD_CALLBACK_PREFIX = "suggestion:add:"
SUGGESTION_CARD_CALLBACK_PREFIX = "suggestion:card:"
SUGGESTION_LIST_CALLBACK_PREFIX = "suggestion:list:"
SUGGESTION_SHOW_CALLBACK_PREFIX = "suggestion:show:"
SUGGESTION_REMOVE_CALLBACK_PREFIX = "suggestion:remove:"
SUGGESTION_REMOVE_CONFIRM_CALLBACK_PREFIX = "suggestion:confirm_remove:"
CHANNEL_LIST_CALLBACK = "channel:list"
CHANNEL_PUBLISH_CALLBACK_PREFIX = "channel:publish:"
CHANNEL_CANCEL_CALLBACK_PREFIX = "channel:cancel:"
CHANNEL_RECONCILE_CALLBACK_PREFIX = "channel:reconcile:"
CHANNEL_RETRY_CONFIRMED_CALLBACK_PREFIX = "channel:retry_confirmed:"
CHANNEL_MARK_PUBLISHED_CALLBACK_PREFIX = "channel:mark_published:"


class AddEventStates(StatesGroup):
    source_url = State()
    parsing = State()
    name = State()
    public_id = State()
    city = State()
    country = State()
    timezone = State()
    event_date = State()
    distance = State()
    regions = State()
    official_url = State()
    registration_url = State()
    registration_status = State()
    registration_open_at = State()
    registration_open_precision = State()
    registration_close_at = State()


class ArchiveEventStates(StatesGroup):
    event_id = State()
    confirm = State()


class DeleteEventStates(StatesGroup):
    event_id = State()
    confirm = State()


class ApplySuggestionStates(StatesGroup):
    suggestion_id = State()


class RejectSuggestionStates(StatesGroup):
    suggestion_id = State()


class ShowSuggestionStates(StatesGroup):
    suggestion_id = State()


class RestoreEventStates(StatesGroup):
    event_id = State()


class EditEventStates(StatesGroup):
    event_id = State()
    field = State()
    value = State()


class UpdateEventStates(StatesGroup):
    event_id = State()


class ShowUpdateStates(StatesGroup):
    update_number = State()


class ApplyUpdateStates(StatesGroup):
    update_number = State()


class RejectUpdateStates(StatesGroup):
    update_number = State()


FIELD_LABELS = {
    "name": "Event name",
    "public_id": "Public ID",
    "city": "City",
    "country": "Country",
    "timezone": "Timezone",
    "event_date": "Event date",
    "distances": "Distance",
    "regions": "Region tags",
    "official_url": "Official URL",
    "registration_url": "Registration URL",
    "registration_status": "Registration status",
    "registration_open_at": "Registration opens",
    "registration_open_precision": "Registration open precision",
    "registration_close_at": "Registration closes",
}

EDITABLE_FIELDS = (
    "name",
    "event_date",
    "city",
    "country",
    "timezone",
    "distances",
    "regions",
    "official_url",
    "registration_url",
    "registration_status",
    "registration_open_at",
    "registration_open_precision",
    "registration_close_at",
)

EDIT_FIELD_ALIASES = {
    "name": "name",
    "event name": "name",
    "date": "event_date",
    "event date": "event_date",
    "city": "city",
    "country": "country",
    "timezone": "timezone",
    "time zone": "timezone",
    "distance": "distances",
    "distances": "distances",
    "region": "regions",
    "regions": "regions",
    "tags": "regions",
    "official url": "official_url",
    "official_url": "official_url",
    "url": "official_url",
    "registration url": "registration_url",
    "registration_url": "registration_url",
    "registration": "registration_url",
    "registration status": "registration_status",
    "registration_status": "registration_status",
    "status": "registration_status",
    "registration opens": "registration_open_at",
    "registration open": "registration_open_at",
    "registration_open_at": "registration_open_at",
    "registration_open": "registration_open_at",
    "opens": "registration_open_at",
    "open at": "registration_open_at",
    "open date": "registration_open_at",
    "registration open precision": "registration_open_precision",
    "registration_open_precision": "registration_open_precision",
    "open precision": "registration_open_precision",
    "precision": "registration_open_precision",
    "registration closes": "registration_close_at",
    "registration close": "registration_close_at",
    "registration_close_at": "registration_close_at",
    "registration_close": "registration_close_at",
    "closes": "registration_close_at",
    "close at": "registration_close_at",
    "close date": "registration_close_at",
}


@router.message(Command("review_login", "review_moderate", "review_revoke"))
async def handle_review_access(message: Message, command: CommandObject) -> None:
    settings = get_settings()
    user = message.from_user
    if (
        user is None
        or user.is_bot
        or message.chat.type != "private"
        or message.chat.id != user.id
        or settings.moderator_ids != (user.id,)
        or settings.review_auth_db is None
        or message.forward_origin is not None
    ):
        return
    if command.command == "review_revoke":
        review_access.revoke(settings.review_auth_db)
        await message.answer("ChatGPT review access revoked. All login codes are invalid.")
        return
    moderate = command.command == "review_moderate"
    code = review_access.issue_login(settings.review_auth_db, moderate=moderate)
    permission = (
        "This allows ChatGPT to read tracked events and reviews, approve or reject registration "
        "statuses and queue standard posts to @run4221 for up to 30 days. "
        "Both scores must be at least 0.90. "
        if moderate else "This grants read access to tracked events and reviews for up to 30 days. "
    )
    await message.answer(
        "<b>ChatGPT review access</b>\n\n"
        f"<code>{code}</code>\n\n"
        "Paste this code only on https://run4221.com/authorize within five minutes. "
        "Do not send it to anyone or paste it into ChatGPT. "
        f"{permission}"
        "Use /review_revoke to disconnect.",
        protect_content=True,
        reply_markup=InlineKeyboardMarkup(
            inline_keyboard=[
                [InlineKeyboardButton(text="Copy code", copy_text=CopyTextButton(text=code))]
            ]
        ),
    )


@router.message(Command("cancel"))
async def handle_cancel(message: Message, state: FSMContext) -> None:
    current_state = await state.get_state()
    if current_state is None:
        await message.answer("Nothing to cancel.", reply_markup=remove_dialog_keyboard())
        return

    await state.clear()
    await message.answer("Cancelled.", reply_markup=remove_dialog_keyboard())


@router.message(lambda message: is_cancel_text(message.text))
async def handle_cancel_button(message: Message, state: FSMContext) -> None:
    await handle_cancel(message, state)


@router.message(Command("add_event"))
async def handle_add_event(
    message: Message,
    state: FSMContext,
    command: CommandObject | None = None,
) -> None:
    if not await require_moderator(message):
        return
    if message_chat_id(message) in _parsing_chats:
        await message.answer(PARSE_IN_PROGRESS_MESSAGE)
        return

    await state.clear()
    source = (command.args or "").strip() if command else ""
    if source:
        if not valid_url(source):
            await message.answer(
                "Please send a full URL starting with http:// or https://."
            )
            return
        await start_add_event_from_url(message, state, source)
        return

    await state.set_state(AddEventStates.source_url)
    await message.answer(
        waiting_prompt(
            "Add event",
            "official event URL",
            example="https://example[.]com/race",
        ),
        reply_markup=dialog_keyboard(),
    )


@router.message(AddEventStates.source_url)
async def handle_add_event_source_url(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    source = text_value(message)
    if not valid_url(source):
        await message.answer("Please send a full URL starting with http:// or https://.")
        return

    await start_add_event_from_url(message, state, source)


@router.message(AddEventStates.parsing)
async def handle_add_event_parsing_input(message: Message) -> None:
    if not await require_moderator(message):
        return

    await message.answer(
        "Still parsing the event page. Wait for the draft, or use /cancel."
    )


async def start_add_event_from_suggestion(
    message: Message,
    state: FSMContext,
    suggestion_number: int,
) -> None:
    suggestion = pending_suggestion_by_number(suggestion_number)
    if suggestion is None:
        await message.answer(
            f"I could not find pending suggestion <code>{suggestion_number}</code>."
        )
        return
    if not suggestion.url:
        await message.answer(
            f"Suggestion <code>{suggestion_number}</code> has no URL. "
            "Reject it or handle it manually."
        )
        return

    await start_add_event_from_suggestion_record(
        message,
        state,
        suggestion,
        label=str(suggestion_number),
    )


async def start_add_event_from_suggestion_record(
    message: Message,
    state: FSMContext,
    suggestion,
    *,
    label: str | None = None,
    announce: bool = True,
) -> None:
    if not suggestion.url:
        await message.answer("This suggestion has no URL. Reject it or handle it manually.")
        return

    if announce:
        label_text = f" <code>{escape(label)}</code>" if label else ""
        await message.answer(
            f"Starting review for suggestion{label_text}: "
            f"<b>{escape(suggestion.event_name)}</b>."
        )
    await start_add_event_from_url(
        message,
        state,
        suggestion.url,
        source_suggestion_id=suggestion.id,
        source_suggestion_note=_researcher_suggestion_evidence(suggestion),
    )


async def start_add_event_from_url(
    message: Message,
    state: FSMContext,
    url: str,
    *,
    source_suggestion_id: int | None = None,
    source_suggestion_note: str | None = None,
) -> None:
    chat_id = message_chat_id(message)
    # KTD8 parse lock: the check and the insert happen in one synchronous step
    # (no await in between), so two concurrent starts can never both pass.
    if not try_begin_parse(chat_id):
        await message.answer(PARSE_IN_PROGRESS_MESSAGE)
        return

    try:
        await warn_existing_url_events(message, url)

        engine = await acquire_engine(message)
        if engine is None:
            return

        # Enter the parsing state with a fresh run token before the engine
        # call; the returned draft is discarded unless both still match.
        parse_token = uuid4().hex
        await state.set_state(AddEventStates.parsing)
        await state.update_data(parse_token=parse_token)
        await message.answer("Parsing the event page...")

        try:
            result = await engine.profile(url)
        except Exception as error:
            if await parse_is_current(state, parse_token):
                await state.clear()
                await message.answer(
                    "Event page parsing failed. Try again later.\n"
                    f"Error: {escape(str(error))}",
                    reply_markup=remove_dialog_keyboard(),
                )
            return
    finally:
        _parsing_chats.discard(chat_id)

    if not await parse_is_current(state, parse_token):
        # The flow was cancelled or replaced while parsing: discard the draft.
        return

    if result.draft is None:
        # No draft: continue the guided flow with an empty manual state so the
        # moderator types every value; nothing is invented on their behalf.
        await message.answer(
            format_profile_failure(result),
            reply_markup=remove_dialog_keyboard(),
        )
        state_data = manual_entry_state(url)
        if source_suggestion_id is not None:
            state_data["source_suggestion_id"] = source_suggestion_id
            state_data["source_suggestion_note"] = source_suggestion_note
        await state.update_data(**state_data)
        await message.answer("Continuing with manual entry - fill each field.")
        await state.set_state(AddEventStates.name)
        await ask_field_confirmation(message, "name", None)
        return

    state_data = draft_to_state(result.draft)
    if source_suggestion_id is not None:
        state_data["source_suggestion_id"] = source_suggestion_id
        state_data["source_suggestion_note"] = source_suggestion_note
    await state.update_data(**state_data)
    await message.answer(
        format_draft_summary(
            result.draft,
            run_id=result.run_id,
            timezone=str(state_data["timezone"]),
            located=result.located,
        )
    )
    await state.set_state(AddEventStates.name)
    await ask_field_confirmation(message, "name", result.draft.name)


def try_begin_parse(chat_id: int | None) -> bool:
    """Atomically claim the per-chat parse marker; True when this call owns it."""

    if chat_id in _parsing_chats:
        return False
    _parsing_chats.add(chat_id)
    return True


def manual_entry_state(source_url: str) -> dict[str, object]:
    """Guided-flow state for manual entry: URL kept, every draft field empty."""

    return {
        "source_url": source_url,
        "name": None,
        "public_id": None,
        "city": None,
        "country": None,
        "timezone": None,
        "event_date": None,
        "distances": None,
        "regions": None,
        "official_url": None,
        "registration_url": None,
        "registration_status": "unknown",
        "registration_open_at": None,
        "registration_open_precision": "unknown",
        "registration_close_at": None,
        "registration_url_candidates": (),
    }


async def parse_is_current(state: FSMContext, parse_token: str) -> bool:
    """True only while this parse still owns the flow's parsing state."""

    if await state.get_state() != AddEventStates.parsing.state:
        return False
    data = await state.get_data()
    return data.get("parse_token") == parse_token


@router.message(AddEventStates.name)
async def handle_add_event_name(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    value = confirmed_value(text_value(message), data.get("name"))
    if not value:
        await message.answer("Please send the event name.")
        return

    await state.update_data(name=value)
    await state.set_state(AddEventStates.public_id)
    await ask_field_confirmation(message, "public_id", (await state.get_data()).get("public_id"))


@router.message(AddEventStates.public_id)
async def handle_add_event_public_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    value = normalize_event_id(str(confirmed_value(text_value(message), data.get("public_id"))))
    if public_id_distance_code(value) not in DISTANCE_CODE_TO_KEY:
        await message.answer(
            "Use public ID format <code>&lt;place&gt;.&lt;distance&gt;</code> "
            f"ending in one of: <code>{escape(supported_distance_codes())}</code>, "
            "for example <i>zurich.42</i>."
        )
        return

    existing_event = find_database_event(value)
    if existing_event is not None:
        await message.answer(
            format_existing_id_warning(existing_event),
            reply_markup=dialog_keyboard(),
        )
        return

    await state.update_data(public_id=value)
    await state.set_state(AddEventStates.city)
    await ask_field_confirmation(message, "city", (await state.get_data()).get("city"))


@router.message(AddEventStates.city)
async def handle_add_event_city(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    value = confirmed_value(text_value(message), data.get("city"))
    if not value:
        await message.answer("Please send the city.")
        return

    await state.update_data(city=value)
    await state.set_state(AddEventStates.country)
    await ask_field_confirmation(message, "country", (await state.get_data()).get("country"))


@router.message(AddEventStates.country)
async def handle_add_event_country(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    value = confirmed_value(text_value(message), data.get("country"))
    if not value:
        await message.answer("Please send the country.")
        return

    await state.update_data(country=value)
    await state.set_state(AddEventStates.timezone)
    await ask_field_confirmation(message, "timezone", (await state.get_data()).get("timezone"))


@router.message(AddEventStates.timezone)
async def handle_add_event_timezone(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    value = str(confirmed_value(text_value(message), data.get("timezone")) or "")
    if "/" not in value:
        await message.answer(
            "Please send an IANA timezone, for example <i>Europe/Berlin</i>."
        )
        return

    await state.update_data(timezone=value)
    await state.set_state(AddEventStates.event_date)
    await ask_field_confirmation(message, "event_date", (await state.get_data()).get("event_date"))


@router.message(AddEventStates.event_date)
async def handle_add_event_date(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    try:
        data = await state.get_data()
        raw_value = confirmed_value(text_value(message), data.get("event_date"))
        event_date = parse_optional_date(str(raw_value or "-"))
    except ValueError:
        await message.answer("Use YYYY-MM-DD, or <code>-</code> if unknown.")
        return

    await state.update_data(event_date=event_date)
    await state.set_state(AddEventStates.distance)
    await ask_field_confirmation(message, "distances", (await state.get_data()).get("distances"))


@router.message(AddEventStates.distance)
async def handle_add_event_distance(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    try:
        data = await state.get_data()
        raw_value = confirmed_value(text_value(message), data.get("distances"))
        distances = (
            tuple(raw_value)
            if isinstance(raw_value, tuple | list)
            else parse_distances(str(raw_value or ""))
        )
    except ValueError as error:
        await message.answer(str(error))
        return

    registration_url = select_registration_url_for_distances(
        tuple(data.get("registration_url_candidates") or ()),
        distances,
        fallback=screened_registration_fallback(
            optional_string(data.get("registration_url")),
            event_name=str(data.get("name") or ""),
            distances=distances,
        ),
    )
    await state.update_data(distances=distances, registration_url=registration_url)
    await state.set_state(AddEventStates.regions)
    await ask_field_confirmation(message, "regions", (await state.get_data()).get("regions"))


def screened_registration_fallback(
    url: str | None,
    *,
    event_name: str,
    distances: tuple[str, ...],
) -> str | None:
    """Drop a drafted registration URL that looks like an article or a
    different event/category; the moderator then fills the field instead."""

    if url is None:
        return None
    if is_likely_article_url(url) or conflicts_with_event_identity(
        url,
        event_name,
        distances,
    ):
        return None
    return url


@router.message(AddEventStates.regions)
async def handle_add_event_regions(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    try:
        data = await state.get_data()
        raw_value = confirmed_value(text_value(message), data.get("regions"))
        regions = (
            tuple(raw_value)
            if isinstance(raw_value, tuple | list)
            else parse_regions(str(raw_value or ""))
        )
    except ValueError as error:
        await message.answer(str(error))
        return

    await state.update_data(regions=regions)
    await state.set_state(AddEventStates.official_url)
    await ask_field_confirmation(
        message,
        "official_url",
        (await state.get_data()).get("official_url"),
    )


@router.message(AddEventStates.official_url)
async def handle_add_event_official_url(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    url = str(confirmed_value(text_value(message), data.get("official_url")) or "")
    if not valid_url(url):
        await message.answer("Please send a full URL starting with http:// or https://.")
        return

    await warn_existing_url_events(message, url)

    await state.update_data(official_url=url)
    await state.set_state(AddEventStates.registration_url)
    await ask_field_confirmation(
        message,
        "registration_url",
        (await state.get_data()).get("registration_url"),
    )


@router.message(AddEventStates.registration_url)
async def handle_add_event_registration_url(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    raw_value = confirmed_value(text_value(message), data.get("registration_url"))
    registration_url = parse_optional_url(str(raw_value or "-"))
    if registration_url is not None and not valid_url(registration_url):
        await message.answer(
            "Please send a full URL starting with http:// or https://, or <code>-</code>."
        )
        return
    if registration_url is not None:
        await warn_existing_url_events(message, registration_url)

    await state.update_data(registration_url=registration_url)
    await state.set_state(AddEventStates.registration_status)
    await ask_field_confirmation(
        message,
        "registration_status",
        (await state.get_data()).get("registration_status"),
    )


@router.message(AddEventStates.registration_status)
async def handle_add_event_registration_status(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    try:
        data = await state.get_data()
        raw_value = confirmed_value(text_value(message), data.get("registration_status"))
        registration_status = parse_registration_status(str(raw_value or "unknown"))
    except ValueError as error:
        await message.answer(str(error))
        return

    await state.update_data(registration_status=registration_status)
    await state.set_state(AddEventStates.registration_open_at)
    await ask_field_confirmation(
        message,
        "registration_open_at",
        (await state.get_data()).get("registration_open_at"),
    )


@router.message(AddEventStates.registration_open_at)
async def handle_add_event_registration_open_at(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    try:
        data = await state.get_data()
        raw_value = confirmed_value(text_value(message), data.get("registration_open_at"))
        registration_open_at = parse_optional_registration_time(str(raw_value or "-"))
    except ValueError as error:
        await message.answer(str(error))
        return

    await state.update_data(registration_open_at=registration_open_at)
    await state.set_state(AddEventStates.registration_open_precision)
    await ask_field_confirmation(
        message,
        "registration_open_precision",
        (await state.get_data()).get("registration_open_precision"),
    )


@router.message(AddEventStates.registration_open_precision)
async def handle_add_event_registration_open_precision(
    message: Message,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    try:
        data = await state.get_data()
        raw_value = confirmed_value(
            text_value(message),
            data.get("registration_open_precision"),
        )
        registration_open_precision = parse_registration_open_precision(
            str(raw_value or "unknown")
        )
    except ValueError as error:
        await message.answer(str(error))
        return

    await state.update_data(registration_open_precision=registration_open_precision)
    await state.set_state(AddEventStates.registration_close_at)
    await ask_field_confirmation(
        message,
        "registration_close_at",
        (await state.get_data()).get("registration_close_at"),
    )


@router.message(AddEventStates.registration_close_at)
async def handle_add_event_registration_close_at(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    try:
        data = await state.get_data()
        raw_value = confirmed_value(text_value(message), data.get("registration_close_at"))
        registration_close_at = parse_optional_registration_time(str(raw_value or "-"))
    except ValueError as error:
        await message.answer(str(error))
        return

    await state.update_data(registration_close_at=registration_close_at)
    data = await state.get_data()
    try:
        event_create = EventCreate(
            public_id=data["public_id"],
            name=data["name"],
            city=data["city"],
            country=data["country"],
            timezone=data["timezone"],
            event_date=data["event_date"],
            distances=data["distances"],
            regions=data["regions"],
            official_url=data["official_url"],
            registration_url=optional_string(data.get("registration_url")),
            registration_status=str(data["registration_status"]),
            registration_open_at=optional_string(data.get("registration_open_at")),
            registration_open_precision=str(data["registration_open_precision"]),
            registration_close_at=registration_close_at,
        )
        source_suggestion_id = data.get("source_suggestion_id")
        # Only the single configured moderator in their own private chat.
        # Never accept an approval flag from a suggestion, model or form field.
        owner_confirmed = (
            message.from_user is not None
            and message.chat.id == message.from_user.id
            and get_settings().moderator_ids == (message.from_user.id,)
        )
        if source_suggestion_id is None:
            event = add_event(event_create, owner_confirmed=owner_confirmed)
        else:
            event = add_event_from_suggestion(
                event_create, int(source_suggestion_id), owner_confirmed=owner_confirmed
            )
    except EventWriteError as error:
        await state.clear()
        await message.answer(
            f"Could not add event: {escape(str(error))}\nStart again with /add_event.",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    await state.clear()
    await message.answer(
        format_event_added_confirmation(
            from_suggestion=source_suggestion_id is not None,
            suggestion_note=optional_string(data.get("source_suggestion_note")),
        ),
        reply_markup=remove_dialog_keyboard(),
    )
    await message.answer(format_event_detail(event))
    announcement = next(
        (
            item
            for item in list_channel_messages(event_id=event.id, status="pending_review")
            if item.message_type == "event_announced"
        ),
        None,
    )
    if announcement is not None:
        await send_channel_draft_preview(message, announcement)
    engine = await acquire_engine(message)
    if engine is None:
        return
    await message.answer(
        "Started the first registration check in the background. "
        "I will post the result here."
    )
    schedule_background_registration_check(engine, event, message)


def schedule_background_registration_check(
    engine: ResearchEngine,
    event: TrackedEvent,
    message: Message,
) -> asyncio.Task:
    """KTD7: post-create scan runs as an asynchronous background engine refresh."""

    task = asyncio.create_task(
        run_background_registration_check(engine, event, message),
        name=f"registration-check:{event.id}",
    )
    _background_refresh_tasks.add(task)
    task.add_done_callback(_background_refresh_tasks.discard)
    return task


async def run_background_registration_check(
    engine: ResearchEngine,
    event: TrackedEvent,
    message: Message,
) -> None:
    """One-shot refresh that reports into the same chat and never raises."""

    async def answer(text: str) -> None:
        with suppress(Exception):
            await message.answer(text)

    await run_registration_refresh(
        engine,
        event,
        answer,
        failure_prefix=(
            "The background registration check failed. "
            "The event was added and can be checked later with /update_event."
        ),
    )


async def run_registration_refresh(
    engine: ResearchEngine,
    event: TrackedEvent,
    answer: Callable[[str], Awaitable[object]],
    *,
    failure_prefix: str,
) -> None:
    """Guarded one-shot engine refresh shared by /update_event and the
    post-create background scan; every outcome becomes one ``answer`` text."""

    _refreshing_events.add(event.id)
    try:
        result = await engine.refresh_source(event.id)
        text = format_refresh_outcome(result)
    except SourceNotFoundError:
        text = (
            "I could not find an active source for event "
            f"<code>{escape(event.public_id)}</code>."
        )
    except Exception as error:
        text = f"{failure_prefix}\nError: {escape(str(error))}"
    finally:
        _refreshing_events.discard(event.id)
    await answer(text)


@router.message(Command("edit_event"))
async def handle_edit_event(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    await state.clear()
    event_id = command.args or ""
    if not event_id.strip():
        await state.set_state(EditEventStates.event_id)
        await message.answer(
            waiting_prompt("Edit event", "event ID", example="berlin.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await start_edit_event(message, state, event_id)


@router.message(EditEventStates.event_id)
async def handle_edit_event_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    event_id = text_value(message)
    if not event_id:
        await message.answer(
            waiting_prompt("Edit event", "event ID", example="berlin.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await start_edit_event(message, state, event_id)


async def start_edit_event(message: Message, state: FSMContext, event_id: str) -> None:
    event = find_database_event(event_id)
    if event is None:
        await message.answer(
            f"I could not find event <code>{escape(event_id.strip())}</code>.",
            reply_markup=dialog_keyboard(),
        )
        return

    await state.update_data(edit_event_id=event.public_id, **event_to_edit_state(event))
    await state.set_state(EditEventStates.field)
    await message.answer(format_edit_event_prompt(event), reply_markup=dialog_keyboard())


@router.message(EditEventStates.field)
async def handle_edit_event_field(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    raw_field = text_value(message)
    field = parse_edit_field(raw_field)
    if field is None:
        await message.answer(format_edit_field_error())
        return

    data = await state.get_data()
    await state.update_data(edit_field=field)
    await state.set_state(EditEventStates.value)
    await ask_edit_value(message, field, data.get(field))


@router.message(EditEventStates.value)
async def handle_edit_event_value(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    field = str(data["edit_field"])
    try:
        new_value = parse_edit_value(field, text_value(message))
    except ValueError as error:
        await message.answer(str(error))
        return

    values = {key: data.get(key) for key in EDITABLE_FIELDS}
    values[field] = new_value

    if field == "official_url":
        await warn_existing_url_events(message, str(new_value))
    elif field == "registration_url" and new_value is not None:
        await warn_existing_url_events(message, str(new_value))

    try:
        event = update_event(
            str(data["edit_event_id"]),
            EventUpdate(
                name=str(values["name"]),
                city=str(values["city"]),
                country=str(values["country"]),
                timezone=str(values["timezone"]),
                event_date=optional_string(values["event_date"]),
                distances=tuple(values["distances"] or ()),
                regions=tuple(values["regions"] or ()),
                official_url=str(values["official_url"]),
                registration_url=optional_string(values["registration_url"]),
                registration_status=str(values["registration_status"]),
                registration_open_at=optional_string(values["registration_open_at"]),
                registration_open_precision=str(values["registration_open_precision"]),
                registration_close_at=optional_string(values["registration_close_at"]),
            ),
        )
    except EventWriteError as error:
        await message.answer(f"Could not update event: {escape(str(error))}")
        return

    if event is None:
        await state.clear()
        await message.answer(
            "Event no longer exists. Start again with /edit_event.",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    await state.clear()
    await message.answer("Event updated.", reply_markup=remove_dialog_keyboard())
    await message.answer(format_event_detail(event))


@router.message(Command("update_event"))
async def handle_update_event(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    event_id = command.args or ""
    if not event_id.strip():
        await state.set_state(UpdateEventStates.event_id)
        await message.answer(
            waiting_prompt("Update event", "event ID", example="berlin.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await update_event_registration_by_id(message, event_id)


@router.message(UpdateEventStates.event_id)
async def handle_update_event_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    event_id = text_value(message)
    if not event_id:
        await message.answer(
            waiting_prompt("Update event", "event ID", example="berlin.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await update_event_registration_by_id(message, event_id, cleanup_keyboard=True)
    await state.clear()


async def update_event_registration_by_id(
    message: Message,
    event_id: str,
    *,
    cleanup_keyboard: bool = False,
) -> None:
    event = find_database_event(event_id)
    if event is None:
        await message.answer(
            f"I could not find event <code>{escape(event_id.strip())}</code>.",
            reply_markup=remove_dialog_keyboard() if cleanup_keyboard else None,
        )
        return

    if event.id in _refreshing_events:
        await message.answer(
            f"A registration check is already running for <b>{escape(event.name)}</b>.",
            reply_markup=remove_dialog_keyboard() if cleanup_keyboard else None,
        )
        return

    engine = await acquire_engine(message)
    if engine is None:
        return

    await message.answer(
        f"Running registration check for <b>{escape(event.name)}</b>...",
        reply_markup=remove_dialog_keyboard() if cleanup_keyboard else None,
    )
    await run_registration_refresh(
        engine,
        event,
        message.answer,
        failure_prefix="Registration check failed. Try again later.",
    )


@router.message(Command("archive_event"))
async def handle_archive_event(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    event_id = command.args or ""
    if not event_id.strip():
        await state.set_state(ArchiveEventStates.event_id)
        await message.answer(
            waiting_prompt("Archive event", "event ID", example="zurich.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await start_archive_event_confirmation(message, state, event_id)


@router.message(ArchiveEventStates.event_id)
async def handle_archive_event_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    event_id = text_value(message)
    if not event_id:
        await message.answer(
            waiting_prompt("Archive event", "event ID", example="zurich.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await start_archive_event_confirmation(message, state, event_id)


async def start_archive_event_confirmation(
    message: Message,
    state: FSMContext,
    event_id: str,
) -> None:
    event = find_database_event(event_id)
    if event is None:
        await message.answer(f"I could not find event <code>{escape(event_id.strip())}</code>.")
        return

    await state.clear()
    await message.answer(
        format_archive_event_confirmation(event),
        reply_markup=archive_event_confirmation_keyboard(event.public_id),
    )


@router.message(ArchiveEventStates.confirm)
async def handle_archive_event_confirmation(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    event_id = str(data.get("archive_event_id") or "")
    if not event_id:
        await state.clear()
        await message.answer(
            "Archive flow lost the event ID. Start again with /archive_event.",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    if not is_archive_event_confirmation(text_value(message)):
        await message.answer(
            "No changes made.",
            reply_markup=archive_event_confirmation_keyboard(event_id),
        )
        return

    await archive_event_by_id(message, state, event_id)


async def archive_event_by_id(message: Message, state: FSMContext, event_id: str) -> None:
    event = archive_event(event_id)
    await state.clear()
    if event is None:
        await message.answer(
            "Event no longer exists. Start again with /archive_event.",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    await message.answer(
        f"Archived <b>{escape(event.name)}</b> from active tracking.",
        reply_markup=remove_dialog_keyboard(),
    )


async def archive_event_by_id_in_place(message: Message, event_id: str) -> None:
    event = archive_event(event_id)
    if event is None:
        await message.edit_text(
            "Event no longer exists. Start again with /archive_event.",
            reply_markup=None,
        )
        return

    await message.edit_text(
        f"Archived <b>{escape(event.name)}</b> from active tracking.",
        reply_markup=None,
    )


@router.callback_query(F.data.startswith(ARCHIVE_EVENT_CALLBACK_PREFIX))
async def handle_archive_event_callback(
    callback: CallbackQuery,
    state: FSMContext,
) -> None:
    if not await require_moderator_callback(callback):
        return

    event_id = (callback.data or "").removeprefix(ARCHIVE_EVENT_CALLBACK_PREFIX)
    if not event_id:
        await callback.answer("Archive button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await state.clear()
    await archive_event_by_id_in_place(callback.message, event_id)


@router.message(Command("list_archive"))
async def handle_list_archive(message: Message, command: CommandObject) -> None:
    if not await require_moderator(message):
        return

    try:
        limit = parse_archive_limit(command.args or "")
    except ValueError as error:
        await message.answer(str(error))
        return

    archived_events = list_archived_events(limit=limit)
    if not archived_events:
        await message.answer("Archive is empty.")
        return

    await send_archived_event_cards(message, archived_events, limit=limit)


@router.callback_query(F.data.startswith(ARCHIVE_LIST_CALLBACK_PREFIX))
async def handle_archive_list_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    try:
        limit = parse_archive_limit(
            (callback.data or "").removeprefix(ARCHIVE_LIST_CALLBACK_PREFIX)
        )
    except ValueError:
        limit = ARCHIVE_LIST_DEFAULT_LIMIT
    archived_events = list_archived_events(limit=limit)
    await callback.answer()
    await replace_with_archived_event_cards(callback.message, archived_events, limit=limit)


@router.callback_query(F.data.startswith(ARCHIVE_SHOW_CALLBACK_PREFIX))
async def handle_archive_show_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    public_id, list_limit = parse_archive_show_callback_payload(
        (callback.data or "").removeprefix(ARCHIVE_SHOW_CALLBACK_PREFIX)
    )
    if not public_id:
        await callback.answer("Archive button is invalid.", show_alert=True)
        return

    archived = find_archived_event(public_id)
    if archived is None:
        await callback.answer("Archived event not found.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_archived_event_detail(archived),
        reply_markup=archived_event_detail_keyboard(
            archived,
            list_limit=list_limit,
        ),
    )


@router.message(Command("restore_event"))
async def handle_restore_event(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    event_id = command.args or ""
    if not event_id.strip():
        await state.set_state(RestoreEventStates.event_id)
        await message.answer(
            waiting_prompt("Restore event", "archived event ID", example="zurich.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await restore_event_by_id(message, event_id)


@router.message(RestoreEventStates.event_id)
async def handle_restore_event_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    event_id = text_value(message)
    if not event_id:
        await message.answer(
            waiting_prompt("Restore event", "archived event ID", example="zurich.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await restore_event_by_id(message, event_id, cleanup_keyboard=True)
    await state.clear()


async def restore_event_by_id(
    message: Message,
    event_id: str,
    *,
    cleanup_keyboard: bool = False,
) -> None:
    event = restore_event(event_id)
    if event is None:
        await message.answer(
            f"I could not find archived event <code>{escape(event_id.strip())}</code>.",
            reply_markup=remove_dialog_keyboard() if cleanup_keyboard else None,
        )
        return

    await message.answer(
        f"Restored <b>{escape(event.name)}</b> to active tracking.",
        reply_markup=remove_dialog_keyboard() if cleanup_keyboard else None,
    )
    await message.answer(format_event_detail(event))


async def restore_event_by_id_in_place(message: Message, event_id: str) -> None:
    event = restore_event(event_id)
    if event is None:
        await message.edit_text(
            f"I could not find archived event <code>{escape(event_id.strip())}</code>.",
            reply_markup=None,
        )
        return

    await message.edit_text(
        "\n\n".join(
            [
                f"Restored <b>{escape(event.name)}</b> to active tracking.",
                format_event_detail(event),
            ]
        ),
        reply_markup=None,
    )


@router.callback_query(F.data.startswith(RESTORE_EVENT_CALLBACK_PREFIX))
async def handle_restore_event_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    event_id, list_limit = parse_restore_callback_payload(
        (callback.data or "").removeprefix(RESTORE_EVENT_CALLBACK_PREFIX)
    )
    if not event_id:
        await callback.answer("Restore button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    archived = find_archived_event(event_id)
    if archived is None:
        await callback.answer("Archived event not found.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_restore_event_confirmation(archived.event),
        reply_markup=restore_event_confirmation_keyboard(
            archived.event.public_id,
            list_limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(RESTORE_CONFIRM_CALLBACK_PREFIX))
async def handle_restore_event_confirm_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    event_id = (callback.data or "").removeprefix(RESTORE_CONFIRM_CALLBACK_PREFIX)
    if not event_id:
        await callback.answer("Confirm button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await restore_event_by_id_in_place(callback.message, event_id)


@router.message(Command("delete_event"))
async def handle_delete_event(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    event_id = command.args or ""
    if not event_id.strip():
        await state.set_state(DeleteEventStates.event_id)
        await message.answer(
            waiting_prompt("Delete event", "event ID", example="zurich.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await start_delete_event_confirmation(message, state, event_id)


@router.message(DeleteEventStates.event_id)
async def handle_delete_event_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    event_id = text_value(message)
    if not event_id:
        await message.answer(
            waiting_prompt("Delete event", "event ID", example="zurich.42"),
            reply_markup=dialog_keyboard(),
        )
        return

    await start_delete_event_confirmation(message, state, event_id)


async def start_delete_event_confirmation(
    message: Message,
    state: FSMContext,
    event_id: str,
) -> None:
    event = find_event_for_delete(event_id)
    if event is None:
        await message.answer(f"I could not find event <code>{escape(event_id.strip())}</code>.")
        return

    await state.clear()
    await message.answer(
        format_delete_event_confirmation(event),
        reply_markup=delete_event_preview_keyboard(event.public_id),
    )


def find_event_for_delete(event_id: str):
    event = find_database_event(event_id)
    if event is not None:
        return event

    archived = find_archived_event(event_id)
    return archived.event if archived is not None else None


async def show_delete_event_preview_in_place(message: Message, event_id: str) -> None:
    event = find_event_for_delete(event_id)
    if event is None:
        await message.edit_text(
            f"I could not find event <code>{escape(event_id.strip())}</code>.",
            reply_markup=None,
        )
        return

    await message.edit_text(
        format_delete_event_confirmation(event),
        reply_markup=delete_event_preview_keyboard(event.public_id),
    )


async def show_delete_event_final_confirmation_in_place(
    message: Message,
    event_id: str,
) -> None:
    event = find_event_for_delete(event_id)
    if event is None:
        await message.edit_text(
            f"I could not find event <code>{escape(event_id.strip())}</code>.",
            reply_markup=None,
        )
        return

    await message.edit_text(
        format_delete_event_final_confirmation(event),
        reply_markup=delete_event_confirmation_keyboard(event.public_id),
    )


async def delete_event_by_id_in_place(message: Message, event_id: str) -> None:
    event = delete_event(event_id)
    if event is None:
        await message.edit_text(
            "Event no longer exists. Start again with /delete_event.",
            reply_markup=None,
        )
        return

    await message.edit_text(
        f"Deleted <b>{escape(event.name)}</b> permanently.",
        reply_markup=None,
    )


@router.callback_query(F.data.startswith(DELETE_EVENT_PREVIEW_CALLBACK_PREFIX))
async def handle_delete_event_preview_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    event_id = (callback.data or "").removeprefix(DELETE_EVENT_PREVIEW_CALLBACK_PREFIX)
    if not event_id:
        await callback.answer("Delete button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await show_delete_event_preview_in_place(callback.message, event_id)


@router.callback_query(F.data.startswith(DELETE_EVENT_CALLBACK_PREFIX))
async def handle_delete_event_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    event_id = (callback.data or "").removeprefix(DELETE_EVENT_CALLBACK_PREFIX)
    if not event_id:
        await callback.answer("Delete button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await show_delete_event_final_confirmation_in_place(callback.message, event_id)


@router.callback_query(F.data.startswith(DELETE_EVENT_CONFIRM_CALLBACK_PREFIX))
async def handle_delete_event_confirm_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    event_id = (callback.data or "").removeprefix(DELETE_EVENT_CONFIRM_CALLBACK_PREFIX)
    if not event_id:
        await callback.answer("Confirm button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await delete_event_by_id_in_place(callback.message, event_id)


@router.message(DeleteEventStates.confirm)
async def handle_delete_event_confirmation(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    data = await state.get_data()
    event_id = str(data.get("delete_event_id") or "")
    if not event_id:
        await state.clear()
        await message.answer(
            "Delete flow lost the event ID. Start again with /delete_event.",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    if not is_delete_event_confirmation(text_value(message), event_id):
        await message.answer(
            f"No changes made. Reply <code>delete {escape(event_id)}</code> "
            "to confirm, or cancel.",
            reply_markup=dialog_keyboard(),
        )
        return

    event = delete_event(event_id)
    await state.clear()
    if event is None:
        await message.answer(
            "Event no longer exists. Start again with /delete_event.",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    await message.answer(
        f"Deleted <b>{escape(event.name)}</b> permanently.",
        reply_markup=remove_dialog_keyboard(),
    )


@router.message(Command("show_suggestion"))
async def handle_show_suggestion(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    suggestion_id = command.args or ""
    if not suggestion_id.strip():
        await state.set_state(ShowSuggestionStates.suggestion_id)
        await message.answer(
            waiting_prompt("Show suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    await show_suggestion_by_record_id(message, suggestion_id)


@router.message(ShowSuggestionStates.suggestion_id)
async def handle_show_suggestion_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    suggestion_id = text_value(message)
    if not suggestion_id:
        await message.answer(
            waiting_prompt("Show suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    completed = await show_suggestion_by_record_id(
        message,
        suggestion_id,
        cleanup_keyboard=True,
        retry_keyboard=True,
    )
    if completed:
        await state.clear()


@router.message(Command("list_suggestions"))
async def handle_list_suggestions(message: Message, command: CommandObject) -> None:
    if not await require_moderator(message):
        return

    if (command.args or "").strip():
        await message.answer("Use /list_suggestions without a count.")
        return

    limit = SUGGESTION_LIST_DEFAULT_LIMIT
    suggestions = list_event_suggestions(limit=limit)
    if not suggestions:
        await message.answer("No pending suggestions.")
        return

    await send_suggestion_cards(message, suggestions, limit=limit)


@router.message(Command("next_update"))
async def handle_next_update(message: Message) -> None:
    if not await require_moderator(message):
        return

    updates = list_proposed_event_updates(limit=1)
    if not updates:
        await message.answer("No pending updates.")
        return

    await show_update_by_record_id(message, format_update_handle(updates[0].id))


@router.message(Command("next_suggestion"))
async def handle_next_suggestion(message: Message) -> None:
    if not await require_moderator(message):
        return

    suggestions = list_event_suggestions(limit=1)
    if not suggestions:
        await message.answer("No pending suggestions.")
        return

    await show_suggestion_by_record_id(message, format_suggestion_handle(suggestions[0].id))


@router.message(Command("apply_suggestion"))
async def handle_apply_suggestion(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    await state.clear()
    suggestion_id = command.args or ""
    if not suggestion_id.strip():
        await state.set_state(ApplySuggestionStates.suggestion_id)
        await message.answer(
            waiting_prompt("Apply suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    await apply_suggestion_by_record_id(message, state, suggestion_id)


@router.message(ApplySuggestionStates.suggestion_id)
async def handle_apply_suggestion_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    suggestion_id = text_value(message)
    if not suggestion_id:
        await message.answer(
            waiting_prompt("Apply suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    completed = await apply_suggestion_by_record_id(
        message,
        state,
        suggestion_id,
        cleanup_keyboard=True,
        retry_keyboard=True,
    )
    if not completed:
        return


@router.message(Command("todo"))
async def handle_todo(message: Message) -> None:
    if not await require_moderator(message):
        return

    database_url = get_settings().database_url
    pending_updates = count_proposed_event_updates(database_url=database_url)
    pending_suggestions = count_event_suggestions(database_url=database_url)
    pending_channel_messages = count_actionable_channel_messages(database_url=database_url)
    await message.answer(
        format_moderator_status(
            pending_updates=pending_updates,
            pending_suggestions=pending_suggestions,
            pending_channel_messages=pending_channel_messages,
        ),
        reply_markup=todo_keyboard(
            pending_updates=pending_updates,
            pending_suggestions=pending_suggestions,
            pending_channel_messages=pending_channel_messages,
        ),
    )


@router.message(Command("channel_drafts"))
async def handle_channel_drafts(message: Message) -> None:
    if not await require_moderator(message):
        return

    drafts = list_actionable_channel_messages(
        limit=10,
        database_url=get_settings().database_url,
    )
    if not drafts:
        await message.answer("No pending channel drafts.")
        return
    await message.answer(format_major_title("Channel drafts"))
    for draft in drafts:
        await send_channel_draft_preview(message, draft)


@router.message(Command("channel_correction"))
async def handle_channel_correction(message: Message, command: CommandObject) -> None:
    if not await require_moderator(message):
        return

    event_id = normalize_event_id(command.args or "")
    if not event_id:
        await message.answer("Usage: <code>/channel_correction event.id</code>")
        return
    draft = prepare_event_correction(
        event_id,
        database_url=get_settings().database_url,
    )
    if draft is None:
        await message.answer(f"Active event not found: <code>{escape(event_id)}</code>.")
        return
    await message.answer("Correction draft prepared for public review.")
    await send_channel_draft_preview(message, draft)


@router.message(Command("list_updates"))
async def handle_list_updates(message: Message, command: CommandObject) -> None:
    if not await require_moderator(message):
        return

    try:
        limit = parse_update_limit(command.args or "")
    except ValueError as error:
        await message.answer(str(error))
        return

    updates = list_proposed_event_updates(limit=limit)
    if not updates:
        await message.answer("No pending updates.")
        return

    await send_proposed_update_cards(message, updates, limit=limit)


@router.message(Command("show_update"))
async def handle_show_update(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    update_id = command.args or ""
    if not update_id.strip():
        await state.set_state(ShowUpdateStates.update_number)
        await message.answer(
            waiting_prompt("Show update", "update ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    await show_update_by_record_id(message, update_id)


@router.message(ShowUpdateStates.update_number)
async def handle_show_update_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    update_id = text_value(message)
    if not update_id:
        await message.answer(
            waiting_prompt("Show update", "update ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    completed = await show_update_by_record_id(
        message,
        update_id,
        cleanup_keyboard=True,
        retry_keyboard=True,
    )
    if completed:
        await state.clear()


@router.message(Command("apply_update"))
async def handle_apply_update(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    update_id = command.args or ""
    if not update_id.strip():
        await state.set_state(ApplyUpdateStates.update_number)
        await message.answer(
            waiting_prompt("Apply update", "update ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    await apply_update_by_record_id_text(message, update_id)


@router.message(ApplyUpdateStates.update_number)
async def handle_apply_update_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    update_id = text_value(message)
    if not update_id:
        await message.answer(
            waiting_prompt("Apply update", "update ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    completed = await apply_update_by_record_id_text(
        message,
        update_id,
        cleanup_keyboard=True,
        retry_keyboard=True,
    )
    if completed:
        await state.clear()


@router.message(Command("reject_update"))
async def handle_reject_update(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    update_id = command.args or ""
    if not update_id.strip():
        await state.set_state(RejectUpdateStates.update_number)
        await message.answer(
            waiting_prompt("Reject update", "update ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    await reject_update_by_record_id_text(message, update_id)


@router.message(RejectUpdateStates.update_number)
async def handle_reject_update_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    update_id = text_value(message)
    if not update_id:
        await message.answer(
            waiting_prompt("Reject update", "update ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    completed = await reject_update_by_record_id_text(
        message,
        update_id,
        cleanup_keyboard=True,
        retry_keyboard=True,
    )
    if completed:
        await state.clear()


async def show_update_by_record_id(
    message: Message,
    value: str,
    *,
    cleanup_keyboard: bool = False,
    retry_keyboard: bool = False,
) -> bool:
    update_id = parse_update_record_id(value)
    if update_id is None:
        await message.answer(
            waiting_prompt("Show update", "update ID", example="#1"),
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await message.answer(
            f"I could not find pending update <code>{format_update_handle(update_id)}</code>.",
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    if cleanup_keyboard:
        await message.answer(INPUT_RECEIVED_MESSAGE, reply_markup=remove_dialog_keyboard())
    await message.answer(
        format_proposed_update_detail(update),
        reply_markup=proposed_update_detail_keyboard(update),
    )
    return True


async def show_suggestion_by_record_id(
    message: Message,
    value: str,
    *,
    cleanup_keyboard: bool = False,
    retry_keyboard: bool = False,
) -> bool:
    suggestion_id = parse_suggestion_record_id(value)
    if suggestion_id is None:
        await message.answer(
            waiting_prompt("Show suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    suggestion = find_pending_suggestion_by_record_id(suggestion_id)
    if suggestion is None:
        await message.answer(
            f"I could not find pending suggestion "
            f"<code>{format_suggestion_handle(suggestion_id)}</code>.",
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    if cleanup_keyboard:
        await message.answer(INPUT_RECEIVED_MESSAGE, reply_markup=remove_dialog_keyboard())
    await message.answer(
        format_suggestion_detail(suggestion),
        reply_markup=suggestion_detail_keyboard(suggestion),
    )
    return True


async def apply_suggestion_by_record_id(
    message: Message,
    state: FSMContext,
    value: str,
    *,
    cleanup_keyboard: bool = False,
    retry_keyboard: bool = False,
) -> bool:
    suggestion_id = parse_suggestion_record_id(value)
    if suggestion_id is None:
        await message.answer(
            waiting_prompt("Apply suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    suggestion = find_pending_suggestion_by_record_id(suggestion_id)
    if suggestion is None:
        await message.answer(
            f"I could not find pending suggestion "
            f"<code>{format_suggestion_handle(suggestion_id)}</code>.",
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False
    if not suggestion.url:
        await message.answer(
            "This suggestion has no URL. Reject it or handle it manually.",
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    if cleanup_keyboard:
        await message.answer(INPUT_RECEIVED_MESSAGE, reply_markup=remove_dialog_keyboard())
    await start_add_event_from_suggestion_record(
        message,
        state,
        suggestion,
        label=format_suggestion_handle(suggestion.id),
    )
    return True


async def apply_update_by_record_id_text(
    message: Message,
    value: str,
    *,
    cleanup_keyboard: bool = False,
    retry_keyboard: bool = False,
) -> bool:
    update_id = parse_update_record_id(value)
    if update_id is None:
        await message.answer(
            waiting_prompt("Apply update", "update ID", example="#1"),
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await message.answer(
            f"I could not find pending update <code>{format_update_handle(update_id)}</code>.",
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    await send_update_review_confirmation(
        message,
        update,
        action="apply",
        cleanup_keyboard=cleanup_keyboard,
    )
    return True


async def reject_update_by_record_id_text(
    message: Message,
    value: str,
    *,
    cleanup_keyboard: bool = False,
    retry_keyboard: bool = False,
) -> bool:
    update_id = parse_update_record_id(value)
    if update_id is None:
        await message.answer(
            waiting_prompt("Reject update", "update ID", example="#1"),
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await message.answer(
            f"I could not find pending update <code>{format_update_handle(update_id)}</code>.",
            reply_markup=dialog_keyboard() if retry_keyboard else None,
        )
        return False

    await send_update_review_confirmation(
        message,
        update,
        action="reject",
        cleanup_keyboard=cleanup_keyboard,
    )
    return True


async def send_update_review_confirmation(
    message: Message,
    update: ProposedEventUpdateRecord,
    *,
    action: str,
    cleanup_keyboard: bool = False,
) -> None:
    if cleanup_keyboard:
        await message.answer(INPUT_RECEIVED_MESSAGE, reply_markup=remove_dialog_keyboard())
    await message.answer(
        format_update_review_confirmation(update, action=action),
        reply_markup=proposed_update_confirmation_keyboard(
            update,
            action=action,
        ),
    )


async def send_proposed_update_cards(
    message: Message,
    updates: tuple[ProposedEventUpdateRecord, ...],
    *,
    limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> None:
    if not updates:
        await message.answer("No pending updates.")
        return

    await message.answer(format_major_title("Pending updates"))
    for update in updates:
        await message.answer(
            format_proposed_update_card(update),
            reply_markup=proposed_update_show_keyboard(update, limit=limit),
        )


async def send_suggestion_cards(
    message: Message,
    suggestions,
    *,
    limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> None:
    if not suggestions:
        await message.answer("No pending suggestions.")
        return

    await message.answer(format_major_title("Pending suggestion"))
    for suggestion in suggestions:
        await message.answer(
            format_suggestion_card(suggestion),
            reply_markup=suggestion_show_keyboard(suggestion, limit=limit),
        )


async def replace_with_proposed_update_cards(
    message: Message,
    updates: tuple[ProposedEventUpdateRecord, ...],
    *,
    limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> None:
    if not updates:
        await message.edit_text("No pending updates.", reply_markup=None)
        return

    await message.edit_text(format_major_title("Pending updates"), reply_markup=None)
    for update in updates:
        await message.answer(
            format_proposed_update_card(update),
            reply_markup=proposed_update_show_keyboard(update, limit=limit),
        )


async def replace_with_suggestion_cards(
    message: Message,
    suggestions,
    *,
    limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> None:
    if not suggestions:
        await message.edit_text("No pending suggestions.", reply_markup=None)
        return

    await message.edit_text(format_major_title("Pending suggestion"), reply_markup=None)
    for suggestion in suggestions:
        await message.answer(
            format_suggestion_card(suggestion),
            reply_markup=suggestion_show_keyboard(suggestion, limit=limit),
        )


async def send_archived_event_cards(
    message: Message,
    archived_events,
    *,
    limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> None:
    if not archived_events:
        await message.answer("Archive is empty.")
        return

    await message.answer(format_major_title("Archived events"))
    for archived in archived_events:
        await message.answer(
            format_archived_event_card(archived),
            reply_markup=archived_event_card_keyboard(
                archived,
                limit=limit,
            ),
        )


async def replace_with_archived_event_cards(
    message: Message,
    archived_events,
    *,
    limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> None:
    if not archived_events:
        await message.edit_text("Archive is empty.", reply_markup=None)
        return

    await message.edit_text(format_major_title("Archived events"), reply_markup=None)
    for archived in archived_events:
        await message.answer(
            format_archived_event_card(archived),
            reply_markup=archived_event_card_keyboard(
                archived,
                limit=limit,
            ),
        )


async def apply_update_by_record_id(
    message: Message,
    update_id: int,
    *,
    reviewer_user_id: str | None,
    label: str | None = None,
) -> None:
    try:
        result = approve_proposed_event_update(
            update_id,
            reviewer_user_id=reviewer_user_id,
        )
    except EventWriteError as error:
        await message.answer(f"Could not apply update: {escape(str(error))}")
        return

    if result is None:
        await message.answer("I could not find that pending update.")
        return

    label_text = f" <code>{escape(label or format_update_handle(update_id))}</code>"
    await message.answer(
        f"Applied update{label_text} to <b>{escape(result.event.name)}</b>."
    )
    await message.answer(format_event_detail(result.event))
    await send_channel_draft_preview(message, getattr(result, "channel_message", None))


async def apply_update_by_record_id_in_place(
    message: Message,
    update_id: int,
    *,
    reviewer_user_id: str | None,
    label: str | None = None,
) -> None:
    try:
        result = approve_proposed_event_update(
            update_id,
            reviewer_user_id=reviewer_user_id,
        )
    except EventWriteError as error:
        await message.edit_text(
            f"Could not apply update: {escape(str(error))}",
            reply_markup=None,
        )
        return

    if result is None:
        await message.edit_text("I could not find that pending update.", reply_markup=None)
        return

    label_text = f" <code>{escape(label or format_update_handle(update_id))}</code>"
    await message.edit_text(
        "\n\n".join(
            [
                f"Applied update{label_text} to <b>{escape(result.event.name)}</b>.",
                format_event_detail(result.event),
            ]
        ),
        reply_markup=None,
    )
    await send_channel_draft_preview(message, getattr(result, "channel_message", None))


async def partial_apply_update_by_record_id_in_place(
    message: Message,
    update_id: int,
    *,
    selected_fields: tuple[str, ...],
    reviewer_user_id: str | None,
) -> None:
    try:
        result = partial_apply_proposed_event_update(
            update_id,
            selected_fields=selected_fields,
            reviewer_user_id=reviewer_user_id,
        )
    except EventWriteError as error:
        await message.edit_text(
            f"Could not apply update: {escape(str(error))}",
            reply_markup=None,
        )
        return

    if result is None:
        await message.edit_text("I could not find that pending update.", reply_markup=None)
        return

    await message.edit_text(
        format_partial_apply_result(result),
        reply_markup=None,
    )
    await send_channel_draft_preview(message, getattr(result, "channel_message", None))


async def reject_update_by_record_id(
    message: Message,
    update_id: int,
    *,
    reviewer_user_id: str | None,
    label: str | None = None,
) -> None:
    update = reject_proposed_event_update(
        update_id,
        reviewer_user_id=reviewer_user_id,
    )
    if update is None:
        await message.answer("I could not find that pending update.")
        return

    label_text = f" <code>{escape(label or format_update_handle(update_id))}</code>"
    await message.answer(f"Rejected update{label_text}.")


async def reject_update_by_record_id_in_place(
    message: Message,
    update_id: int,
    *,
    reviewer_user_id: str | None,
    label: str | None = None,
) -> None:
    update = reject_proposed_event_update(
        update_id,
        reviewer_user_id=reviewer_user_id,
    )
    if update is None:
        await message.edit_text("I could not find that pending update.", reply_markup=None)
        return

    label_text = f" <code>{escape(label or format_update_handle(update_id))}</code>"
    await message.edit_text(
        f"Rejected update{label_text} for <code>{escape(update.event_id)}</code>.",
        reply_markup=None,
    )


@router.callback_query(F.data.startswith(SUGGESTION_ADD_CALLBACK_PREFIX))
async def handle_add_suggestion_callback(
    callback: CallbackQuery,
    state: FSMContext,
) -> None:
    if not await require_moderator_callback(callback):
        return

    suggestion_id, _sequence, _list_limit = parse_suggestion_action_callback_payload(
        (callback.data or "").removeprefix(SUGGESTION_ADD_CALLBACK_PREFIX)
    )
    if suggestion_id is None:
        await callback.answer("Suggestion button is invalid.", show_alert=True)
        return

    suggestion = get_event_suggestion(suggestion_id, status="pending")
    if suggestion is None:
        await callback.answer("Pending suggestion not found.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        f"Starting event review for <b>{escape(suggestion.event_name)}</b>...",
        reply_markup=None,
    )
    await start_add_event_from_suggestion_record(
        callback.message,
        state,
        suggestion,
        label=format_suggestion_handle(suggestion.id),
        announce=False,
    )


@router.callback_query(F.data.startswith(SUGGESTION_REMOVE_CALLBACK_PREFIX))
async def handle_reject_suggestion_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    suggestion_id, sequence, list_limit = parse_suggestion_action_callback_payload(
        (callback.data or "").removeprefix(SUGGESTION_REMOVE_CALLBACK_PREFIX)
    )
    if suggestion_id is None:
        await callback.answer("Suggestion button is invalid.", show_alert=True)
        return

    suggestion = get_event_suggestion(suggestion_id, status="pending")
    if suggestion is None:
        await callback.answer("Pending suggestion not found.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_suggestion_reject_confirmation(
            suggestion,
            label=format_suggestion_handle(suggestion.id),
        ),
        reply_markup=suggestion_reject_confirmation_keyboard(
            suggestion,
            list_limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(SUGGESTION_REMOVE_CONFIRM_CALLBACK_PREFIX))
async def handle_reject_suggestion_confirm_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    suggestion_id, _sequence, _list_limit = parse_suggestion_action_callback_payload(
        (callback.data or "").removeprefix(SUGGESTION_REMOVE_CONFIRM_CALLBACK_PREFIX)
    )
    if suggestion_id is None:
        await callback.answer("Confirm button is invalid.", show_alert=True)
        return

    suggestion = get_event_suggestion(suggestion_id, status="pending")
    if suggestion is None:
        await callback.answer("Pending suggestion not found.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    update_event_suggestion_status(suggestion.id, "removed")
    await callback.answer()
    label_text = f" <code>{format_suggestion_handle(suggestion.id)}</code>"
    await callback.message.edit_text(
        f"Rejected suggestion{label_text}: <b>{escape(suggestion.event_name)}</b>.",
        reply_markup=None,
    )


@router.callback_query(F.data.startswith(SUGGESTION_SHOW_CALLBACK_PREFIX))
async def handle_show_suggestion_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    _sequence, suggestion_id, list_limit = parse_suggestion_show_callback_payload(
        (callback.data or "").removeprefix(SUGGESTION_SHOW_CALLBACK_PREFIX)
    )
    if suggestion_id is None:
        await callback.answer("Suggestion button is invalid.", show_alert=True)
        return

    suggestion = get_event_suggestion(suggestion_id, status="pending")
    if suggestion is None:
        await callback.answer("Pending suggestion not found.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_suggestion_detail(suggestion),
        reply_markup=suggestion_detail_keyboard(
            suggestion,
            list_limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(SUGGESTION_CARD_CALLBACK_PREFIX))
async def handle_suggestion_card_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    suggestion_id, list_limit = parse_suggestion_card_callback_payload(
        (callback.data or "").removeprefix(SUGGESTION_CARD_CALLBACK_PREFIX)
    )
    if suggestion_id is None:
        await callback.answer("Suggestion button is invalid.", show_alert=True)
        return

    suggestion = get_event_suggestion(suggestion_id, status="pending")
    if suggestion is None:
        await callback.answer("Pending suggestion not found.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_suggestion_card(suggestion),
        reply_markup=suggestion_show_keyboard(
            suggestion,
            limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(SUGGESTION_LIST_CALLBACK_PREFIX))
async def handle_suggestion_list_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    try:
        limit = parse_suggestion_list_callback_payload(
            (callback.data or "").removeprefix(SUGGESTION_LIST_CALLBACK_PREFIX)
        )
    except ValueError:
        limit = SUGGESTION_LIST_DEFAULT_LIMIT
    suggestions = list_event_suggestions(limit=limit)
    await callback.answer()
    await replace_with_suggestion_cards(callback.message, suggestions, limit=limit)


@router.callback_query(F.data.startswith(UPDATE_SHOW_CALLBACK_PREFIX))
async def handle_show_update_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    payload = (callback.data or "").removeprefix(UPDATE_SHOW_CALLBACK_PREFIX)
    update_id, list_limit = parse_update_show_callback_payload(payload)
    if update_id is None:
        await callback.answer("Update button is invalid.", show_alert=True)
        return

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await callback.answer("Pending update not found.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_proposed_update_detail(update),
        reply_markup=proposed_update_detail_keyboard(
            update,
            list_limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(UPDATE_CARD_CALLBACK_PREFIX))
async def handle_update_card_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, list_limit = parse_update_action_callback_payload(
        (callback.data or "").removeprefix(UPDATE_CARD_CALLBACK_PREFIX)
    )
    if update_id is None:
        await callback.answer("Update button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await callback.answer("Pending update not found.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_proposed_update_card(update),
        reply_markup=proposed_update_show_keyboard(
            update,
            limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(UPDATE_LIST_CALLBACK_PREFIX))
async def handle_update_list_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    limit = parse_update_list_callback_payload(
        (callback.data or "").removeprefix(UPDATE_LIST_CALLBACK_PREFIX)
    )
    updates = list_proposed_event_updates(limit=limit)
    await callback.answer()
    await replace_with_proposed_update_cards(callback.message, updates, limit=limit)


@router.callback_query(F.data.startswith(UPDATE_APPLY_CALLBACK_PREFIX))
async def handle_apply_update_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, list_limit = parse_update_action_callback_payload(
        (callback.data or "").removeprefix(UPDATE_APPLY_CALLBACK_PREFIX)
    )
    if update_id is None:
        await callback.answer("Update button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await callback.answer("Pending update not found.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_update_review_confirmation(
            update,
            action="apply",
        ),
        reply_markup=proposed_update_confirmation_keyboard(
            update,
            action="apply",
            list_limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(UPDATE_REJECT_CALLBACK_PREFIX))
async def handle_reject_update_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, list_limit = parse_update_action_callback_payload(
        (callback.data or "").removeprefix(UPDATE_REJECT_CALLBACK_PREFIX)
    )
    if update_id is None:
        await callback.answer("Update button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await callback.answer("Pending update not found.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_update_review_confirmation(
            update,
            action="reject",
        ),
        reply_markup=proposed_update_confirmation_keyboard(
            update,
            action="reject",
            list_limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(UPDATE_PARTIAL_CALLBACK_PREFIX))
async def handle_partial_update_callback(callback: CallbackQuery) -> None:
    await show_partial_update_selection(
        callback,
        (callback.data or "").removeprefix(UPDATE_PARTIAL_CALLBACK_PREFIX),
    )


@router.callback_query(F.data.startswith(UPDATE_PARTIAL_TOGGLE_CALLBACK_PREFIX))
async def handle_partial_update_toggle_callback(callback: CallbackQuery) -> None:
    await show_partial_update_selection(
        callback,
        (callback.data or "").removeprefix(UPDATE_PARTIAL_TOGGLE_CALLBACK_PREFIX),
    )


async def show_partial_update_selection(callback: CallbackQuery, payload: str) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, list_limit, selected_mask = parse_update_partial_callback_payload(payload)
    if update_id is None:
        await callback.answer("Update button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await callback.answer("Pending update not found.", show_alert=True)
        return

    changed_fields = proposed_update_changed_field_names(update)
    if not changed_fields:
        await callback.answer("No changed fields to apply.", show_alert=True)
        return

    selected_fields = decode_update_field_mask(selected_mask, changed_fields)
    await callback.answer()
    await callback.message.edit_text(
        format_update_partial_selection(
            update,
            selected_fields=selected_fields,
        ),
        reply_markup=proposed_update_partial_keyboard(
            update,
            selected_fields=selected_fields,
            list_limit=list_limit,
        ),
    )


@router.callback_query(F.data.startswith(UPDATE_PARTIAL_CONFIRM_CALLBACK_PREFIX))
async def handle_partial_update_confirm_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, _list_limit, selected_mask = parse_update_partial_callback_payload(
        (callback.data or "").removeprefix(UPDATE_PARTIAL_CONFIRM_CALLBACK_PREFIX)
    )
    if update_id is None:
        await callback.answer("Confirm button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await callback.answer("Pending update not found.", show_alert=True)
        return

    changed_fields = proposed_update_changed_field_names(update)
    selected_fields = decode_update_field_mask(selected_mask, changed_fields)
    if not selected_fields:
        await callback.answer("Select at least one field.", show_alert=True)
        return

    await callback.answer()
    await callback.message.edit_text(
        format_update_partial_confirmation(
            update,
            selected_fields=selected_fields,
        ),
        reply_markup=proposed_update_partial_confirmation_keyboard(
            update,
            selected_fields=selected_fields,
        ),
    )


@router.callback_query(F.data.startswith(UPDATE_PARTIAL_APPLY_CALLBACK_PREFIX))
async def handle_partial_update_apply_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, _list_limit, selected_mask = parse_update_partial_callback_payload(
        (callback.data or "").removeprefix(UPDATE_PARTIAL_APPLY_CALLBACK_PREFIX)
    )
    if update_id is None:
        await callback.answer("Confirm button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    update = find_pending_update_by_record_id(update_id)
    if update is None:
        await callback.answer("Pending update not found.", show_alert=True)
        return

    changed_fields = proposed_update_changed_field_names(update)
    selected_fields = decode_update_field_mask(selected_mask, changed_fields)
    if not selected_fields:
        await callback.answer("Select at least one field.", show_alert=True)
        return

    await callback.answer()
    await partial_apply_update_by_record_id_in_place(
        callback.message,
        update_id,
        selected_fields=selected_fields,
        reviewer_user_id=str(callback.from_user.id),
    )


@router.callback_query(F.data.startswith(UPDATE_APPLY_CONFIRM_CALLBACK_PREFIX))
async def handle_apply_update_confirm_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, _list_limit = parse_update_action_callback_payload(
        (callback.data or "").removeprefix(UPDATE_APPLY_CONFIRM_CALLBACK_PREFIX)
    )
    if update_id is None:
        await callback.answer("Confirm button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await apply_update_by_record_id_in_place(
        callback.message,
        update_id,
        reviewer_user_id=str(callback.from_user.id),
    )


@router.callback_query(F.data.startswith(UPDATE_REJECT_CONFIRM_CALLBACK_PREFIX))
async def handle_reject_update_confirm_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    update_id, _list_limit = parse_update_action_callback_payload(
        (callback.data or "").removeprefix(UPDATE_REJECT_CONFIRM_CALLBACK_PREFIX)
    )
    if update_id is None:
        await callback.answer("Confirm button is invalid.", show_alert=True)
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    await callback.answer()
    await reject_update_by_record_id_in_place(
        callback.message,
        update_id,
        reviewer_user_id=str(callback.from_user.id),
    )


@router.callback_query(F.data == UPDATE_REVIEW_CANCEL_CALLBACK)
async def handle_update_review_cancel_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return

    await callback.answer("Cancelled.")
    if callback.message is not None:
        await callback.message.answer("Cancelled.")


@router.callback_query(F.data == CHANNEL_LIST_CALLBACK)
async def handle_channel_list_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return

    drafts = list_actionable_channel_messages(
        limit=10,
        database_url=get_settings().database_url,
    )
    await callback.answer()
    if not drafts:
        await callback.message.edit_text("No pending channel drafts.", reply_markup=None)
        return
    await callback.message.edit_text(format_major_title("Channel drafts"), reply_markup=None)
    for draft in drafts:
        await send_channel_draft_preview(callback.message, draft)


@router.callback_query(F.data.startswith(CHANNEL_PUBLISH_CALLBACK_PREFIX))
async def handle_channel_publish_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return
    message_id = parse_channel_message_callback(
        callback.data or "", CHANNEL_PUBLISH_CALLBACK_PREFIX
    )
    if message_id is None:
        await callback.answer("Channel draft button is invalid.", show_alert=True)
        return
    settings = get_settings()
    if not settings.telegram_channel_posting_enabled:
        await callback.answer("Channel publishing is disabled.", show_alert=True)
        return

    current = get_channel_message(message_id, database_url=settings.database_url)
    if current is None:
        await callback.answer("Channel draft not found.", show_alert=True)
        return
    if current.status == "ambiguous":
        await callback.answer(
            "Reconcile the unknown Telegram outcome before retrying.",
            show_alert=True,
        )
        return
    if current.status == "failed":
        approved = retry_channel_message(
            message_id,
            reviewer_user_id=str(callback.from_user.id),
            database_url=settings.database_url,
        )
    else:
        approved = approve_channel_message(
            message_id,
            reviewer_user_id=str(callback.from_user.id),
            database_url=settings.database_url,
        )
    if approved is None:
        await callback.answer("Channel draft not found.", show_alert=True)
        return
    result = await publish_channel_message(
        callback.bot,
        message_id,
        database_url=settings.database_url,
    )
    await callback.answer()
    if result is None:
        await callback.message.edit_text("Channel draft not found.", reply_markup=None)
        return
    await callback.message.edit_text(
        format_channel_delivery_result(result),
        reply_markup=None,
    )


@router.callback_query(F.data.startswith(CHANNEL_RECONCILE_CALLBACK_PREFIX))
async def handle_channel_reconcile_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return
    message_id = parse_channel_message_callback(
        callback.data or "", CHANNEL_RECONCILE_CALLBACK_PREFIX
    )
    if message_id is None:
        await callback.answer("Channel reconciliation button is invalid.", show_alert=True)
        return
    record = get_channel_message(
        message_id,
        database_url=get_settings().database_url,
    )
    if record is None or record.status != "ambiguous":
        await callback.answer("This delivery is no longer ambiguous.", show_alert=True)
        return
    await callback.answer()
    await callback.message.edit_text(
        format_channel_reconciliation_prompt(record),
        reply_markup=channel_reconciliation_keyboard(record.id),
    )


@router.callback_query(F.data.startswith(CHANNEL_RETRY_CONFIRMED_CALLBACK_PREFIX))
async def handle_channel_retry_confirmed_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return
    message_id = parse_channel_message_callback(
        callback.data or "", CHANNEL_RETRY_CONFIRMED_CALLBACK_PREFIX
    )
    if message_id is None:
        await callback.answer("Channel retry button is invalid.", show_alert=True)
        return
    settings = get_settings()
    if not settings.telegram_channel_posting_enabled:
        await callback.answer("Channel publishing is disabled.", show_alert=True)
        return
    reconciled = reconcile_ambiguous_channel_message(
        message_id,
        reviewer_user_id=str(callback.from_user.id),
        decision="absent_retry",
        database_url=settings.database_url,
    )
    if reconciled is None or reconciled.status != "reconciled_absent":
        await callback.answer("This delivery is no longer ambiguous.", show_alert=True)
        return
    result = await publish_channel_message(
        callback.bot,
        message_id,
        database_url=settings.database_url,
    )
    await callback.answer()
    if result is not None:
        await callback.message.edit_text(
            format_channel_delivery_result(result),
            reply_markup=None,
        )


@router.callback_query(F.data.startswith(CHANNEL_MARK_PUBLISHED_CALLBACK_PREFIX))
async def handle_channel_mark_published_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    if callback.message is None:
        await callback.answer("Message is not available.", show_alert=True)
        return
    message_id = parse_channel_message_callback(
        callback.data or "", CHANNEL_MARK_PUBLISHED_CALLBACK_PREFIX
    )
    if message_id is None:
        await callback.answer("Channel reconciliation button is invalid.", show_alert=True)
        return
    reconciled = reconcile_ambiguous_channel_message(
        message_id,
        reviewer_user_id=str(callback.from_user.id),
        decision="published",
        database_url=get_settings().database_url,
    )
    if reconciled is None or reconciled.status != "published":
        await callback.answer("This delivery is no longer ambiguous.", show_alert=True)
        return
    await callback.answer("Delivery marked as already published.")
    await callback.message.edit_text(
        format_channel_delivery_result(reconciled),
        reply_markup=None,
    )


@router.callback_query(F.data.startswith(CHANNEL_CANCEL_CALLBACK_PREFIX))
async def handle_channel_cancel_callback(callback: CallbackQuery) -> None:
    if not await require_moderator_callback(callback):
        return
    message_id = parse_channel_message_callback(
        callback.data or "", CHANNEL_CANCEL_CALLBACK_PREFIX
    )
    if message_id is None:
        await callback.answer("Channel draft button is invalid.", show_alert=True)
        return
    cancelled = cancel_channel_message(
        message_id,
        database_url=get_settings().database_url,
    )
    if cancelled is None:
        await callback.answer("Channel draft not found.", show_alert=True)
        return
    if cancelled.status in {"publishing", "ambiguous"}:
        await callback.answer(
            "Unknown deliveries must be reconciled, not cancelled.",
            show_alert=True,
        )
        return
    await callback.answer("Channel draft cancelled.")
    if callback.message is not None:
        await callback.message.edit_text(
            f"Channel draft <code>#{cancelled.id}</code> cancelled.",
            reply_markup=None,
        )


@router.callback_query(F.data == PANEL_CANCEL_CALLBACK)
async def handle_panel_cancel_callback(callback: CallbackQuery, state: FSMContext) -> None:
    if not await require_moderator_callback(callback):
        return

    await state.clear()
    await callback.answer("Cancelled.")
    if callback.message is not None:
        await callback.message.edit_text("Cancelled.", reply_markup=None)


@router.message(Command("reject_suggestion"))
async def handle_reject_suggestion(
    message: Message,
    command: CommandObject,
    state: FSMContext,
) -> None:
    if not await require_moderator(message):
        return

    suggestion_id = command.args or ""
    if not suggestion_id.strip():
        await state.set_state(RejectSuggestionStates.suggestion_id)
        await message.answer(
            waiting_prompt("Reject suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    await reject_suggestion_by_record_id(message, suggestion_id)


@router.message(RejectSuggestionStates.suggestion_id)
async def handle_reject_suggestion_id(message: Message, state: FSMContext) -> None:
    if not await require_moderator(message):
        return
    if await reject_guided_flow_command(message):
        return

    suggestion_id = text_value(message)
    if not suggestion_id:
        await message.answer(
            waiting_prompt("Reject suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    await reject_suggestion_by_record_id(message, suggestion_id)
    await state.clear()


async def reject_suggestion_by_record_id(message: Message, value: str) -> None:
    suggestion_id = parse_suggestion_record_id(value)
    if suggestion_id is None:
        await message.answer(
            waiting_prompt("Reject suggestion", "suggestion ID", example="#1"),
            reply_markup=dialog_keyboard(),
        )
        return

    suggestion = find_pending_suggestion_by_record_id(suggestion_id)
    if suggestion is None:
        await message.answer(
            f"I could not find pending suggestion "
            f"<code>{format_suggestion_handle(suggestion_id)}</code>."
        )
        return

    await message.answer(
        format_suggestion_reject_confirmation(
            suggestion,
            label=format_suggestion_handle(suggestion.id),
        ),
        reply_markup=suggestion_reject_confirmation_keyboard(
            suggestion,
            list_limit=SUGGESTION_LIST_DEFAULT_LIMIT,
        ),
    )


def pending_suggestion_by_number(number: int):
    if number < 1:
        return None

    suggestions = list_event_suggestions(limit=EVENT_SUGGESTION_MAX_PENDING_TOTAL)
    if number > len(suggestions):
        return None

    return suggestions[number - 1]


def find_pending_suggestion_by_record_id(suggestion_id: int):
    return get_event_suggestion(suggestion_id, status="pending")


def find_pending_update_by_record_id(update_id: int) -> ProposedEventUpdateRecord | None:
    return get_proposed_event_update(update_id, status="pending")


def text_value(message: Message) -> str:
    return (message.text or "").strip()


def is_unexpected_guided_flow_command(value: str) -> bool:
    stripped = value.strip()
    if not stripped.startswith("/"):
        return False

    command = stripped.split(maxsplit=1)[0].split("@", maxsplit=1)[0].lower()
    return command != "/cancel"


async def reject_guided_flow_command(message: Message) -> bool:
    if not is_unexpected_guided_flow_command(text_value(message)):
        return False

    await message.answer(
        "Only /cancel is accepted while this dialog is waiting for input.",
        reply_markup=dialog_keyboard(),
    )
    return True


def message_user_id(message: Message) -> str | None:
    user = getattr(message, "from_user", None)
    user_id = getattr(user, "id", None)
    return str(user_id) if user_id is not None else None


async def require_moderator_callback(callback: CallbackQuery) -> bool:
    user = callback.from_user
    if is_moderator_account(user.id, user.username):
        return True

    await callback.answer("This action is available to moderators only.", show_alert=True)
    return False


def draft_to_state(draft: EventProfileDraft) -> dict[str, object]:
    regions = normalize_draft_regions(draft.regions)
    return {
        "source_url": draft.source_url,
        "name": draft.name,
        "public_id": normalize_draft_public_id(draft.public_id),
        "city": draft.city,
        "country": draft.country,
        "timezone": resolve_timezone(
            draft.timezone,
            country=draft.country,
            regions=regions or (),
            city=draft.city,
        ),
        "event_date": draft.event_date,
        "distances": normalize_draft_distances(draft.distances),
        "regions": regions,
        "official_url": draft.official_url or draft.source_url,
        "registration_url": draft.registration_url,
        "registration_status": "unknown",
        "registration_open_at": None,
        "registration_open_precision": "unknown",
        "registration_close_at": None,
        "registration_url_candidates": tuple(
            candidate.as_pair for candidate in draft.registration_url_candidates
        ),
    }


PARENTHESIZED_ANNOTATION = re.compile(r"\([^()]*\)")


def normalize_draft_distances(values: tuple[str, ...]) -> tuple[str, ...] | None:
    """Map draft distance texts onto the manual-input vocabulary.

    Each value goes through the exact parser the guided distance step uses
    (retried once with parenthesized annotations such as "(42.195 km)"
    stripped). Values the parser rejects are dropped; when nothing survives
    the field is left empty so the guided step asks the moderator.
    """

    distances: list[str] = []
    for value in values:
        for candidate in (value, PARENTHESIZED_ANNOTATION.sub(" ", value)):
            try:
                distances.extend(parse_distances(candidate))
            except ValueError:
                continue
            break
    return tuple(dict.fromkeys(distances)) or None


def normalize_draft_regions(values: tuple[str, ...]) -> tuple[str, ...] | None:
    """Keep only draft region texts the manual-input parser accepts."""

    regions: list[str] = []
    for value in values:
        try:
            regions.extend(parse_regions(value))
        except ValueError:
            continue
    return tuple(dict.fromkeys(regions)) or None


def normalize_draft_public_id(value: str | None) -> str | None:
    """Normalize a draft public ID with the manual-input rules, or drop it."""

    if not value:
        return None
    normalized = normalize_event_id(value)
    if public_id_distance_code(normalized) not in DISTANCE_CODE_TO_KEY:
        return None
    return normalized


def format_draft_summary(
    draft: EventProfileDraft,
    *,
    run_id: str,
    timezone: str | None = None,
    located: bool = False,
) -> str:
    lines = [
        format_major_title("Draft extracted from URL"),
        "",
        format_field_line("Confidence", f"{draft.confidence:.2f}"),
        format_field_line("Name", draft.name),
        format_field_line("Captured page", draft.source_url),
    ]
    if located:
        lines.append(
            f"Located via web search: {escape(source_domain(draft.source_url))} "
            "— verify this is the official site."
        )
    if timezone and timezone != draft.timezone:
        lines.append(format_field_line("Timezone", f"{timezone} (derived)"))
    if draft.summary:
        lines.append(format_bounded_field_line("Summary", draft.summary, max_html_chars=400))
    lines.append(format_field_line("Run ID", run_id, kind="id"))
    lines.extend(["", "I will ask you to confirm or correct each field."])
    return "\n".join(lines)


def format_refresh_outcome(result: ResearchJobResult) -> str:
    lines = [
        "<b>Registration check</b>",
        "",
        escape(research_outcome_headline(result), quote=False),
    ]
    if result.status.detail:
        lines.append(format_bounded_field_line("Detail", result.status.detail, max_html_chars=700))
    lines.append(format_field_line("Run ID", result.run_id, kind="id"))
    return "\n".join(lines)


def format_profile_failure(result: ProfileJobResult) -> str:
    lines = [
        "<b>Event page parsing</b>",
        "",
        escape(research_outcome_headline(result), quote=False),
        "No draft was produced.",
    ]
    if result.status.detail:
        lines.append(format_bounded_field_line("Detail", result.status.detail, max_html_chars=700))
    lines.append(format_field_line("Run ID", result.run_id, kind="id"))
    return "\n".join(lines)


def _append_researcher_source_check(
    lines: list[str],
    evidence: str | tuple[str, ...] | list[str] | None,
) -> None:
    block = format_researcher_source_check(parse_researcher_provenance(evidence))
    if block:
        lines.extend(["", block])


def _researcher_suggestion_evidence(suggestion) -> str | None:
    return suggestion.note if _researcher_suggestion_provenance(suggestion) else None


def _researcher_suggestion_provenance(suggestion) -> ResearcherProvenance | None:
    if suggestion.source != "system":
        return None
    return parse_researcher_provenance(suggestion.note)


def format_stored_evidence(evidence: tuple[str, ...] | list[str]) -> str:
    """Render legacy queue-row evidence lines verbatim, escaped and unparsed."""

    lines = ["<b>Evidence</b>"]
    lines.extend(
        escape(str(line).strip(), quote=False)
        for line in evidence
        if str(line).strip()
    )
    if len(lines) == 1:
        lines.append("unknown")
    return "\n".join(lines)


async def warn_existing_url_events(message: Message, url: str) -> None:
    events = list_events_by_url(url)
    if not events:
        return

    await message.answer(format_existing_url_warning(events))


def format_existing_url_warning(events) -> str:
    event_lines = [
        f"- <b>{escape(event.name)}</b> | "
        f"{format_field_line('ID', event.public_id, kind='id')}"
        for event in events
    ]
    return (
        "⚠️ <b>Warning</b>: this URL is already used by tracked event(s):\n"
        + "\n".join(event_lines)
        + "\n\nYou can continue if this is another distance or related event."
    )


def format_existing_id_warning(event) -> str:
    return (
        "⚠️ <b>Warning</b>: this event ID is already tracked:\n"
        f"<b>{escape(event.name)}</b>\n"
        f"{format_field_line('ID', event.public_id, kind='id')}\n"
        "Send another public ID, or cancel this flow."
    )


def format_archive_event_confirmation(event) -> str:
    return (
        f"{format_event_detail(event)}\n\n"
        "<b>Confirm archive</b>\n"
        "This will archive exactly this event from active tracking."
    )


def is_archive_event_confirmation(value: str) -> bool:
    return value.strip().casefold() == "archive"


def archive_event_confirmation_keyboard(public_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Archive",
                    callback_data=archive_event_callback(public_id),
                ),
                InlineKeyboardButton(
                    text="Cancel",
                    callback_data=PANEL_CANCEL_CALLBACK,
                ),
            ]
        ]
    )


def archive_event_callback(public_id: str) -> str:
    return f"{ARCHIVE_EVENT_CALLBACK_PREFIX}{public_id}"


def format_restore_event_confirmation(event: TrackedEvent) -> str:
    return (
        f"{format_event_detail(event)}\n\n"
        "<b>Confirm restore</b>\n"
        "This will restore exactly this event to active tracking."
    )


def restore_event_confirmation_keyboard(
    public_id: str,
    *,
    list_limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Confirm",
                    callback_data=restore_event_confirm_callback(public_id),
                ),
                InlineKeyboardButton(
                    text="Back",
                    callback_data=archive_show_callback(
                        public_id,
                        limit=list_limit,
                    ),
                ),
            ]
        ]
    )


def restore_event_confirm_callback(public_id: str) -> str:
    return f"{RESTORE_CONFIRM_CALLBACK_PREFIX}{public_id}"


def format_delete_event_confirmation(event) -> str:
    return (
        f"{format_event_detail(event)}\n\n"
        "<b>Delete event</b>\n"
        "This will permanently delete exactly this event and its stored child rows. "
        "It will not appear in the archive and cannot be restored."
    )


def is_delete_event_confirmation(value: str, event_id: str) -> bool:
    return value.strip().casefold() == f"delete {event_id.casefold()}"


def format_delete_event_final_confirmation(event) -> str:
    return (
        f"{format_event_detail(event)}\n\n"
        "<b>Confirm permanent deletion</b>\n"
        "This is the final confirmation. The event cannot be restored after this action."
    )


def delete_event_preview_keyboard(public_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Delete",
                    callback_data=delete_event_callback(public_id),
                ),
                InlineKeyboardButton(
                    text="Cancel",
                    callback_data=PANEL_CANCEL_CALLBACK,
                ),
            ]
        ]
    )


def delete_event_confirmation_keyboard(public_id: str) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Confirm",
                    callback_data=delete_event_confirm_callback(public_id),
                ),
                InlineKeyboardButton(
                    text="Back",
                    callback_data=delete_event_preview_callback(public_id),
                ),
            ]
        ]
    )


def delete_event_preview_callback(public_id: str) -> str:
    return f"{DELETE_EVENT_PREVIEW_CALLBACK_PREFIX}{public_id}"


def delete_event_callback(public_id: str) -> str:
    return f"{DELETE_EVENT_CALLBACK_PREFIX}{public_id}"


def delete_event_confirm_callback(public_id: str) -> str:
    return f"{DELETE_EVENT_CONFIRM_CALLBACK_PREFIX}{public_id}"


def format_archived_events(archived_events) -> str:
    lines = [format_major_title("Archived events")]
    for archived in archived_events:
        lines.extend(["", format_archived_event_card(archived)])

    return "\n".join(lines)


def format_archived_event_card(archived) -> str:
    event = archived.event
    date = event.event_date or "date TBA"
    removed_at = archived.removed_at or "unknown"
    return "\n".join(
        [
            f"<b>{escape(event.name)}</b>",
            format_field_line("ID", event.public_id, kind="id"),
            f"{escape(event.location)} | {escape(event.distance_label)} | {escape(date)}",
            format_field_line("Removed", removed_at),
        ]
    )


def archived_events_keyboard(
    archived_events,
    *,
    limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Show",
                    callback_data=archive_show_callback(
                        archived.event.public_id,
                        limit=limit,
                    ),
                )
            ]
            for archived in archived_events
        ]
    )


def archived_event_card_keyboard(
    archived,
    *,
    limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Show",
                    callback_data=archive_show_callback(
                        archived.event.public_id,
                        limit=limit,
                    ),
                )
            ]
        ]
    )


def format_archived_event_detail(archived) -> str:
    event = archived.event
    removed_at = archived.removed_at or "unknown"
    return "\n".join(
        [
            format_event_detail(event),
            "",
            format_field_line("Removed", removed_at),
        ]
    )


def archived_event_detail_keyboard(
    archived,
    *,
    list_limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    public_id = archived.event.public_id
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Restore",
                    callback_data=restore_event_callback(
                        public_id,
                        list_limit=list_limit,
                    ),
                ),
                InlineKeyboardButton(
                    text="Delete",
                    callback_data=delete_event_preview_callback(public_id),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Back",
                    callback_data=archive_list_callback(list_limit),
                ),
            ],
        ]
    )


def archive_list_callback(limit: int = ARCHIVE_LIST_DEFAULT_LIMIT) -> str:
    return f"{ARCHIVE_LIST_CALLBACK_PREFIX}{limit}"


def archive_show_callback(
    public_id: str,
    *,
    limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{ARCHIVE_SHOW_CALLBACK_PREFIX}{public_id}:{limit}"


def restore_event_callback(
    public_id: str,
    *,
    list_limit: int = ARCHIVE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{RESTORE_EVENT_CALLBACK_PREFIX}{public_id}:{list_limit}"


def format_suggestion_queue(
    suggestions,
    *,
    start: int = 1,
    title: str = "Pending suggestion",
) -> str:
    lines = [format_major_title(title)]
    for suggestion in suggestions:
        lines.extend(["", format_suggestion_card(suggestion)])

    return "\n".join(lines)


def format_suggestion_card(suggestion) -> str:
    lines = [
        f"<b>Suggestion {escape(format_suggestion_handle(suggestion.id))}</b>",
        format_field_line("Name", suggestion.event_name),
        format_field_line(
            "Distances",
            format_distance_input_value(suggestion.distances),
            kind="tag",
        ),
    ]

    return "\n".join(lines)


def suggestion_queue_keyboard(
    suggestions,
    *,
    start: int = 1,
    limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Show",
                    callback_data=suggestion_show_callback(
                        suggestion.id,
                        list_limit=limit,
                    ),
                ),
            ]
            for suggestion in suggestions
        ]
    )


def suggestion_show_keyboard(
    suggestion,
    *,
    limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Show",
                    callback_data=suggestion_show_callback(
                        suggestion.id,
                        list_limit=limit,
                    ),
                ),
            ]
        ]
    )


def format_suggestion_detail(suggestion, *, sequence: int | None = None) -> str:
    provenance = _researcher_suggestion_provenance(suggestion)
    if provenance is not None:
        lines = [
            format_major_title(f"Suggestion {format_suggestion_handle(suggestion.id)}"),
            "",
            format_bounded_field_line("Name", suggestion.event_name, max_html_chars=300),
            format_bounded_field_line(
                "URL",
                suggestion.url or "unknown",
                max_html_chars=600,
            ),
            format_bounded_field_line(
                "Distances",
                format_distance_input_value(suggestion.distances),
                kind="tag",
                max_html_chars=200,
            ),
            format_field_line("From", "Researcher worker"),
        ]
        lines.extend(["", format_researcher_source_check(provenance)])
        return "\n".join(lines)

    lines = [
        format_major_title(f"Suggestion {format_suggestion_handle(suggestion.id)}"),
        "",
        format_field_line("Name", suggestion.event_name),
        format_field_line("URL", suggestion.url or "unknown"),
        format_field_line(
            "Distances",
            format_distance_input_value(suggestion.distances),
            kind="tag",
        ),
        format_field_line("From", format_submitter(suggestion)),
    ]
    if suggestion.note:
        lines.append(format_field_line("Note", suggestion.note))

    return "\n".join(lines)


def suggestion_detail_keyboard(
    suggestion,
    *,
    sequence: int | None = None,
    list_limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Apply",
                    callback_data=suggestion_add_callback(
                        suggestion.id,
                        sequence=sequence,
                        list_limit=list_limit,
                    ),
                ),
                InlineKeyboardButton(
                    text="Reject",
                    callback_data=suggestion_remove_callback(
                        suggestion.id,
                        sequence=sequence,
                        list_limit=list_limit,
                    ),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Back",
                    callback_data=suggestion_card_callback(
                        suggestion.id,
                        list_limit=list_limit,
                    ),
                ),
            ],
        ]
    )


def format_suggestion_reject_confirmation(suggestion, *, label: str | None = None) -> str:
    lines = [
        "<b>Confirm suggestion rejection</b>",
        format_field_line("Suggestion", suggestion.event_name),
    ]
    if label:
        lines.append(format_field_line("Suggestion ID", label, kind="id"))
    lines.append("This will reject the suggestion and remove it from the pending queue.")
    _append_researcher_source_check(
        lines,
        _researcher_suggestion_evidence(suggestion),
    )
    return "\n".join(lines)


def format_event_added_confirmation(
    *,
    from_suggestion: bool,
    suggestion_note: str | None = None,
) -> str:
    lines = [
        (
            "Event added. The source suggestion was removed from the pending queue."
            if from_suggestion
            else "Event added."
        )
    ]
    _append_researcher_source_check(
        lines,
        suggestion_note,
    )
    return "\n".join(lines)


def suggestion_reject_confirmation_keyboard(
    suggestion,
    *,
    sequence: int | None = None,
    list_limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Confirm",
                    callback_data=suggestion_remove_confirm_callback(
                        suggestion.id,
                        sequence=sequence,
                        list_limit=list_limit,
                    ),
                ),
                InlineKeyboardButton(
                    text="Back",
                    callback_data=suggestion_show_callback(
                        suggestion.id,
                        list_limit=list_limit,
                    ),
                ),
            ]
        ]
    )


def suggestion_list_callback(limit: int = SUGGESTION_LIST_DEFAULT_LIMIT) -> str:
    return f"{SUGGESTION_LIST_CALLBACK_PREFIX}{limit}"


def suggestion_card_callback(
    suggestion_id: int,
    *,
    list_limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{SUGGESTION_CARD_CALLBACK_PREFIX}{suggestion_id}:{list_limit}"


def suggestion_show_callback(
    suggestion_id: int,
    *,
    list_limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{SUGGESTION_SHOW_CALLBACK_PREFIX}{suggestion_id}:{list_limit}"


def suggestion_add_callback(
    suggestion_id: int,
    *,
    sequence: int | None = None,
    list_limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> str:
    sequence_value = sequence or 0
    return f"{SUGGESTION_ADD_CALLBACK_PREFIX}{suggestion_id}:{sequence_value}:{list_limit}"


def suggestion_remove_callback(
    suggestion_id: int,
    *,
    sequence: int | None = None,
    list_limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> str:
    sequence_value = sequence or 0
    return f"{SUGGESTION_REMOVE_CALLBACK_PREFIX}{suggestion_id}:{sequence_value}:{list_limit}"


def suggestion_remove_confirm_callback(
    suggestion_id: int,
    *,
    sequence: int | None = None,
    list_limit: int = SUGGESTION_LIST_DEFAULT_LIMIT,
) -> str:
    sequence_value = sequence or 0
    return (
        f"{SUGGESTION_REMOVE_CONFIRM_CALLBACK_PREFIX}"
        f"{suggestion_id}:{sequence_value}:{list_limit}"
    )


def format_moderator_status(
    *,
    pending_updates: int,
    pending_suggestions: int,
    pending_channel_messages: int = 0,
) -> str:
    lines = [
        format_major_title("Todo"),
        format_field_line("Updates", pending_updates),
        format_field_line("Suggestion", pending_suggestions),
    ]
    if pending_channel_messages:
        lines.append(format_field_line("Channel drafts", pending_channel_messages))
    return "\n".join(lines)


def todo_keyboard(
    *,
    pending_updates: int,
    pending_suggestions: int,
    pending_channel_messages: int = 0,
) -> InlineKeyboardMarkup | None:
    rows = []
    if pending_updates:
        rows.append(
            [
                InlineKeyboardButton(
                    text="List update",
                    callback_data=proposed_update_list_callback(),
                )
            ]
        )
    if pending_suggestions:
        rows.append(
            [
                InlineKeyboardButton(
                    text="List suggestion",
                    callback_data=suggestion_list_callback(),
                )
            ]
        )
    if pending_channel_messages:
        rows.append(
            [
                InlineKeyboardButton(
                    text="Channel drafts",
                    callback_data=CHANNEL_LIST_CALLBACK,
                )
            ]
        )

    return InlineKeyboardMarkup(inline_keyboard=rows) if rows else None


async def send_channel_draft_preview(
    message: Message,
    draft: ChannelMessageRecord | None,
) -> None:
    if draft is None:
        return
    await message.answer(
        format_channel_draft_preview(draft),
        reply_markup=channel_draft_keyboard(draft.id, status=draft.status),
    )


def format_channel_draft_preview(draft: ChannelMessageRecord) -> str:
    return "\n\n".join(
        [
            "\n".join(
                [
                    f"<b>✨ Channel draft #{draft.id}</b>",
                    format_field_line("Type", draft.message_type),
                    format_field_line("Status", draft.status),
                ]
            ),
            draft.text,
        ]
    )


def channel_draft_keyboard(
    message_id: int,
    *,
    status: str = "pending_review",
) -> InlineKeyboardMarkup:
    if status == "ambiguous":
        return InlineKeyboardMarkup(
            inline_keyboard=[
                [
                    InlineKeyboardButton(
                        text="Reconcile delivery",
                        callback_data=f"{CHANNEL_RECONCILE_CALLBACK_PREFIX}{message_id}",
                    )
                ]
            ]
        )
    action_text = "Retry" if status == "failed" else "Publish"
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text=action_text,
                    callback_data=f"{CHANNEL_PUBLISH_CALLBACK_PREFIX}{message_id}",
                ),
                InlineKeyboardButton(
                    text="Cancel",
                    callback_data=f"{CHANNEL_CANCEL_CALLBACK_PREFIX}{message_id}",
                ),
            ]
        ]
    )


def format_channel_reconciliation_prompt(draft: ChannelMessageRecord) -> str:
    return (
        f"<b>Reconcile channel message #{draft.id}</b>\n\n"
        "Telegram may have accepted this message even though the bot did not receive "
        "a definitive response. Check the target channel first, then record exactly one "
        "outcome below."
    )


def channel_reconciliation_keyboard(message_id: int) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Confirmed absent — retry",
                    callback_data=f"{CHANNEL_RETRY_CONFIRMED_CALLBACK_PREFIX}{message_id}",
                )
            ],
            [
                InlineKeyboardButton(
                    text="Already published",
                    callback_data=f"{CHANNEL_MARK_PUBLISHED_CALLBACK_PREFIX}{message_id}",
                )
            ],
        ]
    )


def parse_channel_message_callback(value: str, prefix: str) -> int | None:
    raw_id = value.removeprefix(prefix)
    return int(raw_id) if raw_id.isdigit() else None


def format_channel_delivery_result(result: ChannelMessageRecord) -> str:
    if result.status == "published":
        if result.telegram_message_id is None:
            return (
                f"Channel message <code>#{result.id}</code> was marked as already "
                "published after manual reconciliation."
            )
        return (
            f"Published channel message <code>#{result.id}</code> "
            f"as Telegram message <code>{result.telegram_message_id}</code>."
        )
    if result.status == "ambiguous":
        return (
            f"Channel message <code>#{result.id}</code> has ambiguous delivery. "
            "It will not be retried automatically; verify the channel manually."
        )
    return (
        f"Channel message <code>#{result.id}</code> was not published. "
        f"Status: {escape(result.status)}."
    )


def format_proposed_update_list(updates: tuple[ProposedEventUpdateRecord, ...]) -> str:
    lines = [format_major_title("Pending updates")]
    for update in updates:
        lines.extend(["", format_proposed_update_card(update)])

    return "\n".join(lines)


def format_proposed_update_card(update: ProposedEventUpdateRecord) -> str:
    lines = [
        f"<b>Update {escape(format_update_handle(update.id))}</b>",
        format_field_line("Event ID", update.event_id, kind="id"),
        format_field_line("Type", update.update_type),
        format_field_line("Confidence", f"{update.confidence:.2f}"),
    ]
    changed_fields = proposed_update_changed_field_names(update)
    if changed_fields:
        lines.append(format_field_line("Fields", ", ".join(changed_fields)))
    elif update.change_summary and not is_generic_update_summary(update.change_summary):
        lines.append(format_field_line("Summary", update.change_summary))

    return "\n".join(lines)


def proposed_update_list_keyboard(
    updates: tuple[ProposedEventUpdateRecord, ...],
    *,
    limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Show",
                    callback_data=proposed_update_show_callback(
                        update.id,
                        list_limit=limit,
                    ),
                )
            ]
            for update in updates
        ]
    )


def proposed_update_show_keyboard(
    update: ProposedEventUpdateRecord,
    *,
    limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Show",
                    callback_data=proposed_update_show_callback(
                        update.id,
                        list_limit=limit,
                    ),
                )
            ]
        ]
    )


def proposed_update_detail_keyboard(
    update: ProposedEventUpdateRecord,
    *,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Apply",
                    callback_data=proposed_update_apply_callback(
                        update.id,
                        list_limit=list_limit,
                    ),
                ),
                InlineKeyboardButton(
                    text="Partial",
                    callback_data=proposed_update_partial_callback(
                        update.id,
                        list_limit=list_limit,
                    ),
                ),
                InlineKeyboardButton(
                    text="Reject",
                    callback_data=proposed_update_reject_callback(
                        update.id,
                        list_limit=list_limit,
                    ),
                ),
            ],
            [
                InlineKeyboardButton(
                    text="Back",
                    callback_data=proposed_update_card_callback(
                        update.id,
                        list_limit=list_limit,
                    ),
                ),
            ]
        ]
    )


def format_update_partial_selection(
    update: ProposedEventUpdateRecord,
    *,
    selected_fields: tuple[str, ...],
) -> str:
    lines = [
        format_major_title(f"Partial apply {format_update_handle(update.id)}"),
        "",
        format_field_line("Event ID", update.event_id, kind="id"),
        "Choose fields to apply.",
    ]
    if selected_fields:
        lines.append(format_field_line("Selected", ", ".join(selected_fields)))

    changes = proposed_update_changes(update)
    if changes:
        lines.extend(["", "<b>What's changed</b>"])
        lines.extend(changes)

    return "\n".join(lines)


def proposed_update_partial_keyboard(
    update: ProposedEventUpdateRecord,
    *,
    selected_fields: tuple[str, ...],
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    changed_fields = proposed_update_changed_field_names(update)
    selected = set(selected_fields)
    rows = [
        [
            InlineKeyboardButton(
                text=f"{'✅' if field in selected else '⬜'} {field}",
                callback_data=proposed_update_partial_toggle_callback(
                    update.id,
                    field,
                    selected_fields=selected_fields,
                    changed_fields=changed_fields,
                    list_limit=list_limit,
                ),
            )
        ]
        for field in changed_fields
    ]

    action_row = []
    if selected_fields:
        action_row.append(
            InlineKeyboardButton(
                text="Confirm",
                callback_data=proposed_update_partial_confirm_callback(
                    update.id,
                    selected_fields=selected_fields,
                    changed_fields=changed_fields,
                    list_limit=list_limit,
                ),
            )
        )
    action_row.append(
        InlineKeyboardButton(
            text="Back",
            callback_data=proposed_update_show_callback(
                update.id,
                list_limit=list_limit,
            ),
        )
    )
    rows.append(action_row)
    return InlineKeyboardMarkup(inline_keyboard=rows)


def format_update_partial_confirmation(
    update: ProposedEventUpdateRecord,
    *,
    selected_fields: tuple[str, ...],
) -> str:
    changed_fields = proposed_update_changed_field_names(update)
    remaining_fields = tuple(field for field in changed_fields if field not in selected_fields)
    lines = [
        format_major_title(f"Confirm partial apply {format_update_handle(update.id)}"),
        "",
        format_field_line("Event ID", update.event_id, kind="id"),
        format_field_line("Apply fields", ", ".join(selected_fields)),
    ]
    if remaining_fields:
        lines.append(format_field_line("Keep pending", ", ".join(remaining_fields)))
        lines.append(
            "This will apply selected fields and create a new pending update for the rest."
        )
    else:
        lines.append("This will apply selected fields and close the update.")

    _append_researcher_source_check(
        lines,
        update.evidence,
    )
    return "\n".join(lines)


def format_partial_apply_result(result) -> str:
    lines = [
        f"Partially applied update <code>{escape(format_update_handle(result.update.id))}</code> "
        f"to <b>{escape(result.event.name)}</b>.",
        format_field_line("Applied fields", ", ".join(result.applied_fields)),
    ]
    if result.follow_up_update is not None:
        lines.append(
            format_field_line(
                "New pending update",
                format_update_handle(result.follow_up_update.id),
                kind="id",
            )
        )
        lines.append(format_field_line("Remaining fields", ", ".join(result.remaining_fields)))

    lines.extend(["", format_event_detail(result.event)])
    return "\n".join(lines)


def proposed_update_partial_confirmation_keyboard(
    update: ProposedEventUpdateRecord,
    *,
    selected_fields: tuple[str, ...],
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    changed_fields = proposed_update_changed_field_names(update)
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Confirm",
                    callback_data=proposed_update_partial_apply_callback(
                        update.id,
                        selected_fields=selected_fields,
                        changed_fields=changed_fields,
                        list_limit=list_limit,
                    ),
                ),
                InlineKeyboardButton(
                    text="Cancel",
                    callback_data=proposed_update_partial_callback(
                        update.id,
                        selected_fields=selected_fields,
                        changed_fields=changed_fields,
                        list_limit=list_limit,
                    ),
                ),
            ]
        ]
    )


def format_update_review_confirmation(
    update: ProposedEventUpdateRecord,
    *,
    action: str,
) -> str:
    action_label = "Apply" if action == "apply" else "Reject"
    consequence = (
        "This will apply the proposed fields to the tracked event."
        if action == "apply"
        else "This will reject the proposal without changing event data."
    )
    lines = [
        format_major_title(
            f"Confirm {action_label.lower()} {format_update_handle(update.id)}"
        ),
        "",
        format_field_line("Event ID", update.event_id, kind="id"),
        format_field_line("Type", update.update_type),
    ]
    changed_field_count = max(1, len(proposed_update_changed_field_names(update)))
    changes = proposed_update_changes(
        update,
        max_value_html_chars=min(450, max(120, 1_600 // (2 * changed_field_count))),
    )
    if changes:
        lines.extend(["", "<b>What's changed</b>"])
        lines.extend(changes)
    elif proposed_update_has_field_values(update):
        lines.extend(["", PROPOSED_VALUES_MATCH_STORED_NOTE])
    lines.extend(["", consequence])
    provenance = parse_researcher_provenance(update.evidence)
    if provenance is not None:
        base = "\n".join(lines)
        source_check = format_researcher_source_check(
            provenance,
            max_html_chars=4_096 - len(base) - 2,
        )
        if source_check:
            lines.extend(["", source_check])
    return "\n".join(lines)


def proposed_update_confirmation_keyboard(
    update: ProposedEventUpdateRecord,
    *,
    action: str,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> InlineKeyboardMarkup:
    confirm_callback = (
        proposed_update_apply_confirm_callback(
            update.id,
            list_limit=list_limit,
        )
        if action == "apply"
        else proposed_update_reject_confirm_callback(
            update.id,
            list_limit=list_limit,
        )
    )
    return InlineKeyboardMarkup(
        inline_keyboard=[
            [
                InlineKeyboardButton(
                    text="Confirm",
                    callback_data=confirm_callback,
                ),
                InlineKeyboardButton(
                    text="Cancel",
                    callback_data=proposed_update_show_callback(
                        update.id,
                        list_limit=list_limit,
                    ),
                ),
            ]
        ]
    )


def proposed_update_list_callback(limit: int = UPDATE_LIST_DEFAULT_LIMIT) -> str:
    return f"{UPDATE_LIST_CALLBACK_PREFIX}{limit}"


def proposed_update_card_callback(
    update_id: int,
    *,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{UPDATE_CARD_CALLBACK_PREFIX}{update_id}:{list_limit}"


def proposed_update_show_callback(
    update_id: int,
    *,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{UPDATE_SHOW_CALLBACK_PREFIX}{update_id}:{list_limit}"


def proposed_update_apply_callback(
    update_id: int,
    *,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{UPDATE_APPLY_CALLBACK_PREFIX}{update_id}:{list_limit}"


def proposed_update_reject_callback(
    update_id: int,
    *,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{UPDATE_REJECT_CALLBACK_PREFIX}{update_id}:{list_limit}"


def proposed_update_partial_callback(
    update_id: int,
    *,
    selected_fields: tuple[str, ...] = (),
    changed_fields: list[str] | tuple[str, ...] = (),
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    mask = encode_update_field_mask(selected_fields, changed_fields)
    return f"{UPDATE_PARTIAL_CALLBACK_PREFIX}{update_id}:{list_limit}:{mask}"


def proposed_update_partial_toggle_callback(
    update_id: int,
    field: str,
    *,
    selected_fields: tuple[str, ...],
    changed_fields: list[str] | tuple[str, ...],
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    selected = set(selected_fields)
    if field in selected:
        selected.remove(field)
    else:
        selected.add(field)
    mask = encode_update_field_mask(tuple(selected), changed_fields)
    return f"{UPDATE_PARTIAL_TOGGLE_CALLBACK_PREFIX}{update_id}:{list_limit}:{mask}"


def proposed_update_partial_confirm_callback(
    update_id: int,
    *,
    selected_fields: tuple[str, ...],
    changed_fields: list[str] | tuple[str, ...],
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    mask = encode_update_field_mask(selected_fields, changed_fields)
    return f"{UPDATE_PARTIAL_CONFIRM_CALLBACK_PREFIX}{update_id}:{list_limit}:{mask}"


def proposed_update_partial_apply_callback(
    update_id: int,
    *,
    selected_fields: tuple[str, ...],
    changed_fields: list[str] | tuple[str, ...],
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    mask = encode_update_field_mask(selected_fields, changed_fields)
    return f"{UPDATE_PARTIAL_APPLY_CALLBACK_PREFIX}{update_id}:{list_limit}:{mask}"


def proposed_update_apply_confirm_callback(
    update_id: int,
    *,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{UPDATE_APPLY_CONFIRM_CALLBACK_PREFIX}{update_id}:{list_limit}"


def proposed_update_reject_confirm_callback(
    update_id: int,
    *,
    list_limit: int = UPDATE_LIST_DEFAULT_LIMIT,
) -> str:
    return f"{UPDATE_REJECT_CONFIRM_CALLBACK_PREFIX}{update_id}:{list_limit}"


def format_proposed_update_detail(
    update: ProposedEventUpdateRecord,
) -> str:
    provenance = parse_researcher_provenance(update.evidence)
    lines = [
        format_major_title(f"Update {format_update_handle(update.id)}"),
        "",
        format_field_line("Event ID", update.event_id, kind="id"),
        format_field_line("Type", update.update_type),
        format_field_line("Confidence", f"{update.confidence:.2f}"),
    ]
    if update.change_summary and not is_generic_update_summary(update.change_summary):
        if provenance is None:
            lines.append(format_field_line("Summary", update.change_summary))
        else:
            lines.append(
                format_bounded_field_line(
                    "Summary",
                    update.change_summary,
                    max_html_chars=400,
                )
            )

    changed_field_count = max(1, len(proposed_update_changed_field_names(update)))
    changes = proposed_update_changes(
        update,
        max_value_html_chars=(
            min(450, max(120, 1_600 // (2 * changed_field_count)))
            if provenance is not None
            else None
        ),
    )
    if changes:
        lines.extend(["", "<b>What's changed</b>"])
        lines.extend(changes)
    elif proposed_update_has_field_values(update):
        lines.extend(["", PROPOSED_VALUES_MATCH_STORED_NOTE])

    if provenance is not None:
        base = "\n".join(lines)
        source_check = format_researcher_source_check(
            provenance,
            max_html_chars=4_096 - len(base) - 2,
        )
        if source_check:
            lines.extend(["", source_check])
    elif update.evidence:
        lines.extend(["", format_stored_evidence(update.evidence)])

    return "\n".join(lines)


def proposed_update_changes(
    update: ProposedEventUpdateRecord,
    *,
    max_value_html_chars: int | None = None,
) -> list[str]:
    lines = []
    for field, proposed_value in update.proposed_fields.items():
        if is_empty_proposed_update_value(proposed_value):
            continue
        current_value = update.current_fields.get(field)
        if current_value == proposed_value:
            continue
        lines.append(
            "\n".join(
                [
                    f"- <b>{escape(str(field))}</b>",
                    "  "
                    + format_removed_json_field_value(
                        current_value,
                        field=field,
                        max_html_chars=max_value_html_chars,
                    ),
                    "  "
                    + format_proposed_json_field_value(
                        proposed_value,
                        field=field,
                        max_html_chars=max_value_html_chars,
                    ),
                ]
            )
        )

    return lines


def proposed_update_changed_field_names(update: ProposedEventUpdateRecord) -> list[str]:
    return [
        field
        for field, proposed_value in update.proposed_fields.items()
        if not is_empty_proposed_update_value(proposed_value)
        and update.current_fields.get(field) != proposed_value
    ]


def proposed_update_has_field_values(update: ProposedEventUpdateRecord) -> bool:
    return any(
        not is_empty_proposed_update_value(value)
        for value in update.proposed_fields.values()
    )


def encode_update_field_mask(
    selected_fields: tuple[str, ...],
    changed_fields: list[str] | tuple[str, ...],
) -> int:
    selected = set(selected_fields)
    mask = 0
    for index, field in enumerate(changed_fields):
        if field in selected:
            mask |= 1 << index
    return mask


def decode_update_field_mask(
    mask: int,
    changed_fields: list[str] | tuple[str, ...],
) -> tuple[str, ...]:
    return tuple(
        field for index, field in enumerate(changed_fields) if mask & (1 << index)
    )


def is_empty_proposed_update_value(value: object) -> bool:
    return value == "" or value == "unknown"


def format_proposed_json_field_value(
    value: object,
    *,
    field: str,
    max_html_chars: int | None = None,
) -> str:
    if value is None:
        return "<i>clear</i>"
    return format_json_field_value(
        value,
        field=field,
        max_html_chars=max_html_chars,
    )


def is_generic_update_summary(summary: str) -> bool:
    return summary.startswith("Registration update proposed:")


def format_json_field_value(
    value: object,
    *,
    field: str,
    max_html_chars: int | None = None,
) -> str:
    if value in {None, ""}:
        raw_value = "unknown"
    elif isinstance(value, tuple | list):
        raw_value = ",".join(str(item) for item in value) or "unknown"
    else:
        raw_value = str(value)

    rendered_value = (
        escape(raw_value)
        if max_html_chars is None
        else bounded_html_escape(raw_value, max_html_chars=max_html_chars)
    )
    kind = field_value_kind(field)
    if kind == "id":
        return f"<code>{rendered_value}</code>"
    if kind == "tag":
        return f"<u>{rendered_value}</u>"
    return rendered_value


def format_removed_json_field_value(
    value: object,
    *,
    field: str,
    max_html_chars: int | None = None,
) -> str:
    return (
        "<s>"
        f"{format_json_field_value(value, field=field, max_html_chars=max_html_chars)}"
        "</s>"
    )


def format_optional_code(value: str | None) -> str:
    return f"<code>{escape(value)}</code>" if value else "<code>unknown</code>"


def field_value_kind(field: str) -> str:
    normalized = field.casefold()
    if normalized in {"id", "event_id", "public_id"} or normalized.endswith("_id"):
        return "id"
    if normalized in {"distance", "distances", "region_tags", "regions", "tags"}:
        return "tag"
    return "text"


def format_update_handle(update_id: int) -> str:
    return f"#{update_id}"


def format_suggestion_handle(suggestion_id: int) -> str:
    return f"#{suggestion_id}"


def format_region_tags(regions: tuple[str, ...]) -> str | None:
    return ",".join(regions) if regions else None


def format_submitter(suggestion) -> str:
    if suggestion.source == "telegram":
        return "Telegram user"
    if suggestion.source == "seed":
        return "Seed list"
    return "unknown"


def event_to_edit_state(event) -> dict[str, object]:
    return {
        "name": event.name,
        "event_date": event.event_date,
        "city": event.city,
        "country": event.country,
        "timezone": event.timezone,
        "distances": event.distances,
        "regions": event.regions,
        "official_url": event.official_url,
        "registration_url": event.registration_url,
        "registration_status": event.registration_status,
        "registration_open_at": event.registration_open_at,
        "registration_open_precision": event.registration_open_precision,
        "registration_close_at": event.registration_close_at,
    }


def format_edit_event_prompt(event) -> str:
    lines = [
        "<b>💬 Edit event</b>",
        f"<b>{escape(event.name)}</b>",
        format_field_line("ID", event.public_id, kind="id"),
        "Public ID cannot be edited.",
        "",
        "<b>Editable fields</b>:",
    ]
    for field in EDITABLE_FIELDS:
        value = format_field_value(field, getattr(event, event_attr_name(field)))
        lines.append(f"- {format_edit_field_line(field, value)}")
    lines.extend(
        [
            "",
            "Send a field name.",
            "<b>Example</b>: <i>event_date</i>",
        ]
    )
    return "\n".join(lines)


def format_edit_field_error() -> str:
    lines = [
        "Send one editable field name.",
        "Public ID cannot be edited.",
        "",
        "<b>Editable fields</b>:",
    ]
    lines.extend(f"- <code>{field}</code>" for field in EDITABLE_FIELDS)
    return "\n".join(lines)


def event_attr_name(field: str) -> str:
    if field == "name":
        return "name"
    if field == "event_date":
        return "event_date"

    return field


def parse_edit_field(value: str) -> str | None:
    normalized = value.casefold().replace("-", " ").replace("_", " ").strip()
    if normalized in {"public id", "public_id", "id"}:
        return None

    return EDIT_FIELD_ALIASES.get(normalized)


async def ask_edit_value(message: Message, field: str, value: object) -> None:
    lines = [
        "<b>💬 Edit event</b>",
        format_field_line("Field", field, kind="id"),
        "Send a new value.",
        format_field_line(
            "Current",
            format_field_value(field, value),
            kind=field_value_kind(field),
        ),
    ]
    if field == "event_date":
        lines.append("Use <code>YYYY-MM-DD</code>, or <code>-</code> if unknown.")
    elif field == "distances":
        lines.append(
            "Public ID cannot be changed, so the current ID distance must stay included."
        )
    elif field == "registration_status":
        lines.append(
            "Use one of: "
            f"<i>{', '.join(sorted(REGISTRATION_STATUSES))}</i>."
        )
    elif field in {"registration_open_at", "registration_close_at"}:
        lines.append(
            "Use <code>YYYY-MM-DD</code>, <code>YYYY-MM-DD HH:MM</code>, "
            "or <code>-</code>."
        )
    elif field == "registration_open_precision":
        lines.append(
            "Use one of: "
            f"<i>{', '.join(sorted(REGISTRATION_OPEN_PRECISIONS))}</i>."
        )
    elif field == "regions":
        lines.append(
            "Use comma-separated tags, for example <i>global,eu,de</i>. "
            f"{format_field_line('Known', ','.join(REGION_LABELS), kind='tag')}"
        )
    elif field == "registration_url":
        lines.append("Use <code>-</code> if there is no separate registration page.")

    buttons = ("-",) if field in {
        "event_date",
        "registration_url",
        "registration_open_at",
        "registration_close_at",
    } else ()
    reply_markup = (
        distance_dialog_keyboard()
        if field == "distances"
        else dialog_keyboard(*buttons)
    )
    await message.answer("\n".join(lines), reply_markup=reply_markup)


def format_edit_field_line(field: str, value: object) -> str:
    return (
        f"<code>{escape(field)}</code>: "
        f"{format_json_field_value(value, field=field)}"
    )


def parse_edit_value(field: str, value: str) -> object:
    if field in {"name", "city", "country"}:
        if not value:
            raise ValueError(f"Send a value for <code>{FIELD_LABELS[field]}</code>.")
        return value
    if field == "timezone":
        if "/" not in value:
            raise ValueError(
                "Please send an IANA timezone, for example <i>Europe/Berlin</i>."
            )
        return value
    if field == "event_date":
        try:
            return parse_optional_date(value)
        except ValueError as error:
            raise ValueError(
                "Use <code>YYYY-MM-DD</code>, or <code>-</code> if unknown."
            ) from error
    if field == "registration_status":
        return parse_registration_status(value)
    if field in {"registration_open_at", "registration_close_at"}:
        return parse_optional_registration_time(value)
    if field == "registration_open_precision":
        return parse_registration_open_precision(value)
    if field == "distances":
        return parse_distances(value)
    if field == "regions":
        return parse_regions(value)
    if field == "official_url":
        if not valid_url(value):
            raise ValueError("Please send a full URL starting with http:// or https://.")
        return value
    if field == "registration_url":
        registration_url = parse_optional_url(value)
        if registration_url is not None and not valid_url(registration_url):
            raise ValueError(
                "Please send a full URL starting with http:// or https://, or <code>-</code>."
            )
        return registration_url

    raise ValueError("This field cannot be edited.")


async def ask_field_confirmation(message: Message, field: str, value: object) -> None:
    lines = [
        f"<b>💬 {FIELD_LABELS[field]}</b>",
        format_draft_field_line(field, value),
        "Reply ok to keep it, or send the corrected value.",
    ]
    if field == "event_date":
        lines.append("Use <code>YYYY-MM-DD</code>, or <code>-</code> if unknown.")
    elif field == "registration_status":
        lines.append(
            "Use one of: "
            f"<i>{', '.join(sorted(REGISTRATION_STATUSES))}</i>."
        )
    elif field in {"registration_open_at", "registration_close_at"}:
        lines.append(
            "Use <code>YYYY-MM-DD</code>, <code>YYYY-MM-DD HH:MM</code>, "
            "or <code>-</code>."
        )
    elif field == "registration_open_precision":
        lines.append(
            "Use one of: "
            f"<i>{', '.join(sorted(REGISTRATION_OPEN_PRECISIONS))}</i>."
        )
    elif field == "regions":
        lines.append(
            "Use comma-separated tags, for example <i>global,eu,de</i>. "
            f"{format_field_line('Known', ','.join(REGION_LABELS), kind='tag')}"
        )
    elif field == "registration_url":
        lines.append("Use <code>-</code> if there is no separate registration page.")

    buttons = ["ok"]
    if field in {
        "event_date",
        "registration_url",
        "registration_open_at",
        "registration_close_at",
    }:
        buttons.append("-")

    reply_markup = (
        distance_dialog_keyboard(*buttons)
        if field == "distances"
        else dialog_keyboard(*buttons)
    )
    await message.answer("\n".join(lines), reply_markup=reply_markup)


def format_draft_field_line(field: str, value: object) -> str:
    draft_value = format_field_value(field, value)
    if field_value_kind(field) == "id":
        return format_field_line("Draft", draft_value, kind="id")

    return f"<b>Draft</b>: <u>{escape(draft_value)}</u>"


def format_field_value(field: str, value: object) -> str:
    if value is None:
        return "unknown"
    if isinstance(value, tuple | list):
        if field == "distances":
            return format_distance_input_value(value)
        return ",".join(str(item) for item in value) or "unknown"

    return str(value) or "unknown"


def format_distance_input_value(value: tuple[object, ...] | list[object]) -> str:
    codes = [
        DISTANCE_KEY_TO_CODE.get(str(item), str(item))
        for item in value
    ]
    return ",".join(codes) or "unknown"


def confirmed_value(reply: str, current: object) -> object:
    if reply.casefold() in {"ok", "yes", "y", "keep", "confirm", "+"}:
        return current

    return reply


def parse_optional_date(value: str) -> str | None:
    if value in {"", "-", "unknown", "skip"}:
        return None

    date.fromisoformat(value)
    return value


def parse_optional_registration_time(value: str) -> str | None:
    value = value.strip()
    if value.casefold() in {"", "-", "unknown", "skip"}:
        return None

    if re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        date.fromisoformat(value)
        return value

    normalized = value.replace(" ", "T", 1)
    try:
        datetime.fromisoformat(normalized)
    except ValueError as error:
        raise ValueError(
            "Use <code>YYYY-MM-DD</code>, <code>YYYY-MM-DD HH:MM</code>, "
            "or <code>-</code> if unknown."
        ) from error

    return value


def parse_registration_status(value: str) -> str:
    normalized = normalize_choice(value)
    if normalized not in REGISTRATION_STATUSES:
        raise ValueError(
            "Use one of: "
            f"<i>{', '.join(sorted(REGISTRATION_STATUSES))}</i>."
        )
    return normalized


def parse_registration_open_precision(value: str) -> str:
    normalized = normalize_choice(value)
    if normalized not in REGISTRATION_OPEN_PRECISIONS:
        raise ValueError(
            "Use one of: "
            f"<i>{', '.join(sorted(REGISTRATION_OPEN_PRECISIONS))}</i>."
        )
    return normalized


def normalize_choice(value: str) -> str:
    return value.strip().casefold().replace("-", "_").replace(" ", "_")


def parse_distances(value: str) -> tuple[str, ...]:
    normalized = value.casefold().replace("_", " ").replace("-", " ")
    terms = [term.strip() for term in normalized.replace("/", ",").split(",") if term.strip()]
    if not terms:
        raise ValueError(
            "Send one of these distance tags.\n"
            f"{format_field_line('Supported', supported_distance_help(), kind='tag')}"
        )

    distances: list[str] = []
    for term in terms:
        distance = parse_distance_term(term)
        if distance is None:
            raise ValueError(
                format_field_line(
                    "Supported distances",
                    supported_distance_help(),
                    kind="tag",
                )
            )
        distances.append(distance)

    return tuple(dict.fromkeys(distances))


def parse_distance_term(term: str) -> str | None:
    if term in DISTANCE_CODE_TO_KEY:
        return DISTANCE_CODE_TO_KEY[term]
    if term.endswith("k") and term[:-1] in DISTANCE_CODE_TO_KEY:
        return DISTANCE_CODE_TO_KEY[term[:-1]]
    if term in DISTANCE_KEY_TO_CODE:
        return term
    if term in {"half", "half marathon"}:
        return "half_marathon"

    return None


def public_id_distance_code(public_id: str) -> str:
    return public_id.rsplit(".", maxsplit=1)[-1]


def supported_distance_codes() -> str:
    return ",".join(f".{code}" for code in DISTANCE_CODE_TO_KEY)


def supported_distance_help() -> str:
    return ", ".join(
        f"{code}={DISTANCE_LABELS.get(distance_key, distance_key)}"
        for code, distance_key in DISTANCE_CODE_TO_KEY.items()
    )


def parse_regions(value: str) -> tuple[str, ...]:
    regions = tuple(
        dict.fromkeys(
            region.strip().casefold()
            for region in value.replace(";", ",").replace(" ", ",").split(",")
            if region.strip()
        )
    )
    if not regions:
        raise ValueError("Send at least one region tag, for example <i>global,eu</i>.")
    has_invalid_region = any(
        region not in {"global", "eu"} and (len(region) != 2 or not region.isalpha())
        for region in regions
    )
    if has_invalid_region:
        raise ValueError(
            "Use short region tags like <code>global</code>, <code>eu</code>, "
            "or ISO alpha-2 country tags like <code>de</code>."
        )

    return regions


def parse_optional_url(value: str) -> str | None:
    if value in {"", "-", "unknown", "same", "skip"}:
        return None

    return value


def parse_queue_number(value: str) -> int | None:
    normalized = value.strip()
    if normalized.startswith("#"):
        normalized = normalized[1:]
    if not normalized.isdigit():
        return None

    number = int(normalized)
    return number if number >= 1 else None


def parse_update_record_id(value: str) -> int | None:
    return parse_queue_number(value)


def parse_suggestion_record_id(value: str) -> int | None:
    return parse_queue_number(value)


def parse_record_id_callback(value: str) -> int | None:
    if not value.isdigit():
        return None

    record_id = int(value)
    return record_id if record_id >= 1 else None


def parse_update_list_callback_payload(value: str) -> int:
    try:
        return parse_update_limit(value)
    except ValueError:
        return UPDATE_LIST_DEFAULT_LIMIT


def parse_update_show_callback_payload(value: str) -> tuple[int | None, int]:
    parts = value.split(":")
    if len(parts) not in {1, 2}:
        return None, UPDATE_LIST_DEFAULT_LIMIT

    list_limit = (
        parse_update_list_callback_payload(parts[1])
        if len(parts) == 2
        else UPDATE_LIST_DEFAULT_LIMIT
    )
    return parse_record_id_callback(parts[0]), list_limit


def parse_update_action_callback_payload(value: str) -> tuple[int | None, int]:
    parts = value.split(":")
    if not parts:
        return None, UPDATE_LIST_DEFAULT_LIMIT

    update_id = parse_record_id_callback(parts[0])
    list_limit = (
        parse_update_list_callback_payload(parts[1])
        if len(parts) >= 2
        else UPDATE_LIST_DEFAULT_LIMIT
    )
    return update_id, list_limit


def parse_update_partial_callback_payload(value: str) -> tuple[int | None, int, int]:
    parts = value.split(":")
    if len(parts) not in {1, 2, 3}:
        return None, UPDATE_LIST_DEFAULT_LIMIT, 0

    update_id = parse_record_id_callback(parts[0])
    list_limit = (
        parse_update_list_callback_payload(parts[1])
        if len(parts) >= 2
        else UPDATE_LIST_DEFAULT_LIMIT
    )
    try:
        mask = int(parts[2]) if len(parts) == 3 else 0
    except ValueError:
        mask = 0

    return update_id, list_limit, max(mask, 0)


def parse_suggestion_action_callback_payload(value: str) -> tuple[int | None, int | None, int]:
    parts = value.split(":")
    if not parts:
        return None, None, 1

    suggestion_id = parse_record_id_callback(parts[0])
    sequence = parse_queue_number(parts[1]) if len(parts) >= 2 else None
    try:
        list_limit = parse_suggestion_limit(parts[2]) if len(parts) >= 3 else 1
    except ValueError:
        list_limit = 1
    return suggestion_id, sequence, list_limit


def parse_suggestion_show_callback_payload(value: str) -> tuple[int | None, int | None, int]:
    parts = value.split(":")
    if len(parts) == 2:
        return None, parse_record_id_callback(parts[0]), parse_suggestion_list_callback_payload(
            parts[1]
        )
    if len(parts) != 3:
        return None, None, SUGGESTION_LIST_DEFAULT_LIMIT

    try:
        list_limit = parse_suggestion_list_callback_payload(parts[2])
    except ValueError:
        list_limit = SUGGESTION_LIST_DEFAULT_LIMIT
    return parse_queue_number(parts[0]), parse_record_id_callback(parts[1]), list_limit


def parse_suggestion_card_callback_payload(value: str) -> tuple[int | None, int]:
    parts = value.split(":")
    if len(parts) not in {1, 2}:
        return None, SUGGESTION_LIST_DEFAULT_LIMIT

    list_limit = (
        parse_suggestion_list_callback_payload(parts[1])
        if len(parts) == 2
        else SUGGESTION_LIST_DEFAULT_LIMIT
    )
    return parse_record_id_callback(parts[0]), list_limit


def parse_suggestion_list_callback_payload(value: str) -> int:
    try:
        return parse_suggestion_limit(value)
    except ValueError:
        return SUGGESTION_LIST_DEFAULT_LIMIT


def parse_archive_show_callback_payload(value: str) -> tuple[str, int]:
    parts = value.split(":")
    if len(parts) not in {1, 2}:
        return "", ARCHIVE_LIST_DEFAULT_LIMIT

    try:
        list_limit = (
            parse_archive_limit(parts[1])
            if len(parts) == 2
            else ARCHIVE_LIST_DEFAULT_LIMIT
        )
    except ValueError:
        list_limit = ARCHIVE_LIST_DEFAULT_LIMIT
    return parts[0], list_limit


def parse_restore_callback_payload(value: str) -> tuple[str, int]:
    parts = value.split(":")
    if len(parts) not in {1, 2}:
        return "", ARCHIVE_LIST_DEFAULT_LIMIT
    if len(parts) == 1:
        return parts[0], ARCHIVE_LIST_DEFAULT_LIMIT

    try:
        list_limit = parse_archive_limit(parts[1])
    except ValueError:
        list_limit = ARCHIVE_LIST_DEFAULT_LIMIT
    return parts[0], list_limit


def parse_show_suggestion_number(value: str) -> int:
    normalized = value.strip()
    if not normalized:
        return 1

    number = parse_queue_number(normalized)
    if number is None:
        raise ValueError("Use a suggestion number, for example <i>3</i>.")

    return number


def parse_suggestion_limit(value: str) -> int:
    normalized = value.strip()
    if not normalized:
        return SUGGESTION_LIST_DEFAULT_LIMIT
    if not normalized.isdigit() or int(normalized) < 1:
        raise ValueError("Use a list size, for example <i>5</i>.")

    return min(int(normalized), EVENT_SUGGESTION_MAX_PENDING_TOTAL)


def parse_archive_limit(value: str) -> int:
    normalized = value.strip()
    if not normalized:
        return ARCHIVE_LIST_DEFAULT_LIMIT
    if not normalized.isdigit() or int(normalized) < 1:
        raise ValueError("Use a list size, for example <i>20</i>.")

    return min(int(normalized), ARCHIVE_LIST_MAX_LIMIT)


def parse_update_limit(value: str) -> int:
    normalized = value.strip()
    if not normalized:
        return UPDATE_LIST_DEFAULT_LIMIT
    if not normalized.isdigit() or int(normalized) < 1:
        raise ValueError("Use a list size, for example <i>20</i>.")

    return min(int(normalized), UPDATE_LIST_MAX_LIMIT)


def optional_string(value: object) -> str | None:
    if value is None:
        return None

    return str(value)


def valid_url(value: str) -> bool:
    return value.startswith(("https://", "http://"))
