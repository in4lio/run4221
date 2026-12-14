from __future__ import annotations

from html import escape
from urllib.parse import urlsplit

from aiogram import F, Router
from aiogram.filters import Command
from aiogram.fsm.context import FSMContext
from aiogram.fsm.state import State, StatesGroup
from aiogram.types import Message

from run4221.bot.auth import is_moderator_account
from run4221.bot.formatting import format_field_line
from run4221.bot.keyboards import (
    dialog_keyboard,
    distance_dialog_keyboard,
    is_cancel_text,
    remove_dialog_keyboard,
)
from run4221.bot.prompts import waiting_prompt
from run4221.config import get_settings
from run4221.db.repository import (
    EventSuggestionCreate,
    EventWriteError,
    add_event_suggestion,
)
from run4221.db.suggestion_privacy import TELEGRAM, quota_tag
from run4221.events import DISTANCE_CODE_TO_KEY, DISTANCE_KEY_TO_CODE, DISTANCE_LABELS

router = Router(name="suggestions")


class SuggestEventStates(StatesGroup):
    name = State()
    url = State()
    distances = State()


@router.message(Command("suggest"))
async def handle_suggest(message: Message, state: FSMContext) -> None:
    await state.clear()
    await state.set_state(SuggestEventStates.name)
    await message.answer(
        waiting_prompt(
            "Suggest event",
            "event name",
            example="Berlin Marathon",
            extra=(
                "Please omit personal details. Use a public event link.",
                "Publication is not guaranteed.",
            ),
        ),
        reply_markup=dialog_keyboard(),
    )


@router.message(SuggestEventStates.name, lambda message: is_cancel_text(message.text))
@router.message(SuggestEventStates.url, lambda message: is_cancel_text(message.text))
@router.message(SuggestEventStates.distances, lambda message: is_cancel_text(message.text))
async def handle_suggest_cancel_button(message: Message, state: FSMContext) -> None:
    await state.clear()
    await message.answer("Cancelled.", reply_markup=remove_dialog_keyboard())


@router.message(SuggestEventStates.name, ~F.text.startswith("/"))
async def handle_suggest_name(message: Message, state: FSMContext) -> None:
    name = text_value(message)
    if not name:
        await message.answer("Send the event name, for example <i>Berlin Marathon</i>.")
        return

    await state.update_data(event_name=name)
    await state.set_state(SuggestEventStates.url)
    await message.answer(
        waiting_prompt("Suggest event", "official event or registration URL"),
        reply_markup=dialog_keyboard(),
    )


@router.message(SuggestEventStates.url, ~F.text.startswith("/"))
async def handle_suggest_url(message: Message, state: FSMContext) -> None:
    value = text_value(message)
    if not valid_url(value):
        await message.answer("Send a public event URL starting with http:// or https://.")
        return

    await state.update_data(url=value)
    await state.set_state(SuggestEventStates.distances)
    await message.answer(
        waiting_prompt(
            "Suggest event",
            "distance codes",
            example="42",
            extra=("Selecting a distance submits your suggestion.",),
        ),
        reply_markup=distance_dialog_keyboard(),
    )


@router.message(SuggestEventStates.distances, ~F.text.startswith("/"))
async def handle_suggest_distances(message: Message, state: FSMContext) -> None:
    try:
        distances = parse_distances(text_value(message))
    except ValueError as error:
        await message.answer(str(error))
        return

    user = message.from_user
    if user is None or user.id <= 0:
        await state.clear()
        await message.answer(
            "Please use /suggest in a private chat with the bot.",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    data = await state.get_data()
    key = TELEGRAM
    if not is_moderator_account(user.id, None):
        key = quota_tag(user.id, get_settings().suggestion_quota_secret.get_secret_value())
    try:
        suggestion = add_event_suggestion(
            EventSuggestionCreate(
                event_name=str(data["event_name"]),
                url=str(data["url"]),
                event_date=None,
                location=None,
                region_tags=(),
                distances=distances,
                note=None,
                submitter_key=key,
            )
        )
    except EventWriteError as error:
        await state.clear()
        await message.answer(
            f"Could not save suggestion: {escape(str(error))}",
            reply_markup=remove_dialog_keyboard(),
        )
        return

    await state.clear()
    await message.answer(
        "Suggestion submitted.\n"
        f"{format_field_line('Request ID', f'#{suggestion.id}', kind='id')}\n"
        "A moderator will review it. Publication is not guaranteed.",
        reply_markup=remove_dialog_keyboard(),
    )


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


def supported_distance_help() -> str:
    return ", ".join(
        f"{code}={DISTANCE_LABELS.get(distance_key, distance_key)}"
        for code, distance_key in DISTANCE_CODE_TO_KEY.items()
    )


def valid_url(value: str) -> bool:
    try:
        parts = urlsplit(value)
        return (
            parts.scheme in {"http", "https"}
            and bool(parts.hostname)
            and parts.username is None
            and not any(c.isspace() for c in value)
        )
    except ValueError:
        return False


def text_value(message: Message) -> str:
    return (message.text or "").strip()
