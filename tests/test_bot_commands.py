import asyncio
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock

from aiogram.types import BotCommandScopeChat

from run4221.bot import public
from run4221.bot.commands import configure_bot_commands


class FakeBot:
    def __init__(self) -> None:
        self.calls = []

    async def set_my_commands(self, commands, **kwargs) -> None:
        self.calls.append((commands, kwargs))


def run(coro) -> None:
    asyncio.run(coro)


def test_configure_bot_commands_sets_default_and_moderator_scopes() -> None:
    bot = FakeBot()

    run(configure_bot_commands(bot, moderator_ids=(42,), review_enabled=True))

    assert len(bot.calls) == 2
    public_commands, public_kwargs = bot.calls[0]
    assert [command.command for command in public_commands] == [
        "start",
        "help",
        "list_events",
        "list_open",
        "search_events",
        "show_event",
        "suggest",
        "cancel",
    ]
    assert public_kwargs == {}

    moderator_commands, moderator_kwargs = bot.calls[1]
    moderator_command_names = [command.command for command in moderator_commands]
    assert "show_event" in moderator_command_names
    assert moderator_command_names[len(public_commands):] == [
        "todo",
        "channel_drafts",
        "channel_correction",
        "add_event",
        "archive_event",
        "delete_event",
        "edit_event",
        "list_archive",
        "restore_event",
        "update_event",
        "apply_update",
        "list_updates",
        "next_update",
        "reject_update",
        "show_update",
        "apply_suggestion",
        "list_suggestions",
        "next_suggestion",
        "reject_suggestion",
        "show_suggestion",
        "review_login",
        "review_moderate",
        "review_revoke",
    ]
    assert isinstance(moderator_kwargs["scope"], BotCommandScopeChat)
    assert moderator_kwargs["scope"].chat_id == 42


def test_menu_and_help_match_the_callers_access(monkeypatch):
    monkeypatch.setattr(public, "is_moderator_account", lambda uid, username: uid == 42)
    for ids, enabled in [((42,), True), ((42,), False), ((42, 43), True)]:
        settings = SimpleNamespace(review_auth_db="db" if enabled else None, moderator_ids=ids)
        monkeypatch.setattr(public, "get_settings", lambda s=settings: s)
        bot = FakeBot()
        run(configure_bot_commands(bot, ids, review_enabled=enabled))
        default, moderator = bot.calls[0][0], bot.calls[1][0]
        for uid, kind in [(42, "private"), (42, "group"), (11, "private")]:
            user = SimpleNamespace(id=uid, username=None, is_bot=False)
            msg = SimpleNamespace(chat=SimpleNamespace(type=kind, id=uid), bot=bot,
                                  from_user=user, answer=AsyncMock())
            callback = SimpleNamespace(from_user=user, message=msg, answer=AsyncMock())
            owner = uid == 42 and kind == "private"
            for handler, arg in [(public.handle_start, msg), (public.handle_help, msg),
                                 (public.handle_help_callback, callback)]:
                before = len(bot.calls)
                run(handler(arg))
                text = msg.answer.await_args.args[0]
                names = set(re.findall(r"^/(\w+)", text, re.MULTILINE))
                assert names == {c.command for c in (moderator if owner else default)}
                assert ("review_login" in names) == (owner and enabled and len(ids) == 1)
                assert len(text) <= 4096
                assert len(bot.calls) == before + int(owner)
                if owner:
                    assert bot.calls[-1] == bot.calls[1]
