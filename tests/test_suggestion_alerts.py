import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest
from pydantic import ValidationError

from run4221.bot.moderator import suggestion_show_callback
from run4221.bot.suggestion_alerts import send_next_suggestion_alert
from run4221.config import Settings
from run4221.db.bootstrap import initialize_database
from run4221.db.repository import (
    add_event_suggestion,
    count_event_suggestions,
    initialize_suggestion_alerts,
    update_event_suggestion_status,
)
from run4221.db.research import admit_suggestion
from tests.test_database import suggestion_payload


@pytest.fixture
def db(tmp_path):
    url = f"sqlite:///{tmp_path / 'alerts.sqlite3'}"
    initialize_database(url, seed_initial_events=False)
    return url


def deliver(bot, db):
    return asyncio.run(send_next_suggestion_alert(bot, 77, database_url=db))


def test_suggestion_alert_recipient_is_one_authorized_moderator():
    def settings(ids, environment="production", recipient=None):
        return Settings(
            _env_file=None,
            telegram_bot_token="unused",
            telegram_moderator_ids=ids,
            telegram_moderator_accounts="",
            telegram_moderator_usernames="",
            telegram_suggestion_alert_user_id=recipient,
            app_env=environment,
        )

    assert settings("77").suggestion_alert_recipient == 77
    assert settings("77", "local").suggestion_alert_recipient is None
    assert settings("").suggestion_alert_recipient is None
    assert settings("77,88").suggestion_alert_recipient is None
    assert settings("77,88", recipient=88).suggestion_alert_recipient == 88
    with pytest.raises(ValidationError):
        settings("77", recipient=42)
    with pytest.raises(ValidationError):
        settings("77", recipient=-100)


def test_first_activation_skips_history_then_sends_a_private_review_card(db):
    bot = AsyncMock()
    add_event_suggestion(suggestion_payload(1), database_url=db)
    initialize_suggestion_alerts(77, database_url=db)
    assert not deliver(bot, db)
    bot.send_message.assert_not_awaited()

    submitted = add_event_suggestion(
        replace(suggestion_payload(2), event_name="Race & <test>\n" + "X" * 4096),
        database_url=db,
    )
    assert deliver(bot, db)
    sent = bot.send_message.await_args.kwargs
    assert sent["chat_id"] == 77
    assert sent["link_preview_options"]["is_disabled"]
    assert f"Suggestion #{submitted.id}" in sent["text"]
    assert "Race &amp; &lt;test&gt;" in sent["text"]
    assert "42" in sent["text"] and len(sent["text"]) < 512
    assert submitted.note not in sent["text"] and submitted.url not in sent["text"]
    assert submitted.submitter_username not in sent["text"]
    [[button]] = sent["reply_markup"].inline_keyboard
    assert button.text == "Show" and button.callback_data == suggestion_show_callback(submitted.id)

    initialize_suggestion_alerts(77, database_url=db)
    assert not deliver(bot, db)
    bot.send_message.assert_awaited_once()
    assert count_event_suggestions(database_url=db) == 2


def test_restart_skips_resolved_entries_and_delivers_both_sources_in_order(db):
    bot = AsyncMock()
    initialize_suggestion_alerts(77, database_url=db)
    old = add_event_suggestion(suggestion_payload(1), database_url=db)
    update_event_suggestion_status(old.id, "removed", database_url=db)
    first = admit_suggestion(suggestion_payload(2), database_url=db).suggestion
    second = add_event_suggestion(suggestion_payload(3), database_url=db)
    initialize_suggestion_alerts(77, database_url=db)
    assert deliver(bot, db) and deliver(bot, db)
    assert not deliver(bot, db)
    assert [
        call.kwargs["reply_markup"].inline_keyboard[0][0].callback_data
        for call in bot.send_message.await_args_list
    ] == [suggestion_show_callback(first.id), suggestion_show_callback(second.id)]


def test_delivery_failure_keeps_suggestion_pending_for_retry(db):
    bot = AsyncMock()
    initialize_suggestion_alerts(77, database_url=db)
    request = add_event_suggestion(suggestion_payload(), database_url=db)
    bot.send_message.side_effect = TimeoutError
    with pytest.raises(TimeoutError):
        deliver(bot, db)
    assert count_event_suggestions(database_url=db) == 1
    initialize_suggestion_alerts(77, database_url=db)
    bot.send_message.side_effect = None
    assert deliver(bot, db)
    assert f"Suggestion #{request.id}" in bot.send_message.await_args.kwargs["text"]
    assert not deliver(bot, db)
